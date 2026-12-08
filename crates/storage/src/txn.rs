//! Transactions with snapshot isolation.
//!
//! A transaction reads from a snapshot taken when it begins (its read timestamp) and
//! buffers its writes locally, so readers never take locks and never block writers. At
//! commit, under the commit lock, every key it wrote is checked: if another transaction
//! committed a version of that key after our read timestamp, this transaction aborts with
//! `WriteConflict` (first committer wins). Otherwise its writes are appended to the WAL as
//! one record with a new commit timestamp and become visible atomically.
//!
//! While a transaction is open its snapshot is registered with the database, which keeps
//! compaction from discarding any version the transaction can still read.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use crate::db::{Inner, Snapshot};
use crate::error::{Result, StorageError};
use crate::merge::VisibleIter;
use crate::types::{Timestamp, Value};

pub struct Transaction {
    inner: Arc<Inner>,
    snapshot: Snapshot,
    writes: BTreeMap<Vec<u8>, Value>,
}

impl Transaction {
    pub(crate) fn new(inner: Arc<Inner>) -> Self {
        let snapshot = Inner::snapshot(&inner);
        Self {
            inner,
            snapshot,
            writes: BTreeMap::new(),
        }
    }

    /// The commit timestamp this transaction reads at.
    pub fn read_ts(&self) -> Timestamp {
        self.snapshot.ts()
    }

    /// Number of buffered writes.
    pub fn pending_writes(&self) -> usize {
        self.writes.len()
    }

    pub fn put(&mut self, key: Vec<u8>, value: Vec<u8>) {
        self.writes.insert(key, Value::Put(value));
    }

    pub fn delete(&mut self, key: Vec<u8>) {
        self.writes.insert(key, Value::Delete);
    }

    pub fn write_batch(&mut self, ops: Vec<(Vec<u8>, Value)>) {
        self.writes.extend(ops);
    }

    /// Own writes first, then the snapshot.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        match self.writes.get(key) {
            Some(Value::Put(v)) => Ok(Some(v.clone())),
            Some(Value::Delete) => Ok(None),
            None => self.snapshot.get(key),
        }
    }

    /// Visible pairs in `[start, end)`: the snapshot overlaid with this transaction's own
    /// writes (copied when the scan starts).
    pub fn scan(&self, start: &[u8], end: Option<&[u8]>) -> OverlayIter {
        let hi = end.map_or(Bound::Unbounded, |e| Bound::Excluded(e.to_vec()));
        let local: Vec<(Vec<u8>, Value)> = self
            .writes
            .range((Bound::Included(start.to_vec()), hi))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        OverlayIter {
            base: self.snapshot.scan(start, end),
            base_next: None,
            local: local.into_iter().peekable(),
        }
    }

    /// Commit. Fails with `WriteConflict` (and discards the writes) if another transaction
    /// committed a write to one of our keys after we started.
    pub fn commit(self) -> Result<Timestamp> {
        if self.writes.is_empty() {
            return Ok(self.read_ts());
        }
        let read_ts = self.read_ts();
        let mut writer = self.inner.writer.lock().unwrap();
        for key in self.writes.keys() {
            if let Some((ts, _)) = self.inner.get_at(key, Timestamp::MAX)? {
                if ts > read_ts {
                    return Err(StorageError::WriteConflict {
                        key: describe_key(key),
                    });
                }
            }
        }
        let ops: Vec<(Vec<u8>, Value)> = self.writes.into_iter().collect();
        self.inner.write_locked(&mut writer, ops)
    }

    /// Discard all buffered writes.
    pub fn rollback(self) {}
}

impl std::fmt::Debug for Transaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Transaction(read_ts={}, writes={})",
            self.read_ts(),
            self.writes.len()
        )
    }
}

/// Printable form of a key: text if it is mostly printable, else hex.
pub fn describe_key(key: &[u8]) -> String {
    if key.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        String::from_utf8_lossy(key).to_string()
    } else {
        key.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Merge of a snapshot scan and a transaction's local writes (local wins).
pub struct OverlayIter {
    base: VisibleIter,
    base_next: Option<(Vec<u8>, Vec<u8>)>,
    local: std::iter::Peekable<std::vec::IntoIter<(Vec<u8>, Value)>>,
}

impl Iterator for OverlayIter {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.base_next.is_none() {
                match self.base.next() {
                    Some(Ok(kv)) => self.base_next = Some(kv),
                    Some(Err(e)) => return Some(Err(e)),
                    None => {}
                }
            }
            let order = match (&self.base_next, self.local.peek()) {
                (None, None) => return None,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some((bk, _)), Some((lk, _))) => lk.cmp(bk),
            };
            if order == Ordering::Equal {
                self.base_next = None; // shadowed by the local write
            }
            if order != Ordering::Greater {
                let (k, v) = self.local.next().unwrap();
                if let Value::Put(v) = v {
                    return Some(Ok((k, v)));
                }
            } else {
                return self.base_next.take().map(Ok);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Db, Options, StorageError};

    fn db(dir: &std::path::Path) -> Db {
        Db::open(
            dir,
            Options {
                sync: false,
                background: false,
                memtable_bytes: 4 << 10,
                l0_compaction_trigger: 2,
                level_base_bytes: 16 << 10,
                ..Options::default()
            },
        )
        .unwrap()
    }

    fn all(t: &super::Transaction) -> Vec<(String, String)> {
        t.scan(b"", None)
            .map(|r| {
                let (k, v) = r.unwrap();
                (String::from_utf8(k).unwrap(), String::from_utf8(v).unwrap())
            })
            .collect()
    }

    fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn snapshot_reads_and_own_writes() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(dir.path());
        db.put(b"a", b"1").unwrap();
        db.put(b"c", b"3").unwrap();
        let mut t1 = db.begin();
        db.put(b"b", b"2").unwrap(); // committed after t1 started: invisible to t1
        t1.put(b"d".to_vec(), b"4".to_vec());
        t1.delete(b"a".to_vec());
        t1.put(b"c".to_vec(), b"33".to_vec());
        assert_eq!(all(&t1), pairs(&[("c", "33"), ("d", "4")]));
        assert_eq!(t1.get(b"b").unwrap(), None);
        assert_eq!(
            db.get(b"d").unwrap(),
            None,
            "uncommitted writes are invisible"
        );
        t1.commit().unwrap();
        let t2 = db.begin();
        assert_eq!(all(&t2), pairs(&[("b", "2"), ("c", "33"), ("d", "4")]));
    }

    #[test]
    fn first_committer_wins() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(dir.path());
        db.put(b"x", b"0").unwrap();
        let mut t1 = db.begin();
        let mut t2 = db.begin();
        t1.put(b"x".to_vec(), b"t1".to_vec());
        t2.put(b"x".to_vec(), b"t2".to_vec());
        t2.put(b"y".to_vec(), b"t2".to_vec());
        t1.commit().unwrap();
        let err = t2.commit().unwrap_err();
        assert!(
            matches!(err, StorageError::WriteConflict { ref key } if key == "x"),
            "{err}"
        );
        assert_eq!(db.get(b"x").unwrap(), Some(b"t1".to_vec()));
        assert_eq!(
            db.get(b"y").unwrap(),
            None,
            "the aborted transaction wrote nothing"
        );

        // Disjoint keys never conflict; a rolled-back transaction leaves no trace.
        let mut a = db.begin();
        let mut b = db.begin();
        let mut c = db.begin();
        a.put(b"p".to_vec(), b"a".to_vec());
        b.put(b"q".to_vec(), b"b".to_vec());
        c.put(b"p".to_vec(), b"c".to_vec());
        a.commit().unwrap();
        b.commit().unwrap();
        c.rollback();
        assert_eq!(db.get(b"p").unwrap(), Some(b"a".to_vec()));
    }

    #[test]
    fn open_transactions_keep_their_versions_through_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let db = db(dir.path());
        for i in 0..200u32 {
            db.put(&i.to_be_bytes(), b"old").unwrap();
        }
        let reader = db.begin();
        for round in 0..20 {
            for i in 0..200u32 {
                db.put(&i.to_be_bytes(), format!("new{round}").as_bytes())
                    .unwrap();
            }
            db.flush().unwrap();
        }
        assert!(db.stats().compactions > 0);
        assert_eq!(reader.scan(b"", None).count(), 200);
        assert!(reader
            .scan(b"", None)
            .all(|r| r.unwrap().1 == b"old".to_vec()));
        let dropped_while_open = db.stats().versions_dropped;
        drop(reader);
        for i in 0..200u32 {
            db.put(&i.to_be_bytes(), b"final").unwrap();
        }
        db.flush().unwrap();
        // Force a full merge of everything.
        for _ in 0..10 {
            db.put(b"zz", b"z").unwrap();
            db.flush().unwrap();
        }
        assert!(db.stats().versions_dropped > dropped_while_open);
        assert_eq!(
            db.get(&5u32.to_be_bytes()).unwrap(),
            Some(b"final".to_vec())
        );
    }
}
