//! In-memory sorted table of recent writes (all versions).
//!
//! Backed by a lock-free skip list: the single writer inserts while any number of readers
//! iterate, so a long scan never blocks a commit.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::ops::Bound;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use crossbeam_skiplist::SkipMap;

use crate::error::Result;
use crate::types::{compare_versions, Entry, Timestamp, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VersionKey {
    key: Vec<u8>,
    ts: Timestamp,
}

impl Ord for VersionKey {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_versions(&self.key, self.ts, &other.key, other.ts)
    }
}

impl PartialOrd for VersionKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
pub struct Memtable {
    map: SkipMap<VersionKey, Value>,
    bytes: AtomicUsize,
    max_ts: std::sync::atomic::AtomicU64,
}

impl Memtable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&self, key: Vec<u8>, ts: Timestamp, value: Value) {
        let size = key.len() + 8 + value.as_put().map_or(0, <[u8]>::len) + 48;
        self.bytes.fetch_add(size, AtomicOrdering::Relaxed);
        self.max_ts.fetch_max(ts, AtomicOrdering::Relaxed);
        self.map.insert(VersionKey { key, ts }, value);
    }

    /// Approximate memory used by the entries.
    pub fn approx_bytes(&self) -> usize {
        self.bytes.load(AtomicOrdering::Relaxed)
    }

    pub fn max_ts(&self) -> Timestamp {
        self.max_ts.load(AtomicOrdering::Relaxed)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Newest version of `key` with timestamp `<= read_ts`.
    pub fn get(&self, key: &[u8], read_ts: Timestamp) -> Option<(Timestamp, Value)> {
        let start = VersionKey {
            key: key.to_vec(),
            ts: read_ts,
        };
        let e = self.map.range(start..).next()?;
        (e.key().key == key).then(|| (e.key().ts, e.value().clone()))
    }

    /// Every entry in internal order (for flushing).
    pub fn iter(&self) -> impl Iterator<Item = Entry> + '_ {
        self.map.iter().map(|e| Entry {
            key: e.key().key.clone(),
            ts: e.key().ts,
            value: e.value().clone(),
        })
    }
}

/// Owned iterator over all versions of keys in `[start, end)`. It refills a small buffer
/// from the skip list, so it does not borrow the memtable.
pub struct MemtableIter {
    mem: Arc<Memtable>,
    lower: Bound<VersionKey>,
    end: Option<Vec<u8>>,
    buf: VecDeque<Entry>,
    done: bool,
}

impl MemtableIter {
    pub fn new(mem: Arc<Memtable>, start: &[u8], end: Option<&[u8]>) -> Self {
        Self {
            mem,
            lower: Bound::Included(VersionKey {
                key: start.to_vec(),
                ts: Timestamp::MAX,
            }),
            end: end.map(<[u8]>::to_vec),
            buf: VecDeque::new(),
            done: false,
        }
    }

    fn refill(&mut self) {
        let upper = match &self.end {
            Some(e) => Bound::Excluded(VersionKey {
                key: e.clone(),
                ts: Timestamp::MAX,
            }),
            None => Bound::Unbounded,
        };
        for e in self.mem.map.range((self.lower.clone(), upper)).take(512) {
            self.buf.push_back(Entry {
                key: e.key().key.clone(),
                ts: e.key().ts,
                value: e.value().clone(),
            });
        }
        match self.buf.back() {
            Some(last) => {
                self.lower = Bound::Excluded(VersionKey {
                    key: last.key.clone(),
                    ts: last.ts,
                })
            }
            None => self.done = true,
        }
    }
}

impl Iterator for MemtableIter {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.buf.is_empty() && !self.done {
            self.refill();
        }
        self.buf.pop_front().map(Ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_see_newest_version_at_or_before_timestamp() {
        let m = Arc::new(Memtable::new());
        m.put(b"a".to_vec(), 1, Value::Put(b"v1".to_vec()));
        m.put(b"a".to_vec(), 5, Value::Put(b"v5".to_vec()));
        m.put(b"a".to_vec(), 9, Value::Delete);
        m.put(b"ab".to_vec(), 2, Value::Put(b"x".to_vec()));
        m.put(b"b".to_vec(), 3, Value::Put(b"y".to_vec()));
        assert_eq!(m.get(b"a", 0), None);
        assert_eq!(m.get(b"a", 4), Some((1, Value::Put(b"v1".to_vec()))));
        assert_eq!(m.get(b"a", 8), Some((5, Value::Put(b"v5".to_vec()))));
        assert_eq!(m.get(b"a", 100), Some((9, Value::Delete)));
        assert_eq!(m.get(b"c", 100), None);
        let keys: Vec<(Vec<u8>, u64)> = MemtableIter::new(m.clone(), b"a", Some(b"b"))
            .map(|e| e.map(|e| (e.key, e.ts)).unwrap())
            .collect();
        assert_eq!(
            keys,
            vec![
                (b"a".to_vec(), 9),
                (b"a".to_vec(), 5),
                (b"a".to_vec(), 1),
                (b"ab".to_vec(), 2)
            ]
        );
        assert_eq!(MemtableIter::new(m, b"", None).count(), 5);
    }

    #[test]
    fn iterator_spans_many_refills() {
        let m = Arc::new(Memtable::new());
        for i in 0..2000u32 {
            m.put(i.to_be_bytes().to_vec(), 1, Value::Put(vec![]));
        }
        assert_eq!(MemtableIter::new(m, b"", None).count(), 2000);
    }
}
