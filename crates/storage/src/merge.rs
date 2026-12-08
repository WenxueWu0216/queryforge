//! Merging sorted runs of versions.
//!
//! `MergeIter` combines any number of iterators that each yield entries in internal order
//! into one such stream. On top of it, `VisibleIter` turns versions into the rows a
//! snapshot sees, and `GcIter` drops versions no snapshot can see during compaction.

use std::cmp::Ordering;
use std::collections::binary_heap::{BinaryHeap, PeekMut};

use crate::error::Result;
use crate::types::{compare_versions, Entry, Timestamp, Value};

pub type EntryIter = Box<dyn Iterator<Item = Result<Entry>> + Send>;

struct HeapItem {
    entry: Entry,
    /// Index of the source; lower = newer source, preferred on exact duplicates.
    source: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    // BinaryHeap is a max-heap: reverse so the smallest entry is on top.
    fn cmp(&self, other: &Self) -> Ordering {
        compare_versions(
            &self.entry.key,
            self.entry.ts,
            &other.entry.key,
            other.entry.ts,
        )
        .then(self.source.cmp(&other.source))
        .reverse()
    }
}

/// K-way merge of sorted entry streams. An exact duplicate `(key, ts)` is emitted once,
/// from the newest source.
pub struct MergeIter {
    sources: Vec<EntryIter>,
    heap: BinaryHeap<HeapItem>,
    /// Last emitted `(key, ts)`; the key buffer is reused instead of cloned per entry.
    last_key: Vec<u8>,
    last_ts: Option<Timestamp>,
    error: Option<crate::StorageError>,
    started: bool,
}

impl MergeIter {
    pub fn new(sources: Vec<EntryIter>) -> Self {
        Self {
            sources,
            heap: BinaryHeap::new(),
            last_key: Vec::new(),
            last_ts: None,
            error: None,
            started: false,
        }
    }

    fn pull(&mut self, source: usize) {
        match self.sources[source].next() {
            Some(Ok(entry)) => self.heap.push(HeapItem { entry, source }),
            Some(Err(e)) => self.error = Some(e),
            None => {}
        }
    }
}

impl Iterator for MergeIter {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        if !self.started {
            self.started = true;
            for i in 0..self.sources.len() {
                self.pull(i);
            }
        }
        loop {
            if let Some(e) = self.error.take() {
                self.heap.clear();
                return Some(Err(e));
            }
            // Take the smallest entry and refill from the same source in place: one
            // sift-down instead of a pop plus a push, and none at all while that source
            // keeps producing the smallest entries (the common case for a scan).
            let mut top = self.heap.peek_mut()?;
            let source = top.source;
            let entry = match self.sources[source].next() {
                Some(Ok(next)) => std::mem::replace(&mut top.entry, next),
                other => {
                    if let Some(Err(e)) = other {
                        self.error = Some(e);
                    }
                    PeekMut::pop(top).entry
                }
            };
            if self.last_ts == Some(entry.ts) && self.last_key == entry.key {
                continue;
            }
            self.last_key.clear();
            self.last_key.extend_from_slice(&entry.key);
            self.last_ts = Some(entry.ts);
            return Some(Ok(entry));
        }
    }
}

/// The rows visible at `read_ts`: for each key, its newest version `<= read_ts`, unless
/// that version is a delete.
pub struct VisibleIter {
    inner: EntryIter,
    read_ts: Timestamp,
    /// Key whose visible version was already decided (reused buffer).
    current: Vec<u8>,
    has_current: bool,
}

impl VisibleIter {
    pub fn new(inner: EntryIter, read_ts: Timestamp) -> Self {
        Self {
            inner,
            read_ts,
            current: Vec::new(),
            has_current: false,
        }
    }
}

impl Iterator for VisibleIter {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let e = match self.inner.next()? {
                Ok(e) => e,
                Err(err) => return Some(Err(err)),
            };
            if e.ts > self.read_ts || (self.has_current && self.current == e.key) {
                continue; // too new, or an older version of a key already decided
            }
            self.current.clear();
            self.current.extend_from_slice(&e.key);
            self.has_current = true;
            if let Value::Put(v) = e.value {
                return Some(Ok((e.key, v)));
            }
        }
    }
}

/// Counters from garbage collection during one compaction.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct GcStats {
    pub versions_dropped: u64,
    pub tombstones_dropped: u64,
}

/// Garbage collection for compaction. `watermark` is the oldest timestamp any reader can
/// still use. For each key it keeps every version newer than the watermark plus the newest
/// version at or below it (what a reader at the watermark sees); older versions are
/// dropped. That last version is dropped too if it is a delete and `bottom` is set, i.e.
/// no older data for the key exists below the compaction's output level.
pub struct GcIter {
    inner: EntryIter,
    watermark: Timestamp,
    bottom: bool,
    /// Key whose version at/below the watermark has already been handled.
    settled: Option<Vec<u8>>,
    pub stats: std::sync::Arc<std::sync::Mutex<GcStats>>,
}

impl GcIter {
    pub fn new(inner: EntryIter, watermark: Timestamp, bottom: bool) -> Self {
        Self {
            inner,
            watermark,
            bottom,
            settled: None,
            stats: Default::default(),
        }
    }
}

impl Iterator for GcIter {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let e = match self.inner.next()? {
                Ok(e) => e,
                Err(err) => return Some(Err(err)),
            };
            if e.ts > self.watermark {
                return Some(Ok(e));
            }
            if self.settled.as_ref() == Some(&e.key) {
                self.stats.lock().unwrap().versions_dropped += 1;
                continue;
            }
            self.settled = Some(e.key.clone());
            if self.bottom && e.value == Value::Delete {
                let mut s = self.stats.lock().unwrap();
                s.versions_dropped += 1;
                s.tombstones_dropped += 1;
                continue;
            }
            return Some(Ok(e));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(key: &str, ts: u64, v: Option<&str>) -> Entry {
        Entry {
            key: key.as_bytes().to_vec(),
            ts,
            value: v.map_or(Value::Delete, |v| Value::Put(v.as_bytes().to_vec())),
        }
    }

    fn src(entries: Vec<Entry>) -> EntryIter {
        Box::new(entries.into_iter().map(Ok))
    }

    fn sources() -> Vec<EntryIter> {
        vec![
            src(vec![e("a", 9, None), e("c", 7, Some("c7"))]),
            src(vec![
                e("a", 5, Some("a5")),
                e("b", 4, Some("b4")),
                e("c", 7, Some("c7")),
            ]),
            src(vec![
                e("a", 1, Some("a1")),
                e("b", 2, Some("b2")),
                e("d", 3, None),
            ]),
        ]
    }

    #[test]
    fn merge_orders_and_dedups() {
        let got: Vec<(String, u64)> = MergeIter::new(sources())
            .map(|r| {
                r.map(|e| (String::from_utf8(e.key).unwrap(), e.ts))
                    .unwrap()
            })
            .collect();
        let want = [
            ("a", 9),
            ("a", 5),
            ("a", 1),
            ("b", 4),
            ("b", 2),
            ("c", 7),
            ("d", 3),
        ];
        assert_eq!(
            got,
            want.iter()
                .map(|(k, t)| (k.to_string(), *t))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn visibility_at_timestamps() {
        let at = |ts| {
            VisibleIter::new(Box::new(MergeIter::new(sources())), ts)
                .map(|r| {
                    let (k, v) = r.unwrap();
                    format!(
                        "{}={}",
                        String::from_utf8(k).unwrap(),
                        String::from_utf8(v).unwrap()
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(at(0), Vec::<String>::new());
        assert_eq!(at(3), vec!["a=a1", "b=b2"]);
        assert_eq!(at(6), vec!["a=a5", "b=b4"]);
        assert_eq!(at(100), vec!["b=b4", "c=c7"]);
    }

    #[test]
    fn gc_keeps_what_snapshots_can_see() {
        let run = |watermark, bottom| {
            let gc = GcIter::new(Box::new(MergeIter::new(sources())), watermark, bottom);
            let stats = gc.stats.clone();
            let kept: Vec<(String, u64)> = gc
                .map(|r| {
                    r.map(|e| (String::from_utf8(e.key).unwrap(), e.ts))
                        .unwrap()
                })
                .collect();
            let s = *stats.lock().unwrap();
            (kept, s)
        };
        let names = |v: &[(&str, u64)]| {
            v.iter()
                .map(|(k, t)| (k.to_string(), *t))
                .collect::<Vec<_>>()
        };
        // Watermark 6: a@9 is newer, a@5 is what a reader at 6 sees, a@1 is garbage.
        let (kept, stats) = run(6, false);
        assert_eq!(
            kept,
            names(&[("a", 9), ("a", 5), ("b", 4), ("c", 7), ("d", 3)])
        );
        assert_eq!(stats.versions_dropped, 2);
        // At the bottom level and watermark 100, deleted keys disappear entirely.
        let (kept, stats) = run(100, true);
        assert_eq!(kept, names(&[("b", 4), ("c", 7)]));
        assert_eq!(stats.tombstones_dropped, 2);
    }
}
