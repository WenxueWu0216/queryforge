//! Basic entry types.

use std::cmp::Ordering;

/// Commit timestamp of a version. Larger is newer.
pub type Timestamp = u64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Put(Vec<u8>),
    /// Tombstone: the key was deleted at this timestamp.
    Delete,
}

impl Value {
    pub fn as_put(&self) -> Option<&[u8]> {
        match self {
            Value::Put(v) => Some(v),
            Value::Delete => None,
        }
    }
}

/// One version of one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub ts: Timestamp,
    pub value: Value,
}

/// Internal order: by key ascending, then newest version first.
pub fn compare_versions(a_key: &[u8], a_ts: Timestamp, b_key: &[u8], b_ts: Timestamp) -> Ordering {
    a_key.cmp(b_key).then(b_ts.cmp(&a_ts))
}
