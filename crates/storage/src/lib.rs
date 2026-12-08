//! A versioned LSM-tree key-value store.
//!
//! Every entry is `(key, timestamp) -> Put(value) | Delete`. Writes go to a write-ahead
//! log (checksummed, fsynced) and an in-memory memtable; full memtables are written as
//! immutable sorted tables (SSTables) with a block index and a bloom filter, and a
//! background thread merges SSTables level by level (compaction), dropping versions no
//! open snapshot can see. Reads at timestamp `ts` see the newest version `<= ts`, which is
//! what multi-version concurrency control (`txn`) is built on.

pub mod bloom;
pub mod codec;
pub mod db;
pub mod error;
pub mod failpoint;
pub mod manifest;
pub mod memtable;
pub mod merge;
pub mod sstable;
pub mod txn;
pub mod types;
pub mod wal;

pub use db::{Db, DbStats, Options, Snapshot};
pub use error::{Result, StorageError};
pub use txn::Transaction;
pub use types::{Entry, Timestamp, Value};
