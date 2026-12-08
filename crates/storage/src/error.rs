//! Errors returned by the storage engine.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// On-disk data failed a checksum or could not be decoded.
    #[error("corruption: {0}")]
    Corruption(String),

    /// A transaction tried to write a key that another transaction committed after it
    /// started (first committer wins).
    #[error("write-write conflict on key {key}: transaction aborted, retry it")]
    WriteConflict { key: String },

    #[error("transaction is no longer active")]
    TransactionClosed,

    #[error("database is closed")]
    Closed,
}

pub type Result<T> = std::result::Result<T, StorageError>;

pub(crate) fn corruption(msg: impl Into<String>) -> StorageError {
    StorageError::Corruption(msg.into())
}
