//! Unified error type for QueryForge.

use thiserror::Error;

/// Every fallible function in QueryForge returns this error type.
#[derive(Debug, Error)]
pub enum QfError {
    /// SQL text could not be parsed.
    #[error("SQL parse error: {0}")]
    Parse(#[from] sqlparser::parser::ParserError),

    /// Error from the Arrow library (schema mismatch, bad cast, ...).
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    /// Error from the Parquet reader/writer.
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// Error from the storage engine (IO, corruption, write conflict, ...).
    #[error("{0}")]
    Storage(#[from] queryforge_storage::StorageError),

    /// A transaction could not commit because of a concurrent write; it was rolled back.
    #[error("{0}")]
    Conflict(String),

    /// BEGIN / COMMIT / ROLLBACK used out of order.
    #[error("Transaction error: {0}")]
    Transaction(String),

    /// File system / IO error.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Semantic error found while planning: unknown table/column, type mismatch, ...
    #[error("Planning error: {0}")]
    Plan(String),

    /// SQL feature we have not implemented yet.
    #[error("Not implemented: {0}")]
    NotImplemented(String),

    /// Bug or invariant violation inside the engine.
    #[error("Internal error: {0}")]
    Internal(String),
}

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, QfError>;
