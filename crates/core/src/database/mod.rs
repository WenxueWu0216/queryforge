//! Tables stored in the LSM key-value engine (`queryforge-storage`).
//!
//! Key layout (all integers big-endian, so keys sort by table and row id):
//!
//! ```text
//! 'c' + table name          -> table definition (id, columns)
//! 'm' + "next_table_id"     -> u64
//! 'n' + table id (u32)      -> highest reserved row id (u64)
//! 'r' + table id + row id   -> encoded row (see rowcodec)
//! ```
//!
//! The catalog lives in the same store as the rows, so DDL is as durable and atomic as
//! any other write. Row ids are internal, never reused, and handed out in reserved blocks
//! so that concurrent inserts do not contend on one counter key.

pub mod dml;
pub mod rowcodec;
pub mod scan;

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use queryforge_storage::{Db, Options, Snapshot, Transaction, Value};

use crate::catalog::{TableEntry, TableSource};
use crate::error::{QfError, Result};

/// Name of the hidden row-id column that UPDATE and DELETE use internally.
pub const ROWID_COLUMN: &str = "_rowid";

const ROW_ID_BLOCK: u64 = 4096;

pub fn catalog_key(name: &str) -> Vec<u8> {
    let mut k = vec![b'c'];
    k.extend_from_slice(name.as_bytes());
    k
}

fn next_table_id_key() -> Vec<u8> {
    b"mnext_table_id".to_vec()
}

fn row_id_counter_key(table: u32) -> Vec<u8> {
    let mut k = vec![b'n'];
    k.extend_from_slice(&table.to_be_bytes());
    k
}

pub fn row_key(table: u32, row_id: u64) -> Vec<u8> {
    let mut k = Vec::with_capacity(13);
    k.push(b'r');
    k.extend_from_slice(&table.to_be_bytes());
    k.extend_from_slice(&row_id.to_be_bytes());
    k
}

/// `[start, end)` covering every row of `table`.
pub fn table_range(table: u32) -> (Vec<u8>, Vec<u8>) {
    let mut start = vec![b'r'];
    start.extend_from_slice(&table.to_be_bytes());
    let mut end = vec![b'r'];
    end.extend_from_slice(&(table + 1).to_be_bytes());
    (start, end)
}

pub fn row_id_of(key: &[u8]) -> Result<u64> {
    key.get(5..13)
        .and_then(|b| b.try_into().ok())
        .map(u64::from_be_bytes)
        .ok_or_else(|| QfError::Internal("malformed row key".into()))
}

/// A consistent view of the store that queries read from.
pub trait ReadView: Send + Sync {
    /// Visible `(key, value)` pairs with `start <= key < end`.
    fn scan(&self, start: &[u8], end: &[u8]) -> KvIter;
}

pub type KvIter = Box<dyn Iterator<Item = queryforge_storage::Result<(Vec<u8>, Vec<u8>)>> + Send>;

/// Reads through a transaction: its snapshot overlaid with its own uncommitted writes.
pub struct TxnView(pub Arc<Mutex<Transaction>>);

impl ReadView for TxnView {
    fn scan(&self, start: &[u8], end: &[u8]) -> KvIter {
        Box::new(self.0.lock().unwrap().scan(start, Some(end)))
    }
}

impl ReadView for Snapshot {
    fn scan(&self, start: &[u8], end: &[u8]) -> KvIter {
        Box::new(Snapshot::scan(self, start, Some(end)))
    }
}

/// A table stored in the key-value engine.
pub struct StorageTable {
    pub id: u32,
    pub name: String,
    /// The user-visible columns.
    pub schema: SchemaRef,
    pub db: Arc<Db>,
    /// Scans also produce the hidden `_rowid` column (last), for UPDATE and DELETE.
    pub with_rowid: bool,
}

impl fmt::Debug for StorageTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StorageTable({}, id={})", self.name, self.id)
    }
}

fn type_tag(t: &DataType) -> Result<(u8, u8, i8)> {
    Ok(match t {
        DataType::Int64 => (1, 0, 0),
        DataType::Float64 => (2, 0, 0),
        DataType::Utf8 => (3, 0, 0),
        DataType::Boolean => (4, 0, 0),
        DataType::Date32 => (5, 0, 0),
        DataType::Decimal128(p, s) => (6, *p, *s),
        other => {
            return Err(QfError::NotImplemented(format!(
                "column type {other} in a stored table"
            )))
        }
    })
}

fn tag_type(tag: u8, p: u8, s: i8) -> Result<DataType> {
    Ok(match tag {
        1 => DataType::Int64,
        2 => DataType::Float64,
        3 => DataType::Utf8,
        4 => DataType::Boolean,
        5 => DataType::Date32,
        6 => DataType::Decimal128(p, s),
        t => return Err(QfError::Internal(format!("unknown stored type tag {t}"))),
    })
}

fn encode_table_def(id: u32, schema: &Schema) -> Result<Vec<u8>> {
    let mut out = id.to_le_bytes().to_vec();
    out.extend_from_slice(&(schema.fields().len() as u32).to_le_bytes());
    for f in schema.fields() {
        let (tag, p, s) = type_tag(f.data_type())?;
        out.extend_from_slice(&(f.name().len() as u32).to_le_bytes());
        out.extend_from_slice(f.name().as_bytes());
        out.extend_from_slice(&[tag, p, s as u8, f.is_nullable() as u8]);
    }
    Ok(out)
}

fn decode_table_def(data: &[u8]) -> Result<(u32, Schema)> {
    let bad = || QfError::Internal("corrupt table definition".into());
    let mut pos = 0usize;
    let mut take = |n: usize| -> Result<&[u8]> {
        let s = data.get(pos..pos + n).ok_or_else(bad)?;
        pos += n;
        Ok(s)
    };
    let id = u32::from_le_bytes(take(4)?.try_into().unwrap());
    let n = u32::from_le_bytes(take(4)?.try_into().unwrap());
    let mut fields = Vec::new();
    for _ in 0..n {
        let len = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let name = String::from_utf8(take(len)?.to_vec()).map_err(|_| bad())?;
        let t = take(4)?;
        fields.push(Field::new(
            name,
            tag_type(t[0], t[1], t[2] as i8)?,
            t[3] == 1,
        ));
    }
    Ok((id, Schema::new(fields)))
}

/// The stored tables of one database directory.
pub struct Database {
    db: Arc<Db>,
    tables: RwLock<HashMap<String, Arc<TableEntry>>>,
    /// Per table: next row id to hand out and the end of the reserved block.
    row_ids: Mutex<HashMap<u32, (u64, u64)>>,
    ddl: Mutex<()>,
}

impl fmt::Debug for Database {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Database({})", self.db.dir().display())
    }
}

impl Database {
    pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let db = Arc::new(Db::open(path, options)?);
        let mut tables = HashMap::new();
        let snapshot = db.snapshot();
        for kv in snapshot.scan(b"c", Some(b"d")) {
            let (key, value) = kv?;
            let name = String::from_utf8_lossy(&key[1..]).to_string();
            let (id, schema) = decode_table_def(&value)?;
            tables.insert(
                name.clone(),
                Arc::new(Self::entry(&db, id, &name, Arc::new(schema), false)),
            );
        }
        drop(snapshot);
        Ok(Self {
            db,
            tables: RwLock::new(tables),
            row_ids: Mutex::new(HashMap::new()),
            ddl: Mutex::new(()),
        })
    }

    fn entry(db: &Arc<Db>, id: u32, name: &str, schema: SchemaRef, with_rowid: bool) -> TableEntry {
        let scan_schema = if with_rowid {
            let mut fields: Vec<Field> =
                schema.fields().iter().map(|f| f.as_ref().clone()).collect();
            fields.push(Field::new(ROWID_COLUMN, DataType::Int64, false));
            Arc::new(Schema::new(fields))
        } else {
            schema.clone()
        };
        TableEntry {
            name: name.to_string(),
            schema: scan_schema,
            source: TableSource::Storage(Arc::new(StorageTable {
                id,
                name: name.to_string(),
                schema,
                db: db.clone(),
                with_rowid,
            })),
            statistics: OnceLock::new(),
        }
    }

    /// The key-value store.
    pub fn kv(&self) -> &Arc<Db> {
        &self.db
    }

    pub fn table(&self, name: &str) -> Option<Arc<TableEntry>> {
        self.tables.read().unwrap().get(name).cloned()
    }

    pub fn table_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tables.read().unwrap().keys().cloned().collect();
        names.sort();
        names
    }

    pub(crate) fn storage_table(&self, name: &str) -> Result<Arc<StorageTable>> {
        match self.table(name).map(|e| e.source.clone()) {
            Some(TableSource::Storage(t)) => Ok(t),
            _ => Err(QfError::Plan(format!(
                "table '{name}' is not a stored table"
            ))),
        }
    }

    /// The table with the hidden `_rowid` column appended (for UPDATE / DELETE).
    pub(crate) fn entry_with_rowid(&self, name: &str) -> Result<Arc<TableEntry>> {
        let t = self.storage_table(name)?;
        Ok(Arc::new(Self::entry(
            &self.db,
            t.id,
            name,
            t.schema.clone(),
            true,
        )))
    }

    /// Drop cached statistics after the table changed.
    pub(crate) fn invalidate_statistics(&self, name: &str) {
        let mut tables = self.tables.write().unwrap();
        if let Some(e) = tables.get(name).cloned() {
            if e.statistics.get().is_some() {
                let fresh = TableEntry {
                    statistics: OnceLock::new(),
                    ..e.as_ref().clone()
                };
                tables.insert(name.to_string(), Arc::new(fresh));
            }
        }
    }

    /// Returns false if the table exists and `if_not_exists` is set.
    pub fn create_table(&self, name: &str, schema: SchemaRef, if_not_exists: bool) -> Result<bool> {
        let _ddl = self.ddl.lock().unwrap();
        if self.table(name).is_some() {
            return if if_not_exists {
                Ok(false)
            } else {
                Err(QfError::Plan(format!("table '{name}' already exists")))
            };
        }
        if schema.fields().is_empty() {
            return Err(QfError::Plan("a table needs at least one column".into()));
        }
        for f in schema.fields() {
            if f.name() == ROWID_COLUMN {
                return Err(QfError::Plan(format!(
                    "column name {ROWID_COLUMN} is reserved"
                )));
            }
        }
        let id = match self.db.get(&next_table_id_key())? {
            Some(v) => u64::from_le_bytes(
                v.try_into()
                    .map_err(|_| QfError::Internal("corrupt table id counter".into()))?,
            ) as u32,
            None => 1,
        };
        self.db.write(vec![
            (
                catalog_key(name),
                Value::Put(encode_table_def(id, &schema)?),
            ),
            (
                next_table_id_key(),
                Value::Put((id as u64 + 1).to_le_bytes().to_vec()),
            ),
        ])?;
        self.tables.write().unwrap().insert(
            name.to_string(),
            Arc::new(Self::entry(&self.db, id, name, schema, false)),
        );
        Ok(true)
    }

    /// Remove the table and all its rows in one atomic write. Returns false if it did not
    /// exist and `if_exists` is set.
    pub fn drop_table(&self, name: &str, if_exists: bool) -> Result<bool> {
        let _ddl = self.ddl.lock().unwrap();
        let table = match self.storage_table(name) {
            Ok(t) => t,
            Err(_) if if_exists => return Ok(false),
            Err(_) => return Err(QfError::Plan(format!("table '{name}' does not exist"))),
        };
        let (start, end) = table_range(table.id);
        let mut ops = vec![
            (catalog_key(name), Value::Delete),
            (row_id_counter_key(table.id), Value::Delete),
        ];
        for kv in self.db.snapshot().scan(&start, Some(&end)) {
            ops.push((kv?.0, Value::Delete));
        }
        self.db.write(ops)?;
        self.tables.write().unwrap().remove(name);
        self.row_ids.lock().unwrap().remove(&table.id);
        Ok(true)
    }

    /// Hand out `n` new row ids for `table`; returns the first.
    pub(crate) fn allocate_row_ids(&self, table: u32, n: u64) -> Result<u64> {
        let mut ids = self.row_ids.lock().unwrap();
        let (next, limit) = match ids.get(&table) {
            Some(x) => *x,
            None => {
                let reserved = match self.db.get(&row_id_counter_key(table))? {
                    Some(v) => u64::from_le_bytes(
                        v.try_into()
                            .map_err(|_| QfError::Internal("corrupt row id counter".into()))?,
                    ),
                    None => 0,
                };
                (reserved, reserved)
            }
        };
        let limit = if next + n > limit {
            // Persist the new reservation before any of its ids can be used.
            let new_limit = next + n + ROW_ID_BLOCK;
            self.db.write(vec![(
                row_id_counter_key(table),
                Value::Put(new_limit.to_le_bytes().to_vec()),
            )])?;
            new_limit
        } else {
            limit
        };
        ids.insert(table, (next + n, limit));
        Ok(next)
    }
}
