//! Catalog: maps table names to their schemas and data sources.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use arrow::csv::reader::Format;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::database::{Database, StorageTable};
use crate::error::{QfError, Result};
use crate::statistics::{compute_statistics, TableStatistics};
use crate::types::canonical_type;

/// The schema the engine sees for a file: same columns, canonical types.
fn canonical_schema(schema: &Schema) -> SchemaRef {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| Field::new(f.name(), canonical_type(f.data_type()), f.is_nullable()))
        .collect();
    Arc::new(Schema::new(fields))
}

/// Where a table's rows live.
#[derive(Debug, Clone)]
pub enum TableSource {
    /// Batches held in memory.
    Memory(Vec<RecordBatch>),
    /// A CSV file.
    Csv {
        path: PathBuf,
        has_header: bool,
        delimiter: u8,
    },
    /// A Parquet file.
    Parquet { path: PathBuf },
    /// A table stored in the LSM key-value engine.
    Storage(Arc<StorageTable>),
}

/// A registered table.
#[derive(Debug, Clone)]
pub struct TableEntry {
    pub name: String,
    pub schema: SchemaRef,
    pub source: TableSource,
    /// Computed on first use (one full scan) and cached.
    pub statistics: OnceLock<Arc<TableStatistics>>,
}

/// Anything that can look up tables by name.
pub trait Catalog: Send + Sync {
    /// The table called `name`, or a planning error if it does not exist.
    fn table(&self, name: &str) -> Result<Arc<TableEntry>>;

    /// Arrow schema of `name`.
    fn table_schema(&self, name: &str) -> Result<SchemaRef> {
        Ok(self.table(name)?.schema.clone())
    }

    /// Statistics of `name`, computed by scanning the table the first time they are needed.
    fn statistics(&self, name: &str) -> Result<Arc<TableStatistics>> {
        let entry = self.table(name)?;
        if let Some(stats) = entry.statistics.get() {
            return Ok(stats.clone());
        }
        let stats = Arc::new(compute_statistics(&entry)?);
        let _ = entry.statistics.set(stats.clone());
        Ok(stats)
    }
}

/// A catalog backed by an in-memory hash map. Names are stored lowercase.
#[derive(Debug, Default, Clone)]
pub struct MemoryCatalog {
    tables: HashMap<String, Arc<TableEntry>>,
    /// Stored tables, looked up before the registered ones.
    database: Option<Arc<Database>>,
}

impl MemoryCatalog {
    /// Create an empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Make the tables of `database` visible through this catalog.
    pub fn attach_database(&mut self, database: Arc<Database>) {
        self.database = Some(database);
    }

    pub fn database(&self) -> Option<&Arc<Database>> {
        self.database.as_ref()
    }

    /// Register (or replace) a table entry.
    pub fn register(&mut self, entry: TableEntry) {
        let name = entry.name.to_lowercase();
        self.tables
            .insert(name.clone(), Arc::new(TableEntry { name, ..entry }));
    }

    /// Register an empty in-memory table (useful for planning-only tests).
    pub fn register_table(&mut self, name: &str, schema: SchemaRef) {
        self.register_batches(name, schema, vec![])
            .expect("an empty table always matches its schema");
    }

    /// Register in-memory batches; every batch must have exactly `schema`'s types.
    pub fn register_batches(
        &mut self,
        name: &str,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    ) -> Result<()> {
        for b in &batches {
            if b.schema().fields().len() != schema.fields().len()
                || b.schema()
                    .fields()
                    .iter()
                    .zip(schema.fields())
                    .any(|(a, e)| a.data_type() != e.data_type())
            {
                return Err(QfError::Plan(format!(
                    "batch schema {} does not match table schema {}",
                    b.schema(),
                    schema
                )));
            }
        }
        self.register(TableEntry {
            name: name.to_string(),
            schema,
            source: TableSource::Memory(batches),
            statistics: OnceLock::new(),
        });
        Ok(())
    }

    /// Register a CSV file. If `schema` is `None` it is inferred from the file.
    pub fn register_csv(
        &mut self,
        name: &str,
        path: impl AsRef<Path>,
        schema: Option<SchemaRef>,
        has_header: bool,
    ) -> Result<()> {
        let path = path.as_ref().to_path_buf();
        let schema = match schema {
            Some(s) => s,
            None => {
                let file = File::open(&path)?;
                let format = Format::default().with_header(has_header);
                let (inferred, _) = format.infer_schema(file, Some(1000))?;
                canonical_schema(&inferred)
            }
        };
        self.register(TableEntry {
            name: name.to_string(),
            schema,
            source: TableSource::Csv {
                path,
                has_header,
                delimiter: b',',
            },
            statistics: OnceLock::new(),
        });
        Ok(())
    }

    /// Register a Parquet file; the schema comes from the file footer.
    pub fn register_parquet(&mut self, name: &str, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref().to_path_buf();
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?;
        let schema = canonical_schema(builder.schema());
        self.register(TableEntry {
            name: name.to_string(),
            schema,
            source: TableSource::Parquet { path },
            statistics: OnceLock::new(),
        });
        Ok(())
    }

    /// Register every `*.csv` and `*.parquet` file in `dir`, named after the file stem.
    pub fn register_dir(&mut self, dir: impl AsRef<Path>) -> Result<Vec<String>> {
        let mut names = Vec::new();
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir.as_ref())?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        paths.sort();
        for path in paths {
            let (Some(stem), Some(ext)) = (path.file_stem(), path.extension()) else {
                continue;
            };
            let name = stem.to_string_lossy().to_lowercase();
            match ext.to_string_lossy().as_ref() {
                "csv" => self.register_csv(&name, &path, None, true)?,
                "parquet" => self.register_parquet(&name, &path)?,
                _ => continue,
            }
            names.push(name);
        }
        Ok(names)
    }

    /// Use the given statistics for `name` instead of computing them (e.g. statistics
    /// loaded from a file, or synthetic statistics in tests).
    pub fn set_statistics(&mut self, name: &str, stats: TableStatistics) -> Result<()> {
        let entry = self.table(name)?;
        let updated = TableEntry {
            statistics: OnceLock::from(Arc::new(stats)),
            ..entry.as_ref().clone()
        };
        self.tables.insert(updated.name.clone(), Arc::new(updated));
        Ok(())
    }

    /// Names of all registered and stored tables, sorted.
    pub fn table_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tables.keys().cloned().collect();
        if let Some(db) = &self.database {
            names.extend(db.table_names());
        }
        names.sort();
        names
    }
}

impl Catalog for MemoryCatalog {
    fn table(&self, name: &str) -> Result<Arc<TableEntry>> {
        if let Some(entry) = self.database.as_ref().and_then(|db| db.table(name)) {
            return Ok(entry);
        }
        self.tables.get(name).cloned().ok_or_else(|| {
            QfError::Plan(format!(
                "table '{name}' not found; known tables: {:?}",
                self.table_names()
            ))
        })
    }
}

/// Schemas of a small subset of TPC-H, matching the CSV files in `data/sample`.
pub fn demo_schemas() -> Vec<(&'static str, SchemaRef)> {
    vec![
        (
            "customer",
            Arc::new(Schema::new(vec![
                Field::new("c_custkey", DataType::Int64, false),
                Field::new("c_name", DataType::Utf8, false),
                Field::new("c_nationkey", DataType::Int64, false),
                Field::new("c_acctbal", DataType::Float64, false),
                Field::new("c_mktsegment", DataType::Utf8, false),
            ])),
        ),
        (
            "orders",
            Arc::new(Schema::new(vec![
                Field::new("o_orderkey", DataType::Int64, false),
                Field::new("o_custkey", DataType::Int64, false),
                Field::new("o_orderstatus", DataType::Utf8, false),
                Field::new("o_totalprice", DataType::Float64, false),
                Field::new("o_orderdate", DataType::Date32, false),
                Field::new("o_orderpriority", DataType::Utf8, false),
            ])),
        ),
        (
            "lineitem",
            Arc::new(Schema::new(vec![
                Field::new("l_orderkey", DataType::Int64, false),
                Field::new("l_quantity", DataType::Float64, false),
                Field::new("l_extendedprice", DataType::Float64, false),
                Field::new("l_discount", DataType::Float64, false),
                Field::new("l_returnflag", DataType::Utf8, false),
                Field::new("l_shipdate", DataType::Date32, false),
            ])),
        ),
        (
            "nation",
            Arc::new(Schema::new(vec![
                Field::new("n_nationkey", DataType::Int64, false),
                Field::new("n_name", DataType::Utf8, false),
                Field::new("n_regionkey", DataType::Int64, false),
            ])),
        ),
    ]
}

/// Catalog with the demo schemas and no data (for planning-only tests).
pub fn demo_catalog() -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new();
    for (name, schema) in demo_schemas() {
        catalog.register_table(name, schema);
    }
    catalog
}

/// Catalog with the demo schemas backed by the CSV files in `dir` (e.g. `data/sample`).
pub fn sample_catalog(dir: impl AsRef<Path>) -> Result<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new();
    for (name, schema) in demo_schemas() {
        let path = dir.as_ref().join(format!("{name}.csv"));
        catalog.register_csv(name, path, Some(schema), true)?;
    }
    Ok(catalog)
}
