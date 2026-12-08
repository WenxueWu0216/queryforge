//! TPC-H helpers: the 22 benchmark queries and table registration.

use std::path::Path;
use std::sync::Arc;

use arrow::array::AsArray;

use crate::catalog::{Catalog, MemoryCatalog, TableSource};
use crate::context::SessionContext;
use crate::error::{QfError, Result};
use crate::physical_plan::collect;
use crate::physical_plan::scan::ParquetExec;

/// The eight TPC-H tables.
pub const TABLES: [&str; 8] = [
    "customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier",
];

const QUERIES: [&str; 22] = [
    include_str!("../../../benchmarks/tpch/queries/q01.sql"),
    include_str!("../../../benchmarks/tpch/queries/q02.sql"),
    include_str!("../../../benchmarks/tpch/queries/q03.sql"),
    include_str!("../../../benchmarks/tpch/queries/q04.sql"),
    include_str!("../../../benchmarks/tpch/queries/q05.sql"),
    include_str!("../../../benchmarks/tpch/queries/q06.sql"),
    include_str!("../../../benchmarks/tpch/queries/q07.sql"),
    include_str!("../../../benchmarks/tpch/queries/q08.sql"),
    include_str!("../../../benchmarks/tpch/queries/q09.sql"),
    include_str!("../../../benchmarks/tpch/queries/q10.sql"),
    include_str!("../../../benchmarks/tpch/queries/q11.sql"),
    include_str!("../../../benchmarks/tpch/queries/q12.sql"),
    include_str!("../../../benchmarks/tpch/queries/q13.sql"),
    include_str!("../../../benchmarks/tpch/queries/q14.sql"),
    include_str!("../../../benchmarks/tpch/queries/q15.sql"),
    include_str!("../../../benchmarks/tpch/queries/q16.sql"),
    include_str!("../../../benchmarks/tpch/queries/q17.sql"),
    include_str!("../../../benchmarks/tpch/queries/q18.sql"),
    include_str!("../../../benchmarks/tpch/queries/q19.sql"),
    include_str!("../../../benchmarks/tpch/queries/q20.sql"),
    include_str!("../../../benchmarks/tpch/queries/q21.sql"),
    include_str!("../../../benchmarks/tpch/queries/q22.sql"),
];

/// SQL text of TPC-H query `n` (1..=22), without the trailing semicolon.
pub fn query(n: usize) -> Result<&'static str> {
    QUERIES
        .get(n.wrapping_sub(1))
        .map(|q| q.trim().trim_end_matches(';'))
        .ok_or_else(|| QfError::Plan(format!("TPC-H has queries 1..=22, not {n}")))
}

/// Copy every TPC-H table from `<dir>/<table>.parquet` into the context's database
/// (`CREATE TABLE <table> AS SELECT * FROM <file>`). Returns the rows loaded.
pub fn load_into_database(ctx: &mut SessionContext, dir: &Path) -> Result<u64> {
    let mut rows = 0;
    for table in TABLES {
        let source = format!("tpch_file_{table}");
        ctx.register_parquet(&source, dir.join(format!("{table}.parquet")))?;
        let result = ctx.sql(&format!("CREATE TABLE {table} AS SELECT * FROM {source}"))?;
        rows += result[0]
            .column(0)
            .as_primitive::<arrow::datatypes::Int64Type>()
            .value(0) as u64;
    }
    Ok(rows)
}

/// Register `<dir>/<table>.parquet` for every TPC-H table. With `in_memory`, the files are
/// decoded once and the tables are served from memory (as the benchmarks do).
pub fn register_tables(catalog: &mut MemoryCatalog, dir: &Path, in_memory: bool) -> Result<()> {
    for table in TABLES {
        catalog.register_parquet(table, dir.join(format!("{table}.parquet")))?;
        if in_memory {
            load_into_memory(catalog, table)?;
        }
    }
    Ok(())
}

/// Replace a file-backed table by its decoded batches.
pub fn load_into_memory(catalog: &mut MemoryCatalog, table: &str) -> Result<()> {
    let entry = catalog.table(table)?;
    let batches = match &entry.source {
        TableSource::Memory(_) => return Ok(()),
        TableSource::Parquet { path } => {
            let scan = ParquetExec::new(
                path.clone(),
                entry.schema.clone(),
                None,
                entry.schema.clone(),
            );
            collect(&scan)?
        }
        TableSource::Storage(t) => {
            let scan = crate::database::scan::StorageScanExec::new(
                t.clone(),
                Arc::new(t.db.snapshot()),
                entry.schema.clone(),
                None,
                entry.schema.clone(),
            );
            collect(&scan)?
        }
        TableSource::Csv { .. } => {
            return Err(QfError::NotImplemented(
                "loading CSV tables into memory".into(),
            ))
        }
    };
    let schema = Arc::clone(&entry.schema);
    catalog.register_batches(table, schema, batches)
}
