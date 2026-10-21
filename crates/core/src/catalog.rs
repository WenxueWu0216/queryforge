//! Catalog: maps table names to their schemas.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};

use crate::error::{QfError, Result};

/// Anything that can look up a table's schema by name.
pub trait Catalog {
    /// Return the Arrow schema of `name`, or a planning error if it does not exist.
    fn table_schema(&self, name: &str) -> Result<SchemaRef>;
}

/// A catalog backed by an in-memory hash map.
#[derive(Debug, Default)]
pub struct MemoryCatalog {
    tables: HashMap<String, SchemaRef>,
}

impl MemoryCatalog {
    /// Create an empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register (or replace) a table. Names are stored lowercase.
    pub fn register_table(&mut self, name: &str, schema: SchemaRef) {
        self.tables.insert(name.to_lowercase(), schema);
    }
}

impl Catalog for MemoryCatalog {
    fn table_schema(&self, name: &str) -> Result<SchemaRef> {
        self.tables.get(name).cloned().ok_or_else(|| {
            let mut names: Vec<&String> = self.tables.keys().collect();
            names.sort();
            QfError::Plan(format!("table '{name}' not found; known tables: {names:?}"))
        })
    }
}

/// A small subset of the TPC-H schema, used by the CLI and tests until stage 6.
pub fn demo_catalog() -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new();
    catalog.register_table(
        "customer",
        Arc::new(Schema::new(vec![
            Field::new("c_custkey", DataType::Int64, false),
            Field::new("c_name", DataType::Utf8, false),
            Field::new("c_nationkey", DataType::Int64, false),
            Field::new("c_acctbal", DataType::Float64, false),
            Field::new("c_mktsegment", DataType::Utf8, false),
        ])),
    );
    catalog.register_table(
        "orders",
        Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_custkey", DataType::Int64, false),
            Field::new("o_orderstatus", DataType::Utf8, false),
            Field::new("o_totalprice", DataType::Float64, false),
            Field::new("o_orderdate", DataType::Date32, false),
            Field::new("o_orderpriority", DataType::Utf8, false),
        ])),
    );
    catalog.register_table(
        "lineitem",
        Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_quantity", DataType::Float64, false),
            Field::new("l_extendedprice", DataType::Float64, false),
            Field::new("l_discount", DataType::Float64, false),
            Field::new("l_returnflag", DataType::Utf8, false),
            Field::new("l_shipdate", DataType::Date32, false),
        ])),
    );
    catalog
}
