//! SessionContext: the user-facing entry point (register tables, run SQL).

use std::path::Path;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use std::sync::Arc;

use crate::catalog::MemoryCatalog;
use crate::error::Result;
use crate::logical_plan::LogicalPlan;
use crate::physical_plan::{collect, display_plan, ExecutionPlan};
use crate::physical_planner::PhysicalPlanner;
use crate::planner::SqlToRel;

/// Holds the catalog and runs queries against it.
#[derive(Debug, Default)]
pub struct SessionContext {
    catalog: MemoryCatalog,
}

impl SessionContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Context over an existing catalog.
    pub fn with_catalog(catalog: MemoryCatalog) -> Self {
        Self { catalog }
    }

    pub fn catalog(&self) -> &MemoryCatalog {
        &self.catalog
    }

    pub fn catalog_mut(&mut self) -> &mut MemoryCatalog {
        &mut self.catalog
    }

    pub fn register_batches(
        &mut self,
        name: &str,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    ) -> Result<()> {
        self.catalog.register_batches(name, schema, batches)
    }

    pub fn register_csv(
        &mut self,
        name: &str,
        path: impl AsRef<Path>,
        schema: Option<SchemaRef>,
    ) -> Result<()> {
        self.catalog.register_csv(name, path, schema, true)
    }

    pub fn register_parquet(&mut self, name: &str, path: impl AsRef<Path>) -> Result<()> {
        self.catalog.register_parquet(name, path)
    }

    /// SQL -> logical plan.
    pub fn create_logical_plan(&self, sql: &str) -> Result<LogicalPlan> {
        SqlToRel::new(&self.catalog).sql_to_plan(sql)
    }

    /// Logical plan -> physical plan.
    pub fn create_physical_plan(&self, plan: &LogicalPlan) -> Result<Arc<dyn ExecutionPlan>> {
        PhysicalPlanner::new(&self.catalog).create_physical_plan(plan)
    }

    /// Plan and run a query, returning all result batches.
    pub fn sql(&self, sql: &str) -> Result<Vec<RecordBatch>> {
        let logical = self.create_logical_plan(sql)?;
        let physical = self.create_physical_plan(&logical)?;
        collect(physical.as_ref())
    }

    /// Text of the logical and physical plans for a query.
    pub fn explain(&self, sql: &str) -> Result<String> {
        let logical = self.create_logical_plan(sql)?;
        let physical = self.create_physical_plan(&logical)?;
        Ok(format!(
            "== Logical Plan ==\n{logical}\n\n== Physical Plan ==\n{}",
            display_plan(physical.as_ref())
        ))
    }
}
