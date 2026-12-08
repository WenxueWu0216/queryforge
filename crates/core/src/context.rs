//! SessionContext: the user-facing entry point (register tables, run SQL, EXPLAIN).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use arrow::array::StringArray;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use sqlparser::ast::Statement;

use queryforge_storage::{Options, Value};

use crate::catalog::{Catalog, MemoryCatalog};
use crate::cost::{display_with_estimates, CardinalityEstimator};
use crate::database::{Database, ReadView};
use crate::error::Result;
use crate::logical_plan::LogicalPlan;
use crate::optimizer::{Optimizer, OptimizerContext};
use crate::physical_plan::analyze::{display_analyzed, instrument};
use crate::physical_plan::{collect, display_plan, ExecutionPlan};
use crate::physical_planner::PhysicalPlanner;
use crate::planner::SqlToRel;
use crate::sql::{parse_sql, parse_statements};

/// Holds the catalog and runs queries against it.
#[derive(Debug, Default)]
pub struct SessionContext {
    catalog: MemoryCatalog,
    optimizer: Optimizer,
    /// When false, logical plans are executed exactly as the binder produced them.
    disable_optimizer: bool,
}

impl SessionContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Context over an existing catalog.
    pub fn with_catalog(catalog: MemoryCatalog) -> Self {
        Self {
            catalog,
            ..Self::default()
        }
    }

    /// Context over the database in `path` (created if missing), recovering it from its
    /// write-ahead log if it was not closed cleanly.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, Options::default())
    }

    pub fn open_with_options(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let mut ctx = Self::new();
        ctx.attach_database(path, options)?;
        Ok(ctx)
    }

    /// Store tables in the database in `path`; registered files stay available.
    pub fn attach_database(&mut self, path: impl AsRef<Path>, options: Options) -> Result<()> {
        let db = Arc::new(Database::open(path, options)?);
        self.catalog.attach_database(db);
        Ok(())
    }

    pub fn database(&self) -> Option<&Arc<Database>> {
        self.catalog.database()
    }

    /// The view queries read stored tables through: a snapshot of the latest commit.
    pub(crate) fn read_view(&self) -> Option<Arc<dyn ReadView>> {
        self.database()
            .map(|db| Arc::new(db.kv().snapshot()) as Arc<dyn ReadView>)
    }

    /// Commit a batch of writes produced by one statement.
    pub(crate) fn apply_writes(&self, ops: Vec<(Vec<u8>, Value)>, tables: &[&str]) -> Result<()> {
        let db = self
            .database()
            .ok_or_else(|| crate::QfError::Internal("no database".into()))?;
        db.kv().write(ops)?;
        for t in tables {
            db.invalidate_statistics(t);
        }
        Ok(())
    }

    pub(crate) fn ensure_no_transaction(&self, _what: &str) -> Result<()> {
        Ok(())
    }

    /// Plan, optimize and run a query statement against `catalog`.
    pub(crate) fn run_statement_plan(
        &self,
        catalog: &dyn Catalog,
        statement: Statement,
    ) -> Result<Vec<RecordBatch>> {
        let logical = SqlToRel::new(catalog).statement_to_plan(statement)?;
        let optimized = if self.disable_optimizer {
            logical
        } else {
            self.optimizer.optimize(
                &logical,
                &OptimizerContext {
                    catalog: Some(catalog),
                },
            )?
        };
        let physical = PhysicalPlanner::new(catalog)
            .with_read_view(self.read_view())
            .create_physical_plan(&optimized)?;
        collect(physical.as_ref())
    }

    /// Turn the logical optimizer on or off (useful for comparing plans and results).
    pub fn set_optimizer_enabled(&mut self, enabled: bool) {
        self.disable_optimizer = !enabled;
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

    /// SQL -> logical plan (unoptimized).
    pub fn create_logical_plan(&self, sql: &str) -> Result<LogicalPlan> {
        SqlToRel::new(&self.catalog).sql_to_plan(sql)
    }

    /// Apply the optimizer rules (unless disabled).
    pub fn optimize(&self, plan: &LogicalPlan) -> Result<LogicalPlan> {
        if self.disable_optimizer {
            Ok(plan.clone())
        } else {
            self.optimizer.optimize(plan, &self.optimizer_context())
        }
    }

    fn optimizer_context(&self) -> OptimizerContext<'_> {
        OptimizerContext {
            catalog: Some(&self.catalog),
        }
    }

    /// Logical plan -> physical plan.
    pub fn create_physical_plan(&self, plan: &LogicalPlan) -> Result<Arc<dyn ExecutionPlan>> {
        PhysicalPlanner::new(&self.catalog).create_physical_plan(plan)
    }

    /// Run one or more `;`-separated statements and return the result of the last one.
    /// Queries return their rows, `EXPLAIN [VERBOSE]` the plans as a two-column table,
    /// and DDL / DML statements a one-row `count` (rows inserted, updated or deleted).
    pub fn sql(&self, sql: &str) -> Result<Vec<RecordBatch>> {
        let mut result = Vec::new();
        for statement in parse_statements(sql)? {
            result = self.execute(statement)?;
        }
        Ok(result)
    }

    /// Run one parsed statement.
    pub fn execute(&self, statement: Statement) -> Result<Vec<RecordBatch>> {
        match statement {
            Statement::Explain {
                statement,
                verbose,
                analyze,
                ..
            } => {
                let rows = if analyze {
                    let (plan, elapsed_ms) = self.analyze_statement(*statement)?;
                    vec![
                        ("analyzed_plan".to_string(), plan),
                        ("total_time".to_string(), format!("{elapsed_ms:.2}ms")),
                    ]
                } else {
                    self.explain_statement(*statement, verbose)?
                };
                explain_batch(rows)
            }
            Statement::CreateTable(ct) => self.create_table(ct),
            Statement::Drop {
                object_type,
                if_exists,
                names,
                ..
            } => self.drop_tables(object_type, if_exists, &names),
            Statement::Insert(ins) => self.insert(ins),
            Statement::Update(upd) => self.update(upd),
            Statement::Delete(del) => self.delete(del),
            other => self.run_statement_plan(&self.catalog, other),
        }
    }

    fn explain_statement(
        &self,
        statement: Statement,
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let logical = SqlToRel::new(&self.catalog).statement_to_plan(statement)?;
        let mut rows = vec![("logical_plan".to_string(), logical.to_string())];
        let optimized = if self.disable_optimizer {
            logical
        } else if verbose {
            let trace = self
                .optimizer
                .optimize_with_trace(&logical, &self.optimizer_context())?;
            for (rule, plan) in &trace {
                rows.push((format!("logical_plan after {rule}"), plan.to_string()));
            }
            trace.last().map(|(_, p)| p.clone()).unwrap_or(logical)
        } else {
            self.optimizer
                .optimize(&logical, &self.optimizer_context())?
        };
        rows.push((
            "optimized_logical_plan".to_string(),
            display_with_estimates(&optimized, &CardinalityEstimator::new(&self.catalog)),
        ));
        let physical = self.create_physical_plan(&optimized)?;
        rows.push(("physical_plan".to_string(), display_plan(physical.as_ref())));
        Ok(rows)
    }

    /// Run a statement with every operator instrumented. Returns the annotated physical
    /// plan (estimated vs actual rows, time per operator) and the total time in ms.
    fn analyze_statement(&self, statement: Statement) -> Result<(String, f64)> {
        let start = Instant::now();
        let logical = SqlToRel::new(&self.catalog).statement_to_plan(statement)?;
        let optimized = self.optimize(&logical)?;
        let planner =
            PhysicalPlanner::with_estimates(&self.catalog).with_read_view(self.read_view());
        let physical = planner.create_physical_plan(&optimized)?;
        let instrumented = instrument(&physical, &planner.take_estimates())?;
        let planning_ms = start.elapsed().as_secs_f64() * 1e3;
        collect(instrumented.as_ref())?;
        let total_ms = start.elapsed().as_secs_f64() * 1e3;
        let text = format!(
            "{}
planning: {planning_ms:.2}ms, execution: {:.2}ms",
            display_analyzed(instrumented.as_ref()),
            total_ms - planning_ms
        );
        Ok((text, total_ms))
    }

    /// `EXPLAIN ANALYZE` text for a query: runs it and reports per-operator metrics.
    pub fn explain_analyze(&self, sql: &str) -> Result<String> {
        let statement = match parse_sql(sql)? {
            Statement::Explain { statement, .. } => *statement,
            other => other,
        };
        Ok(self.analyze_statement(statement)?.0)
    }

    /// Human-readable EXPLAIN text for a query (or for an `EXPLAIN ...` statement).
    pub fn explain(&self, sql: &str) -> Result<String> {
        let (statement, verbose) = match parse_sql(sql)? {
            Statement::Explain {
                statement,
                analyze: true,
                ..
            } => return Ok(self.analyze_statement(*statement)?.0),
            Statement::Explain {
                statement, verbose, ..
            } => (*statement, verbose),
            other => (other, false),
        };
        let rows = self.explain_statement(statement, verbose)?;
        Ok(rows
            .into_iter()
            .map(|(kind, plan)| format!("== {kind} ==\n{plan}"))
            .collect::<Vec<_>>()
            .join("\n\n"))
    }
}

fn explain_batch(rows: Vec<(String, String)>) -> Result<Vec<RecordBatch>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("plan_type", DataType::Utf8, false),
        Field::new("plan", DataType::Utf8, false),
    ]));
    let (kinds, plans): (Vec<String>, Vec<String>) = rows.into_iter().unzip();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(kinds)),
            Arc::new(StringArray::from(plans)),
        ],
    )?;
    Ok(vec![batch])
}
