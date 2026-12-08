//! SessionContext: the user-facing entry point (register tables, run SQL, EXPLAIN).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use arrow::array::StringArray;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use sqlparser::ast::Statement;

use std::sync::Mutex;

use queryforge_storage::{Options, StorageError, Transaction, Value};

use crate::catalog::{Catalog, MemoryCatalog};
use crate::cost::{display_with_estimates, CardinalityEstimator};
use crate::database::{Database, ReadView, TxnView};
use crate::error::QfError;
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
    /// Transaction opened with BEGIN, if any.
    explicit_txn: Mutex<Option<Arc<Mutex<Transaction>>>>,
    /// Transaction of the statement being executed (explicit, or implicit for one statement).
    current_txn: Mutex<Option<Arc<Mutex<Transaction>>>>,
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

    /// Another session on the same tables and database, with its own transaction state
    /// (for concurrent use from another thread).
    pub fn new_session(&self) -> SessionContext {
        SessionContext {
            catalog: self.catalog.clone(),
            disable_optimizer: self.disable_optimizer,
            ..Self::default()
        }
    }

    /// True between BEGIN and COMMIT / ROLLBACK.
    pub fn in_transaction(&self) -> bool {
        self.explicit_txn.lock().unwrap().is_some()
    }

    /// The view queries read stored tables through: the current transaction (its snapshot
    /// plus its own writes), or a snapshot of the latest commit.
    pub(crate) fn read_view(&self) -> Option<Arc<dyn ReadView>> {
        if let Some(txn) = self.current_txn.lock().unwrap().clone() {
            return Some(Arc::new(TxnView(txn)));
        }
        self.database()
            .map(|db| Arc::new(db.kv().snapshot()) as Arc<dyn ReadView>)
    }

    /// Add the writes of one statement to the current transaction.
    pub(crate) fn apply_writes(&self, ops: Vec<(Vec<u8>, Value)>, tables: &[&str]) -> Result<()> {
        let db = self
            .database()
            .ok_or_else(|| QfError::Internal("no database".into()))?;
        match self.current_txn.lock().unwrap().clone() {
            Some(txn) => txn.lock().unwrap().write_batch(ops),
            None => {
                db.kv().write(ops)?;
            }
        }
        for t in tables {
            db.invalidate_statistics(t);
        }
        Ok(())
    }

    pub(crate) fn ensure_no_transaction(&self, what: &str) -> Result<()> {
        if self.in_transaction() {
            return Err(QfError::Transaction(format!(
                "{what} is not allowed inside a transaction"
            )));
        }
        Ok(())
    }

    fn begin(&self) -> Result<Vec<RecordBatch>> {
        let db = self
            .database()
            .ok_or_else(|| QfError::Transaction("BEGIN needs a database".into()))?;
        let mut explicit = self.explicit_txn.lock().unwrap();
        if explicit.is_some() {
            return Err(QfError::Transaction(
                "a transaction is already in progress".into(),
            ));
        }
        *explicit = Some(Arc::new(Mutex::new(db.kv().begin())));
        Ok(vec![])
    }

    fn commit(&self) -> Result<Vec<RecordBatch>> {
        let txn = self
            .explicit_txn
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| QfError::Transaction("COMMIT without BEGIN".into()))?;
        self.commit_txn(txn)?;
        Ok(vec![])
    }

    fn rollback(&self) -> Result<Vec<RecordBatch>> {
        self.explicit_txn
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| QfError::Transaction("ROLLBACK without BEGIN".into()))?;
        Ok(vec![])
    }

    fn commit_txn(&self, txn: Arc<Mutex<Transaction>>) -> Result<()> {
        let txn = Arc::try_unwrap(txn)
            .map_err(|_| QfError::Internal("transaction still in use".into()))?
            .into_inner()
            .unwrap();
        match txn.commit() {
            Ok(_) => Ok(()),
            Err(StorageError::WriteConflict { key }) => Err(QfError::Conflict(format!(
                "could not commit: {} was changed by another transaction that committed after \
                 this one started (first committer wins); this transaction was rolled back, retry it",
                self.describe_key(&key)
            ))),
            Err(e) => Err(e.into()),
        }
    }

    /// `table t, row 42` for a row key (printed by the storage layer as hex).
    fn describe_key(&self, key: &str) -> String {
        let bytes: Option<Vec<u8>> = (0..key.len())
            .step_by(2)
            .map(|i| {
                key.get(i..i + 2)
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
            })
            .collect();
        if let (Some(b), Some(db)) = (bytes, self.database()) {
            if b.len() == 13 && b[0] == b'r' {
                let id = u32::from_be_bytes(b[1..5].try_into().unwrap());
                let row = u64::from_be_bytes(b[5..13].try_into().unwrap());
                let table = db
                    .table_names()
                    .into_iter()
                    .find(|n| db.storage_table(n).is_ok_and(|t| t.id == id))
                    .unwrap_or_else(|| format!("#{id}"));
                return format!("row {row} of table {table}");
            }
        }
        format!("key {key}")
    }

    /// Run a statement inside the open transaction, or in its own transaction.
    fn execute_in_transaction(&self, statement: Statement) -> Result<Vec<RecordBatch>> {
        let Some(db) = self.database() else {
            return self.execute_statement(statement);
        };
        let explicit = self.explicit_txn.lock().unwrap().clone();
        let (txn, implicit) = match explicit {
            Some(t) => (t, false),
            None => (Arc::new(Mutex::new(db.kv().begin())), true),
        };
        *self.current_txn.lock().unwrap() = Some(txn.clone());
        let result = self.execute_statement(statement);
        *self.current_txn.lock().unwrap() = None;
        let batches = result?;
        if implicit {
            self.commit_txn(txn)?;
        }
        Ok(batches)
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
            Statement::StartTransaction { .. } => self.begin(),
            Statement::Commit { .. } => self.commit(),
            Statement::Rollback {
                savepoint: None, ..
            } => self.rollback(),
            Statement::Rollback { .. } => {
                Err(QfError::NotImplemented("ROLLBACK TO SAVEPOINT".into()))
            }
            other => self.execute_in_transaction(other),
        }
    }

    fn execute_statement(&self, statement: Statement) -> Result<Vec<RecordBatch>> {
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
