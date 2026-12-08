//! CREATE TABLE, DROP TABLE, INSERT, UPDATE and DELETE on stored tables.
//!
//! UPDATE and DELETE are planned as ordinary queries over the target table with its hidden
//! `_rowid` column: `SELECT _rowid, <new values> FROM t WHERE <cond>`. The resulting rows
//! become a batch of writes that is committed atomically (or added to the open
//! transaction).

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{new_null_array, Array, ArrayRef, AsArray, Int64Array};
use arrow::compute::{cast_with_options, CastOptions};
use arrow::datatypes::{Field, Int64Type, Schema};
use arrow::record_batch::RecordBatch;
use queryforge_storage::Value;
use sqlparser::ast::{
    AssignmentTarget, ColumnOption, CreateTable, Delete, Expr as SqlExpr, FromTable, Ident, Insert,
    ObjectName, ObjectType, Query, SelectItem, SetExpr, Statement, TableFactor, TableObject,
    TableWithJoins, Update,
};

use super::rowcodec::{encode_rows, is_supported};
use super::{row_key, Database, StorageTable, ROWID_COLUMN};
use crate::catalog::{Catalog, MemoryCatalog, TableEntry};
use crate::context::SessionContext;
use crate::error::{QfError, Result};
use crate::planner::{convert_data_type, normalize_ident, object_name_to_string};
use crate::sql::parse_sql;

type Ops = Vec<(Vec<u8>, Value)>;

fn not_impl(what: impl Into<String>) -> QfError {
    QfError::NotImplemented(what.into())
}

/// One-row result `count` for DDL and DML statements.
pub(crate) fn count_batch(n: usize) -> Result<Vec<RecordBatch>> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        arrow::datatypes::DataType::Int64,
        false,
    )]));
    Ok(vec![RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(vec![n as i64]))],
    )?])
}

/// The catalog with one table replaced (the DML target, with its `_rowid` column).
struct DmlCatalog<'a> {
    base: &'a MemoryCatalog,
    name: String,
    entry: Arc<TableEntry>,
}

impl Catalog for DmlCatalog<'_> {
    fn table(&self, name: &str) -> Result<Arc<TableEntry>> {
        if name == self.name {
            Ok(self.entry.clone())
        } else {
            self.base.table(name)
        }
    }
}

/// Cast a computed column to the stored column's type and enforce NOT NULL.
fn coerce(array: &ArrayRef, field: &Field) -> Result<ArrayRef> {
    let out = if array.data_type() == field.data_type() {
        array.clone()
    } else if array.null_count() == array.len() {
        new_null_array(field.data_type(), array.len())
    } else {
        cast_with_options(
            array,
            field.data_type(),
            &CastOptions {
                safe: false,
                ..Default::default()
            },
        )
        .map_err(|e| {
            QfError::Plan(format!(
                "cannot store {} value in column {} of type {}: {e}",
                array.data_type(),
                field.name(),
                field.data_type()
            ))
        })?
    };
    if !field.is_nullable() && out.null_count() > 0 {
        return Err(QfError::Plan(format!(
            "NULL value in column {} violates NOT NULL",
            field.name()
        )));
    }
    Ok(out)
}

fn quote(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Name and optional alias of a single-table target.
fn single_table(twj: &TableWithJoins, what: &str) -> Result<(String, Option<String>)> {
    if !twj.joins.is_empty() {
        return Err(not_impl(format!("{what} with joins")));
    }
    match &twj.relation {
        TableFactor::Table { name, alias, .. } => Ok((
            object_name_to_string(name)?,
            alias.as_ref().map(|a| normalize_ident(&a.name)),
        )),
        other => Err(not_impl(format!("{what} target {other}"))),
    }
}

impl SessionContext {
    fn require_database(&self) -> Result<&Arc<Database>> {
        self.database().ok_or_else(|| {
            QfError::Plan(
                "this statement needs a database; open one with SessionContext::open or `qf --db`"
                    .into(),
            )
        })
    }

    /// Run a query statement against `catalog` and collect its result.
    fn query_rows(&self, catalog: &dyn Catalog, statement: Statement) -> Result<Vec<RecordBatch>> {
        self.run_statement_plan(catalog, statement)
    }

    pub(crate) fn create_table(&self, ct: CreateTable) -> Result<Vec<RecordBatch>> {
        let db = self.require_database()?;
        self.ensure_no_transaction("CREATE TABLE")?;
        if ct.or_replace || ct.temporary || !ct.constraints.is_empty() {
            return Err(not_impl(
                "CREATE TABLE options (OR REPLACE / TEMPORARY / constraints)",
            ));
        }
        let name = object_name_to_string(&ct.name)?;
        if self.catalog().table(&name).is_ok() && db.table(&name).is_none() {
            return Err(QfError::Plan(format!("table '{name}' already exists")));
        }
        let mut fields = Vec::new();
        for col in &ct.columns {
            let t = convert_data_type(&col.data_type)?;
            let mut nullable = true;
            for opt in &col.options {
                match opt.option {
                    ColumnOption::Null => nullable = true,
                    ColumnOption::NotNull => nullable = false,
                    ref other => return Err(not_impl(format!("column option {other}"))),
                }
            }
            fields.push(Field::new(normalize_ident(&col.name), t, nullable));
        }
        let source = match ct.query {
            Some(q) => {
                let batches = self.query_rows(self.catalog(), Statement::Query(q.clone()))?;
                let schema = self.plan_schema(&q)?;
                if fields.is_empty() {
                    fields = schema
                        .fields()
                        .iter()
                        .map(|f| Field::new(f.name(), f.data_type().clone(), true))
                        .collect();
                } else if fields.len() != schema.fields().len() {
                    return Err(QfError::Plan(
                        "CREATE TABLE AS: column list does not match the query".into(),
                    ));
                }
                Some(batches)
            }
            None => None,
        };
        for f in &fields {
            if !is_supported(f.data_type()) {
                return Err(not_impl(format!(
                    "column {} of type {} in a stored table",
                    f.name(),
                    f.data_type()
                )));
            }
        }
        let created = db.create_table(&name, Arc::new(Schema::new(fields)), ct.if_not_exists)?;
        let Some(batches) = source.filter(|_| created) else {
            return count_batch(0);
        };
        let table = db.storage_table(&name)?;
        let targets: Vec<usize> = (0..table.schema.fields().len()).collect();
        let (ops, n) = self.rows_to_inserts(&table, &targets, &batches)?;
        self.apply_writes(ops, &[&name])?;
        count_batch(n)
    }

    /// Output schema of a query (planned, not run).
    fn plan_schema(&self, q: &Query) -> Result<Arc<Schema>> {
        let plan = crate::planner::SqlToRel::new(self.catalog())
            .statement_to_plan(Statement::Query(Box::new(q.clone())))?;
        Ok(plan.schema().to_arrow())
    }

    pub(crate) fn drop_tables(
        &self,
        object_type: ObjectType,
        if_exists: bool,
        names: &[ObjectName],
    ) -> Result<Vec<RecordBatch>> {
        if object_type != ObjectType::Table {
            return Err(not_impl(format!("DROP {object_type}")));
        }
        let db = self.require_database()?;
        self.ensure_no_transaction("DROP TABLE")?;
        let mut dropped = 0;
        for n in names {
            dropped += db.drop_table(&object_name_to_string(n)?, if_exists)? as usize;
        }
        count_batch(dropped)
    }

    /// Encode `batches` (columns in the order of `targets`, indices into the table's
    /// columns) as new rows. Columns not in `targets` are NULL.
    fn rows_to_inserts(
        &self,
        table: &StorageTable,
        targets: &[usize],
        batches: &[RecordBatch],
    ) -> Result<(Ops, usize)> {
        let db = self.require_database()?;
        let fields = table.schema.fields();
        let mut ops = Vec::new();
        for batch in batches {
            if batch.num_columns() != targets.len() {
                return Err(QfError::Plan(format!(
                    "INSERT has {} values per row but {} target columns",
                    batch.num_columns(),
                    targets.len()
                )));
            }
            let mut columns: Vec<Option<ArrayRef>> = vec![None; fields.len()];
            for (j, &i) in targets.iter().enumerate() {
                columns[i] = Some(coerce(batch.column(j), &fields[i])?);
            }
            let columns = columns
                .into_iter()
                .zip(fields.iter())
                .map(|(c, f)| match c {
                    Some(c) => Ok(c),
                    None => coerce(&new_null_array(f.data_type(), batch.num_rows()), f),
                })
                .collect::<Result<Vec<_>>>()?;
            let rows = encode_rows(&columns)?;
            let first = db.allocate_row_ids(table.id, rows.len() as u64)?;
            ops.extend(
                rows.into_iter()
                    .enumerate()
                    .map(|(k, r)| (row_key(table.id, first + k as u64), Value::Put(r))),
            );
        }
        let n = ops.len();
        Ok((ops, n))
    }

    pub(crate) fn insert(&self, ins: Insert) -> Result<Vec<RecordBatch>> {
        let db = self.require_database()?;
        let name = match &ins.table {
            TableObject::TableName(n) => object_name_to_string(n)?,
            other => return Err(not_impl(format!("INSERT INTO {other}"))),
        };
        if ins.on.is_some() || ins.returning.is_some() || ins.overwrite {
            return Err(not_impl("INSERT with ON CONFLICT / RETURNING / OVERWRITE"));
        }
        let table = db.storage_table(&name)?;
        let index: HashMap<&str, usize> = table
            .schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name().as_str(), i))
            .collect();
        let targets: Vec<usize> = if ins.columns.is_empty() {
            (0..index.len()).collect()
        } else {
            let mut t = Vec::new();
            for c in &ins.columns {
                let c = object_name_to_string(c)?;
                let i = *index
                    .get(c.as_str())
                    .ok_or_else(|| QfError::Plan(format!("table {name} has no column {c}")))?;
                if t.contains(&i) {
                    return Err(QfError::Plan(format!("column {c} listed twice")));
                }
                t.push(i);
            }
            t
        };
        let source = ins
            .source
            .ok_or_else(|| not_impl("INSERT without VALUES or SELECT"))?;
        let batches = self.query_rows(self.catalog(), Statement::Query(source))?;
        let (ops, n) = self.rows_to_inserts(&table, &targets, &batches)?;
        self.apply_writes(ops, &[&name])?;
        count_batch(n)
    }

    pub(crate) fn update(&self, upd: Update) -> Result<Vec<RecordBatch>> {
        let db = self.require_database()?;
        if upd.from.is_some() || upd.returning.is_some() || upd.limit.is_some() {
            return Err(not_impl("UPDATE with FROM / RETURNING / LIMIT"));
        }
        let (name, alias) = single_table(&upd.table, "UPDATE")?;
        let table = db.storage_table(&name)?;
        let mut new_values: HashMap<usize, SqlExpr> = HashMap::new();
        for a in &upd.assignments {
            let AssignmentTarget::ColumnName(col) = &a.target else {
                return Err(not_impl("UPDATE of a column tuple"));
            };
            let col = object_name_to_string(col)?;
            let i = table
                .schema
                .index_of(&col)
                .map_err(|_| QfError::Plan(format!("table {name} has no column {col}")))?;
            if new_values.insert(i, a.value.clone()).is_some() {
                return Err(QfError::Plan(format!("column {col} assigned twice")));
            }
        }
        let select: Vec<SqlExpr> = table
            .schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| {
                new_values
                    .remove(&i)
                    .unwrap_or_else(|| SqlExpr::Identifier(Ident::with_quote('"', f.name())))
            })
            .collect();
        let batches = self.select_with_rowid(db, &name, alias, &select, upd.selection.as_ref())?;
        let fields = table.schema.fields();
        let mut ops = Vec::new();
        for b in &batches {
            let ids = b.column(0).as_primitive::<Int64Type>();
            let columns = fields
                .iter()
                .enumerate()
                .map(|(i, f)| coerce(b.column(i + 1), f))
                .collect::<Result<Vec<_>>>()?;
            for (k, row) in encode_rows(&columns)?.into_iter().enumerate() {
                ops.push((row_key(table.id, ids.value(k) as u64), Value::Put(row)));
            }
        }
        let n = ops.len();
        self.apply_writes(ops, &[&name])?;
        count_batch(n)
    }

    pub(crate) fn delete(&self, del: Delete) -> Result<Vec<RecordBatch>> {
        let db = self.require_database()?;
        if !del.tables.is_empty()
            || del.using.is_some()
            || del.returning.is_some()
            || del.limit.is_some()
        {
            return Err(not_impl("multi-table DELETE / USING / RETURNING / LIMIT"));
        }
        let from = match &del.from {
            FromTable::WithFromKeyword(t) | FromTable::WithoutKeyword(t) => t,
        };
        let [target] = from.as_slice() else {
            return Err(not_impl("DELETE from several tables"));
        };
        let (name, alias) = single_table(target, "DELETE")?;
        let table = db.storage_table(&name)?;
        let batches = self.select_with_rowid(db, &name, alias, &[], del.selection.as_ref())?;
        let mut ops = Vec::new();
        for b in &batches {
            for id in b.column(0).as_primitive::<Int64Type>().values() {
                ops.push((row_key(table.id, *id as u64), Value::Delete));
            }
        }
        let n = ops.len();
        self.apply_writes(ops, &[&name])?;
        count_batch(n)
    }

    /// `SELECT _rowid, <exprs> FROM name [alias] [WHERE cond]` over the current read view.
    /// The user's expressions are put into the AST as they are: printing them back to SQL
    /// text is not lossless (`- -2` prints as `--2`, a comment).
    fn select_with_rowid(
        &self,
        db: &Database,
        name: &str,
        alias: Option<String>,
        exprs: &[SqlExpr],
        selection: Option<&SqlExpr>,
    ) -> Result<Vec<RecordBatch>> {
        let mut sql = format!("SELECT {} FROM {}", quote(ROWID_COLUMN), quote(name));
        if let Some(a) = alias {
            sql.push_str(&format!(" AS {}", quote(&a)));
        }
        let mut statement = parse_sql(&sql)?;
        let Statement::Query(query) = &mut statement else {
            unreachable!("built a SELECT")
        };
        let SetExpr::Select(select) = query.body.as_mut() else {
            unreachable!("built a SELECT")
        };
        for (i, e) in exprs.iter().enumerate() {
            // Distinct aliases, so two equal expressions do not clash as output columns.
            select.projection.push(SelectItem::ExprWithAlias {
                expr: e.clone(),
                alias: Ident::with_quote('"', format!("_new{i}")),
            });
        }
        select.selection = selection.cloned();
        let catalog = DmlCatalog {
            base: self.catalog(),
            name: name.to_string(),
            entry: db.entry_with_rowid(name)?,
        };
        self.query_rows(&catalog, statement)
    }
}
