//! Logical plan: a tree of relational operators describing *what* to compute.

use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{DataType, Schema, SchemaRef};

use crate::error::{QfError, Result};
use crate::expr::Expr;
use crate::schema::QfSchema;

/// Join types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
    Right,
    Full,
    /// Left rows with at least one match; output has only the left columns (EXISTS / IN).
    LeftSemi,
    /// Left rows with no match; output has only the left columns (NOT EXISTS).
    LeftAnti,
    /// `NOT IN` semantics: like LeftAnti, but a NULL on either side makes the result unknown.
    NullAwareLeftAnti,
}

impl JoinType {
    /// Semi/anti joins output only the left side.
    pub fn is_semi_or_anti(self) -> bool {
        matches!(
            self,
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::NullAwareLeftAnti
        )
    }
}

impl fmt::Display for JoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            JoinType::Inner => "Inner",
            JoinType::Left => "Left",
            JoinType::Right => "Right",
            JoinType::Full => "Full",
            JoinType::LeftSemi => "LeftSemi",
            JoinType::LeftAnti => "LeftAnti",
            JoinType::NullAwareLeftAnti => "LeftAnti(null-aware)",
        };
        write!(f, "{s}")
    }
}

/// One ORDER BY key.
#[derive(Debug, Clone, PartialEq)]
pub struct SortExpr {
    pub expr: Expr,
    pub asc: bool,
    pub nulls_first: bool,
}

impl fmt::Display for SortExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dir = if self.asc { "ASC" } else { "DESC" };
        let nulls = if self.nulls_first { "FIRST" } else { "LAST" };
        write!(f, "{} {dir} NULLS {nulls}", self.expr)
    }
}

/// Logical operators. Children are `Arc` so plans can share subtrees cheaply.
#[derive(Debug, Clone, PartialEq)]
pub enum LogicalPlan {
    /// Read a base table. `projection` (columns to read) and `filters` (predicates pushed
    /// into the scan) are filled in by the optimizer.
    TableScan {
        table_name: String,
        alias: Option<String>,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        filters: Vec<Expr>,
        schema: Arc<QfSchema>,
    },
    /// `(subquery) AS alias`: re-qualifies the input's columns.
    SubqueryAlias {
        input: Arc<LogicalPlan>,
        alias: String,
        schema: Arc<QfSchema>,
    },
    /// Keep rows where `predicate` is true.
    Filter {
        input: Arc<LogicalPlan>,
        predicate: Expr,
    },
    /// Compute a new list of columns.
    Projection {
        input: Arc<LogicalPlan>,
        exprs: Vec<Expr>,
        schema: Arc<QfSchema>,
    },
    /// `on == None` with `Inner` is a cross join.
    Join {
        left: Arc<LogicalPlan>,
        right: Arc<LogicalPlan>,
        join_type: JoinType,
        on: Option<Expr>,
        schema: Arc<QfSchema>,
    },
    /// Group by `group_expr` and compute `aggr_expr`. Output = group columns, then aggregates.
    Aggregate {
        input: Arc<LogicalPlan>,
        group_expr: Vec<Expr>,
        aggr_expr: Vec<Expr>,
        schema: Arc<QfSchema>,
    },
    /// ORDER BY.
    Sort {
        input: Arc<LogicalPlan>,
        exprs: Vec<SortExpr>,
    },
    /// OFFSET `skip` LIMIT `fetch`.
    Limit {
        input: Arc<LogicalPlan>,
        skip: usize,
        fetch: Option<usize>,
    },
    /// Literal rows: `VALUES (...), (...)`, or one empty row for `SELECT` without `FROM`.
    Values {
        rows: Vec<Vec<Expr>>,
        schema: Arc<QfSchema>,
    },
}

fn check_boolean(expr: &Expr, schema: &QfSchema, what: &str) -> Result<()> {
    let t = expr.data_type(schema)?;
    if matches!(t, DataType::Boolean | DataType::Null) {
        Ok(())
    } else {
        Err(QfError::Plan(format!(
            "{what} must be boolean, got {t}: {expr}"
        )))
    }
}

impl LogicalPlan {
    /// Scan of a catalog table; columns are qualified by `alias` or the table name.
    pub fn scan(table_name: &str, alias: Option<&str>, source_schema: SchemaRef) -> Result<Self> {
        Self::scan_with(table_name, alias, source_schema, None, vec![])
    }

    /// Scan that reads only `projection` (indices into `source_schema`) and carries pushed-down filters.
    pub fn scan_with(
        table_name: &str,
        alias: Option<&str>,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        filters: Vec<Expr>,
    ) -> Result<Self> {
        let qualifier = alias.unwrap_or(table_name);
        let projected = match &projection {
            Some(p) => Schema::new(
                p.iter()
                    .map(|i| source_schema.field(*i).as_ref().clone())
                    .collect::<Vec<_>>(),
            ),
            None => source_schema.as_ref().clone(),
        };
        let schema = QfSchema::from_arrow(qualifier, &projected)?;
        for f in &filters {
            check_boolean(f, &schema, "scan filter")?;
        }
        Ok(LogicalPlan::TableScan {
            table_name: table_name.to_string(),
            alias: alias.map(str::to_string),
            source_schema,
            projection,
            filters,
            schema: Arc::new(schema),
        })
    }

    /// `(input) AS alias`.
    pub fn subquery_alias(input: LogicalPlan, alias: &str) -> Result<Self> {
        let schema = input.schema().with_qualifier(alias)?;
        Ok(LogicalPlan::SubqueryAlias {
            input: Arc::new(input),
            alias: alias.to_string(),
            schema: Arc::new(schema),
        })
    }

    /// Filter; the predicate must be boolean.
    pub fn filter(input: LogicalPlan, predicate: Expr) -> Result<Self> {
        check_boolean(&predicate, input.schema(), "filter predicate")?;
        Ok(LogicalPlan::Filter {
            input: Arc::new(input),
            predicate,
        })
    }

    /// Projection; output schema is derived from the expressions.
    pub fn projection(input: LogicalPlan, exprs: Vec<Expr>) -> Result<Self> {
        let fields = exprs
            .iter()
            .map(|e| e.to_field(input.schema()))
            .collect::<Result<Vec<_>>>()?;
        Ok(LogicalPlan::Projection {
            input: Arc::new(input),
            exprs,
            schema: Arc::new(QfSchema::new(fields)?),
        })
    }

    /// Join; outer joins make the padded side nullable, semi/anti joins output only the left side.
    pub fn join(
        left: LogicalPlan,
        right: LogicalPlan,
        join_type: JoinType,
        on: Option<Expr>,
    ) -> Result<Self> {
        let combined = left.schema().join(right.schema())?;
        if let Some(on) = &on {
            check_boolean(on, &combined, "join condition")?;
        }
        let schema = match join_type {
            JoinType::Inner => combined,
            JoinType::Left => left
                .schema()
                .join(&right.schema().clone().into_nullable())?,
            JoinType::Right => left.schema().clone().into_nullable().join(right.schema())?,
            JoinType::Full => left
                .schema()
                .clone()
                .into_nullable()
                .join(&right.schema().clone().into_nullable())?,
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::NullAwareLeftAnti => {
                left.schema().clone()
            }
        };
        Ok(LogicalPlan::Join {
            left: Arc::new(left),
            right: Arc::new(right),
            join_type,
            on,
            schema: Arc::new(schema),
        })
    }

    /// Aggregate; output = group expressions followed by aggregate expressions.
    pub fn aggregate(
        input: LogicalPlan,
        group_expr: Vec<Expr>,
        aggr_expr: Vec<Expr>,
    ) -> Result<Self> {
        let fields = group_expr
            .iter()
            .chain(aggr_expr.iter())
            .map(|e| e.to_field(input.schema()))
            .collect::<Result<Vec<_>>>()?;
        Ok(LogicalPlan::Aggregate {
            input: Arc::new(input),
            group_expr,
            aggr_expr,
            schema: Arc::new(QfSchema::new(fields)?),
        })
    }

    /// Sort; every key must type-check against the input.
    pub fn sort(input: LogicalPlan, exprs: Vec<SortExpr>) -> Result<Self> {
        for s in &exprs {
            s.expr.data_type(input.schema())?;
        }
        Ok(LogicalPlan::Sort {
            input: Arc::new(input),
            exprs,
        })
    }

    /// Literal rows. Every row must have one expression per field of `schema`.
    pub fn values(rows: Vec<Vec<Expr>>, schema: QfSchema) -> Result<Self> {
        if let Some(r) = rows.iter().find(|r| r.len() != schema.fields().len()) {
            return Err(QfError::Plan(format!(
                "VALUES row has {} columns, expected {}",
                r.len(),
                schema.fields().len()
            )));
        }
        Ok(LogicalPlan::Values {
            rows,
            schema: Arc::new(schema),
        })
    }

    /// Limit / offset.
    pub fn limit(input: LogicalPlan, skip: usize, fetch: Option<usize>) -> Self {
        LogicalPlan::Limit {
            input: Arc::new(input),
            skip,
            fetch,
        }
    }

    /// Output schema of this node.
    pub fn schema(&self) -> &QfSchema {
        match self {
            LogicalPlan::TableScan { schema, .. }
            | LogicalPlan::Values { schema, .. }
            | LogicalPlan::SubqueryAlias { schema, .. }
            | LogicalPlan::Projection { schema, .. }
            | LogicalPlan::Join { schema, .. }
            | LogicalPlan::Aggregate { schema, .. } => schema.as_ref(),
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => input.schema(),
        }
    }

    /// Child plans, left to right.
    pub fn inputs(&self) -> Vec<&LogicalPlan> {
        match self {
            LogicalPlan::TableScan { .. } | LogicalPlan::Values { .. } => vec![],
            LogicalPlan::Join { left, right, .. } => vec![left.as_ref(), right.as_ref()],
            LogicalPlan::SubqueryAlias { input, .. }
            | LogicalPlan::Filter { input, .. }
            | LogicalPlan::Projection { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => vec![input.as_ref()],
        }
    }

    /// Expressions held directly by this node.
    pub fn expressions(&self) -> Vec<&Expr> {
        match self {
            LogicalPlan::TableScan { filters, .. } => filters.iter().collect(),
            LogicalPlan::Filter { predicate, .. } => vec![predicate],
            LogicalPlan::Projection { exprs, .. } => exprs.iter().collect(),
            LogicalPlan::Join { on, .. } => on.iter().collect(),
            LogicalPlan::Aggregate {
                group_expr,
                aggr_expr,
                ..
            } => group_expr.iter().chain(aggr_expr.iter()).collect(),
            LogicalPlan::Sort { exprs, .. } => exprs.iter().map(|s| &s.expr).collect(),
            LogicalPlan::SubqueryAlias { .. } | LogicalPlan::Limit { .. } => vec![],
            LogicalPlan::Values { rows, .. } => rows.iter().flatten().collect(),
        }
    }

    /// Rebuild this node on top of new children (same count and order as `inputs()`),
    /// recomputing the output schema.
    pub fn with_new_inputs(&self, mut inputs: Vec<LogicalPlan>) -> Result<LogicalPlan> {
        let expected = self.inputs().len();
        if inputs.len() != expected {
            return Err(QfError::Internal(format!(
                "expected {expected} inputs, got {}",
                inputs.len()
            )));
        }
        let mut next = || inputs.remove(0);
        match self {
            LogicalPlan::TableScan { .. } | LogicalPlan::Values { .. } => Ok(self.clone()),
            LogicalPlan::SubqueryAlias { alias, .. } => LogicalPlan::subquery_alias(next(), alias),
            LogicalPlan::Filter { predicate, .. } => LogicalPlan::filter(next(), predicate.clone()),
            LogicalPlan::Projection { exprs, .. } => LogicalPlan::projection(next(), exprs.clone()),
            LogicalPlan::Join { join_type, on, .. } => {
                let left = next();
                let right = next();
                LogicalPlan::join(left, right, *join_type, on.clone())
            }
            LogicalPlan::Aggregate {
                group_expr,
                aggr_expr,
                ..
            } => LogicalPlan::aggregate(next(), group_expr.clone(), aggr_expr.clone()),
            LogicalPlan::Sort { exprs, .. } => LogicalPlan::sort(next(), exprs.clone()),
            LogicalPlan::Limit { skip, fetch, .. } => Ok(LogicalPlan::limit(next(), *skip, *fetch)),
        }
    }

    /// Bottom-up rewrite: rewrite the children, rebuild this node, then apply `f` to it.
    pub fn transform_up(
        &self,
        f: &mut dyn FnMut(LogicalPlan) -> Result<LogicalPlan>,
    ) -> Result<LogicalPlan> {
        let children = self
            .inputs()
            .into_iter()
            .map(|c| c.transform_up(f))
            .collect::<Result<Vec<_>>>()?;
        let rebuilt = if children.is_empty() {
            self.clone()
        } else {
            self.with_new_inputs(children)?
        };
        f(rebuilt)
    }

    /// Visit every node (pre-order).
    pub fn apply(&self, f: &mut dyn FnMut(&LogicalPlan)) {
        f(self);
        for child in self.inputs() {
            child.apply(f);
        }
    }

    /// True if any expression anywhere in this plan (including nested subqueries)
    /// references an outer query's column.
    pub fn has_outer_references(&self) -> bool {
        let mut found = false;
        self.apply(&mut |node| {
            for e in node.expressions() {
                if e.contains_outer_column()
                    || e.subqueries().iter().any(|s| s.has_outer_references())
                {
                    found = true;
                }
            }
        });
        found
    }

    /// One-line description of this node (without children).
    fn node_line(&self) -> String {
        match self {
            LogicalPlan::TableScan {
                table_name,
                alias,
                source_schema,
                projection,
                filters,
                ..
            } => {
                let mut s = format!("TableScan: {table_name}");
                if let Some(a) = alias {
                    s.push_str(&format!(" AS {a}"));
                }
                if let Some(p) = projection {
                    let names: Vec<&str> = p
                        .iter()
                        .map(|i| source_schema.field(*i).name().as_str())
                        .collect();
                    s.push_str(&format!(" projection=[{}]", names.join(", ")));
                }
                if !filters.is_empty() {
                    s.push_str(&format!(" filters=[{}]", join_exprs(filters)));
                }
                s
            }
            LogicalPlan::SubqueryAlias { alias, .. } => format!("SubqueryAlias: {alias}"),
            LogicalPlan::Filter { predicate, .. } => format!("Filter: {predicate}"),
            LogicalPlan::Projection { exprs, .. } => format!("Projection: {}", join_exprs(exprs)),
            LogicalPlan::Join { join_type, on, .. } => match on {
                Some(on) => format!("Join: type={join_type}, on={on}"),
                None => format!("Join: type={join_type}, on=<cross>"),
            },
            LogicalPlan::Aggregate {
                group_expr,
                aggr_expr,
                ..
            } => format!(
                "Aggregate: groupBy=[{}], aggr=[{}]",
                join_exprs(group_expr),
                join_exprs(aggr_expr)
            ),
            LogicalPlan::Sort { exprs, .. } => {
                let keys: Vec<String> = exprs.iter().map(ToString::to_string).collect();
                format!("Sort: {}", keys.join(", "))
            }
            LogicalPlan::Limit { skip, fetch, .. } => match fetch {
                Some(n) => format!("Limit: skip={skip}, fetch={n}"),
                None => format!("Limit: skip={skip}, fetch=None"),
            },
            LogicalPlan::Values { rows, .. } => {
                let rows: Vec<String> = rows
                    .iter()
                    .map(|r| format!("({})", join_exprs(r)))
                    .collect();
                format!("Values: {}", rows.join(", "))
            }
        }
    }

    /// Indented tree, one node per line (the format EXPLAIN prints).
    /// Subqueries inside expressions are printed under a `Subquery:` line.
    pub fn display_indent(&self) -> String {
        let mut lines = Vec::new();
        self.collect_lines(0, &mut lines);
        lines.join("\n")
    }

    fn collect_lines(&self, depth: usize, lines: &mut Vec<String>) {
        lines.push(format!("{}{}", "  ".repeat(depth), self.node_line()));
        for e in self.expressions() {
            for sub in e.subqueries() {
                lines.push(format!("{}Subquery:", "  ".repeat(depth + 1)));
                sub.collect_lines(depth + 2, lines);
            }
        }
        for child in self.inputs() {
            child.collect_lines(depth + 1, lines);
        }
    }
}

fn join_exprs(exprs: &[Expr]) -> String {
    let parts: Vec<String> = exprs.iter().map(ToString::to_string).collect();
    parts.join(", ")
}

impl fmt::Display for LogicalPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_indent())
    }
}
