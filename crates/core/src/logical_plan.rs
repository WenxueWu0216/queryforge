//! Logical plan: a tree of relational operators describing *what* to compute.

use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};

use crate::error::{QfError, Result};
use crate::expr::Expr;
use crate::schema::QfSchema;

/// Join types produced by the SQL planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
    Right,
    Full,
}

impl fmt::Display for JoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            JoinType::Inner => "Inner",
            JoinType::Left => "Left",
            JoinType::Right => "Right",
            JoinType::Full => "Full",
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
    /// Read a base table. `projection` and `filters` are filled in by the optimizer (stage 4).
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
        let qualifier = alias.unwrap_or(table_name);
        let schema = QfSchema::from_arrow(qualifier, &source_schema)?;
        Ok(LogicalPlan::TableScan {
            table_name: table_name.to_string(),
            alias: alias.map(str::to_string),
            source_schema,
            projection: None,
            filters: vec![],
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

    /// Join; outer joins make the padded side nullable.
    pub fn join(
        left: LogicalPlan,
        right: LogicalPlan,
        join_type: JoinType,
        on: Option<Expr>,
    ) -> Result<Self> {
        let mut l = left.schema().clone();
        let mut r = right.schema().clone();
        if matches!(join_type, JoinType::Left | JoinType::Full) {
            r = r.into_nullable();
        }
        if matches!(join_type, JoinType::Right | JoinType::Full) {
            l = l.into_nullable();
        }
        let schema = l.join(&r)?;
        if let Some(on) = &on {
            check_boolean(on, &schema, "join condition")?;
        }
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
            LogicalPlan::TableScan { .. } => vec![],
            LogicalPlan::Join { left, right, .. } => vec![left.as_ref(), right.as_ref()],
            LogicalPlan::SubqueryAlias { input, .. }
            | LogicalPlan::Filter { input, .. }
            | LogicalPlan::Projection { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => vec![input.as_ref()],
        }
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
        }
    }

    /// Indented tree, one node per line (the format EXPLAIN will print).
    pub fn display_indent(&self) -> String {
        let mut lines = Vec::new();
        self.collect_lines(0, &mut lines);
        lines.join("\n")
    }

    fn collect_lines(&self, depth: usize, lines: &mut Vec<String>) {
        lines.push(format!("{}{}", "  ".repeat(depth), self.node_line()));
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
