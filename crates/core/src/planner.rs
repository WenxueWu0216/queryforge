//! SQL planner (binder): turns a sqlparser AST into a type-checked LogicalPlan.

use std::cell::RefCell;
use std::sync::Arc;

use arrow::compute::kernels::cast_utils::Parser;
use arrow::datatypes::{DataType, Date32Type};
use sqlparser::ast::{
    BinaryOperator, DataType as SqlDataType, Distinct, DuplicateTreatment, Expr as SqlExpr,
    Function, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, Ident, JoinConstraint,
    JoinOperator, LimitClause, ObjectName, ObjectNamePart, OrderBy, OrderByKind, OrderBySort,
    Query, Select, SelectItem, SelectItemQualifiedWildcardKind, SetExpr, Statement, TableAlias,
    TableFactor, TableWithJoins, TypedString, UnaryOperator, Value,
};

use crate::catalog::Catalog;
use crate::error::{QfError, Result};
use crate::expr::{AggregateFunc, Column, Expr, Operator, ScalarValue};
use crate::logical_plan::{JoinType, LogicalPlan, SortExpr};
use crate::schema::QfSchema;
use crate::sql::parse_sql;

/// Converts SQL into logical plans, resolving names against a catalog.
pub struct SqlToRel<'a> {
    catalog: &'a dyn Catalog,
    /// Schemas of enclosing queries, innermost last; used to resolve correlated columns.
    outer_scopes: RefCell<Vec<QfSchema>>,
}

/// Where an ORDER BY key comes from.
enum OrderKey {
    /// Already an output column of the SELECT.
    Output(Expr),
    /// Must be computed as an extra (hidden) projection column.
    Hidden(Expr),
}

/// Aggregation context: the expressions an Aggregate node computes, and its output schema.
struct AggContext {
    targets: Vec<Expr>,
    schema: QfSchema,
}

impl<'a> SqlToRel<'a> {
    /// Create a planner that looks tables up in `catalog`.
    pub fn new(catalog: &'a dyn Catalog) -> Self {
        Self {
            catalog,
            outer_scopes: RefCell::new(Vec::new()),
        }
    }

    /// Plan a subquery that may reference columns of `scope` (the enclosing query).
    fn plan_subquery(&self, query: Query, scope: &QfSchema) -> Result<LogicalPlan> {
        self.outer_scopes.borrow_mut().push(scope.clone());
        let result = self.query_to_plan(query);
        self.outer_scopes.borrow_mut().pop();
        result
    }

    /// Plan a subquery used as a value or in IN: it must produce exactly one column.
    fn plan_single_column_subquery(
        &self,
        query: Query,
        scope: &QfSchema,
    ) -> Result<Arc<LogicalPlan>> {
        let plan = self.plan_subquery(query, scope)?;
        if plan.schema().len() != 1 {
            return Err(plan_err(format!(
                "subquery must return exactly one column, got {}",
                plan.schema().len()
            )));
        }
        Ok(Arc::new(plan))
    }

    /// Look up a column in the current scope; if it is not there, try enclosing queries.
    fn resolve_column(
        &self,
        schema: &QfSchema,
        relation: Option<String>,
        name: String,
    ) -> Result<Expr> {
        let col = Column { relation, name };
        match schema.index_of_column(&col) {
            Ok(index) => Ok(Expr::Column(schema.field(index).column())),
            Err(err) => {
                if err.to_string().contains("ambiguous") {
                    return Err(err);
                }
                for outer in self.outer_scopes.borrow().iter().rev() {
                    if let Ok(i) = outer.index_of_column(&col) {
                        let field = outer.field(i);
                        return Ok(Expr::OuterColumn {
                            column: field.column(),
                            data_type: field.data_type().clone(),
                            nullable: field.is_nullable(),
                        });
                    }
                }
                Err(err)
            }
        }
    }

    /// Parse and plan one SQL statement.
    pub fn sql_to_plan(&self, sql: &str) -> Result<LogicalPlan> {
        let statement = parse_sql(sql)?;
        self.statement_to_plan(statement)
    }

    /// Plan an already-parsed statement.
    pub fn statement_to_plan(&self, statement: Statement) -> Result<LogicalPlan> {
        match statement {
            Statement::Query(query) => self.query_to_plan(*query),
            other => Err(not_impl(format!("statement: {other}"))),
        }
    }

    fn query_to_plan(&self, query: Query) -> Result<LogicalPlan> {
        if query.with.is_some() {
            return Err(not_impl("WITH (common table expressions)"));
        }
        if query.fetch.is_some() {
            return Err(not_impl("FETCH FIRST"));
        }
        let select = match *query.body {
            SetExpr::Select(select) => *select,
            other => return Err(not_impl(format!("set expression: {other}"))),
        };
        let plan = self.select_to_plan(select, query.order_by)?;
        plan_limit(plan, query.limit_clause)
    }

    fn select_to_plan(&self, select: Select, order_by: Option<OrderBy>) -> Result<LogicalPlan> {
        if select.top.is_some() || select.into.is_some() || select.qualify.is_some() {
            return Err(not_impl("TOP / INTO / QUALIFY"));
        }

        // 1. FROM
        let mut plan = self.plan_from(select.from)?;

        // 2. WHERE
        if let Some(selection) = select.selection {
            let predicate = self.sql_to_expr(selection, plan.schema())?;
            if predicate.contains_aggregate() {
                return Err(plan_err("aggregate functions are not allowed in WHERE"));
            }
            plan = LogicalPlan::filter(plan, predicate)?;
        }
        let from_schema = plan.schema().clone();

        // 3. SELECT list, GROUP BY and HAVING are all bound against the FROM/WHERE scope.
        let mut select_exprs = self.plan_select_items(select.projection, &from_schema)?;
        let group_expr = match select.group_by {
            GroupByExpr::Expressions(exprs, modifiers) => {
                if !modifiers.is_empty() {
                    return Err(not_impl("GROUP BY modifiers (ROLLUP/CUBE)"));
                }
                exprs
                    .into_iter()
                    .map(|e| self.sql_to_expr(e, &from_schema))
                    .collect::<Result<Vec<_>>>()?
            }
            GroupByExpr::All(_) => return Err(not_impl("GROUP BY ALL")),
        };
        let having = select
            .having
            .map(|h| self.sql_to_expr(h, &from_schema))
            .transpose()?;

        // 4. Aggregation: collect aggregates, add an Aggregate node, rewrite references.
        let mut aggr_expr = Vec::new();
        for e in select_exprs.iter().chain(having.iter()) {
            collect_aggregates(e, &mut aggr_expr);
        }
        let mut agg_ctx = None;
        if !group_expr.is_empty() || !aggr_expr.is_empty() {
            if group_expr.iter().any(Expr::contains_aggregate) {
                return Err(plan_err("aggregate functions are not allowed in GROUP BY"));
            }
            let targets: Vec<Expr> = group_expr.iter().chain(aggr_expr.iter()).cloned().collect();
            plan = LogicalPlan::aggregate(plan, group_expr, aggr_expr)?;
            let ctx = AggContext {
                targets,
                schema: plan.schema().clone(),
            };
            select_exprs = select_exprs
                .iter()
                .map(|e| rewrite_for_aggregate(e, &ctx))
                .collect::<Result<Vec<_>>>()?;
            if let Some(h) = having {
                let h = rewrite_for_aggregate(&h, &ctx)?;
                plan = LogicalPlan::filter(plan, h)?;
            }
            agg_ctx = Some(ctx);
        } else if having.is_some() {
            return Err(plan_err(
                "HAVING requires GROUP BY or an aggregate function",
            ));
        }

        // 5. Projection
        let pre_projection = plan;
        plan = LogicalPlan::projection(pre_projection.clone(), select_exprs.clone())?;

        // 6. DISTINCT = group by every output column
        let distinct = match select.distinct {
            None | Some(Distinct::All) => false,
            Some(Distinct::Distinct) => true,
            Some(Distinct::On(_)) => return Err(not_impl("DISTINCT ON")),
        };
        if distinct {
            let cols = plan
                .schema()
                .fields()
                .iter()
                .map(|f| Expr::Column(f.column()))
                .collect();
            plan = LogicalPlan::aggregate(plan, cols, vec![])?;
        }

        // 7. ORDER BY. Keys not in the SELECT list are computed as hidden columns,
        //    sorted on, and then projected away.
        if let Some(order_by) = order_by {
            let (sort_exprs, hidden) = self.plan_order_by(
                order_by,
                plan.schema(),
                &from_schema,
                agg_ctx.as_ref(),
                &select_exprs,
            )?;
            if hidden.is_empty() {
                plan = LogicalPlan::sort(plan, sort_exprs)?;
            } else {
                if distinct {
                    return Err(plan_err(
                        "for SELECT DISTINCT, ORDER BY expressions must appear in the select list",
                    ));
                }
                let visible = select_exprs.len();
                let mut exprs = select_exprs.clone();
                exprs.extend(hidden);
                plan = LogicalPlan::projection(pre_projection, exprs)?;
                plan = LogicalPlan::sort(plan, sort_exprs)?;
                let keep = plan.schema().fields()[..visible]
                    .iter()
                    .map(|f| Expr::Column(f.column()))
                    .collect();
                plan = LogicalPlan::projection(plan, keep)?;
            }
        }
        Ok(plan)
    }

    fn plan_from(&self, from: Vec<TableWithJoins>) -> Result<LogicalPlan> {
        let mut items = from.into_iter();
        let first = items
            .next()
            .ok_or_else(|| not_impl("SELECT without FROM"))?;
        let mut plan = self.plan_table_with_joins(first)?;
        for item in items {
            let right = self.plan_table_with_joins(item)?;
            plan = LogicalPlan::join(plan, right, JoinType::Inner, None)?;
        }
        Ok(plan)
    }

    fn plan_table_with_joins(&self, twj: TableWithJoins) -> Result<LogicalPlan> {
        let mut plan = self.plan_relation(twj.relation)?;
        for join in twj.joins {
            let right = self.plan_relation(join.relation)?;
            let (join_type, constraint) = match join.join_operator {
                JoinOperator::Join(c) | JoinOperator::Inner(c) | JoinOperator::CrossJoin(c) => {
                    (JoinType::Inner, c)
                }
                JoinOperator::Left(c) | JoinOperator::LeftOuter(c) => (JoinType::Left, c),
                JoinOperator::Right(c) | JoinOperator::RightOuter(c) => (JoinType::Right, c),
                JoinOperator::FullOuter(c) => (JoinType::Full, c),
                other => return Err(not_impl(format!("join operator {other:?}"))),
            };
            let combined = plan.schema().join(right.schema())?;
            let on = match constraint {
                JoinConstraint::On(e) => Some(self.sql_to_expr(e, &combined)?),
                JoinConstraint::None => None,
                JoinConstraint::Using(_) | JoinConstraint::Natural => {
                    return Err(not_impl("USING / NATURAL joins"))
                }
            };
            if on.as_ref().is_some_and(Expr::contains_aggregate) {
                return Err(plan_err("aggregate functions are not allowed in JOIN ON"));
            }
            plan = LogicalPlan::join(plan, right, join_type, on)?;
        }
        Ok(plan)
    }

    fn plan_relation(&self, factor: TableFactor) -> Result<LogicalPlan> {
        match factor {
            TableFactor::Table {
                name, alias, args, ..
            } => {
                if args.is_some() {
                    return Err(not_impl("table functions"));
                }
                let table = object_name_to_string(&name)?;
                let source_schema = self.catalog.table_schema(&table)?;
                let alias = alias.map(table_alias).transpose()?;
                LogicalPlan::scan(&table, alias.as_deref(), source_schema)
            }
            TableFactor::Derived {
                lateral,
                subquery,
                alias,
                ..
            } => {
                if lateral {
                    return Err(not_impl("LATERAL subqueries"));
                }
                let plan = self.query_to_plan(*subquery)?;
                match alias {
                    Some(a) => LogicalPlan::subquery_alias(plan, &table_alias(a)?),
                    None => Ok(plan),
                }
            }
            other => Err(not_impl(format!("FROM item: {other}"))),
        }
    }

    fn plan_select_items(&self, items: Vec<SelectItem>, schema: &QfSchema) -> Result<Vec<Expr>> {
        let mut out = Vec::new();
        for item in items {
            match item {
                SelectItem::UnnamedExpr(e) => out.push(self.sql_to_expr(e, schema)?),
                SelectItem::ExprWithAlias { expr, alias } => {
                    let e = self.sql_to_expr(expr, schema)?;
                    out.push(e.alias(&normalize_ident(&alias)));
                }
                SelectItem::Wildcard(_) => {
                    out.extend(schema.fields().iter().map(|f| Expr::Column(f.column())));
                }
                SelectItem::QualifiedWildcard(
                    SelectItemQualifiedWildcardKind::ObjectName(name),
                    _,
                ) => {
                    let q = object_name_to_string(&name)?;
                    let cols: Vec<Expr> = schema
                        .fields()
                        .iter()
                        .filter(|f| f.qualifier.as_deref() == Some(q.as_str()))
                        .map(|f| Expr::Column(f.column()))
                        .collect();
                    if cols.is_empty() {
                        return Err(plan_err(format!("no table named {q} in FROM")));
                    }
                    out.extend(cols);
                }
                other => return Err(not_impl(format!("select item: {other}"))),
            }
        }
        Ok(out)
    }

    /// Resolve ORDER BY items. Returns the sort keys and any hidden expressions that must
    /// be appended to the projection (named `__qf_sort_<i>`).
    fn plan_order_by(
        &self,
        order_by: OrderBy,
        output: &QfSchema,
        from_schema: &QfSchema,
        agg: Option<&AggContext>,
        select_exprs: &[Expr],
    ) -> Result<(Vec<SortExpr>, Vec<Expr>)> {
        let items = match order_by.kind {
            OrderByKind::Expressions(items) => items,
            OrderByKind::All(_) => return Err(not_impl("ORDER BY ALL")),
        };
        let mut sort_exprs = Vec::new();
        let mut hidden: Vec<Expr> = Vec::new();
        for item in items {
            let asc = !matches!(item.options.sort, Some(OrderBySort::Desc));
            let nulls_first = item.options.nulls_first.unwrap_or(!asc);
            let expr =
                match self.order_by_expr(item.expr, output, from_schema, agg, select_exprs)? {
                    OrderKey::Output(e) => e,
                    OrderKey::Hidden(e) => {
                        let name = format!("__qf_sort_{}", hidden.len());
                        hidden.push(e.alias(&name));
                        Expr::Column(Column::from_name(&name))
                    }
                };
            sort_exprs.push(SortExpr {
                expr,
                asc,
                nulls_first,
            });
        }
        Ok((sort_exprs, hidden))
    }

    /// Resolve one ORDER BY key: position, output column/alias, a SELECT-list expression,
    /// or (otherwise) an expression over the FROM scope that becomes a hidden column.
    fn order_by_expr(
        &self,
        e: SqlExpr,
        output: &QfSchema,
        from_schema: &QfSchema,
        agg: Option<&AggContext>,
        select_exprs: &[Expr],
    ) -> Result<OrderKey> {
        if let Some(n) = literal_usize(&e) {
            if n == 0 || n > output.len() {
                return Err(plan_err(format!("ORDER BY position {n} is out of range")));
            }
            return Ok(OrderKey::Output(Expr::Column(output.field(n - 1).column())));
        }
        if let Ok(expr) = self.sql_to_expr(e.clone(), output) {
            return Ok(OrderKey::Output(expr));
        }
        let mut expr = self.sql_to_expr(e, from_schema)?;
        if let Some(ctx) = agg {
            expr = rewrite_for_aggregate(&expr, ctx)?;
        }
        match select_exprs.iter().position(|s| s.unalias() == &expr) {
            Some(i) => Ok(OrderKey::Output(Expr::Column(output.field(i).column()))),
            None => Ok(OrderKey::Hidden(expr)),
        }
    }

    /// Convert a SQL expression, resolving column names against `schema`.
    fn sql_to_expr(&self, e: SqlExpr, schema: &QfSchema) -> Result<Expr> {
        match e {
            SqlExpr::Identifier(id) => self.resolve_column(schema, None, normalize_ident(&id)),
            SqlExpr::CompoundIdentifier(ids) => match ids.as_slice() {
                [table, column] => self.resolve_column(
                    schema,
                    Some(normalize_ident(table)),
                    normalize_ident(column),
                ),
                _ => Err(not_impl(format!(
                    "compound identifier {}",
                    join_idents(&ids)
                ))),
            },
            SqlExpr::Value(v) => Ok(Expr::Literal(sql_value_to_scalar(v.value)?)),
            SqlExpr::TypedString(ts) => Ok(Expr::Literal(typed_string_to_scalar(ts)?)),
            SqlExpr::Nested(inner) => self.sql_to_expr(*inner, schema),
            SqlExpr::BinaryOp { left, op, right } => Ok(Expr::BinaryExpr {
                left: Box::new(self.sql_to_expr(*left, schema)?),
                op: map_binary_op(&op)?,
                right: Box::new(self.sql_to_expr(*right, schema)?),
            }),
            SqlExpr::UnaryOp { op, expr } => {
                let inner = self.sql_to_expr(*expr, schema)?;
                match op {
                    UnaryOperator::Not => Ok(Expr::Not(Box::new(inner))),
                    UnaryOperator::Minus => Ok(Expr::Negative(Box::new(inner))),
                    UnaryOperator::Plus => Ok(inner),
                    other => Err(not_impl(format!("unary operator {other}"))),
                }
            }
            SqlExpr::IsNull(inner) => Ok(Expr::IsNull(Box::new(self.sql_to_expr(*inner, schema)?))),
            SqlExpr::IsNotNull(inner) => {
                Ok(Expr::IsNotNull(Box::new(self.sql_to_expr(*inner, schema)?)))
            }
            SqlExpr::Between {
                expr,
                negated,
                low,
                high,
            } => Ok(Expr::Between {
                expr: Box::new(self.sql_to_expr(*expr, schema)?),
                negated,
                low: Box::new(self.sql_to_expr(*low, schema)?),
                high: Box::new(self.sql_to_expr(*high, schema)?),
            }),
            SqlExpr::Like {
                negated,
                any,
                expr,
                pattern,
                escape_char,
            } => {
                if any || escape_char.is_some() {
                    return Err(not_impl("LIKE ANY / ESCAPE"));
                }
                Ok(Expr::Like {
                    expr: Box::new(self.sql_to_expr(*expr, schema)?),
                    negated,
                    pattern: Box::new(self.sql_to_expr(*pattern, schema)?),
                })
            }
            SqlExpr::InList {
                expr,
                list,
                negated,
            } => Ok(Expr::InList {
                expr: Box::new(self.sql_to_expr(*expr, schema)?),
                list: list
                    .into_iter()
                    .map(|item| self.sql_to_expr(item, schema))
                    .collect::<Result<Vec<_>>>()?,
                negated,
            }),
            SqlExpr::Cast {
                expr,
                data_type,
                format,
                ..
            } => {
                if format.is_some() {
                    return Err(not_impl("CAST ... FORMAT"));
                }
                Ok(Expr::Cast {
                    expr: Box::new(self.sql_to_expr(*expr, schema)?),
                    data_type: convert_data_type(&data_type)?,
                })
            }
            SqlExpr::Function(f) => self.function_to_expr(f, schema),
            SqlExpr::Exists { subquery, negated } => Ok(Expr::Exists {
                subquery: Arc::new(self.plan_subquery(*subquery, schema)?),
                negated,
            }),
            SqlExpr::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                let expr = self.sql_to_expr(*expr, schema)?;
                let subquery = self.plan_single_column_subquery(*subquery, schema)?;
                let e = Expr::InSubquery {
                    expr: Box::new(expr),
                    subquery,
                    negated,
                };
                e.data_type(schema)?;
                Ok(e)
            }
            SqlExpr::Subquery(query) => Ok(Expr::ScalarSubquery(
                self.plan_single_column_subquery(*query, schema)?,
            )),
            other => Err(not_impl(format!("expression: {other}"))),
        }
    }

    fn function_to_expr(&self, f: Function, schema: &QfSchema) -> Result<Expr> {
        let name = object_name_to_string(&f.name)?;
        let func = AggregateFunc::from_name(&name)
            .ok_or_else(|| not_impl(format!("scalar function {name}()")))?;
        if f.over.is_some() || f.filter.is_some() || !f.within_group.is_empty() {
            return Err(not_impl("window functions / FILTER / WITHIN GROUP"));
        }
        let list = match f.args {
            FunctionArguments::List(list) => list,
            _ => return Err(plan_err(format!("{name}() requires an argument list"))),
        };
        let distinct = matches!(list.duplicate_treatment, Some(DuplicateTreatment::Distinct));
        let mut args = Vec::new();
        for arg in list.args {
            match arg {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => {
                    let e = self.sql_to_expr(e, schema)?;
                    if e.contains_aggregate() {
                        return Err(plan_err("aggregate function calls cannot be nested"));
                    }
                    args.push(e);
                }
                FunctionArg::Unnamed(FunctionArgExpr::Wildcard) if func == AggregateFunc::Count => {
                }
                other => return Err(not_impl(format!("function argument: {other}"))),
            }
        }
        let arity_ok = match func {
            AggregateFunc::Count => args.len() <= 1,
            _ => args.len() == 1,
        };
        if !arity_ok {
            return Err(plan_err(format!("{name}() takes exactly one argument")));
        }
        Ok(Expr::AggregateFunction {
            func,
            args,
            distinct,
        })
    }
}

/// Add each distinct aggregate call in `expr` to `out` (pre-order, no duplicates).
fn collect_aggregates(expr: &Expr, out: &mut Vec<Expr>) {
    expr.apply(&mut |e| {
        if matches!(e, Expr::AggregateFunction { .. }) {
            if !out.contains(e) {
                out.push(e.clone());
            }
            false
        } else {
            true
        }
    });
}

/// Replace group-by / aggregate sub-expressions with references to the Aggregate's output.
/// Any column left over was neither grouped nor aggregated, which is an error.
fn rewrite_for_aggregate(expr: &Expr, ctx: &AggContext) -> Result<Expr> {
    let rewritten = expr.transform_down(&mut |e| {
        ctx.targets
            .iter()
            .position(|t| t == e)
            .map(|i| Expr::Column(ctx.schema.field(i).column()))
    });
    for c in rewritten.columns() {
        if ctx.schema.index_of_column(&c).is_err() {
            return Err(plan_err(format!(
                "column {c} must appear in GROUP BY or be used in an aggregate function"
            )));
        }
    }
    Ok(rewritten)
}

fn plan_limit(plan: LogicalPlan, clause: Option<LimitClause>) -> Result<LogicalPlan> {
    let (limit, offset) = match clause {
        None => return Ok(plan),
        Some(LimitClause::LimitOffset {
            limit,
            offset,
            limit_by,
        }) => {
            if !limit_by.is_empty() {
                return Err(not_impl("LIMIT BY"));
            }
            (limit, offset.map(|o| o.value))
        }
        Some(LimitClause::OffsetCommaLimit { offset, limit }) => (Some(limit), Some(offset)),
    };
    let to_usize = |e: SqlExpr| {
        literal_usize(&e).ok_or_else(|| {
            plan_err(format!(
                "LIMIT/OFFSET must be a non-negative integer, got {e}"
            ))
        })
    };
    let fetch = limit.map(to_usize).transpose()?;
    let skip = offset.map(to_usize).transpose()?.unwrap_or(0);
    Ok(LogicalPlan::limit(plan, skip, fetch))
}

fn literal_usize(e: &SqlExpr) -> Option<usize> {
    match e {
        SqlExpr::Value(v) => match &v.value {
            Value::Number(s, _) => s.parse().ok(),
            _ => None,
        },
        _ => None,
    }
}

/// Unquoted identifiers are case-insensitive (folded to lowercase); quoted ones are kept as-is.
fn normalize_ident(id: &Ident) -> String {
    match id.quote_style {
        Some(_) => id.value.clone(),
        None => id.value.to_lowercase(),
    }
}

fn join_idents(ids: &[Ident]) -> String {
    ids.iter()
        .map(normalize_ident)
        .collect::<Vec<_>>()
        .join(".")
}

fn object_name_to_string(name: &ObjectName) -> Result<String> {
    let parts = name
        .0
        .iter()
        .map(|p| match p {
            ObjectNamePart::Identifier(id) => Ok(normalize_ident(id)),
            other => Err(not_impl(format!("object name part {other}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    match parts.as_slice() {
        [single] => Ok(single.clone()),
        _ => Err(not_impl(format!("qualified name {}", parts.join(".")))),
    }
}

fn table_alias(alias: TableAlias) -> Result<String> {
    if !alias.columns.is_empty() {
        return Err(not_impl("column aliases in table alias, e.g. t(a, b)"));
    }
    Ok(normalize_ident(&alias.name))
}

fn sql_value_to_scalar(v: Value) -> Result<ScalarValue> {
    match v {
        Value::Number(s, _) => {
            if let Ok(i) = s.parse::<i64>() {
                Ok(ScalarValue::Int64(i))
            } else {
                s.parse::<f64>()
                    .map(ScalarValue::Float64)
                    .map_err(|_| plan_err(format!("invalid number literal {s}")))
            }
        }
        Value::SingleQuotedString(s) => Ok(ScalarValue::Utf8(s)),
        Value::Boolean(b) => Ok(ScalarValue::Boolean(b)),
        Value::Null => Ok(ScalarValue::Null),
        other => Err(not_impl(format!("literal {other}"))),
    }
}

/// `DATE '1998-12-01'` -> Date32 literal.
fn typed_string_to_scalar(ts: TypedString) -> Result<ScalarValue> {
    let text = match ts.value.value {
        Value::SingleQuotedString(s) => s,
        other => return Err(plan_err(format!("expected a quoted string, got {other}"))),
    };
    match ts.data_type {
        SqlDataType::Date => Date32Type::parse(&text)
            .map(ScalarValue::Date32)
            .ok_or_else(|| plan_err(format!("invalid date literal '{text}'"))),
        other => Err(not_impl(format!("typed literal {other} '{text}'"))),
    }
}

fn map_binary_op(op: &BinaryOperator) -> Result<Operator> {
    Ok(match op {
        BinaryOperator::Eq => Operator::Eq,
        BinaryOperator::NotEq => Operator::NotEq,
        BinaryOperator::Lt => Operator::Lt,
        BinaryOperator::LtEq => Operator::LtEq,
        BinaryOperator::Gt => Operator::Gt,
        BinaryOperator::GtEq => Operator::GtEq,
        BinaryOperator::Plus => Operator::Plus,
        BinaryOperator::Minus => Operator::Minus,
        BinaryOperator::Multiply => Operator::Multiply,
        BinaryOperator::Divide => Operator::Divide,
        BinaryOperator::Modulo => Operator::Modulo,
        BinaryOperator::And => Operator::And,
        BinaryOperator::Or => Operator::Or,
        other => return Err(not_impl(format!("binary operator {other}"))),
    })
}

/// SQL type -> Arrow type. DECIMAL is mapped to Float64 for now (a deliberate simplification).
fn convert_data_type(t: &SqlDataType) -> Result<DataType> {
    Ok(match t {
        SqlDataType::Int(_)
        | SqlDataType::Integer(_)
        | SqlDataType::BigInt(_)
        | SqlDataType::Int64 => DataType::Int64,
        SqlDataType::Double(_)
        | SqlDataType::Float(_)
        | SqlDataType::Real
        | SqlDataType::Float64
        | SqlDataType::Decimal(_)
        | SqlDataType::Numeric(_) => DataType::Float64,
        SqlDataType::Varchar(_)
        | SqlDataType::Char(_)
        | SqlDataType::Text
        | SqlDataType::String(_) => DataType::Utf8,
        SqlDataType::Boolean | SqlDataType::Bool => DataType::Boolean,
        SqlDataType::Date => DataType::Date32,
        other => return Err(not_impl(format!("data type {other}"))),
    })
}

fn not_impl(msg: impl Into<String>) -> QfError {
    QfError::NotImplemented(msg.into())
}

fn plan_err(msg: impl Into<String>) -> QfError {
    QfError::Plan(msg.into())
}
