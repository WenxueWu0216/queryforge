//! SQL planner (binder): turns a sqlparser AST into a type-checked LogicalPlan.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use arrow::compute::kernels::cast_utils::Parser;
use arrow::datatypes::{DataType, Date32Type, Field, IntervalMonthDayNano};
use sqlparser::ast::{
    BinaryOperator, DataType as SqlDataType, DateTimeField, Distinct, DuplicateTreatment,
    ExactNumberInfo, Expr as SqlExpr, Function, FunctionArg, FunctionArgExpr, FunctionArguments,
    GroupByExpr, Ident, Interval, JoinConstraint, JoinOperator, LimitClause, ObjectName,
    ObjectNamePart, OrderBy, OrderByKind, OrderBySort, Query, Select, SelectItem,
    SelectItemQualifiedWildcardKind, SetExpr, Statement, TableAlias, TableFactor, TableWithJoins,
    TrimWhereField, TypedString, UnaryOperator, Value, Values,
};

use crate::catalog::Catalog;
use crate::error::{QfError, Result};
use crate::expr::{
    parse_decimal, AggregateFunc, Column, DateField, Expr, Operator, ScalarFunc, ScalarValue,
};
use crate::logical_plan::{JoinType, LogicalPlan, SortExpr};
use crate::schema::{QfField, QfSchema};
use crate::sql::parse_sql;
use crate::types::common_type;

/// Converts SQL into logical plans, resolving names against a catalog.
pub struct SqlToRel<'a> {
    catalog: &'a dyn Catalog,
    /// Schemas of enclosing queries, innermost last; used to resolve correlated columns.
    outer_scopes: RefCell<Vec<QfSchema>>,
    /// Common table expressions in scope, innermost `WITH` last. CTEs are inlined:
    /// each reference plans the CTE's query again as a subquery.
    ctes: RefCell<Vec<HashMap<String, LogicalPlan>>>,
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
            ctes: RefCell::new(Vec::new()),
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

    fn query_to_plan(&self, mut query: Query) -> Result<LogicalPlan> {
        let Some(with) = query.with.take() else {
            return self.query_body_to_plan(query);
        };
        if with.recursive {
            return Err(not_impl("WITH RECURSIVE"));
        }
        self.ctes.borrow_mut().push(HashMap::new());
        let result = (|| {
            for cte in with.cte_tables {
                let name = normalize_ident(&cte.alias.name);
                let plan = self.query_to_plan(*cte.query)?;
                let plan = apply_column_aliases(plan, &cte.alias)?;
                let mut scopes = self.ctes.borrow_mut();
                let scope = scopes.last_mut().expect("pushed above");
                if scope.insert(name.clone(), plan).is_some() {
                    return Err(plan_err(format!(
                        "WITH query name {name} specified more than once"
                    )));
                }
            }
            self.query_body_to_plan(query)
        })();
        self.ctes.borrow_mut().pop();
        result
    }

    /// The plan of CTE `name` if one is in scope (innermost first).
    fn lookup_cte(&self, name: &str) -> Option<LogicalPlan> {
        self.ctes
            .borrow()
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).cloned())
    }

    fn query_body_to_plan(&self, query: Query) -> Result<LogicalPlan> {
        if query.fetch.is_some() {
            return Err(not_impl("FETCH FIRST"));
        }
        let select = match *query.body {
            SetExpr::Select(select) => *select,
            SetExpr::Values(values) => {
                if query.order_by.is_some() {
                    return Err(not_impl("ORDER BY on VALUES"));
                }
                let plan = self.values_to_plan(values)?;
                return plan_limit(plan, query.limit_clause);
            }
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
                    .map(|e| self.group_by_expr(e, &from_schema, &select_exprs))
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

    /// A GROUP BY item: an expression over the FROM scope, a position in the SELECT list
    /// (`GROUP BY 1`), or the alias of a SELECT item. Input columns win over aliases.
    fn group_by_expr(&self, e: SqlExpr, scope: &QfSchema, select_exprs: &[Expr]) -> Result<Expr> {
        if let Some(n) = literal_usize(&e) {
            return match select_exprs.get(n.wrapping_sub(1)) {
                Some(expr) => Ok(expr.unalias().clone()),
                None => Err(plan_err(format!("GROUP BY position {n} is out of range"))),
            };
        }
        let alias = match &e {
            SqlExpr::Identifier(id) => Some(normalize_ident(id)),
            _ => None,
        };
        match self.sql_to_expr(e, scope) {
            Ok(expr) => Ok(expr),
            Err(err) => {
                let aliased = alias.and_then(|a| {
                    select_exprs
                        .iter()
                        .find(|s| matches!(s, Expr::Alias(_, name) if *name == a))
                });
                match aliased {
                    Some(s) if !s.contains_aggregate() => Ok(s.unalias().clone()),
                    _ => Err(err),
                }
            }
        }
    }

    fn plan_from(&self, from: Vec<TableWithJoins>) -> Result<LogicalPlan> {
        let mut items = from.into_iter();
        let Some(first) = items.next() else {
            // SELECT without FROM: one row with no columns.
            return LogicalPlan::values(vec![vec![]], QfSchema::new(vec![])?);
        };
        let mut plan = self.plan_table_with_joins(first)?;
        for item in items {
            let right = self.plan_table_with_joins(item)?;
            plan = LogicalPlan::join(plan, right, JoinType::Inner, None)?;
        }
        Ok(plan)
    }

    /// `VALUES (...), (...)`: columns are named column1, column2, ... and get the common
    /// type of their values.
    pub(crate) fn values_to_plan(&self, values: Values) -> Result<LogicalPlan> {
        let empty = QfSchema::new(vec![])?;
        let rows = values
            .rows
            .into_iter()
            .map(|row| {
                row.content
                    .into_iter()
                    .map(|e| self.sql_to_expr(e, &empty))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let width = rows.first().map_or(0, Vec::len);
        let mut fields = Vec::with_capacity(width);
        for i in 0..width {
            let mut t = DataType::Null;
            for row in &rows {
                let et = row
                    .get(i)
                    .ok_or_else(|| plan_err("all VALUES rows must have the same length"))?
                    .data_type(&empty)?;
                t = common_type(&t, &et).ok_or_else(|| {
                    plan_err(format!("VALUES column {} mixes {t} and {et}", i + 1))
                })?;
            }
            fields.push(QfField::new(
                None,
                Field::new(format!("column{}", i + 1), t, true),
            ));
        }
        LogicalPlan::values(rows, QfSchema::new(fields)?)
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
                if let Some(cte) = self.lookup_cte(&table) {
                    let (qualifier, cte) = match alias {
                        Some(a) => (normalize_ident(&a.name), apply_column_aliases(cte, &a)?),
                        None => (table, cte),
                    };
                    return LogicalPlan::subquery_alias(cte, &qualifier);
                }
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
                    Some(a) => {
                        let plan = apply_column_aliases(plan, &a)?;
                        LogicalPlan::subquery_alias(plan, &normalize_ident(&a.name))
                    }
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
            SqlExpr::BinaryOp {
                left,
                op: BinaryOperator::StringConcat,
                right,
            } => self.scalar_function(
                ScalarFunc::Concat,
                vec![
                    self.sql_to_expr(*left, schema)?,
                    self.sql_to_expr(*right, schema)?,
                ],
                schema,
            ),
            SqlExpr::BinaryOp { left, op, right } => Ok(Expr::BinaryExpr {
                left: Box::new(self.sql_to_expr(*left, schema)?),
                op: map_binary_op(&op)?,
                right: Box::new(self.sql_to_expr(*right, schema)?),
            }),
            SqlExpr::Interval(interval) => Ok(Expr::Literal(interval_to_scalar(interval)?)),
            SqlExpr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => {
                let operand = operand.map(|o| self.sql_to_expr(*o, schema)).transpose()?;
                let mut when_then = Vec::new();
                for c in conditions {
                    let mut when = self.sql_to_expr(c.condition, schema)?;
                    if let Some(o) = &operand {
                        when = Expr::BinaryExpr {
                            left: Box::new(o.clone()),
                            op: Operator::Eq,
                            right: Box::new(when),
                        };
                    }
                    when_then.push((when, self.sql_to_expr(c.result, schema)?));
                }
                let else_expr = else_result
                    .map(|e| self.sql_to_expr(*e, schema).map(Box::new))
                    .transpose()?;
                let e = Expr::Case {
                    when_then,
                    else_expr,
                };
                e.data_type(schema)?;
                Ok(e)
            }
            SqlExpr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => {
                let mut args = vec![self.sql_to_expr(*expr, schema)?];
                args.push(match substring_from {
                    Some(f) => self.sql_to_expr(*f, schema)?,
                    None => Expr::Literal(ScalarValue::Int64(1)),
                });
                if let Some(f) = substring_for {
                    args.push(self.sql_to_expr(*f, schema)?);
                }
                self.scalar_function(ScalarFunc::Substring, args, schema)
            }
            SqlExpr::Extract { field, expr, .. } => {
                let field = match field {
                    DateTimeField::Year | DateTimeField::Years => DateField::Year,
                    DateTimeField::Month | DateTimeField::Months => DateField::Month,
                    DateTimeField::Day | DateTimeField::Days => DateField::Day,
                    other => return Err(not_impl(format!("EXTRACT({other})"))),
                };
                let arg = self.sql_to_expr(*expr, schema)?;
                self.scalar_function(ScalarFunc::DatePart(field), vec![arg], schema)
            }
            SqlExpr::Trim {
                trim_where,
                trim_what,
                expr,
                trim_characters,
            } => {
                if trim_what.is_some() || trim_characters.is_some() {
                    return Err(not_impl("TRIM with explicit characters"));
                }
                let func = match trim_where {
                    None | Some(TrimWhereField::Both) => ScalarFunc::Trim,
                    Some(TrimWhereField::Leading) => ScalarFunc::Ltrim,
                    Some(TrimWhereField::Trailing) => ScalarFunc::Rtrim,
                };
                let arg = self.sql_to_expr(*expr, schema)?;
                self.scalar_function(func, vec![arg], schema)
            }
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
                if any {
                    return Err(not_impl("LIKE ANY"));
                }
                // The generic dialect binds `=` tighter than LIKE, so `s LIKE 'a%' = TRUE`
                // arrives as `s LIKE ('a%' = TRUE)` (or with the comparison inside ESCAPE).
                // Patterns and escapes are never boolean: rotate to `(s LIKE 'a%') = TRUE`,
                // as PostgreSQL and SQLite parse it.
                let is_comparison = |e: &SqlExpr| {
                    matches!(e, SqlExpr::BinaryOp { op, .. }
                        if map_binary_op(op).is_ok_and(|op| op.is_comparison()))
                };
                let (pattern, escape_char, rest) = match (*pattern, escape_char) {
                    (p, Some(e)) if is_comparison(&e) => {
                        let SqlExpr::BinaryOp { left, op, right } = *e else {
                            unreachable!()
                        };
                        (Box::new(p), Some(left), Some((op, right)))
                    }
                    (SqlExpr::BinaryOp { left, op, right }, None)
                        if map_binary_op(&op).is_ok_and(|op| op.is_comparison()) =>
                    {
                        (left, None, Some((op, right)))
                    }
                    (p, e) => (Box::new(p), e, None),
                };
                if let Some((op, right)) = rest {
                    let like = SqlExpr::Like {
                        negated,
                        any,
                        expr,
                        pattern,
                        escape_char,
                    };
                    return self.sql_to_expr(
                        SqlExpr::BinaryOp {
                            left: Box::new(like),
                            op,
                            right,
                        },
                        schema,
                    );
                }
                let mut pattern = self.sql_to_expr(*pattern, schema)?;
                if let Some(escape) = escape_char {
                    pattern = with_escape(pattern, self.sql_to_expr(*escape, schema)?)?;
                }
                Ok(Expr::Like {
                    expr: Box::new(self.sql_to_expr(*expr, schema)?),
                    negated,
                    pattern: Box::new(pattern),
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

    /// Build a scalar function call and type-check it.
    fn scalar_function(
        &self,
        func: ScalarFunc,
        args: Vec<Expr>,
        schema: &QfSchema,
    ) -> Result<Expr> {
        let e = Expr::ScalarFunction { func, args };
        e.data_type(schema)?;
        Ok(e)
    }

    fn function_to_expr(&self, f: Function, schema: &QfSchema) -> Result<Expr> {
        let name = object_name_to_string(&f.name)?;
        let Some(func) = AggregateFunc::from_name(&name) else {
            let func = ScalarFunc::from_name(&name)
                .ok_or_else(|| not_impl(format!("scalar function {name}()")))?;
            if f.over.is_some() || f.filter.is_some() {
                return Err(not_impl("window functions / FILTER"));
            }
            let FunctionArguments::List(list) = f.args else {
                return Err(plan_err(format!("{name}() requires an argument list")));
            };
            let args = list
                .args
                .into_iter()
                .map(|arg| match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => self.sql_to_expr(e, schema),
                    other => Err(not_impl(format!("function argument: {other}"))),
                })
                .collect::<Result<Vec<_>>>()?;
            return self.scalar_function(func, args, schema);
        };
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
pub(crate) fn normalize_ident(id: &Ident) -> String {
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

pub(crate) fn object_name_to_string(name: &ObjectName) -> Result<String> {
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
            } else if let Some((v, p, scale)) = parse_decimal(&s) {
                // Exact numeric literals are DECIMAL, so `0.06 + 0.01` is exactly 0.07.
                Ok(ScalarValue::Decimal128(v, p, scale))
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

/// SQL type -> Arrow type.
pub(crate) fn convert_data_type(t: &SqlDataType) -> Result<DataType> {
    Ok(match t {
        SqlDataType::Int(_)
        | SqlDataType::Integer(_)
        | SqlDataType::BigInt(_)
        | SqlDataType::Int64 => DataType::Int64,
        SqlDataType::Double(_)
        | SqlDataType::DoublePrecision
        | SqlDataType::Float(_)
        | SqlDataType::Real
        | SqlDataType::Float64 => DataType::Float64,
        SqlDataType::Decimal(info) | SqlDataType::Numeric(info) => match info {
            ExactNumberInfo::None => DataType::Decimal128(18, 3),
            ExactNumberInfo::Precision(p) => decimal_type(*p, 0)?,
            ExactNumberInfo::PrecisionAndScale(p, s) => decimal_type(*p, *s)?,
        },
        SqlDataType::Varchar(_)
        | SqlDataType::Char(_)
        | SqlDataType::Text
        | SqlDataType::String(_) => DataType::Utf8,
        SqlDataType::Boolean | SqlDataType::Bool => DataType::Boolean,
        SqlDataType::Date => DataType::Date32,
        other => return Err(not_impl(format!("data type {other}"))),
    })
}

fn decimal_type(precision: u64, scale: i64) -> Result<DataType> {
    if precision == 0 || precision > 38 || scale < 0 || scale as u64 > precision {
        return Err(plan_err(format!("invalid DECIMAL({precision}, {scale})")));
    }
    Ok(DataType::Decimal128(precision as u8, scale as i8))
}

/// Rename the output columns of a derived table or CTE: `(...) AS t(a, b)`.
fn apply_column_aliases(plan: LogicalPlan, alias: &TableAlias) -> Result<LogicalPlan> {
    if alias.columns.is_empty() {
        return Ok(plan);
    }
    let n = plan.schema().len();
    if alias.columns.len() > n {
        return Err(plan_err(format!(
            "{} has {n} columns but {} column aliases were given",
            alias.name,
            alias.columns.len()
        )));
    }
    let exprs = plan
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let e = Expr::Column(f.column());
            match alias.columns.get(i) {
                Some(c) => e.alias(&normalize_ident(&c.name)),
                None => e,
            }
        })
        .collect();
    LogicalPlan::projection(plan, exprs)
}

/// `INTERVAL '3' MONTH`, `INTERVAL '90 days'`, `INTERVAL '1 year 2 months'`.
fn interval_to_scalar(interval: Interval) -> Result<ScalarValue> {
    let text = match *interval.value {
        SqlExpr::Value(v) => match v.value {
            Value::SingleQuotedString(s) | Value::Number(s, _) => s,
            other => return Err(plan_err(format!("invalid interval value {other}"))),
        },
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => match *expr {
            SqlExpr::Value(v) => match v.value {
                Value::Number(s, _) => format!("-{s}"),
                other => return Err(plan_err(format!("invalid interval value {other}"))),
            },
            other => return Err(plan_err(format!("invalid interval value {other}"))),
        },
        other => return Err(not_impl(format!("interval value {other}"))),
    };
    if interval.last_field.is_some() {
        return Err(not_impl("interval ranges such as YEAR TO MONTH"));
    }
    let mut total = IntervalMonthDayNano::new(0, 0, 0);
    let mut add = |amount: &str, unit: &str| -> Result<()> {
        let n: i64 = amount
            .trim()
            .parse()
            .map_err(|_| plan_err(format!("invalid interval amount '{amount}'")))?;
        let too_big = || plan_err(format!("interval '{text}' is out of range"));
        let to_i32 = |v: i64| i32::try_from(v).map_err(|_| too_big());
        match unit.trim_end_matches('s') {
            "year" => total.months += to_i32(n * 12)?,
            "month" => total.months += to_i32(n)?,
            "week" => total.days += to_i32(n * 7)?,
            "day" => total.days += to_i32(n)?,
            "hour" => total.nanoseconds += n * 3_600_000_000_000,
            "minute" => total.nanoseconds += n * 60_000_000_000,
            "second" => total.nanoseconds += n * 1_000_000_000,
            other => return Err(not_impl(format!("interval unit {other}"))),
        }
        Ok(())
    };
    match interval.leading_field {
        Some(field) => {
            let unit = field.to_string().to_lowercase();
            add(&text, &unit)?;
        }
        None => {
            let words: Vec<&str> = text.split_whitespace().collect();
            if words.is_empty() || !words.len().is_multiple_of(2) {
                return Err(plan_err(format!("invalid interval '{text}'")));
            }
            for pair in words.chunks(2) {
                add(pair[0], &pair[1].to_lowercase())?;
            }
        }
    }
    Ok(ScalarValue::Interval(total))
}

fn not_impl(msg: impl Into<String>) -> QfError {
    QfError::NotImplemented(msg.into())
}

fn plan_err(msg: impl Into<String>) -> QfError {
    QfError::Plan(msg.into())
}

/// Rewrite a LIKE pattern written with `ESCAPE 'c'` to the backslash escapes the LIKE
/// kernel understands. `ESCAPE ''` turns escaping off.
fn with_escape(pattern: Expr, escape: Expr) -> Result<Expr> {
    let escape = match escape {
        Expr::Literal(ScalarValue::Utf8(e)) if e.chars().count() <= 1 => e.chars().next(),
        _ => return Err(QfError::Plan("ESCAPE must be a single character".into())),
    };
    if escape == Some('\\') {
        return Ok(pattern);
    }
    let Expr::Literal(ScalarValue::Utf8(p)) = pattern else {
        return Err(not_impl("ESCAPE with a non-constant pattern"));
    };
    let mut out = String::with_capacity(p.len());
    let mut chars = p.chars();
    while let Some(c) = chars.next() {
        if Some(c) == escape {
            match chars.next() {
                Some(next) => {
                    out.push('\\');
                    out.push(next);
                }
                None => {
                    return Err(QfError::Plan(
                        "LIKE pattern ends with the escape character".into(),
                    ))
                }
            }
        } else if c == '\\' {
            out.push_str("\\\\");
        } else {
            out.push(c);
        }
    }
    Ok(Expr::Literal(ScalarValue::Utf8(out)))
}
