//! Subquery decorrelation: rewrite subqueries in WHERE/HAVING into joins.
//!
//! - `EXISTS (... WHERE inner = outer ...)`   -> LeftSemi join on the correlated predicates
//! - `NOT EXISTS (...)`                       -> LeftAnti join
//! - `x IN (SELECT y ...)`                    -> LeftSemi join on `x = y`
//! - `x NOT IN (SELECT y ...)`                -> (null-aware) LeftAnti join on `x = y`
//! - `x > (SELECT agg(...) WHERE k = outer)`  -> Left join with the aggregate grouped by `k`
//! - uncorrelated scalar subqueries           -> Left join (no condition) with a 1-row input
//!
//! A correlated subquery executed naively runs once per outer row (O(N*M)); after the
//! rewrite it is a single hash join.

use std::cell::Cell;
use std::sync::Arc;

use super::{OptimizerContext, OptimizerRule};
use crate::error::{QfError, Result};
use crate::expr::{binary, conjunction, split_conjunction, AggregateFunc, Column, Expr, Operator};
use crate::logical_plan::{JoinType, LogicalPlan};
use crate::schema::QfSchema;

#[derive(Debug)]
pub struct DecorrelateSubqueries;

impl OptimizerRule for DecorrelateSubqueries {
    fn name(&self) -> &'static str {
        "decorrelate_subqueries"
    }

    fn rewrite(&self, plan: &LogicalPlan, _ctx: &OptimizerContext<'_>) -> Result<LogicalPlan> {
        let counter = Cell::new(0);
        decorrelate_plan(plan, &counter)
    }
}

fn not_impl(msg: &str) -> QfError {
    QfError::NotImplemented(msg.to_string())
}

fn next_alias(counter: &Cell<usize>) -> String {
    counter.set(counter.get() + 1);
    format!("__sq_{}", counter.get())
}

fn decorrelate_plan(plan: &LogicalPlan, counter: &Cell<usize>) -> Result<LogicalPlan> {
    plan.transform_up(&mut |node| match &node {
        LogicalPlan::Filter { input, predicate } if predicate.contains_subquery() => {
            rewrite_filter(input, predicate, counter)
        }
        LogicalPlan::Projection { input, exprs, .. }
            if exprs.iter().any(Expr::contains_subquery) =>
        {
            rewrite_projection(input, exprs, counter)
        }
        _ => Ok(node),
    })
}

/// Scalar subqueries in a SELECT list become left joins below the projection; the
/// projected column keeps the name it had before the rewrite.
fn rewrite_projection(
    input: &LogicalPlan,
    exprs: &[Expr],
    counter: &Cell<usize>,
) -> Result<LogicalPlan> {
    let mut plan = input.clone();
    let mut out = Vec::with_capacity(exprs.len());
    for e in exprs {
        if !e.contains_subquery() {
            out.push(e.clone());
            continue;
        }
        let name = e.output_name();
        let (p, rewritten) = rewrite_scalar_subqueries(plan, e.unalias(), counter)?;
        plan = p;
        out.push(rewritten.alias(&name));
    }
    LogicalPlan::projection(plan, out)
}

/// Turn the subquery conjuncts of a filter into joins below the remaining filter.
fn rewrite_filter(
    input: &LogicalPlan,
    predicate: &Expr,
    counter: &Cell<usize>,
) -> Result<LogicalPlan> {
    let mut plan = input.clone();
    let mut keep = Vec::new();
    for conjunct in split_conjunction(predicate) {
        match conjunct {
            Expr::Exists { subquery, negated } => {
                plan = exists_join(plan, subquery, *negated, counter)?;
            }
            Expr::Not(inner) if matches!(inner.as_ref(), Expr::Exists { .. }) => {
                if let Expr::Exists { subquery, negated } = inner.as_ref() {
                    plan = exists_join(plan, subquery, !*negated, counter)?;
                }
            }
            Expr::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                plan = in_join(plan, expr, subquery, *negated, counter)?;
            }
            other if other.contains_subquery() => {
                let (p, e) = rewrite_scalar_subqueries(plan, other, counter)?;
                plan = p;
                keep.push(e);
            }
            other => keep.push(other.clone()),
        }
    }
    match conjunction(keep) {
        Some(p) => LogicalPlan::filter(plan, p),
        None => Ok(plan),
    }
}

/// Remove correlated conjuncts from the Filter nodes at the top of `plan`.
/// Returns the remaining plan and the removed predicates (still containing outer refs).
fn pull_correlated(plan: &LogicalPlan) -> Result<(LogicalPlan, Vec<Expr>)> {
    match plan {
        LogicalPlan::Filter { input, predicate } => {
            let (inner, mut correlated) = pull_correlated(input)?;
            let mut keep = Vec::new();
            for c in split_conjunction(predicate) {
                if c.contains_outer_column() {
                    correlated.push(c.clone());
                } else {
                    keep.push(c.clone());
                }
            }
            let plan = match conjunction(keep) {
                Some(p) => LogicalPlan::filter(inner, p)?,
                None => inner,
            };
            Ok((plan, correlated))
        }
        other => Ok((other.clone(), vec![])),
    }
}

/// Rewrite an expression from inside the subquery into a join condition: columns of the
/// subquery get the alias as qualifier, outer references become ordinary columns.
fn to_join_condition(expr: &Expr, inner: &QfSchema, alias: &str) -> Expr {
    expr.transform_down(&mut |e| match e {
        Expr::Column(c) => inner
            .index_of_column(c)
            .ok()
            .map(|i| Expr::Column(Column::new(Some(alias), inner.field(i).name()))),
        Expr::OuterColumn { column, .. } => Some(Expr::Column(column.clone())),
        _ => None,
    })
}

fn ensure_uncorrelated(body: &LogicalPlan) -> Result<()> {
    if body.has_outer_references() {
        Err(not_impl(
            "correlated reference outside the subquery's WHERE clause",
        ))
    } else {
        Ok(())
    }
}

/// `[NOT] EXISTS (subquery)` -> LeftSemi / LeftAnti join.
fn exists_join(
    outer: LogicalPlan,
    subquery: &Arc<LogicalPlan>,
    negated: bool,
    counter: &Cell<usize>,
) -> Result<LogicalPlan> {
    let sub = decorrelate_plan(subquery, counter)?;
    // EXISTS ignores the select list
    let mut body = &sub;
    while let LogicalPlan::Projection { input, .. } = body {
        body = input;
    }
    let (body, correlated) = pull_correlated(body)?;
    ensure_uncorrelated(&body)?;
    if correlated.is_empty() {
        return Err(not_impl("uncorrelated EXISTS"));
    }
    let alias = next_alias(counter);
    let on = conjunction(
        correlated
            .iter()
            .map(|c| to_join_condition(c, body.schema(), &alias)),
    );
    let right = LogicalPlan::subquery_alias(body, &alias)?;
    let join_type = if negated {
        JoinType::LeftAnti
    } else {
        JoinType::LeftSemi
    };
    LogicalPlan::join(outer, right, join_type, on)
}

/// `expr [NOT] IN (subquery)` -> LeftSemi / LeftAnti join on `expr = value`.
fn in_join(
    outer: LogicalPlan,
    expr: &Expr,
    subquery: &Arc<LogicalPlan>,
    negated: bool,
    counter: &Cell<usize>,
) -> Result<LogicalPlan> {
    let sub = decorrelate_plan(subquery, counter)?;
    let (body, value, correlated) = if sub.has_outer_references() {
        match &sub {
            LogicalPlan::Projection { input, exprs, .. } if exprs.len() == 1 => {
                let (body, correlated) = pull_correlated(input)?;
                (body, exprs[0].unalias().clone(), correlated)
            }
            _ => return Err(not_impl("correlated IN subquery of this shape")),
        }
    } else {
        let value = Expr::Column(sub.schema().field(0).column());
        (sub, value, vec![])
    };
    ensure_uncorrelated(&body)?;
    let alias = next_alias(counter);
    let value = to_join_condition(&value, body.schema(), &alias);
    let mut conditions = vec![binary(expr.clone(), Operator::Eq, value.clone())];
    conditions.extend(
        correlated
            .iter()
            .map(|c| to_join_condition(c, body.schema(), &alias)),
    );
    let right = LogicalPlan::subquery_alias(body, &alias)?;
    let join_type = if !negated {
        JoinType::LeftSemi
    } else {
        let nullable = expr.nullable(outer.schema())? || value.nullable(right.schema())?;
        match (nullable, correlated.is_empty()) {
            (false, _) => JoinType::LeftAnti,
            (true, true) => JoinType::NullAwareLeftAnti,
            (true, false) => return Err(not_impl("correlated NOT IN over nullable columns")),
        }
    };
    LogicalPlan::join(outer, right, join_type, conjunction(conditions))
}

/// Replace every scalar subquery in `expr` with a column of a new Left join.
fn rewrite_scalar_subqueries(
    mut plan: LogicalPlan,
    expr: &Expr,
    counter: &Cell<usize>,
) -> Result<(LogicalPlan, Expr)> {
    let mut subqueries: Vec<Arc<LogicalPlan>> = Vec::new();
    expr.apply(&mut |e| {
        if let Expr::ScalarSubquery(s) = e {
            subqueries.push(s.clone());
        }
        true
    });
    let mut replacements: Vec<(Arc<LogicalPlan>, Expr)> = Vec::new();
    for sub in subqueries {
        let decorrelated = decorrelate_plan(&sub, counter)?;
        let alias = next_alias(counter);
        let (right, on, value) = if decorrelated.has_outer_references() {
            correlated_scalar(&decorrelated, &alias)?
        } else {
            let right = LogicalPlan::subquery_alias(decorrelated, &alias)?;
            let value = Expr::Column(Column::new(Some(&alias), right.schema().field(0).name()));
            (right, None, value)
        };
        plan = LogicalPlan::join(plan, right, JoinType::Left, on)?;
        replacements.push((sub, value));
    }
    let rewritten = expr.transform_down(&mut |e| match e {
        Expr::ScalarSubquery(s) => replacements
            .iter()
            .find(|(p, _)| Arc::ptr_eq(p, s))
            .map(|(_, v)| v.clone()),
        _ => None,
    });
    if rewritten.contains_subquery() {
        return Err(not_impl("EXISTS / IN subquery inside OR or NOT"));
    }
    Ok((plan, rewritten))
}

/// `Projection([f(agg)]) <- Aggregate(no group) <- Filter(k = outer AND ...)` becomes
/// `Projection([k AS __key0, f(agg) AS __value]) <- Aggregate(group by k)`, joined on
/// `outer = __key0`.
fn correlated_scalar(sub: &LogicalPlan, alias: &str) -> Result<(LogicalPlan, Option<Expr>, Expr)> {
    let shape_err =
        || not_impl("correlated scalar subquery must be SELECT <aggregate> FROM ... WHERE ...");
    let LogicalPlan::Projection { input, exprs, .. } = sub else {
        return Err(shape_err());
    };
    if exprs.len() != 1 {
        return Err(shape_err());
    }
    let LogicalPlan::Aggregate {
        input: agg_input,
        group_expr,
        aggr_expr,
        ..
    } = input.as_ref()
    else {
        return Err(shape_err());
    };
    if !group_expr.is_empty() {
        return Err(shape_err());
    }
    if aggr_expr.iter().any(|a| {
        matches!(
            a,
            Expr::AggregateFunction {
                func: AggregateFunc::Count,
                ..
            }
        )
    }) {
        // COUNT over no rows is 0, but a missing join match would give NULL ("count bug")
        return Err(not_impl("COUNT in a correlated scalar subquery"));
    }
    let (body, correlated) = pull_correlated(agg_input)?;
    ensure_uncorrelated(&body)?;

    let mut inner_keys = Vec::new();
    let mut outer_cols = Vec::new();
    for c in &correlated {
        let Expr::BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        } = c
        else {
            return Err(not_impl("non-equality correlation in a scalar subquery"));
        };
        match (left.as_ref(), right.as_ref()) {
            (Expr::OuterColumn { column, .. }, inner)
            | (inner, Expr::OuterColumn { column, .. })
                if !inner.contains_outer_column() =>
            {
                outer_cols.push(column.clone());
                inner_keys.push(inner.clone());
            }
            _ => return Err(not_impl("non-equality correlation in a scalar subquery")),
        }
    }

    let agg = LogicalPlan::aggregate(body, inner_keys.clone(), aggr_expr.clone())?;
    let mut proj_exprs: Vec<Expr> = (0..inner_keys.len())
        .map(|i| Expr::Column(agg.schema().field(i).column()).alias(&format!("__key{i}")))
        .collect();
    proj_exprs.push(exprs[0].unalias().clone().alias("__value"));
    let proj = LogicalPlan::projection(agg, proj_exprs)?;
    let right = LogicalPlan::subquery_alias(proj, alias)?;
    let on = conjunction(outer_cols.into_iter().enumerate().map(|(i, o)| {
        binary(
            Expr::Column(o),
            Operator::Eq,
            Expr::Column(Column::new(Some(alias), &format!("__key{i}"))),
        )
    }));
    let value = Expr::Column(Column::new(Some(alias), "__value"));
    Ok((right, on, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::test_util::{assert_rule, plan};

    #[test]
    fn exists_becomes_semi_join() {
        assert_rule(
            &DecorrelateSubqueries,
            "SELECT o_orderkey FROM orders WHERE o_orderstatus = 'F' AND EXISTS \
             (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_quantity > 10)",
            "
Projection: orders.o_orderkey
  Filter: orders.o_orderstatus = 'F'
    Join: type=LeftSemi, on=__sq_1.l_orderkey = orders.o_orderkey
      TableScan: orders
      SubqueryAlias: __sq_1
        Filter: lineitem.l_quantity > 10
          TableScan: lineitem",
        );
    }

    #[test]
    fn not_exists_becomes_anti_join() {
        assert_rule(
            &DecorrelateSubqueries,
            "SELECT c_custkey FROM customer WHERE NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey)",
            "
Projection: customer.c_custkey
  Join: type=LeftAnti, on=__sq_1.o_custkey = customer.c_custkey
    TableScan: customer
    SubqueryAlias: __sq_1
      TableScan: orders",
        );
    }

    #[test]
    fn in_and_not_in() {
        assert_rule(
            &DecorrelateSubqueries,
            "SELECT o_orderkey FROM orders WHERE o_custkey IN (SELECT c_custkey FROM customer WHERE c_acctbal > 0)",
            "
Projection: orders.o_orderkey
  Join: type=LeftSemi, on=orders.o_custkey = __sq_1.c_custkey
    TableScan: orders
    SubqueryAlias: __sq_1
      Projection: customer.c_custkey
        Filter: customer.c_acctbal > 0
          TableScan: customer",
        );
        // both sides non-nullable -> plain anti join (no NULL special case needed)
        let p = DecorrelateSubqueries
            .rewrite(
                &plan("SELECT o_orderkey FROM orders WHERE o_custkey NOT IN (SELECT c_custkey FROM customer)"),
                &OptimizerContext::default(),
            )
            .unwrap();
        assert!(p.to_string().contains("type=LeftAnti, on="), "{p}");
    }

    #[test]
    fn correlated_scalar_subquery_becomes_grouped_left_join() {
        assert_rule(
            &DecorrelateSubqueries,
            "SELECT l_orderkey FROM lineitem, orders WHERE l_orderkey = o_orderkey \
             AND l_quantity > (SELECT AVG(l2.l_quantity) FROM lineitem l2 WHERE l2.l_orderkey = o_orderkey)",
            "
Projection: lineitem.l_orderkey
  Filter: (lineitem.l_orderkey = orders.o_orderkey) AND (lineitem.l_quantity > __sq_1.__value)
    Join: type=Left, on=orders.o_orderkey = __sq_1.__key0
      Join: type=Inner, on=<cross>
        TableScan: lineitem
        TableScan: orders
      SubqueryAlias: __sq_1
        Projection: l2.l_orderkey AS __key0, avg(l2.l_quantity) AS __value
          Aggregate: groupBy=[l2.l_orderkey], aggr=[avg(l2.l_quantity)]
            TableScan: lineitem AS l2",
        );
    }

    #[test]
    fn uncorrelated_scalar_subquery_in_having() {
        assert_rule(
            &DecorrelateSubqueries,
            "SELECT o_custkey, SUM(o_totalprice) AS s FROM orders GROUP BY o_custkey \
             HAVING SUM(o_totalprice) > (SELECT AVG(o_totalprice) FROM orders)",
            "
Projection: orders.o_custkey, sum(orders.o_totalprice) AS s
  Filter: sum(orders.o_totalprice) > __sq_1.avg(orders.o_totalprice)
    Join: type=Left, on=<cross>
      Aggregate: groupBy=[orders.o_custkey], aggr=[sum(orders.o_totalprice)]
        TableScan: orders
      SubqueryAlias: __sq_1
        Projection: avg(orders.o_totalprice)
          Aggregate: groupBy=[], aggr=[avg(orders.o_totalprice)]
            TableScan: orders",
        );
    }

    #[test]
    fn count_bug_is_rejected() {
        let p = plan(
            "SELECT c_custkey FROM customer WHERE 0 = (SELECT COUNT(*) FROM orders WHERE o_custkey = c_custkey)",
        );
        let err = DecorrelateSubqueries
            .rewrite(&p, &OptimizerContext::default())
            .unwrap_err();
        assert!(err.to_string().contains("COUNT"), "{err}");
    }
}
