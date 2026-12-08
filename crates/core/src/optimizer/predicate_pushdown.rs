//! Predicate pushdown: move filters as close to the scans as possible, so that
//! fewer rows flow through the rest of the plan.
//!
//! - Through Projection / SubqueryAlias / Sort: rewrite column references and keep going.
//! - Through Aggregate: only predicates on group-by columns.
//! - Into Join: single-side predicates go to that side; predicates on both sides become
//!   join conditions (this is how `FROM a, b WHERE a.x = b.y` turns into a hash join).
//! - Outer joins: a NULL-rejecting predicate on the NULL-padded side turns the outer join
//!   into an inner join (outer join simplification).
//! - Into TableScan: recorded as scan filters (used for Parquet pruning later).

use super::{OptimizerContext, OptimizerRule};
use crate::error::Result;
use crate::expr::{conjunction, refers_only_to, split_conjunction, Expr};
use crate::logical_plan::{JoinType, LogicalPlan};
use crate::schema::QfSchema;

#[derive(Debug)]
pub struct PredicatePushdown;

impl OptimizerRule for PredicatePushdown {
    fn name(&self) -> &'static str {
        "predicate_pushdown"
    }

    fn rewrite(&self, plan: &LogicalPlan, _ctx: &OptimizerContext<'_>) -> Result<LogicalPlan> {
        push_down(plan, vec![])
    }
}

fn wrap(plan: LogicalPlan, preds: Vec<Expr>) -> Result<LogicalPlan> {
    match conjunction(preds) {
        Some(p) => LogicalPlan::filter(plan, p),
        None => Ok(plan),
    }
}

fn movable(p: &Expr) -> bool {
    !p.contains_subquery() && !p.contains_outer_column()
}

/// Replace each column of `p` (resolved in `schema`) by `map(index)`. `None` if any column
/// cannot be mapped, meaning the predicate cannot move below this node.
fn substitute(p: &Expr, schema: &QfSchema, map: &dyn Fn(usize) -> Option<Expr>) -> Option<Expr> {
    let mut ok = true;
    let out = p.transform_down(&mut |e| match e {
        Expr::Column(c) => {
            let replacement = schema.index_of_column(c).ok().and_then(map);
            if replacement.is_none() {
                ok = false;
            }
            replacement
        }
        _ => None,
    });
    ok.then_some(out)
}

/// Push `preds` (conjuncts that must hold on `plan`'s output) into `plan`.
fn push_down(plan: &LogicalPlan, preds: Vec<Expr>) -> Result<LogicalPlan> {
    match plan {
        LogicalPlan::Filter { input, predicate } => {
            let mut all = preds;
            all.extend(split_conjunction(predicate).into_iter().cloned());
            push_down(input, all)
        }
        LogicalPlan::Projection {
            input,
            exprs,
            schema,
        } => {
            let (mut down, mut keep) = (vec![], vec![]);
            for p in preds {
                let mapped = movable(&p)
                    .then(|| substitute(&p, schema, &|i| Some(exprs[i].unalias().clone())))
                    .flatten();
                match mapped {
                    Some(m) if !m.contains_subquery() => down.push(m),
                    _ => keep.push(p),
                }
            }
            let child = push_down(input, down)?;
            wrap(LogicalPlan::projection(child, exprs.clone())?, keep)
        }
        LogicalPlan::SubqueryAlias {
            input,
            alias,
            schema,
        } => {
            let in_schema = input.schema();
            let (mut down, mut keep) = (vec![], vec![]);
            for p in preds {
                let mapped = movable(&p)
                    .then(|| {
                        substitute(&p, schema, &|i| {
                            Some(Expr::Column(in_schema.field(i).column()))
                        })
                    })
                    .flatten();
                match mapped {
                    Some(m) => down.push(m),
                    None => keep.push(p),
                }
            }
            let child = push_down(input, down)?;
            wrap(LogicalPlan::subquery_alias(child, alias)?, keep)
        }
        LogicalPlan::Aggregate {
            input,
            group_expr,
            aggr_expr,
            schema,
        } => {
            let (mut down, mut keep) = (vec![], vec![]);
            for p in preds {
                let n = group_expr.len();
                let mapped = movable(&p)
                    .then(|| substitute(&p, schema, &|i| (i < n).then(|| group_expr[i].clone())))
                    .flatten();
                match mapped {
                    Some(m) => down.push(m),
                    None => keep.push(p),
                }
            }
            let child = push_down(input, down)?;
            let agg = LogicalPlan::aggregate(child, group_expr.clone(), aggr_expr.clone())?;
            wrap(agg, keep)
        }
        LogicalPlan::Sort { input, exprs } => {
            let child = push_down(input, preds)?;
            LogicalPlan::sort(child, exprs.clone())
        }
        LogicalPlan::Limit { input, skip, fetch } => {
            // filtering before a LIMIT would change which rows are kept
            let child = push_down(input, vec![])?;
            wrap(LogicalPlan::limit(child, *skip, *fetch), preds)
        }
        LogicalPlan::Join {
            left,
            right,
            join_type,
            on,
            ..
        } => push_into_join(left, right, *join_type, on.as_ref(), preds),
        LogicalPlan::Values { .. } => wrap(plan.clone(), preds),
        LogicalPlan::TableScan {
            table_name,
            alias,
            source_schema,
            projection,
            filters,
            schema,
        } => {
            let (mut to_scan, mut keep) = (filters.clone(), vec![]);
            for p in preds {
                if movable(&p)
                    && p.columns()
                        .iter()
                        .all(|c| schema.index_of_column(c).is_ok())
                {
                    if !to_scan.contains(&p) {
                        to_scan.push(p);
                    }
                } else {
                    keep.push(p);
                }
            }
            let scan = LogicalPlan::scan_with(
                table_name,
                alias.as_deref(),
                source_schema.clone(),
                projection.clone(),
                to_scan,
            )?;
            wrap(scan, keep)
        }
    }
}

/// Can `expr` be non-NULL when every column of `schema` is NULL? `true` means "always NULL".
fn null_if_side_null(expr: &Expr, schema: &QfSchema) -> bool {
    match expr {
        Expr::Column(c) => schema.index_of_column(c).is_ok(),
        Expr::BinaryExpr { op, left, right } if !op.is_logical() => {
            null_if_side_null(left, schema) || null_if_side_null(right, schema)
        }
        Expr::Negative(e) | Expr::Cast { expr: e, .. } | Expr::Alias(e, _) => {
            null_if_side_null(e, schema)
        }
        _ => false,
    }
}

/// A predicate is NULL-rejecting for a side if it can never be true when that side's
/// columns are all NULL (as in the padding rows of an outer join).
fn null_rejecting(p: &Expr, schema: &QfSchema) -> bool {
    use crate::expr::Operator;
    match p {
        Expr::BinaryExpr {
            left,
            op: Operator::And,
            right,
        } => null_rejecting(left, schema) || null_rejecting(right, schema),
        Expr::BinaryExpr {
            left,
            op: Operator::Or,
            right,
        } => null_rejecting(left, schema) && null_rejecting(right, schema),
        Expr::BinaryExpr { op, .. } if op.is_comparison() => null_if_side_null(p, schema),
        Expr::Not(inner) => match inner.as_ref() {
            Expr::BinaryExpr { op, .. } if op.is_comparison() => null_if_side_null(inner, schema),
            _ => false,
        },
        Expr::IsNotNull(e) => null_if_side_null(e, schema),
        Expr::Like { expr, .. } | Expr::Between { expr, .. } | Expr::InList { expr, .. } => {
            null_if_side_null(expr, schema)
        }
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Left,
    Right,
    Both,
}

fn side_of(p: &Expr, l: &QfSchema, r: &QfSchema) -> Side {
    if !movable(p) {
        Side::Both
    } else if refers_only_to(p, l) {
        Side::Left
    } else if refers_only_to(p, r) {
        Side::Right
    } else {
        Side::Both
    }
}

fn push_into_join(
    left: &LogicalPlan,
    right: &LogicalPlan,
    join_type: JoinType,
    on: Option<&Expr>,
    preds: Vec<Expr>,
) -> Result<LogicalPlan> {
    let (ls, rs) = (left.schema(), right.schema());

    // Outer join simplification.
    let rejects = |s: &QfSchema| preds.iter().any(|p| null_rejecting(p, s));
    let join_type = match join_type {
        JoinType::Left if rejects(rs) => JoinType::Inner,
        JoinType::Right if rejects(ls) => JoinType::Inner,
        JoinType::Full => match (rejects(ls), rejects(rs)) {
            (true, true) => JoinType::Inner,
            (true, false) => JoinType::Left,
            (false, true) => JoinType::Right,
            (false, false) => JoinType::Full,
        },
        other => other,
    };

    let on_preds: Vec<Expr> = on
        .map(|e| split_conjunction(e).into_iter().cloned().collect())
        .unwrap_or_default();
    let (mut lp, mut rp, mut join_on, mut above) = (vec![], vec![], vec![], vec![]);
    match join_type {
        JoinType::Inner => {
            for p in preds.into_iter().chain(on_preds) {
                match side_of(&p, ls, rs) {
                    Side::Left => lp.push(p),
                    Side::Right => rp.push(p),
                    Side::Both if movable(&p) => join_on.push(p),
                    Side::Both => above.push(p),
                }
            }
        }
        JoinType::Left | JoinType::Right => {
            let preserved_is_left = join_type == JoinType::Left;
            for p in preds {
                match (side_of(&p, ls, rs), preserved_is_left) {
                    (Side::Left, true) => lp.push(p),
                    (Side::Right, false) => rp.push(p),
                    _ => above.push(p),
                }
            }
            // ON conditions may filter the NULL-padded side before the join
            for p in on_preds {
                match (side_of(&p, ls, rs), preserved_is_left) {
                    (Side::Right, true) => rp.push(p),
                    (Side::Left, false) => lp.push(p),
                    _ => join_on.push(p),
                }
            }
        }
        JoinType::Full => {
            above = preds;
            join_on = on_preds;
        }
        JoinType::LeftSemi | JoinType::LeftAnti | JoinType::NullAwareLeftAnti => {
            // the output is the left side, so WHERE predicates only mention left columns
            for p in preds {
                if movable(&p) {
                    lp.push(p);
                } else {
                    above.push(p);
                }
            }
            for p in on_preds {
                match side_of(&p, ls, rs) {
                    Side::Right => rp.push(p),
                    // a left-only condition decides "no match" for semi joins (= filter),
                    // but for anti joins it would keep the row, so it must stay
                    Side::Left if join_type == JoinType::LeftSemi => lp.push(p),
                    _ => join_on.push(p),
                }
            }
        }
    }
    let new_left = push_down(left, lp)?;
    let new_right = push_down(right, rp)?;
    let join = LogicalPlan::join(new_left, new_right, join_type, conjunction(join_on))?;
    wrap(join, above)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::test_util::assert_rule;

    #[test]
    fn filter_moves_into_scan() {
        assert_rule(
            &PredicatePushdown,
            "SELECT o_orderkey FROM orders WHERE o_totalprice > 100",
            "
Projection: orders.o_orderkey
  TableScan: orders filters=[orders.o_totalprice > 100]",
        );
    }

    #[test]
    fn where_clause_becomes_join_condition() {
        assert_rule(
            &PredicatePushdown,
            "SELECT c_name, o_orderkey FROM customer, orders \
             WHERE c_custkey = o_custkey AND c_mktsegment = 'BUILDING' AND o_totalprice > 1000",
            "
Projection: customer.c_name, orders.o_orderkey
  Join: type=Inner, on=customer.c_custkey = orders.o_custkey
    TableScan: customer filters=[customer.c_mktsegment = 'BUILDING']
    TableScan: orders filters=[orders.o_totalprice > 1000]",
        );
    }

    #[test]
    fn pushes_through_projection_alias_and_aggregate() {
        assert_rule(
            &PredicatePushdown,
            "SELECT t.k, t.total FROM (SELECT o_custkey AS k, SUM(o_totalprice) AS total \
             FROM orders GROUP BY o_custkey) AS t WHERE t.k < 10 AND t.total > 5",
            "
Projection: t.k, t.total
  SubqueryAlias: t
    Projection: orders.o_custkey AS k, sum(orders.o_totalprice) AS total
      Filter: sum(orders.o_totalprice) > 5
        Aggregate: groupBy=[orders.o_custkey], aggr=[sum(orders.o_totalprice)]
          TableScan: orders filters=[orders.o_custkey < 10]",
        );
    }

    #[test]
    fn stops_at_limit() {
        assert_rule(
            &PredicatePushdown,
            "SELECT t.o_orderkey FROM (SELECT o_orderkey FROM orders LIMIT 5) AS t WHERE t.o_orderkey > 2",
            "
Projection: t.o_orderkey
  SubqueryAlias: t
    Filter: orders.o_orderkey > 2
      Limit: skip=0, fetch=5
        Projection: orders.o_orderkey
          TableScan: orders",
        );
    }

    #[test]
    fn left_join_keeps_padded_side_predicates_above() {
        assert_rule(
            &PredicatePushdown,
            "SELECT c.c_custkey FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey AND o.o_totalprice > 10 \
             WHERE c.c_acctbal > 0 AND o.o_orderkey IS NULL",
            "
Projection: c.c_custkey
  Filter: o.o_orderkey IS NULL
    Join: type=Left, on=c.c_custkey = o.o_custkey
      TableScan: customer AS c filters=[c.c_acctbal > 0]
      TableScan: orders AS o filters=[o.o_totalprice > 10]",
        );
    }

    #[test]
    fn null_rejecting_predicate_turns_left_join_into_inner() {
        assert_rule(
            &PredicatePushdown,
            "SELECT c.c_custkey FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey \
             WHERE o.o_totalprice > 10",
            "
Projection: c.c_custkey
  Join: type=Inner, on=c.c_custkey = o.o_custkey
    TableScan: customer AS c
    TableScan: orders AS o filters=[o.o_totalprice > 10]",
        );
    }
}
