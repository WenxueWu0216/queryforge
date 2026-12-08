//! Projection pushdown / column pruning: each node asks its children only for the
//! columns it actually uses, so scans read fewer columns (a big win for columnar formats
//! like Parquet) and joins/sorts move narrower batches.

use std::collections::HashSet;

use super::{OptimizerContext, OptimizerRule};
use crate::error::Result;
use crate::expr::{Column, Expr};
use crate::logical_plan::LogicalPlan;

#[derive(Debug)]
pub struct ProjectionPushdown;

impl OptimizerRule for ProjectionPushdown {
    fn name(&self) -> &'static str {
        "projection_pushdown"
    }

    fn rewrite(&self, plan: &LogicalPlan, _ctx: &OptimizerContext<'_>) -> Result<LogicalPlan> {
        let all: HashSet<Column> = plan.schema().fields().iter().map(|f| f.column()).collect();
        prune(plan, &all)
    }
}

fn add_columns<'a>(set: &mut HashSet<Column>, exprs: impl IntoIterator<Item = &'a Expr>) {
    for e in exprs {
        set.extend(e.columns());
    }
}

/// Rewrite `plan` so it produces (at least) the columns in `required`.
fn prune(plan: &LogicalPlan, required: &HashSet<Column>) -> Result<LogicalPlan> {
    match plan {
        LogicalPlan::Projection {
            input,
            exprs,
            schema,
        } => {
            let mut keep: Vec<Expr> = exprs
                .iter()
                .zip(schema.fields())
                .filter(|(_, f)| required.contains(&f.column()))
                .map(|(e, _)| e.clone())
                .collect();
            if keep.is_empty() {
                keep.push(exprs[0].clone()); // keep the row count meaningful
            }
            let mut child_req = HashSet::new();
            add_columns(&mut child_req, &keep);
            let child = prune(input, &child_req)?;
            // a projection that just passes its input through unchanged can be dropped
            let identity = keep.len() == child.schema().len()
                && keep
                    .iter()
                    .zip(child.schema().fields())
                    .all(|(e, f)| *e == Expr::Column(f.column()));
            if identity {
                return Ok(child);
            }
            LogicalPlan::projection(child, keep)
        }
        LogicalPlan::Filter { input, predicate } => {
            let mut req = required.clone();
            add_columns(&mut req, [predicate]);
            LogicalPlan::filter(prune(input, &req)?, predicate.clone())
        }
        LogicalPlan::Sort { input, exprs } => {
            let mut req = required.clone();
            add_columns(&mut req, exprs.iter().map(|s| &s.expr));
            LogicalPlan::sort(prune(input, &req)?, exprs.clone())
        }
        LogicalPlan::Limit { input, skip, fetch } => {
            Ok(LogicalPlan::limit(prune(input, required)?, *skip, *fetch))
        }
        LogicalPlan::SubqueryAlias {
            input,
            alias,
            schema,
        } => {
            let in_schema = input.schema();
            let req = schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| required.contains(&f.column()))
                .map(|(i, _)| in_schema.field(i).column())
                .collect();
            LogicalPlan::subquery_alias(prune(input, &req)?, alias)
        }
        LogicalPlan::Aggregate {
            input,
            group_expr,
            aggr_expr,
            schema,
        } => {
            let n = group_expr.len();
            let mut aggs: Vec<Expr> = aggr_expr
                .iter()
                .enumerate()
                .filter(|(j, _)| required.contains(&schema.field(n + j).column()))
                .map(|(_, e)| e.clone())
                .collect();
            if aggs.is_empty() && group_expr.is_empty() && !aggr_expr.is_empty() {
                aggs.push(aggr_expr[0].clone());
            }
            let mut req = HashSet::new();
            add_columns(&mut req, group_expr.iter().chain(aggs.iter()));
            LogicalPlan::aggregate(prune(input, &req)?, group_expr.clone(), aggs)
        }
        LogicalPlan::Join {
            left,
            right,
            join_type,
            on,
            ..
        } => {
            let mut req = required.clone();
            add_columns(&mut req, on.iter());
            let (ls, rs) = (left.schema(), right.schema());
            let l_req = req
                .iter()
                .filter(|c| ls.index_of_column(c).is_ok())
                .cloned()
                .collect();
            let r_req = req
                .iter()
                .filter(|c| rs.index_of_column(c).is_ok())
                .cloned()
                .collect();
            LogicalPlan::join(
                prune(left, &l_req)?,
                prune(right, &r_req)?,
                *join_type,
                on.clone(),
            )
        }
        LogicalPlan::Values { .. } => Ok(plan.clone()),
        LogicalPlan::TableScan {
            table_name,
            alias,
            source_schema,
            projection,
            filters,
            schema,
        } => {
            let mut req = required.clone();
            add_columns(&mut req, filters);
            let mut indices: Vec<usize> = schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| req.contains(&f.column()))
                .map(|(i, _)| projection.as_ref().map_or(i, |p| p[i]))
                .collect();
            if indices.is_empty() {
                // e.g. COUNT(*): still need the row count, so read one column
                indices.push(projection.as_ref().map_or(0, |p| p[0]));
            }
            indices.sort_unstable();
            indices.dedup();
            LogicalPlan::scan_with(
                table_name,
                alias.as_deref(),
                source_schema.clone(),
                Some(indices),
                filters.clone(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::test_util::assert_rule;

    #[test]
    fn identity_projections_are_removed() {
        // the SELECT list is exactly the aggregate's output, so its projection is redundant
        assert_rule(
            &ProjectionPushdown,
            "SELECT COUNT(*) FROM lineitem",
            "
Aggregate: groupBy=[], aggr=[count(*)]
  TableScan: lineitem projection=[l_orderkey]",
        );
    }

    #[test]
    fn scan_reads_only_used_columns() {
        assert_rule(
            &ProjectionPushdown,
            "SELECT o_orderkey FROM orders WHERE o_totalprice > 100",
            "
Projection: orders.o_orderkey
  Filter: orders.o_totalprice > 100
    TableScan: orders projection=[o_orderkey, o_totalprice]",
        );
    }

    #[test]
    fn prunes_through_join_and_aggregate() {
        assert_rule(
            &ProjectionPushdown,
            "SELECT c.c_name, SUM(o.o_totalprice) FROM customer c JOIN orders o \
             ON c.c_custkey = o.o_custkey GROUP BY c.c_name",
            "
Aggregate: groupBy=[c.c_name], aggr=[sum(o.o_totalprice)]
  Join: type=Inner, on=c.c_custkey = o.o_custkey
    TableScan: customer AS c projection=[c_custkey, c_name]
    TableScan: orders AS o projection=[o_custkey, o_totalprice]",
        );
    }

    #[test]
    fn prunes_unused_subquery_columns_and_aggregates() {
        assert_rule(
            &ProjectionPushdown,
            "SELECT t.k FROM (SELECT o_custkey AS k, SUM(o_totalprice) AS s, MAX(o_orderdate) AS d \
             FROM orders GROUP BY o_custkey) AS t",
            "
SubqueryAlias: t
  Projection: orders.o_custkey AS k
    Aggregate: groupBy=[orders.o_custkey], aggr=[]
      TableScan: orders projection=[o_custkey]",
        );
    }

    #[test]
    fn count_star_reads_one_column() {
        assert_rule(
            &ProjectionPushdown,
            "SELECT COUNT(*) FROM lineitem",
            "
Aggregate: groupBy=[], aggr=[count(*)]
  TableScan: lineitem projection=[l_orderkey]",
        );
    }
}
