//! Constant folding and boolean simplification.
//!
//! Sub-expressions without column references are evaluated once at planning time using
//! the same physical expression code that runs at execution time, so the folded value is
//! exactly what execution would have computed.

use std::sync::Arc;

use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use super::{OptimizerContext, OptimizerRule};
use crate::error::Result;
use crate::expr::{binary, conjunction, split_conjunction, Expr, Operator, ScalarValue};
use crate::logical_plan::LogicalPlan;
use crate::physical_expr::{create_physical_expr, ColumnarValue};
use crate::schema::QfSchema;

#[derive(Debug)]
pub struct ConstantFolding;

impl OptimizerRule for ConstantFolding {
    fn name(&self) -> &'static str {
        "constant_folding"
    }

    fn rewrite(&self, plan: &LogicalPlan, _ctx: &OptimizerContext<'_>) -> Result<LogicalPlan> {
        plan.transform_up(&mut |node| fold_node(node))
    }
}

fn fold_node(node: LogicalPlan) -> Result<LogicalPlan> {
    Ok(match node {
        LogicalPlan::Filter { input, predicate } => match simplify(&predicate) {
            Expr::Literal(ScalarValue::Boolean(true)) => input.as_ref().clone(),
            p => LogicalPlan::filter(input.as_ref().clone(), p)?,
        },
        LogicalPlan::Projection { input, exprs, .. } => {
            // keep output names stable: parents refer to columns by name
            let exprs = exprs
                .iter()
                .map(|e| {
                    let folded = simplify(e);
                    if folded.output_name() == e.output_name() {
                        folded
                    } else {
                        folded.alias(&e.output_name())
                    }
                })
                .collect();
            LogicalPlan::projection(input.as_ref().clone(), exprs)?
        }
        LogicalPlan::Join {
            left,
            right,
            join_type,
            on,
            ..
        } => {
            let on = on.map(|e| simplify(&e)).and_then(|e| match e {
                Expr::Literal(ScalarValue::Boolean(true)) => None,
                other => Some(other),
            });
            LogicalPlan::join(left.as_ref().clone(), right.as_ref().clone(), join_type, on)?
        }
        LogicalPlan::Sort { input, exprs } => {
            let exprs = exprs
                .into_iter()
                .map(|mut s| {
                    s.expr = simplify(&s.expr);
                    s
                })
                .collect();
            LogicalPlan::sort(input.as_ref().clone(), exprs)?
        }
        LogicalPlan::TableScan {
            table_name,
            alias,
            source_schema,
            projection,
            filters,
            ..
        } => {
            let filters: Vec<Expr> = filters
                .iter()
                .map(simplify)
                .filter(|f| *f != Expr::Literal(ScalarValue::Boolean(true)))
                .collect();
            LogicalPlan::scan_with(
                &table_name,
                alias.as_deref(),
                source_schema,
                projection,
                filters,
            )?
        }
        // Aggregate output names are derived from the expressions; leave them untouched.
        other => other,
    })
}

/// Fold constants, then simplify boolean logic.
pub fn simplify(expr: &Expr) -> Expr {
    let folded = expr.transform_down(&mut |e| {
        if is_foldable(e) {
            evaluate_constant(e)
        } else {
            None
        }
    });
    folded.transform_up(&mut simplify_boolean)
}

/// A sub-expression with no columns, aggregates or subqueries can be computed now.
fn is_foldable(e: &Expr) -> bool {
    if matches!(e, Expr::Literal(_) | Expr::Alias(..)) {
        return false;
    }
    if let Expr::Cast { expr, .. } = e {
        if matches!(expr.as_ref(), Expr::Literal(ScalarValue::Null)) {
            return false; // typed NULL: already as simple as it gets
        }
    }
    !e.exists(|x| {
        matches!(
            x,
            Expr::Column(_)
                | Expr::OuterColumn { .. }
                | Expr::AggregateFunction { .. }
                | Expr::Exists { .. }
                | Expr::InSubquery { .. }
                | Expr::ScalarSubquery(_)
        )
    })
}

/// Evaluate a constant expression on a 1-row, 0-column batch. `None` if evaluation fails
/// (e.g. overflow): then the expression is left alone and fails (or not) at run time.
fn evaluate_constant(e: &Expr) -> Option<Expr> {
    let empty = QfSchema::new(vec![]).ok()?;
    let data_type = e.data_type(&empty).ok()?;
    let physical = create_physical_expr(e, &empty).ok()?;
    let options = RecordBatchOptions::new().with_row_count(Some(1));
    let batch =
        RecordBatch::try_new_with_options(Arc::new(Schema::empty()), vec![], &options).ok()?;
    let value = match physical.evaluate(&batch).ok()? {
        ColumnarValue::Scalar(v, _) => v,
        ColumnarValue::Array(a) => ScalarValue::try_from_array(&a, 0).ok()?,
    };
    if value.is_null() && data_type != DataType::Null {
        return Some(Expr::Cast {
            expr: Box::new(Expr::Literal(ScalarValue::Null)),
            data_type,
        });
    }
    Some(Expr::Literal(value))
}

fn is_bool(e: &Expr, b: bool) -> bool {
    *e == Expr::Literal(ScalarValue::Boolean(b))
}

/// `x AND true -> x`, `x AND false -> false`, `x OR true -> true`, `NOT NOT x -> x`, ...
fn simplify_boolean(e: Expr) -> Expr {
    match e {
        Expr::BinaryExpr {
            left,
            op: Operator::And,
            right,
        } => {
            if is_bool(&left, false) || is_bool(&right, false) {
                Expr::Literal(ScalarValue::Boolean(false))
            } else if is_bool(&left, true) {
                *right
            } else if is_bool(&right, true) {
                *left
            } else {
                Expr::BinaryExpr {
                    left,
                    op: Operator::And,
                    right,
                }
            }
        }
        Expr::BinaryExpr {
            left,
            op: Operator::Or,
            right,
        } => {
            if is_bool(&left, true) || is_bool(&right, true) {
                Expr::Literal(ScalarValue::Boolean(true))
            } else if is_bool(&left, false) {
                *right
            } else if is_bool(&right, false) {
                *left
            } else {
                factor_or(Expr::BinaryExpr {
                    left,
                    op: Operator::Or,
                    right,
                })
            }
        }
        Expr::Not(inner) => match *inner {
            Expr::Literal(ScalarValue::Boolean(b)) => Expr::Literal(ScalarValue::Boolean(!b)),
            Expr::Not(x) => *x,
            other => Expr::Not(Box::new(other)),
        },
        other => other,
    }
}

fn split_disjunction(e: &Expr, out: &mut Vec<Expr>) {
    match e {
        Expr::BinaryExpr {
            left,
            op: Operator::Or,
            right,
        } => {
            split_disjunction(left, out);
            split_disjunction(right, out);
        }
        other => out.push(other.clone()),
    }
}

/// Pull conjuncts shared by every branch out of a disjunction:
/// `(a AND b) OR (a AND c)  ->  a AND (b OR c)`.
/// TPC-H Q19 repeats its join key in each branch; once factored out, the join can be a
/// hash join instead of a nested loop over the cross product.
fn factor_or(e: Expr) -> Expr {
    let mut branches = Vec::new();
    split_disjunction(&e, &mut branches);
    let conjuncts: Vec<Vec<Expr>> = branches
        .iter()
        .map(|b| split_conjunction(b).into_iter().cloned().collect())
        .collect();
    let common: Vec<Expr> = conjuncts[0]
        .iter()
        .filter(|c| conjuncts[1..].iter().all(|other| other.contains(c)))
        .fold(Vec::new(), |mut acc, c| {
            if !acc.contains(c) {
                acc.push(c.clone());
            }
            acc
        });
    if common.is_empty() {
        return e;
    }
    let mut rest = Vec::new();
    for branch in conjuncts {
        let remaining: Vec<Expr> = branch.into_iter().filter(|c| !common.contains(c)).collect();
        match conjunction(remaining) {
            Some(r) => rest.push(r),
            // One branch is just the common part: the whole disjunction reduces to it.
            None => return conjunction(common).expect("non-empty"),
        }
    }
    let disjunction = rest
        .into_iter()
        .reduce(|a, b| binary(a, Operator::Or, b))
        .expect("at least two branches");
    conjunction(common.into_iter().chain([disjunction])).expect("non-empty")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::test_util::assert_rule;

    #[test]
    fn folds_arithmetic_and_removes_true_filters() {
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey, 2 * 3 + 1 AS seven FROM orders WHERE o_totalprice > 10 * 100 AND 1 = 1",
            "
Projection: orders.o_orderkey, 7 AS seven
  Filter: orders.o_totalprice > 1000
    TableScan: orders",
        );
    }

    #[test]
    fn factors_common_conjuncts_out_of_or() {
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey FROM orders WHERE (o_custkey = 1 AND o_totalprice > 5) \
             OR (o_custkey = 1 AND o_orderstatus = 'F')",
            "
Projection: orders.o_orderkey
  Filter: (orders.o_custkey = 1) AND ((orders.o_totalprice > 5) OR (orders.o_orderstatus = 'F'))
    TableScan: orders",
        );
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey FROM orders WHERE o_custkey = 1 OR (o_custkey = 1 AND o_totalprice > 5)",
            "
Projection: orders.o_orderkey
  Filter: orders.o_custkey = 1
    TableScan: orders",
        );
    }

    #[test]
    fn simplifies_boolean_logic() {
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey FROM orders WHERE (o_custkey = 1 OR 1 > 2) AND NOT (2 < 1)",
            "
Projection: orders.o_orderkey
  Filter: orders.o_custkey = 1
    TableScan: orders",
        );
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey FROM orders WHERE o_custkey = 1 OR 2 > 1",
            "
Projection: orders.o_orderkey
  TableScan: orders",
        );
    }

    #[test]
    fn keeps_unaliased_projection_names() {
        assert_rule(
            &ConstantFolding,
            "SELECT 1 + 2, o_orderkey FROM orders",
            "
Projection: 3 AS 1 + 2, orders.o_orderkey
  TableScan: orders",
        );
    }

    #[test]
    fn folds_dates_and_null_arithmetic() {
        assert_rule(
            &ConstantFolding,
            "SELECT o_orderkey FROM orders WHERE o_orderdate < CAST('1995-03-15' AS DATE) AND o_custkey + NULL > 1",
            "
Projection: orders.o_orderkey
  Filter: (orders.o_orderdate < DATE '1995-03-15') AND ((orders.o_custkey + NULL) > 1)
    TableScan: orders",
        );
    }
}
