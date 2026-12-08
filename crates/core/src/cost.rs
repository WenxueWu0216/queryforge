//! Cardinality estimation: how many rows each plan node produces, derived from
//! table statistics with the textbook assumptions — uniform values within [min, max],
//! independent predicates, and containment of join keys (the side with fewer distinct
//! keys finds all of them in the other side).

use std::collections::HashMap;

use crate::catalog::Catalog;
use crate::error::Result;
use crate::expr::{split_conjunction, Column, Expr, Operator, ScalarValue};
use crate::logical_plan::{JoinType, LogicalPlan};
use crate::schema::QfSchema;

/// Selectivity used when nothing better is known.
pub const DEFAULT_SELECTIVITY: f64 = 0.2;
const RANGE_SELECTIVITY: f64 = 1.0 / 3.0;
const LIKE_SELECTIVITY: f64 = 0.1;

/// What we know about one column of an intermediate result.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnEstimate {
    pub ndv: f64,
    pub null_fraction: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// Estimated output of a plan node.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    pub rows: f64,
    pub columns: HashMap<Column, ColumnEstimate>,
}

impl Estimate {
    fn column(&self, e: &Expr) -> Option<&ColumnEstimate> {
        match e.unalias() {
            Expr::Column(c) => self.columns.get(c),
            _ => None,
        }
    }

    /// Distinct values of `e`, falling back to the row count when unknown.
    pub fn ndv(&self, e: &Expr) -> f64 {
        self.column(e)
            .map_or(self.rows, |c| c.ndv)
            .clamp(1.0, self.rows.max(1.0))
    }

    /// Keep NDVs consistent with a new (smaller) row count.
    fn with_rows(mut self, rows: f64) -> Self {
        self.rows = rows.max(0.0);
        for c in self.columns.values_mut() {
            c.ndv = c.ndv.min(self.rows).max(1.0);
        }
        self
    }
}

/// Numeric value of a literal for range estimation (dates are days since 1970).
fn numeric(v: &ScalarValue) -> Option<f64> {
    match v {
        ScalarValue::Int64(x) => Some(*x as f64),
        ScalarValue::Float64(x) => Some(*x),
        ScalarValue::Date32(x) => Some(*x as f64),
        ScalarValue::Decimal128(v, _, s) => Some(*v as f64 / 10f64.powi(*s as i32)),
        _ => None,
    }
}

fn literal(e: &Expr) -> Option<&ScalarValue> {
    match e.unalias() {
        Expr::Literal(v) => Some(v),
        Expr::Cast { expr, .. } => literal(expr),
        _ => None,
    }
}

fn flip(op: Operator) -> Operator {
    match op {
        Operator::Lt => Operator::Gt,
        Operator::LtEq => Operator::GtEq,
        Operator::Gt => Operator::Lt,
        Operator::GtEq => Operator::LtEq,
        other => other,
    }
}

/// Fraction of a column's [min, max] range that satisfies `col op value`.
fn range_fraction(c: &ColumnEstimate, op: Operator, value: f64) -> f64 {
    let (Some(lo), Some(hi)) = (c.min, c.max) else {
        return RANGE_SELECTIVITY;
    };
    if hi <= lo {
        // single value: the predicate is either always or never true
        let holds = match op {
            Operator::Lt => lo < value,
            Operator::LtEq => lo <= value,
            Operator::Gt => lo > value,
            _ => lo >= value,
        };
        return if holds { 1.0 } else { 0.0 };
    }
    let below = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
    match op {
        Operator::Lt | Operator::LtEq => below,
        _ => 1.0 - below,
    }
}

/// Selectivity of `pred` over an input described by `input`.
pub fn selectivity(pred: &Expr, input: &Estimate) -> f64 {
    let s = match pred {
        Expr::Literal(ScalarValue::Boolean(true)) => 1.0,
        Expr::Literal(_) => 0.0,
        Expr::BinaryExpr {
            left,
            op: Operator::And,
            right,
        } => selectivity(left, input) * selectivity(right, input),
        Expr::BinaryExpr {
            left,
            op: Operator::Or,
            right,
        } => {
            let (a, b) = (selectivity(left, input), selectivity(right, input));
            a + b - a * b
        }
        Expr::Not(e) => 1.0 - selectivity(e, input),
        Expr::BinaryExpr { left, op, right } if op.is_comparison() => {
            comparison_selectivity(left, *op, right, input)
        }
        Expr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            let s = match (
                input.column(expr),
                literal(low).and_then(numeric),
                literal(high).and_then(numeric),
            ) {
                (Some(c), Some(lo), Some(hi)) => (range_fraction(c, Operator::LtEq, hi)
                    - range_fraction(c, Operator::Lt, lo))
                .max(0.0),
                _ => RANGE_SELECTIVITY * RANGE_SELECTIVITY,
            };
            if *negated {
                1.0 - s
            } else {
                s
            }
        }
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let s = (list.len() as f64 / input.ndv(expr)).min(1.0);
            if *negated {
                1.0 - s
            } else {
                s
            }
        }
        Expr::Like { negated, .. } => {
            if *negated {
                1.0 - LIKE_SELECTIVITY
            } else {
                LIKE_SELECTIVITY
            }
        }
        Expr::IsNull(e) => input.column(e).map_or(0.1, |c| c.null_fraction),
        Expr::IsNotNull(e) => input.column(e).map_or(0.9, |c| 1.0 - c.null_fraction),
        _ => DEFAULT_SELECTIVITY,
    };
    s.clamp(0.0, 1.0)
}

fn comparison_selectivity(left: &Expr, op: Operator, right: &Expr, input: &Estimate) -> f64 {
    // normalize to `column op literal`
    let (col, op, lit) = match (literal(left), literal(right)) {
        (None, Some(v)) => (left, op, Some(v)),
        (Some(v), None) => (right, flip(op), Some(v)),
        _ => (left, op, None),
    };
    match lit {
        Some(v) => {
            let ndv = input.ndv(col);
            match op {
                Operator::Eq => {
                    // outside the known range -> (almost) nothing matches
                    if let (Some(c), Some(x)) = (input.column(col), numeric(v)) {
                        if c.min.is_some_and(|lo| x < lo) || c.max.is_some_and(|hi| x > hi) {
                            return 0.0;
                        }
                    }
                    1.0 / ndv
                }
                Operator::NotEq => 1.0 - 1.0 / ndv,
                _ => match (input.column(col), numeric(v)) {
                    (Some(c), Some(x)) => range_fraction(c, op, x),
                    _ => RANGE_SELECTIVITY,
                },
            }
        }
        None => match op {
            Operator::Eq => 1.0 / input.ndv(left).max(input.ndv(right)),
            Operator::NotEq => 1.0 - 1.0 / input.ndv(left).max(input.ndv(right)),
            _ => RANGE_SELECTIVITY,
        },
    }
}

/// Selectivity of a set of equi-join keys between two inputs. Distinct-value counts of a
/// composite key are multiplied, but can never exceed the input's row count.
pub fn equi_join_selectivity(keys: &[(Expr, Expr)], left: &Estimate, right: &Estimate) -> f64 {
    if keys.is_empty() {
        return 1.0;
    }
    let l: f64 = keys
        .iter()
        .map(|(a, _)| left.ndv(a))
        .product::<f64>()
        .min(left.rows.max(1.0));
    let r: f64 = keys
        .iter()
        .map(|(_, b)| right.ndv(b))
        .product::<f64>()
        .min(right.rows.max(1.0));
    1.0 / l.max(r).max(1.0)
}

/// Estimates cardinalities using table statistics from a catalog.
pub struct CardinalityEstimator<'a> {
    catalog: &'a dyn Catalog,
}

impl<'a> CardinalityEstimator<'a> {
    pub fn new(catalog: &'a dyn Catalog) -> Self {
        Self { catalog }
    }

    pub fn estimate(&self, plan: &LogicalPlan) -> Result<Estimate> {
        Ok(match plan {
            LogicalPlan::Values { rows, .. } => Estimate {
                rows: rows.len() as f64,
                columns: HashMap::new(),
            },
            LogicalPlan::TableScan {
                table_name,
                projection,
                filters,
                schema,
                ..
            } => {
                let stats = self.catalog.statistics(table_name)?;
                let rows = stats.row_count as f64;
                let mut columns = HashMap::new();
                for (i, field) in schema.fields().iter().enumerate() {
                    let src = projection.as_ref().map_or(i, |p| p[i]);
                    let cs = &stats.columns[src];
                    columns.insert(
                        field.column(),
                        ColumnEstimate {
                            ndv: (cs.distinct_count as f64).max(1.0),
                            null_fraction: if rows > 0.0 {
                                cs.null_count as f64 / rows
                            } else {
                                0.0
                            },
                            min: cs.min.as_ref().and_then(numeric),
                            max: cs.max.as_ref().and_then(numeric),
                        },
                    );
                }
                let mut est = Estimate { rows, columns };
                for f in filters {
                    est = apply_filter(est, f);
                }
                est
            }
            LogicalPlan::Filter { input, predicate } => {
                apply_filter(self.estimate(input)?, predicate)
            }
            LogicalPlan::Projection {
                input,
                exprs,
                schema,
            } => {
                let inp = self.estimate(input)?;
                let columns = exprs
                    .iter()
                    .zip(schema.fields())
                    .map(|(e, f)| {
                        let c = inp.column(e).cloned().unwrap_or(ColumnEstimate {
                            ndv: inp.rows.max(1.0),
                            null_fraction: 0.0,
                            min: None,
                            max: None,
                        });
                        (f.column(), c)
                    })
                    .collect();
                Estimate {
                    rows: inp.rows,
                    columns,
                }
            }
            LogicalPlan::SubqueryAlias { input, schema, .. } => {
                let inp = self.estimate(input)?;
                let in_schema = input.schema();
                let columns = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| {
                        inp.columns
                            .get(&in_schema.field(i).column())
                            .map(|c| (f.column(), c.clone()))
                    })
                    .collect();
                Estimate {
                    rows: inp.rows,
                    columns,
                }
            }
            LogicalPlan::Aggregate {
                input,
                group_expr,
                schema,
                ..
            } => {
                let inp = self.estimate(input)?;
                let rows = if group_expr.is_empty() {
                    1.0
                } else {
                    group_expr
                        .iter()
                        .map(|g| inp.ndv(g))
                        .product::<f64>()
                        .min(inp.rows)
                        .max(1.0)
                };
                let columns = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let c = group_expr.get(i).and_then(|g| inp.column(g).cloned());
                        (
                            f.column(),
                            c.unwrap_or(ColumnEstimate {
                                ndv: rows,
                                null_fraction: 0.0,
                                min: None,
                                max: None,
                            }),
                        )
                    })
                    .collect();
                Estimate { rows, columns }.with_rows(rows)
            }
            LogicalPlan::Sort { input, .. } => self.estimate(input)?,
            LogicalPlan::Limit { input, skip, fetch } => {
                let inp = self.estimate(input)?;
                let rows = (inp.rows - *skip as f64).max(0.0);
                let rows = fetch.map_or(rows, |f| rows.min(f as f64));
                inp.with_rows(rows)
            }
            LogicalPlan::Join {
                left,
                right,
                join_type,
                on,
                ..
            } => self.estimate_join(left, right, *join_type, on.as_ref())?,
        })
    }

    fn estimate_join(
        &self,
        left: &LogicalPlan,
        right: &LogicalPlan,
        join_type: JoinType,
        on: Option<&Expr>,
    ) -> Result<Estimate> {
        let l = self.estimate(left)?;
        let r = self.estimate(right)?;
        let (keys, other) = split_join_condition(on, left.schema(), right.schema());
        let mut combined = Estimate {
            rows: 0.0,
            columns: l.columns.clone(),
        };
        combined.columns.extend(r.columns.clone());
        combined.rows = l.rows * r.rows;
        let mut inner_rows = l.rows * r.rows * equi_join_selectivity(&keys, &l, &r);
        for p in &other {
            inner_rows *= selectivity(p, &combined);
        }
        let est = |rows: f64, columns| Estimate { rows, columns }.with_rows(rows);
        Ok(match join_type {
            JoinType::Inner => est(inner_rows, combined.columns),
            JoinType::Left => est(inner_rows.max(l.rows), combined.columns),
            JoinType::Right => est(inner_rows.max(r.rows), combined.columns),
            JoinType::Full => est(inner_rows.max(l.rows).max(r.rows), combined.columns),
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::NullAwareLeftAnti => {
                // fraction of left keys that find a partner (containment assumption)
                let matched = if keys.is_empty() {
                    0.5
                } else {
                    let lk: f64 = keys.iter().map(|(a, _)| l.ndv(a)).product();
                    let rk: f64 = keys.iter().map(|(_, b)| r.ndv(b)).product();
                    (rk / lk.max(1.0)).min(1.0)
                };
                let frac = if join_type == JoinType::LeftSemi {
                    matched
                } else {
                    1.0 - matched
                };
                est((l.rows * frac).max(1.0_f64.min(l.rows)), l.columns)
            }
        })
    }
}

/// Filter an estimate by a predicate.
pub fn apply_filter(est: Estimate, pred: &Expr) -> Estimate {
    let rows = est.rows * selectivity(pred, &est);
    let mut out = est.with_rows(rows);
    // `col = literal` leaves exactly one distinct value
    for c in split_conjunction(pred) {
        if let Expr::BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        } = c
        {
            for (a, b) in [(left, right), (right, left)] {
                if let (Expr::Column(col), Some(_)) = (a.unalias(), literal(b)) {
                    if let Some(ce) = out.columns.get_mut(col) {
                        ce.ndv = 1.0;
                    }
                }
            }
        }
    }
    out
}

/// Equality conjuncts `left_col = right_col` (as key pairs) and everything else.
pub fn split_join_condition(
    on: Option<&Expr>,
    left: &QfSchema,
    right: &QfSchema,
) -> (Vec<(Expr, Expr)>, Vec<Expr>) {
    crate::physical_planner::extract_equi_keys(on, left, right)
}

/// The plan's EXPLAIN text with the estimated row count of every node appended.
pub fn display_with_estimates(plan: &LogicalPlan, est: &CardinalityEstimator<'_>) -> String {
    let mut lines = Vec::new();
    fn walk(
        p: &LogicalPlan,
        depth: usize,
        est: &CardinalityEstimator<'_>,
        lines: &mut Vec<String>,
    ) {
        let text = p.display_indent();
        let first = text.lines().next().unwrap_or_default();
        let rows = est
            .estimate(p)
            .map(|e| format!("  [est_rows={}]", e.rows.round() as u64))
            .unwrap_or_default();
        lines.push(format!("{}{first}{rows}", "  ".repeat(depth)));
        for child in p.inputs() {
            walk(child, depth + 1, est, lines);
        }
    }
    walk(plan, 0, est, &mut lines);
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{binary, col, lit};

    fn input() -> Estimate {
        let mut columns = HashMap::new();
        columns.insert(
            Column::new(Some("t"), "a"),
            ColumnEstimate {
                ndv: 100.0,
                null_fraction: 0.1,
                min: Some(0.0),
                max: Some(1000.0),
            },
        );
        columns.insert(
            Column::new(Some("t"), "b"),
            ColumnEstimate {
                ndv: 4.0,
                null_fraction: 0.0,
                min: None,
                max: None,
            },
        );
        Estimate {
            rows: 10_000.0,
            columns,
        }
    }

    fn sel(e: &Expr) -> f64 {
        selectivity(e, &input())
    }

    fn a() -> Expr {
        col(Some("t"), "a")
    }

    #[test]
    fn equality_uses_distinct_count() {
        assert!((sel(&binary(a(), Operator::Eq, lit(ScalarValue::Int64(5)))) - 0.01).abs() < 1e-9);
        // outside [min, max]: nothing matches
        assert_eq!(
            sel(&binary(a(), Operator::Eq, lit(ScalarValue::Int64(5000)))),
            0.0
        );
    }

    #[test]
    fn ranges_use_min_and_max() {
        let lt = binary(a(), Operator::Lt, lit(ScalarValue::Int64(250)));
        assert!((sel(&lt) - 0.25).abs() < 1e-9);
        // literal on the left: 250 < a  ==  a > 250
        let gt = binary(lit(ScalarValue::Int64(250)), Operator::Lt, a());
        assert!((sel(&gt) - 0.75).abs() < 1e-9);
        let between = Expr::Between {
            expr: Box::new(a()),
            negated: false,
            low: Box::new(lit(ScalarValue::Int64(100))),
            high: Box::new(lit(ScalarValue::Int64(300))),
        };
        assert!((sel(&between) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn and_or_not_combine_independently() {
        let p = binary(a(), Operator::Lt, lit(ScalarValue::Int64(500))); // 0.5
        let q = binary(
            col(Some("t"), "b"),
            Operator::Eq,
            lit(ScalarValue::Utf8("x".into())),
        ); // 0.25
        assert!((sel(&binary(p.clone(), Operator::And, q.clone())) - 0.125).abs() < 1e-9);
        assert!((sel(&binary(p.clone(), Operator::Or, q)) - 0.625).abs() < 1e-9);
        assert!((sel(&Expr::Not(Box::new(p))) - 0.5).abs() < 1e-9);
        assert!((sel(&Expr::IsNull(Box::new(a()))) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn composite_join_keys_are_capped_by_row_count() {
        let left = input();
        let right = Estimate {
            rows: 50.0,
            columns: HashMap::new(),
        };
        // left: ndv(a) * ndv(b) = 400 keys; right: unknown NDVs, capped at its 50 rows
        let keys = vec![
            (a(), col(Some("u"), "x")),
            (col(Some("t"), "b"), col(Some("u"), "y")),
        ];
        let s = equi_join_selectivity(&keys, &left, &right);
        assert!((s - 1.0 / 400.0).abs() < 1e-12, "{s}");
    }
}
