//! Cost-based join reordering (连接重排序) with dynamic programming over subsets (DPsub).
//!
//! A maximal tree of inner joins is flattened into a *join graph*: the inputs ("relations")
//! and the join predicates between them. For every subset S of relations we estimate the
//! cardinality |S| once (product of input sizes times the selectivities of all predicates
//! inside S), then find the cheapest plan for S as the best split S = S1 ∪ S2:
//!
//!   cost(S) = |S| + cost(S1) + cost(S2)        (C_out: sum of intermediate result sizes)
//!
//! Only splits connected by a predicate are considered (no cross products) unless the
//! graph itself is disconnected. With n relations this is O(3^n), fine for n <= 12;
//! larger graphs fall back to a greedy algorithm.

use std::collections::HashMap;

use super::{OptimizerContext, OptimizerRule};
use crate::cost::{equi_join_selectivity, CardinalityEstimator, Estimate, DEFAULT_SELECTIVITY};
use crate::error::Result;
use crate::expr::{conjunction, split_conjunction, Expr, Operator};
use crate::logical_plan::{JoinType, LogicalPlan};

/// Largest join graph solved exactly with dynamic programming.
pub const DP_LIMIT: usize = 12;

#[derive(Debug)]
pub struct JoinReorder;

impl OptimizerRule for JoinReorder {
    fn name(&self) -> &'static str {
        "join_reorder"
    }

    fn rewrite(&self, plan: &LogicalPlan, ctx: &OptimizerContext<'_>) -> Result<LogicalPlan> {
        let Some(catalog) = ctx.catalog else {
            return Ok(plan.clone());
        };
        let estimator = CardinalityEstimator::new(catalog);
        reorder(plan, &estimator)
    }
}

fn is_inner_join(plan: &LogicalPlan) -> bool {
    matches!(
        plan,
        LogicalPlan::Join {
            join_type: JoinType::Inner,
            ..
        }
    )
}

fn reorder(plan: &LogicalPlan, est: &CardinalityEstimator<'_>) -> Result<LogicalPlan> {
    if is_inner_join(plan) {
        return reorder_region(plan, est);
    }
    let inputs = plan.inputs();
    if inputs.is_empty() {
        return Ok(plan.clone());
    }
    let children = inputs
        .into_iter()
        .map(|c| reorder(c, est))
        .collect::<Result<Vec<_>>>()?;
    plan.with_new_inputs(children)
}

/// Collect the inputs and the predicates of a tree of inner joins.
fn flatten(plan: &LogicalPlan, leaves: &mut Vec<LogicalPlan>, preds: &mut Vec<Expr>) {
    match plan {
        LogicalPlan::Join {
            left,
            right,
            join_type: JoinType::Inner,
            on,
            ..
        } => {
            flatten(left, leaves, preds);
            flatten(right, leaves, preds);
            if let Some(on) = on {
                preds.extend(split_conjunction(on).into_iter().cloned());
            }
        }
        other => leaves.push(other.clone()),
    }
}

/// A predicate of the join graph and the set of relations it references (bitmask).
struct GraphEdge {
    expr: Expr,
    mask: u32,
}

/// The join graph with per-subset cardinality estimates.
pub struct JoinGraph {
    pub leaves: Vec<LogicalPlan>,
    pub estimates: Vec<Estimate>,
    edges: Vec<GraphEdge>,
    /// Selectivity of equi-join predicates, grouped by the pair of relations they connect.
    pair_selectivity: HashMap<u32, f64>,
    /// Predicates on more than two relations, or non-equi predicates between two.
    other: Vec<(u32, f64)>,
    /// Predicates without column references, applied at the top.
    constant: Vec<Expr>,
}

fn bit(i: usize) -> u32 {
    1 << i
}

impl JoinGraph {
    fn new(
        leaves: Vec<LogicalPlan>,
        preds: Vec<Expr>,
        est: &CardinalityEstimator<'_>,
    ) -> Result<Self> {
        let n = leaves.len();
        // single-relation predicates go into that relation (they affect its estimate)
        let mut leaves = leaves;
        let mut edges = Vec::new();
        let mut constant = Vec::new();
        let mut single: Vec<Vec<Expr>> = vec![vec![]; n];
        for p in preds {
            let mut mask = 0u32;
            for c in p.columns() {
                if let Some(i) = leaves
                    .iter()
                    .position(|l| l.schema().index_of_column(&c).is_ok())
                {
                    mask |= bit(i);
                }
            }
            match mask.count_ones() {
                0 => constant.push(p),
                1 => single[mask.trailing_zeros() as usize].push(p),
                _ => edges.push(GraphEdge { expr: p, mask }),
            }
        }
        for (i, preds) in single.into_iter().enumerate() {
            if let Some(p) = conjunction(preds) {
                leaves[i] = LogicalPlan::filter(leaves[i].clone(), p)?;
            }
        }
        let estimates = leaves
            .iter()
            .map(|l| est.estimate(l))
            .collect::<Result<Vec<_>>>()?;

        // group `a = b` edges between the same two relations into one composite key
        let mut keys_by_pair: HashMap<u32, Vec<(Expr, Expr)>> = HashMap::new();
        let mut other = Vec::new();
        for e in &edges {
            let pair_key = (e.mask.count_ones() == 2).then(|| {
                let i = e.mask.trailing_zeros() as usize;
                let j = (e.mask & !bit(i)).trailing_zeros() as usize;
                (i, j)
            });
            let equi = match (&e.expr, pair_key) {
                (
                    Expr::BinaryExpr {
                        left,
                        op: Operator::Eq,
                        right,
                    },
                    Some((i, j)),
                ) => {
                    let in_i = |x: &Expr| crate::expr::refers_only_to(x, leaves[i].schema());
                    let in_j = |x: &Expr| crate::expr::refers_only_to(x, leaves[j].schema());
                    if in_i(left) && in_j(right) {
                        Some((left.as_ref().clone(), right.as_ref().clone()))
                    } else if in_i(right) && in_j(left) {
                        Some((right.as_ref().clone(), left.as_ref().clone()))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            match equi {
                Some(k) => keys_by_pair.entry(e.mask).or_default().push(k),
                None => other.push((e.mask, DEFAULT_SELECTIVITY)),
            }
        }
        let pair_selectivity = keys_by_pair
            .into_iter()
            .map(|(mask, keys)| {
                let i = mask.trailing_zeros() as usize;
                let j = (mask & !bit(i)).trailing_zeros() as usize;
                (
                    mask,
                    equi_join_selectivity(&keys, &estimates[i], &estimates[j]),
                )
            })
            .collect();
        Ok(Self {
            leaves,
            estimates,
            edges,
            pair_selectivity,
            other,
            constant,
        })
    }

    /// Estimated rows of joining the relations in `set`. Independent of the join order.
    pub fn cardinality(&self, set: u32) -> f64 {
        let mut rows: f64 = (0..self.leaves.len())
            .filter(|i| set & bit(*i) != 0)
            .map(|i| self.estimates[i].rows)
            .product();
        for (mask, sel) in &self.pair_selectivity {
            if mask & set == *mask {
                rows *= sel;
            }
        }
        for (mask, sel) in &self.other {
            if mask & set == *mask {
                rows *= sel;
            }
        }
        rows.max(1.0)
    }

    fn connected(&self, a: u32, b: u32) -> bool {
        self.edges
            .iter()
            .any(|e| e.mask & a != 0 && e.mask & b != 0 && e.mask & !(a | b) == 0)
    }

    /// Predicates that become applicable when `a` and `b` are joined.
    fn predicates_between(&self, a: u32, b: u32) -> Vec<Expr> {
        let s = a | b;
        self.edges
            .iter()
            .filter(|e| e.mask & s == e.mask && e.mask & a != e.mask && e.mask & b != e.mask)
            .map(|e| e.expr.clone())
            .collect()
    }
}

/// A join tree over subsets of the graph's relations.
#[derive(Debug, Clone)]
pub enum JoinTree {
    Leaf(usize),
    Join(Box<JoinTree>, Box<JoinTree>),
}

impl JoinTree {
    fn mask(&self) -> u32 {
        match self {
            JoinTree::Leaf(i) => bit(*i),
            JoinTree::Join(a, b) => a.mask() | b.mask(),
        }
    }

    /// C_out cost of this tree.
    pub fn cost(&self, graph: &JoinGraph) -> f64 {
        match self {
            JoinTree::Leaf(_) => 0.0,
            JoinTree::Join(a, b) => graph.cardinality(self.mask()) + a.cost(graph) + b.cost(graph),
        }
    }
}

/// Exact DP over all subsets.
pub fn dp_best_tree(graph: &JoinGraph) -> JoinTree {
    let n = graph.leaves.len();
    let full = (1u32 << n) - 1;
    let mut cost = vec![f64::INFINITY; 1 << n];
    let mut split: Vec<(u32, u32)> = vec![(0, 0); 1 << n];
    for i in 0..n {
        cost[bit(i) as usize] = 0.0;
    }
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        let card = graph.cardinality(s);
        for allow_cross in [false, true] {
            // enumerate proper non-empty subsets s1 of s, each unordered pair once
            let mut s1 = (s - 1) & s;
            while s1 > 0 {
                let s2 = s ^ s1;
                if s1 < s2 && (allow_cross || graph.connected(s1, s2)) {
                    let c = card + cost[s1 as usize] + cost[s2 as usize];
                    if c < cost[s as usize] {
                        cost[s as usize] = c;
                        split[s as usize] = (s1, s2);
                    }
                }
                s1 = (s1 - 1) & s;
            }
            if cost[s as usize].is_finite() {
                break; // a connected split exists: never consider cross products
            }
        }
    }
    fn build(s: u32, split: &[(u32, u32)]) -> JoinTree {
        if s.count_ones() == 1 {
            return JoinTree::Leaf(s.trailing_zeros() as usize);
        }
        let (a, b) = split[s as usize];
        JoinTree::Join(Box::new(build(a, split)), Box::new(build(b, split)))
    }
    build(full, &split)
}

/// Greedy fallback: repeatedly join the pair of subtrees with the smallest result.
pub fn greedy_tree(graph: &JoinGraph) -> JoinTree {
    let mut trees: Vec<JoinTree> = (0..graph.leaves.len()).map(JoinTree::Leaf).collect();
    while trees.len() > 1 {
        let mut best: Option<(usize, usize, bool, f64)> = None;
        for i in 0..trees.len() {
            for j in i + 1..trees.len() {
                let (a, b) = (trees[i].mask(), trees[j].mask());
                let connected = graph.connected(a, b);
                let card = graph.cardinality(a | b);
                let better = match best {
                    None => true,
                    Some((_, _, bc, bcard)) => {
                        (connected && !bc) || (connected == bc && card < bcard)
                    }
                };
                if better {
                    best = Some((i, j, connected, card));
                }
            }
        }
        let (i, j, _, _) = best.expect("at least two trees");
        let b = trees.remove(j);
        let a = trees.remove(i);
        trees.push(JoinTree::Join(Box::new(a), Box::new(b)));
    }
    trees.pop().expect("one tree left")
}

/// The join tree in the order the SQL was written (left-deep), for comparison.
pub fn syntactic_tree(n: usize) -> JoinTree {
    (1..n).fold(JoinTree::Leaf(0), |acc, i| {
        JoinTree::Join(Box::new(acc), Box::new(JoinTree::Leaf(i)))
    })
}

/// Turn a join tree into a logical plan. The smaller input goes on the left, which the
/// physical planner uses as the hash-join build side.
fn build_plan(tree: &JoinTree, graph: &JoinGraph) -> Result<LogicalPlan> {
    match tree {
        JoinTree::Leaf(i) => Ok(graph.leaves[*i].clone()),
        JoinTree::Join(a, b) => {
            let (ma, mb) = (a.mask(), b.mask());
            let on = conjunction(graph.predicates_between(ma, mb));
            let (pa, pb) = (build_plan(a, graph)?, build_plan(b, graph)?);
            if graph.cardinality(ma) <= graph.cardinality(mb) {
                LogicalPlan::join(pa, pb, JoinType::Inner, on)
            } else {
                LogicalPlan::join(pb, pa, JoinType::Inner, on)
            }
        }
    }
}

/// Build the join graph for an inner-join tree (exposed for tests and benchmarks).
pub fn join_graph(plan: &LogicalPlan, est: &CardinalityEstimator<'_>) -> Result<JoinGraph> {
    let mut leaves = Vec::new();
    let mut preds = Vec::new();
    flatten(plan, &mut leaves, &mut preds);
    JoinGraph::new(leaves, preds, est)
}

fn reorder_region(plan: &LogicalPlan, est: &CardinalityEstimator<'_>) -> Result<LogicalPlan> {
    let mut leaves = Vec::new();
    let mut preds = Vec::new();
    flatten(plan, &mut leaves, &mut preds);
    let leaves = leaves
        .iter()
        .map(|l| reorder(l, est))
        .collect::<Result<Vec<_>>>()?;
    let graph = match JoinGraph::new(leaves, preds, est) {
        Ok(g) => g,
        Err(_) => return Ok(plan.clone()), // no statistics: keep the written order
    };
    let tree = if graph.leaves.len() <= DP_LIMIT {
        dp_best_tree(&graph)
    } else {
        greedy_tree(&graph)
    };
    let mut new_plan = build_plan(&tree, &graph)?;
    if let Some(p) = conjunction(graph.constant.clone()) {
        new_plan = LogicalPlan::filter(new_plan, p)?;
    }
    // restore the original column order for the parent
    if new_plan.schema() != plan.schema() {
        let exprs = plan
            .schema()
            .fields()
            .iter()
            .map(|f| Expr::Column(f.column()))
            .collect();
        new_plan = LogicalPlan::projection(new_plan, exprs)?;
    }
    Ok(new_plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::expr::ScalarValue;
    use crate::optimizer::{PredicatePushdown, ProjectionPushdown};
    use crate::planner::SqlToRel;
    use crate::statistics::{ColumnStatistics, TableStatistics};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    /// TPC-H SF1-like schemas and statistics, without any data.
    fn tpch_like() -> MemoryCatalog {
        let mut c = MemoryCatalog::new();
        let int = |n: &str| Field::new(n, DataType::Int64, false);
        let text = |n: &str| Field::new(n, DataType::Utf8, false);
        let col = |ndv: u64, min: i64, max: i64| ColumnStatistics {
            null_count: 0,
            distinct_count: ndv,
            min: Some(ScalarValue::Int64(min)),
            max: Some(ScalarValue::Int64(max)),
        };
        let txt = |ndv: u64| ColumnStatistics {
            null_count: 0,
            distinct_count: ndv,
            min: None,
            max: None,
        };
        let tables = vec![
            (
                "region",
                vec![int("r_regionkey"), text("r_name")],
                5,
                vec![col(5, 0, 4), txt(5)],
            ),
            (
                "nation",
                vec![int("n_nationkey"), text("n_name"), int("n_regionkey")],
                25,
                vec![col(25, 0, 24), txt(25), col(5, 0, 4)],
            ),
            (
                "customer",
                vec![int("c_custkey"), int("c_nationkey"), text("c_mktsegment")],
                150_000,
                vec![col(150_000, 1, 150_000), col(25, 0, 24), txt(5)],
            ),
            (
                "orders",
                vec![int("o_orderkey"), int("o_custkey"), int("o_totalprice")],
                1_500_000,
                vec![
                    col(1_500_000, 1, 6_000_000),
                    col(100_000, 1, 150_000),
                    col(1_400_000, 800, 600_000),
                ],
            ),
            (
                "lineitem",
                vec![int("l_orderkey"), int("l_suppkey"), int("l_quantity")],
                6_000_000,
                vec![
                    col(1_500_000, 1, 6_000_000),
                    col(10_000, 1, 10_000),
                    col(50, 1, 50),
                ],
            ),
            (
                "supplier",
                vec![int("s_suppkey"), int("s_nationkey")],
                10_000,
                vec![col(10_000, 1, 10_000), col(25, 0, 24)],
            ),
        ];
        for (name, fields, rows, cols) in tables {
            c.register_table(name, Arc::new(Schema::new(fields)));
            c.set_statistics(
                name,
                TableStatistics {
                    row_count: rows,
                    columns: cols,
                },
            )
            .unwrap();
        }
        c
    }

    const Q5_LIKE: &str = "SELECT n_name, SUM(o_totalprice) FROM lineitem, orders, customer, supplier, nation, region \
        WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey AND l_suppkey = s_suppkey \
        AND c_nationkey = s_nationkey AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey \
        AND r_name = 'ASIA' GROUP BY n_name";

    fn optimized(catalog: &MemoryCatalog, sql: &str) -> LogicalPlan {
        let ctx = OptimizerContext {
            catalog: Some(catalog),
        };
        let plan = SqlToRel::new(catalog).sql_to_plan(sql).unwrap();
        let plan = PredicatePushdown.rewrite(&plan, &ctx).unwrap();
        let plan = JoinReorder.rewrite(&plan, &ctx).unwrap();
        ProjectionPushdown.rewrite(&plan, &ctx).unwrap()
    }

    /// Indentation depth of the line that scans `table`.
    fn scan_depth(plan: &LogicalPlan, table: &str) -> usize {
        let text = plan.to_string();
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("TableScan: {table} ")))
            .unwrap_or_else(|| panic!("no scan of {table} in\n{text}"));
        line.len() - line.trim_start().len()
    }

    #[test]
    fn dp_starts_from_the_selective_small_relations() {
        let catalog = tpch_like();
        let plan = optimized(&catalog, Q5_LIKE);
        // the filtered region (1 row) is joined first: it is the deepest scan
        let region = scan_depth(&plan, "region");
        for t in ["nation", "customer", "orders", "lineitem", "supplier"] {
            assert!(
                scan_depth(&plan, t) <= region,
                "{t} is deeper than region:\n{plan}"
            );
        }
        // lineitem is never joined directly with orders before being reduced by supplier
        assert!(
            scan_depth(&plan, "lineitem") > scan_depth(&plan, "customer"),
            "{plan}"
        );
    }

    #[test]
    fn dp_is_never_worse_than_written_order_or_greedy() {
        let catalog = tpch_like();
        let ctx = OptimizerContext {
            catalog: Some(&catalog),
        };
        let plan = SqlToRel::new(&catalog).sql_to_plan(Q5_LIKE).unwrap();
        let plan = PredicatePushdown.rewrite(&plan, &ctx).unwrap();
        // find the join region under Projection/Aggregate
        let mut region = &plan;
        while !is_inner_join(region) {
            region = region.inputs()[0];
        }
        let est = CardinalityEstimator::new(&catalog);
        let graph = join_graph(region, &est).unwrap();
        let dp = dp_best_tree(&graph).cost(&graph);
        let greedy = greedy_tree(&graph).cost(&graph);
        let written = syntactic_tree(graph.leaves.len()).cost(&graph);
        assert!(dp <= greedy + 1e-6, "dp={dp} greedy={greedy}");
        assert!(dp < written, "dp={dp} written={written}");
        // the written order starts with lineitem x orders: ~6M rows
        assert!(written > 6_000_000.0, "{written}");
    }

    #[test]
    fn cross_products_are_avoided_when_possible() {
        let catalog = tpch_like();
        // written as a cross product of nation and lineitem first
        let plan = optimized(
            &catalog,
            "SELECT COUNT(*) FROM nation, lineitem, supplier \
             WHERE l_suppkey = s_suppkey AND s_nationkey = n_nationkey",
        );
        assert!(!plan.to_string().contains("on=<cross>"), "{plan}");
    }

    #[test]
    fn keeps_output_column_order() {
        let catalog = tpch_like();
        let before = SqlToRel::new(&catalog)
            .sql_to_plan("SELECT * FROM lineitem, orders, customer WHERE l_orderkey = o_orderkey AND o_custkey = c_custkey")
            .unwrap();
        let after = optimized(&catalog, "SELECT * FROM lineitem, orders, customer WHERE l_orderkey = o_orderkey AND o_custkey = c_custkey");
        let names = |p: &LogicalPlan| p.schema().qualified_names();
        assert_eq!(names(&before), names(&after));
        assert!(catalog.statistics("lineitem").is_ok());
    }
}
