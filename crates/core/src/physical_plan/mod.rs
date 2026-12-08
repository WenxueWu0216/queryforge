//! Physical operators. Each operator pulls RecordBatches from its children and
//! produces RecordBatches: a pipelined, vectorized iterator model.

use std::fmt::Debug;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray};
use arrow::datatypes::{Float64Type, SchemaRef};
use arrow::record_batch::RecordBatch;

use crate::error::{QfError, Result};

pub mod aggregate;
pub mod analyze;
pub mod filter;
pub mod hash_join;
pub mod limit;
pub mod nested_loop_join;
pub mod projection;
pub mod scan;
pub mod sort;
pub mod values;

/// SQL treats -0.0 and 0.0 as equal, but their bit patterns (and Arrow's row encoding and
/// total-order sort) differ. Key columns for grouping, joining and sorting go through this.
pub(crate) fn normalize_float_key(a: ArrayRef) -> ArrayRef {
    match a.as_primitive_opt::<Float64Type>() {
        Some(f) => Arc::new(f.unary::<_, Float64Type>(|x| x + 0.0)),
        None => a,
    }
}

/// Target number of rows per batch produced by scans.
pub const BATCH_SIZE: usize = 8192;

/// A stream of batches produced by an operator.
pub type BatchStream = Box<dyn Iterator<Item = Result<RecordBatch>> + Send>;

/// A node in a physical plan.
pub trait ExecutionPlan: Debug + Send + Sync {
    /// Operator name, e.g. `FilterExec`.
    fn name(&self) -> &'static str;

    /// Output schema. Column `i` corresponds to column `i` of the logical node.
    fn schema(&self) -> SchemaRef;

    /// Child operators.
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>>;

    /// The same operator over new children (same number and order as `children()`).
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>>;

    /// Operator-specific details for EXPLAIN (without the name).
    fn details(&self) -> String;

    /// Start executing and return the output stream.
    fn execute(&self) -> Result<BatchStream>;

    /// The metrics wrapper, if this operator is one (EXPLAIN ANALYZE).
    fn as_metrics(&self) -> Option<&analyze::MetricsExec> {
        None
    }
}

/// Unpack exactly `N` children for `with_new_children`.
pub(crate) fn take_children<const N: usize>(
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> Result<[Arc<dyn ExecutionPlan>; N]> {
    let n = children.len();
    children
        .try_into()
        .map_err(|_| QfError::Internal(format!("expected {N} children, got {n}")))
}

/// Indented physical plan, one operator per line.
pub fn display_plan(plan: &dyn ExecutionPlan) -> String {
    let mut lines = Vec::new();
    fn walk(p: &dyn ExecutionPlan, depth: usize, lines: &mut Vec<String>) {
        let details = p.details();
        let line = if details.is_empty() {
            p.name().to_string()
        } else {
            format!("{}: {details}", p.name())
        };
        lines.push(format!("{}{line}", "  ".repeat(depth)));
        for child in p.children() {
            walk(child.as_ref(), depth + 1, lines);
        }
    }
    walk(plan, 0, &mut lines);
    lines.join("\n")
}

/// Run a plan to completion and gather all non-empty output batches.
pub fn collect(plan: &dyn ExecutionPlan) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::new();
    for batch in plan.execute()? {
        let batch = batch?;
        if batch.num_rows() > 0 {
            out.push(batch);
        }
    }
    Ok(out)
}
