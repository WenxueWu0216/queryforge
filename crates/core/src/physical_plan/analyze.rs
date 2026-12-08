//! EXPLAIN ANALYZE: run a plan with every operator wrapped in a `MetricsExec` that counts
//! output rows and batches and measures time spent inside the operator.
//!
//! Operators are pull-based, so the time measured around an operator's `next()` includes
//! the time its children spend producing input. "self" time subtracts the children's
//! inclusive time, leaving the work done by the operator itself.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use arrow::datatypes::SchemaRef;

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;

#[derive(Debug, Default)]
pub struct OperatorMetrics {
    elapsed_ns: AtomicU64,
    output_rows: AtomicU64,
    output_batches: AtomicU64,
}

impl OperatorMetrics {
    pub fn elapsed_ms(&self) -> f64 {
        self.elapsed_ns.load(Ordering::Relaxed) as f64 / 1e6
    }
    pub fn output_rows(&self) -> u64 {
        self.output_rows.load(Ordering::Relaxed)
    }
    pub fn output_batches(&self) -> u64 {
        self.output_batches.load(Ordering::Relaxed)
    }
    fn add_time(&self, start: Instant) {
        self.elapsed_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Transparent wrapper that records metrics for `inner`.
#[derive(Debug)]
pub struct MetricsExec {
    inner: Arc<dyn ExecutionPlan>,
    metrics: Arc<OperatorMetrics>,
    /// The optimizer's row estimate for this operator, if it has one.
    estimated_rows: Option<f64>,
}

impl MetricsExec {
    pub fn metrics(&self) -> &OperatorMetrics {
        &self.metrics
    }
}

impl ExecutionPlan for MetricsExec {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        self.inner.children()
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(MetricsExec {
            inner: self.inner.with_new_children(children)?,
            metrics: Arc::new(OperatorMetrics::default()),
            estimated_rows: self.estimated_rows,
        }))
    }
    fn details(&self) -> String {
        self.inner.details()
    }
    fn execute(&self) -> Result<BatchStream> {
        let start = Instant::now();
        let mut stream = self.inner.execute()?;
        self.metrics.add_time(start);
        let metrics = self.metrics.clone();
        Ok(Box::new(std::iter::from_fn(move || {
            let start = Instant::now();
            let next = stream.next();
            metrics.add_time(start);
            if let Some(Ok(batch)) = &next {
                metrics
                    .output_rows
                    .fetch_add(batch.num_rows() as u64, Ordering::Relaxed);
                metrics.output_batches.fetch_add(1, Ordering::Relaxed);
            }
            next
        })))
    }
    fn as_metrics(&self) -> Option<&MetricsExec> {
        Some(self)
    }
}

/// Wrap every operator of `plan` (bottom-up) in a `MetricsExec`. `estimates` maps the
/// address of an operator in the original plan to the optimizer's row estimate.
pub fn instrument(
    plan: &Arc<dyn ExecutionPlan>,
    estimates: &HashMap<usize, f64>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let children = plan
        .children()
        .iter()
        .map(|c| instrument(c, estimates))
        .collect::<Result<Vec<_>>>()?;
    let inner = if children.is_empty() {
        plan.clone()
    } else {
        plan.with_new_children(children)?
    };
    Ok(Arc::new(MetricsExec {
        inner,
        metrics: Arc::new(OperatorMetrics::default()),
        estimated_rows: estimates.get(&plan_address(plan)).copied(),
    }))
}

/// Identity of an operator in a plan (its allocation address).
pub fn plan_address(plan: &Arc<dyn ExecutionPlan>) -> usize {
    Arc::as_ptr(plan) as *const () as usize
}

fn format_rows(rows: f64) -> String {
    if rows >= 1e6 {
        format!("{:.2}M", rows / 1e6)
    } else if rows >= 1e4 {
        format!("{:.1}K", rows / 1e3)
    } else {
        format!("{rows:.0}")
    }
}

/// Indented plan with per-operator metrics (after the plan has run).
pub fn display_analyzed(plan: &dyn ExecutionPlan) -> String {
    fn inclusive_ms(p: &dyn ExecutionPlan) -> f64 {
        p.as_metrics().map_or(0.0, |m| m.metrics.elapsed_ms())
    }
    fn walk(p: &dyn ExecutionPlan, depth: usize, lines: &mut Vec<String>) {
        let details = p.details();
        let mut line = if details.is_empty() {
            p.name().to_string()
        } else {
            format!("{}: {details}", p.name())
        };
        if let Some(m) = p.as_metrics() {
            let total = m.metrics.elapsed_ms();
            let children: f64 = p.children().iter().map(|c| inclusive_ms(c.as_ref())).sum();
            let estimate = m
                .estimated_rows
                .map_or("-".to_string(), |e| format_rows(e.round()));
            line.push_str(&format!(
                "  [est_rows={estimate} rows={} batches={} time={total:.2}ms self={:.2}ms]",
                m.metrics.output_rows(),
                m.metrics.output_batches(),
                (total - children).max(0.0)
            ));
        }
        lines.push(format!("{}{line}", "  ".repeat(depth)));
        for child in p.children() {
            walk(child.as_ref(), depth + 1, lines);
        }
    }
    let mut lines = Vec::new();
    walk(plan, 0, &mut lines);
    lines.join("\n")
}
