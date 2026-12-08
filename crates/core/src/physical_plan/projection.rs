//! ProjectionExec: compute output columns from expressions.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;
use crate::physical_expr::PhysicalExpr;

#[derive(Debug, Clone)]
pub struct ProjectionExec {
    input: Arc<dyn ExecutionPlan>,
    exprs: Vec<PhysicalExpr>,
    schema: SchemaRef,
}

impl ProjectionExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, exprs: Vec<PhysicalExpr>, schema: SchemaRef) -> Self {
        Self {
            input,
            exprs,
            schema,
        }
    }
}

/// Evaluate `exprs` on `batch` and assemble a batch with `schema`.
pub fn project_batch(
    batch: &RecordBatch,
    exprs: &[PhysicalExpr],
    schema: &SchemaRef,
) -> Result<RecordBatch> {
    let columns = exprs
        .iter()
        .map(|e| e.evaluate_to_array(batch))
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &options,
    )?)
}

impl ExecutionPlan for ProjectionExec {
    fn name(&self) -> &'static str {
        "ProjectionExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![self.input.clone()]
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = super::take_children(children)?;
        Ok(Arc::new(Self {
            input,
            ..self.clone()
        }))
    }
    fn details(&self) -> String {
        let items: Vec<String> = self
            .exprs
            .iter()
            .zip(self.schema.fields())
            .map(|(e, f)| format!("{e} as {}", f.name()))
            .collect();
        format!("exprs=[{}]", items.join(", "))
    }
    fn execute(&self) -> Result<BatchStream> {
        let input = self.input.execute()?;
        let exprs = self.exprs.clone();
        let schema = self.schema.clone();
        Ok(Box::new(
            input.map(move |b| project_batch(&b?, &exprs, &schema)),
        ))
    }
}
