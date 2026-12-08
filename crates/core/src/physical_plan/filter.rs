//! FilterExec: keep rows where the predicate is true.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;
use crate::physical_expr::PhysicalExpr;

#[derive(Debug, Clone)]
pub struct FilterExec {
    input: Arc<dyn ExecutionPlan>,
    predicate: PhysicalExpr,
}

impl FilterExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, predicate: PhysicalExpr) -> Self {
        Self { input, predicate }
    }
}

impl ExecutionPlan for FilterExec {
    fn name(&self) -> &'static str {
        "FilterExec"
    }
    fn schema(&self) -> SchemaRef {
        self.input.schema()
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
        format!("predicate={}", self.predicate)
    }
    fn execute(&self) -> Result<BatchStream> {
        let input = self.input.execute()?;
        let predicate = self.predicate.clone();
        Ok(Box::new(input.filter_map(move |batch| {
            let filtered = batch.and_then(|b| predicate.filter_batch(&b));
            match filtered {
                Ok(b) if b.num_rows() == 0 => None,
                other => Some(other),
            }
        })))
    }
}
