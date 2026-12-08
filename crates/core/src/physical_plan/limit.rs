//! LimitExec: skip `skip` rows, then emit at most `fetch` rows, and stop pulling early.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;

#[derive(Debug, Clone)]
pub struct LimitExec {
    input: Arc<dyn ExecutionPlan>,
    skip: usize,
    fetch: Option<usize>,
}

impl LimitExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, skip: usize, fetch: Option<usize>) -> Self {
        Self { input, skip, fetch }
    }
}

impl ExecutionPlan for LimitExec {
    fn name(&self) -> &'static str {
        "LimitExec"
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
        match self.fetch {
            Some(n) => format!("skip={}, fetch={n}", self.skip),
            None => format!("skip={}, fetch=None", self.skip),
        }
    }
    fn execute(&self) -> Result<BatchStream> {
        let mut input = self.input.execute()?;
        let mut to_skip = self.skip;
        let mut remaining = self.fetch.unwrap_or(usize::MAX);
        Ok(Box::new(std::iter::from_fn(move || {
            while remaining > 0 {
                let batch = match input.next()? {
                    Ok(b) => b,
                    Err(e) => return Some(Err(e)),
                };
                let n = batch.num_rows();
                if to_skip >= n {
                    to_skip -= n;
                    continue;
                }
                let take = (n - to_skip).min(remaining);
                let out = batch.slice(to_skip, take);
                to_skip = 0;
                remaining -= take;
                return Some(Ok(out));
            }
            None
        })))
    }
}
