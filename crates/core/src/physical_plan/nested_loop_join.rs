//! NestedLoopJoinExec: joins without equality keys (cross joins, non-equi conditions).
//!
//! The right input is buffered; each left batch is joined against one right row at a
//! time, so the inner loop is still a vectorized operation over a whole left batch.

use std::sync::Arc;

use arrow::array::{new_null_array, Array, ArrayRef, AsArray, UInt32Array};
use arrow::compute::{concat_batches, take};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use super::{BatchStream, ExecutionPlan};
use crate::error::{QfError, Result};
use crate::physical_expr::PhysicalExpr;

#[derive(Debug, Clone)]
pub struct NestedLoopJoinExec {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    /// Join condition over [left columns, right columns]; `None` = cross join.
    filter: Option<PhysicalExpr>,
    /// Keep unmatched left rows (LEFT JOIN) or not (INNER JOIN).
    preserve_left: bool,
    schema: SchemaRef,
}

impl NestedLoopJoinExec {
    pub fn new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        filter: Option<PhysicalExpr>,
        preserve_left: bool,
        schema: SchemaRef,
    ) -> Self {
        Self {
            left,
            right,
            filter,
            preserve_left,
            schema,
        }
    }
}

fn gather(batch: &RecordBatch, idx: &UInt32Array) -> Result<Vec<ArrayRef>> {
    batch
        .columns()
        .iter()
        .map(|c| Ok(take(c.as_ref(), idx, None)?))
        .collect()
}

/// Join one left batch with the whole buffered right side.
fn join_batch(
    left: &RecordBatch,
    right: &RecordBatch,
    filter: Option<&PhysicalExpr>,
    preserve_left: bool,
    schema: &SchemaRef,
) -> Result<RecordBatch> {
    let n = left.num_rows();
    let mut left_idx: Vec<u32> = Vec::new();
    let mut right_idx: Vec<Option<u32>> = Vec::new();
    let mut matched = vec![false; n];
    for j in 0..right.num_rows() {
        // Pair every left row with right row j.
        let selected: Vec<u32> = match filter {
            None => (0..n as u32).collect(),
            Some(f) => {
                let repeated = UInt32Array::from(vec![j as u32; n]);
                let mut cols = left.columns().to_vec();
                cols.extend(gather(right, &repeated)?);
                let candidates = RecordBatch::try_new_with_options(
                    schema.clone(),
                    cols,
                    &RecordBatchOptions::new().with_row_count(Some(n)),
                )?;
                let mask = f.evaluate_to_array(&candidates)?;
                if mask.data_type() != &arrow::datatypes::DataType::Boolean {
                    continue; // NULL condition matches nothing
                }
                let mask = mask.as_boolean();
                (0..n as u32)
                    .filter(|i| mask.is_valid(*i as usize) && mask.value(*i as usize))
                    .collect()
            }
        };
        for i in selected {
            matched[i as usize] = true;
            left_idx.push(i);
            right_idx.push(Some(j as u32));
        }
    }
    if preserve_left {
        for (i, m) in matched.iter().enumerate() {
            if !m {
                left_idx.push(i as u32);
                right_idx.push(None);
            }
        }
    }
    let rows = left_idx.len();
    let mut cols = gather(left, &UInt32Array::from(left_idx))?;
    if right.num_rows() == 0 {
        cols.extend(
            right
                .schema()
                .fields()
                .iter()
                .map(|f| new_null_array(f.data_type(), rows)),
        );
    } else {
        cols.extend(gather(right, &UInt32Array::from(right_idx))?);
    }
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        cols,
        &options,
    )?)
}

impl ExecutionPlan for NestedLoopJoinExec {
    fn name(&self) -> &'static str {
        "NestedLoopJoinExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![self.left.clone(), self.right.clone()]
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [left, right] = super::take_children(children)?;
        Ok(Arc::new(Self {
            left,
            right,
            ..self.clone()
        }))
    }
    fn details(&self) -> String {
        let kind = if self.preserve_left { "Left" } else { "Inner" };
        match &self.filter {
            Some(f) => format!("type={kind}, filter={f}"),
            None => format!("type={kind}, filter=<cross>"),
        }
    }
    fn execute(&self) -> Result<BatchStream> {
        let right_schema = self.right.schema();
        let right_batches = super::collect(self.right.as_ref())?;
        let right = concat_batches(&right_schema, &right_batches)?;
        if right.num_rows() > u32::MAX as usize {
            return Err(QfError::NotImplemented(
                "nested loop join input too large".into(),
            ));
        }
        let left = self.left.execute()?;
        let filter = self.filter.clone();
        let preserve_left = self.preserve_left;
        let schema = self.schema.clone();
        Ok(Box::new(left.filter_map(move |batch| {
            let out =
                batch.and_then(|b| join_batch(&b, &right, filter.as_ref(), preserve_left, &schema));
            match out {
                Ok(b) if b.num_rows() == 0 => None,
                other => Some(other),
            }
        })))
    }
}
