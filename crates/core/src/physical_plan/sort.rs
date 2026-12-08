//! SortExec (full sort) and TopKExec (ORDER BY ... LIMIT k with bounded memory).

use std::sync::Arc;

use super::normalize_float_key;
use arrow::compute::{
    concat_batches, lexsort_to_indices, take_record_batch, SortColumn, SortOptions,
};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;

use super::{BatchStream, ExecutionPlan, BATCH_SIZE};
use crate::error::Result;
use crate::physical_expr::PhysicalExpr;

/// One ORDER BY key.
#[derive(Debug, Clone)]
pub struct PhysicalSortExpr {
    pub expr: PhysicalExpr,
    pub options: SortOptions,
}

impl std::fmt::Display for PhysicalSortExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dir = if self.options.descending {
            "DESC"
        } else {
            "ASC"
        };
        let nulls = if self.options.nulls_first {
            "NULLS FIRST"
        } else {
            "NULLS LAST"
        };
        write!(f, "{} {dir} {nulls}", self.expr)
    }
}

fn keys_display(keys: &[PhysicalSortExpr]) -> String {
    keys.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Sort `batch` by `keys`, keeping at most `limit` rows.
fn sort_batch(
    batch: &RecordBatch,
    keys: &[PhysicalSortExpr],
    limit: Option<usize>,
) -> Result<RecordBatch> {
    let columns = keys
        .iter()
        .map(|k| {
            Ok(SortColumn {
                values: normalize_float_key(k.expr.evaluate_to_array(batch)?),
                options: Some(k.options),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let indices = lexsort_to_indices(&columns, limit)?;
    Ok(take_record_batch(batch, &indices)?)
}

fn into_chunks(batch: RecordBatch) -> BatchStream {
    let n = batch.num_rows();
    let chunks: Vec<RecordBatch> = (0..n)
        .step_by(BATCH_SIZE)
        .map(|start| batch.slice(start, BATCH_SIZE.min(n - start)))
        .collect();
    Box::new(chunks.into_iter().map(Ok))
}

/// Buffers the whole input, then sorts it once.
#[derive(Debug, Clone)]
pub struct SortExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<PhysicalSortExpr>,
}

impl SortExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, keys: Vec<PhysicalSortExpr>) -> Self {
        Self { input, keys }
    }
}

impl ExecutionPlan for SortExec {
    fn name(&self) -> &'static str {
        "SortExec"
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
        format!("[{}]", keys_display(&self.keys))
    }
    fn execute(&self) -> Result<BatchStream> {
        let schema = self.input.schema();
        let batches = super::collect(self.input.as_ref())?;
        let all = concat_batches(&schema, &batches)?;
        Ok(into_chunks(sort_batch(&all, &self.keys, None)?))
    }
}

/// Keeps only the best `k` rows seen so far: memory is O(k + batch size), not O(input).
#[derive(Debug, Clone)]
pub struct TopKExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<PhysicalSortExpr>,
    k: usize,
}

impl TopKExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, keys: Vec<PhysicalSortExpr>, k: usize) -> Self {
        Self { input, keys, k }
    }
}

impl ExecutionPlan for TopKExec {
    fn name(&self) -> &'static str {
        "TopKExec"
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
        format!("k={}, [{}]", self.k, keys_display(&self.keys))
    }
    fn execute(&self) -> Result<BatchStream> {
        let schema = self.input.schema();
        let mut best = RecordBatch::new_empty(schema.clone());
        if self.k > 0 {
            for batch in self.input.execute()? {
                let batch = batch?;
                if batch.num_rows() == 0 {
                    continue;
                }
                // merge the current top-k with the new batch and keep the best k again
                let merged = concat_batches(&schema, [&best, &batch])?;
                best = sort_batch(&merged, &self.keys, Some(self.k))?;
            }
        }
        Ok(into_chunks(best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical_plan::collect;
    use crate::physical_plan::scan::MemoryExec;
    use arrow::array::{AsArray, Int64Array};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};

    fn input() -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
        let batches = [
            vec![Some(5), None, Some(1)],
            vec![Some(9), Some(3)],
            vec![Some(7), Some(2), Some(8)],
        ]
        .into_iter()
        .map(|v| RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(v))]).unwrap())
        .collect();
        Arc::new(MemoryExec::new("t", batches, schema.clone(), None, schema))
    }

    fn values(plan: &dyn ExecutionPlan) -> Vec<Option<i64>> {
        collect(plan)
            .unwrap()
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<Int64Type>()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn key(descending: bool, nulls_first: bool) -> Vec<PhysicalSortExpr> {
        vec![PhysicalSortExpr {
            expr: PhysicalExpr::Column {
                index: 0,
                name: "x".into(),
            },
            options: SortOptions {
                descending,
                nulls_first,
            },
        }]
    }

    #[test]
    fn full_sort_orders_nulls() {
        let sort = SortExec::new(input(), key(false, false));
        assert_eq!(
            values(&sort),
            [
                Some(1),
                Some(2),
                Some(3),
                Some(5),
                Some(7),
                Some(8),
                Some(9),
                None
            ]
        );
    }

    #[test]
    fn topk_across_batches_matches_full_sort_prefix() {
        let topk = TopKExec::new(input(), key(true, true), 3);
        assert_eq!(values(&topk), [None, Some(9), Some(8)]);
        let topk = TopKExec::new(input(), key(false, false), 4);
        assert_eq!(values(&topk), [Some(1), Some(2), Some(3), Some(5)]);
    }
}
