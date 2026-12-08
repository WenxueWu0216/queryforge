//! Scan of a stored table through a read view (snapshot or transaction).

use std::fmt;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Builder};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use super::rowcodec::RowDecoder;
use super::{row_id_of, table_range, ReadView, StorageTable};
use crate::error::Result;
use crate::physical_plan::{BatchStream, ExecutionPlan, BATCH_SIZE};

#[derive(Clone)]
pub struct StorageScanExec {
    table: Arc<StorageTable>,
    view: Arc<dyn ReadView>,
    /// Table columns (plus `_rowid` when the table was opened for DML).
    source_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
}

impl fmt::Debug for StorageScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StorageScanExec({})", self.table.name)
    }
}

impl StorageScanExec {
    pub fn new(
        table: Arc<StorageTable>,
        view: Arc<dyn ReadView>,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            table,
            view,
            source_schema,
            projection,
            schema,
        }
    }
}

impl ExecutionPlan for StorageScanExec {
    fn name(&self) -> &'static str {
        "StorageScanExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        crate::physical_plan::take_children::<0>(children)?;
        Ok(Arc::new(self.clone()))
    }
    fn details(&self) -> String {
        let mut s = format!("table={}", self.table.name);
        if let Some(p) = &self.projection {
            let names: Vec<&str> = p
                .iter()
                .map(|i| self.source_schema.field(*i).name().as_str())
                .collect();
            s.push_str(&format!(", projection=[{}]", names.join(", ")));
        }
        s
    }
    fn execute(&self) -> Result<BatchStream> {
        let ncols = self.table.schema.fields().len();
        let projection: Vec<usize> = self
            .projection
            .clone()
            .unwrap_or_else(|| (0..self.source_schema.fields().len()).collect());
        let table_cols: Vec<usize> = projection.iter().copied().filter(|i| *i < ncols).collect();
        let wants_rowid = projection.contains(&ncols);
        let types: Vec<DataType> = self
            .table
            .schema
            .fields()
            .iter()
            .map(|f| f.data_type().clone())
            .collect();
        let mut decoder = RowDecoder::new(types, &table_cols);
        let (start, end) = table_range(self.table.id);
        let mut rows = self.view.scan(&start, &end);
        let schema = self.schema.clone();
        let mut done = false;
        Ok(Box::new(std::iter::from_fn(move || {
            if done {
                return None;
            }
            let mut n = 0usize;
            let mut row_ids = Int64Builder::new();
            let result = (|| -> Result<Option<RecordBatch>> {
                while n < BATCH_SIZE {
                    let Some(kv) = rows.next() else {
                        done = true;
                        break;
                    };
                    let (key, value) = kv?;
                    decoder.push(&value)?;
                    if wants_rowid {
                        row_ids.append_value(row_id_of(&key)? as i64);
                    }
                    n += 1;
                }
                if n == 0 {
                    return Ok(None);
                }
                let mut decoded = decoder.finish().into_iter();
                let mut row_id_col = Some(Arc::new(row_ids.finish()) as ArrayRef);
                let columns: Vec<ArrayRef> = projection
                    .iter()
                    .map(|i| {
                        if *i == ncols {
                            row_id_col.take().expect("_rowid projected once")
                        } else {
                            decoded.next().expect("one decoded column per table column")
                        }
                    })
                    .collect();
                Ok(Some(RecordBatch::try_new_with_options(
                    schema.clone(),
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(n)),
                )?))
            })();
            match result {
                Ok(Some(b)) => Some(Ok(b)),
                Ok(None) => None,
                Err(e) => {
                    done = true;
                    Some(Err(e))
                }
            }
        })))
    }
}
