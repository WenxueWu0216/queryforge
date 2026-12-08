//! Literal rows (`VALUES`, and the single empty row of `SELECT` without `FROM`).

use std::sync::Arc;

use arrow::array::{new_null_array, ArrayRef};
use arrow::compute::{cast, concat};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;
use crate::physical_expr::PhysicalExpr;

#[derive(Debug, Clone)]
pub struct ValuesExec {
    rows: Vec<Vec<PhysicalExpr>>,
    schema: SchemaRef,
}

impl ValuesExec {
    pub fn new(rows: Vec<Vec<PhysicalExpr>>, schema: SchemaRef) -> Self {
        Self { rows, schema }
    }

    fn build(&self) -> Result<RecordBatch> {
        let one_row = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(1)),
        )?;
        let mut columns = Vec::with_capacity(self.schema.fields().len());
        for (i, field) in self.schema.fields().iter().enumerate() {
            let parts = self
                .rows
                .iter()
                .map(|row| {
                    let a = row[i].evaluate_to_array(&one_row)?;
                    Ok(if a.data_type() == field.data_type() {
                        a
                    } else if a.null_count() == a.len() {
                        new_null_array(field.data_type(), a.len())
                    } else {
                        cast(&a, field.data_type())?
                    })
                })
                .collect::<Result<Vec<ArrayRef>>>()?;
            let refs: Vec<&dyn arrow::array::Array> = parts.iter().map(|a| a.as_ref()).collect();
            columns.push(concat(&refs)?);
        }
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(self.rows.len())),
        )?)
    }
}

impl ExecutionPlan for ValuesExec {
    fn name(&self) -> &'static str {
        "ValuesExec"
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
        super::take_children::<0>(children)?;
        Ok(Arc::new(self.clone()))
    }
    fn details(&self) -> String {
        format!("rows={}", self.rows.len())
    }
    fn execute(&self) -> Result<BatchStream> {
        let batch = self.build()?;
        Ok(Box::new(std::iter::once(Ok(batch))))
    }
}
