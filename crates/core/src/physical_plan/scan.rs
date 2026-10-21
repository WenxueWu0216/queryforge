//! Leaf operators that read table data.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::csv::ReaderBuilder;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;

use super::{BatchStream, ExecutionPlan, BATCH_SIZE};
use crate::error::{QfError, Result};

/// Re-label a batch with the plan's schema (same columns, canonical field names/nullability).
fn with_schema(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new(
        schema.clone(),
        batch.columns().to_vec(),
    )?)
}

fn projection_names(file_schema: &SchemaRef, projection: &Option<Vec<usize>>) -> String {
    match projection {
        None => String::new(),
        Some(p) => {
            let names: Vec<&str> = p
                .iter()
                .map(|i| file_schema.field(*i).name().as_str())
                .collect();
            format!(", projection=[{}]", names.join(", "))
        }
    }
}

/// Scan of in-memory batches.
#[derive(Debug)]
pub struct MemoryExec {
    table: String,
    batches: Vec<RecordBatch>,
    projection: Option<Vec<usize>>,
    source_schema: SchemaRef,
    schema: SchemaRef,
}

impl MemoryExec {
    pub fn new(
        table: &str,
        batches: Vec<RecordBatch>,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            table: table.to_string(),
            batches,
            projection,
            source_schema,
            schema,
        }
    }
}

impl ExecutionPlan for MemoryExec {
    fn name(&self) -> &'static str {
        "MemoryExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn details(&self) -> String {
        format!(
            "table={}, batches={}{}",
            self.table,
            self.batches.len(),
            projection_names(&self.source_schema, &self.projection)
        )
    }
    fn execute(&self) -> Result<BatchStream> {
        let batches = self.batches.clone();
        let projection = self.projection.clone();
        let schema = self.schema.clone();
        Ok(Box::new(batches.into_iter().map(move |b| {
            let b = match &projection {
                Some(p) => b.project(p)?,
                None => b,
            };
            with_schema(b, &schema)
        })))
    }
}

/// Streaming CSV scan.
#[derive(Debug)]
pub struct CsvExec {
    path: PathBuf,
    has_header: bool,
    delimiter: u8,
    source_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
}

impl CsvExec {
    pub fn new(
        path: PathBuf,
        has_header: bool,
        delimiter: u8,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            path,
            has_header,
            delimiter,
            source_schema,
            projection,
            schema,
        }
    }
}

impl ExecutionPlan for CsvExec {
    fn name(&self) -> &'static str {
        "CsvExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn details(&self) -> String {
        format!(
            "file={}{}",
            self.path.display(),
            projection_names(&self.source_schema, &self.projection)
        )
    }
    fn execute(&self) -> Result<BatchStream> {
        let file = File::open(&self.path)
            .map_err(|e| QfError::Internal(format!("cannot open {}: {e}", self.path.display())))?;
        let mut builder = ReaderBuilder::new(self.source_schema.clone())
            .with_header(self.has_header)
            .with_delimiter(self.delimiter)
            .with_batch_size(BATCH_SIZE);
        if let Some(p) = &self.projection {
            builder = builder.with_projection(p.clone());
        }
        let reader = builder.build(file)?;
        let schema = self.schema.clone();
        Ok(Box::new(reader.map(move |b| with_schema(b?, &schema))))
    }
}

/// Streaming Parquet scan with column projection.
#[derive(Debug)]
pub struct ParquetExec {
    path: PathBuf,
    source_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
}

impl ParquetExec {
    pub fn new(
        path: PathBuf,
        source_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            path,
            source_schema,
            projection,
            schema,
        }
    }
}

impl ExecutionPlan for ParquetExec {
    fn name(&self) -> &'static str {
        "ParquetExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn details(&self) -> String {
        format!(
            "file={}{}",
            self.path.display(),
            projection_names(&self.source_schema, &self.projection)
        )
    }
    fn execute(&self) -> Result<BatchStream> {
        let file = File::open(&self.path)
            .map_err(|e| QfError::Internal(format!("cannot open {}: {e}", self.path.display())))?;
        let mut builder =
            ParquetRecordBatchReaderBuilder::try_new(file)?.with_batch_size(BATCH_SIZE);
        if let Some(p) = &self.projection {
            let mask = ProjectionMask::roots(builder.parquet_schema(), p.iter().copied());
            builder = builder.with_projection(mask);
        }
        let reader = builder.build()?;
        let schema = self.schema.clone();
        Ok(Box::new(reader.map(move |b| with_schema(b?, &schema))))
    }
}
