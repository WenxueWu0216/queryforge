//! Leaf operators that read table data.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::compute::cast;
use arrow::csv::ReaderBuilder;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::ProjectionMask;

use super::{BatchStream, ExecutionPlan, BATCH_SIZE};
use crate::error::{QfError, Result};

/// Re-label a batch with the plan's schema (same columns, canonical field names and
/// nullability), casting columns a file stores with a narrower type (e.g. Int32 -> Int64).
fn with_schema(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(c, f)| {
            if c.data_type() == f.data_type() {
                Ok(c.clone())
            } else {
                Ok(cast(c, f.data_type())?)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(schema.clone(), columns)?)
}

/// Ask the Parquet reader to decode string columns as plain Utf8 (instead of Utf8View),
/// which avoids a cast per batch.
fn parquet_reader_metadata(file: &File) -> Result<ArrowReaderMetadata> {
    let metadata = ArrowReaderMetadata::load(file, ArrowReaderOptions::new())?;
    let schema = metadata.schema();
    let is_view = |t: &DataType| matches!(t, DataType::Utf8View | DataType::LargeUtf8);
    if !schema.fields().iter().any(|f| is_view(f.data_type())) {
        return Ok(metadata);
    }
    let hinted: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| {
            let f = f.as_ref().clone();
            if is_view(f.data_type()) {
                f.with_data_type(DataType::Utf8)
            } else {
                f
            }
        })
        .collect();
    let options = ArrowReaderOptions::new().with_schema(Arc::new(Schema::new(hinted)));
    Ok(ArrowReaderMetadata::try_new(
        metadata.metadata().clone(),
        options,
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
#[derive(Debug, Clone)]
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
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        super::take_children::<0>(children)?;
        Ok(Arc::new(self.clone()))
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
#[derive(Debug, Clone)]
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
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        super::take_children::<0>(children)?;
        Ok(Arc::new(self.clone()))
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
#[derive(Debug, Clone)]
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
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        super::take_children::<0>(children)?;
        Ok(Arc::new(self.clone()))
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
        let metadata = parquet_reader_metadata(&file)?;
        let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
            .with_batch_size(BATCH_SIZE);
        if let Some(p) = &self.projection {
            let mask = ProjectionMask::roots(builder.parquet_schema(), p.iter().copied());
            builder = builder.with_projection(mask);
        }
        let reader = builder.build()?;
        let schema = self.schema.clone();
        Ok(Box::new(reader.map(move |b| with_schema(b?, &schema))))
    }
}
