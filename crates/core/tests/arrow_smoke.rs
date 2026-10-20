//! Smoke test: build a RecordBatch, round-trip it through Parquet.

use std::fs::File;
use std::sync::Arc;

use arrow::array::{Array, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

fn sample_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("price", DataType::Float64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("apple"), None, Some("cherry")])),
            Arc::new(Float64Array::from(vec![Some(1.5), Some(2.0), None])),
        ],
    )
    .expect("schema and columns must match")
}

#[test]
fn record_batch_basics() {
    let batch = sample_batch();
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(batch.num_columns(), 3);
    let names = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(names.is_null(1));
    assert_eq!(names.value(2), "cherry");
}

#[test]
fn parquet_round_trip() {
    let batch = sample_batch();
    let path = std::env::temp_dir().join("queryforge_smoke.parquet");

    let file = File::create(&path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let file = File::open(&path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();

    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0], batch);
}
