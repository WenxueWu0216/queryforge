//! Table and column statistics used by the cost model: row count, NULL count, min/max,
//! and the number of distinct values (NDV) estimated with HyperLogLog.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::kernels::aggregate::{max, max_string, min, min_string};
use arrow::datatypes::{DataType, Date32Type, Decimal128Type, Float64Type, Int64Type, SchemaRef};

use crate::catalog::{TableEntry, TableSource};
use crate::database::scan::StorageScanExec;
use crate::error::Result;
use crate::expr::ScalarValue;
use crate::physical_plan::scan::{CsvExec, MemoryExec, ParquetExec};
use crate::physical_plan::ExecutionPlan;

/// HyperLogLog distinct-count sketch with 2^14 one-byte registers (~0.8% standard error).
#[derive(Debug, Clone)]
pub struct HyperLogLog {
    registers: Vec<u8>,
}

const HLL_P: u32 = 14;
const HLL_M: usize = 1 << HLL_P;

impl Default for HyperLogLog {
    fn default() -> Self {
        Self {
            registers: vec![0; HLL_M],
        }
    }
}

impl HyperLogLog {
    /// Add a 64-bit hash of a value.
    pub fn add_hash(&mut self, hash: u64) {
        // first P bits pick the register, the rest give the rank (position of the first 1-bit)
        let index = (hash >> (64 - HLL_P)) as usize;
        let rest = (hash << HLL_P) | (1 << (HLL_P - 1));
        let rank = rest.leading_zeros() as u8 + 1;
        if rank > self.registers[index] {
            self.registers[index] = rank;
        }
    }

    /// Estimated number of distinct hashes added.
    pub fn estimate(&self) -> f64 {
        let m = HLL_M as f64;
        let alpha = 0.7213 / (1.0 + 1.079 / m);
        let sum: f64 = self.registers.iter().map(|r| 2f64.powi(-(*r as i32))).sum();
        let raw = alpha * m * m / sum;
        let zeros = self.registers.iter().filter(|r| **r == 0).count();
        if raw <= 2.5 * m && zeros > 0 {
            m * (m / zeros as f64).ln() // linear counting for small cardinalities
        } else {
            raw
        }
    }
}

/// 64-bit finalizer from MurmurHash3: spreads input bits over the whole word.
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

/// FNV-1a over bytes, then mixed. Deterministic across runs (unlike a random-seeded hasher),
/// so estimates and EXPLAIN output are reproducible.
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

/// Statistics of one column.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStatistics {
    pub null_count: u64,
    /// Estimated number of distinct non-NULL values.
    pub distinct_count: u64,
    pub min: Option<ScalarValue>,
    pub max: Option<ScalarValue>,
}

/// Statistics of a table.
#[derive(Debug, Clone, PartialEq)]
pub struct TableStatistics {
    pub row_count: u64,
    pub columns: Vec<ColumnStatistics>,
}

/// Accumulates statistics for one column, batch by batch.
struct ColumnStatsBuilder {
    data_type: DataType,
    hll: HyperLogLog,
    nulls: u64,
    min: Option<ScalarValue>,
    max: Option<ScalarValue>,
}

fn pick(
    current: Option<ScalarValue>,
    candidate: Option<ScalarValue>,
    want_less: bool,
) -> Option<ScalarValue> {
    match (current, candidate) {
        (None, c) => c,
        (c, None) => c,
        (Some(a), Some(b)) => {
            let b_better = match (&a, &b) {
                (ScalarValue::Int64(x), ScalarValue::Int64(y)) => (y < x) == want_less && y != x,
                (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
                    (y < x) == want_less && y != x
                }
                (ScalarValue::Date32(x), ScalarValue::Date32(y)) => (y < x) == want_less && y != x,
                (ScalarValue::Decimal128(x, ..), ScalarValue::Decimal128(y, ..)) => {
                    (y < x) == want_less && y != x
                }
                (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => (y < x) == want_less && y != x,
                _ => false,
            };
            Some(if b_better { b } else { a })
        }
    }
}

impl ColumnStatsBuilder {
    fn new(data_type: DataType) -> Self {
        Self {
            data_type,
            hll: HyperLogLog::default(),
            nulls: 0,
            min: None,
            max: None,
        }
    }

    fn update(&mut self, array: &ArrayRef) {
        self.nulls += array.null_count() as u64;
        let (lo, hi) = match &self.data_type {
            DataType::Int64 => {
                let a = array.as_primitive::<Int64Type>();
                for v in a.iter().flatten() {
                    self.hll.add_hash(mix64(v as u64));
                }
                (
                    min(a).map(ScalarValue::Int64),
                    max(a).map(ScalarValue::Int64),
                )
            }
            DataType::Float64 => {
                let a = array.as_primitive::<Float64Type>();
                for v in a.iter().flatten() {
                    let v = if v == 0.0 { 0.0 } else { v }; // -0.0 == 0.0
                    self.hll.add_hash(mix64(v.to_bits()));
                }
                (
                    min(a).map(ScalarValue::Float64),
                    max(a).map(ScalarValue::Float64),
                )
            }
            DataType::Date32 => {
                let a = array.as_primitive::<Date32Type>();
                for v in a.iter().flatten() {
                    self.hll.add_hash(mix64(v as u64));
                }
                (
                    min(a).map(ScalarValue::Date32),
                    max(a).map(ScalarValue::Date32),
                )
            }
            DataType::Decimal128(p, scale) => {
                let a = array.as_primitive::<Decimal128Type>();
                for v in a.iter().flatten() {
                    self.hll
                        .add_hash(mix64(v as u64 ^ ((v >> 64) as u64).rotate_left(17)));
                }
                let (p, scale) = (*p, *scale);
                (
                    min(a).map(|v| ScalarValue::Decimal128(v, p, scale)),
                    max(a).map(|v| ScalarValue::Decimal128(v, p, scale)),
                )
            }
            DataType::Utf8 => {
                let a = array.as_string::<i32>();
                for v in a.iter().flatten() {
                    self.hll.add_hash(hash_bytes(v.as_bytes()));
                }
                (
                    min_string(a).map(|s| ScalarValue::Utf8(s.to_string())),
                    max_string(a).map(|s| ScalarValue::Utf8(s.to_string())),
                )
            }
            DataType::Boolean => {
                for v in array.as_boolean().iter().flatten() {
                    self.hll.add_hash(mix64(v as u64));
                }
                (None, None)
            }
            _ => (None, None),
        };
        self.min = pick(self.min.take(), lo, true);
        self.max = pick(self.max.take(), hi, false);
    }

    fn finish(self, rows: u64) -> ColumnStatistics {
        let non_null = rows - self.nulls;
        let distinct = (self.hll.estimate().round() as u64).min(non_null);
        ColumnStatistics {
            null_count: self.nulls,
            distinct_count: if non_null > 0 { distinct.max(1) } else { 0 },
            min: self.min,
            max: self.max,
        }
    }
}

/// Scan a table once and compute its statistics.
pub fn compute_statistics(entry: &TableEntry) -> Result<TableStatistics> {
    let schema: SchemaRef = entry.schema.clone();
    let scan: Arc<dyn ExecutionPlan> = match &entry.source {
        TableSource::Memory(batches) => Arc::new(MemoryExec::new(
            &entry.name,
            batches.clone(),
            schema.clone(),
            None,
            schema.clone(),
        )),
        TableSource::Csv {
            path,
            has_header,
            delimiter,
        } => Arc::new(CsvExec::new(
            path.clone(),
            *has_header,
            *delimiter,
            schema.clone(),
            None,
            schema.clone(),
        )),
        TableSource::Parquet { path } => Arc::new(ParquetExec::new(
            path.clone(),
            schema.clone(),
            None,
            schema.clone(),
        )),
        TableSource::Storage(t) => Arc::new(StorageScanExec::new(
            t.clone(),
            Arc::new(t.db.snapshot()),
            schema.clone(),
            None,
            schema.clone(),
        )),
    };
    let mut builders: Vec<ColumnStatsBuilder> = schema
        .fields()
        .iter()
        .map(|f| ColumnStatsBuilder::new(f.data_type().clone()))
        .collect();
    let mut rows = 0u64;
    for batch in scan.execute()? {
        let batch = batch?;
        rows += batch.num_rows() as u64;
        for (b, col) in builders.iter_mut().zip(batch.columns()) {
            b.update(col);
        }
    }
    Ok(TableStatistics {
        row_count: rows,
        columns: builders.into_iter().map(|b| b.finish(rows)).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;

    #[test]
    fn hll_is_accurate() {
        for n in [10u64, 1_000, 100_000] {
            let mut hll = HyperLogLog::default();
            for i in 0..n {
                hll.add_hash(mix64(i));
                hll.add_hash(mix64(i)); // duplicates must not count
            }
            let err = (hll.estimate() - n as f64).abs() / n as f64;
            assert!(err < 0.03, "n={n} estimate={} err={err}", hll.estimate());
        }
    }

    #[test]
    fn computes_column_statistics() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        let batch = |k: Vec<Option<i64>>, s: Vec<Option<&str>>| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(k)),
                    Arc::new(StringArray::from(s)),
                ],
            )
            .unwrap()
        };
        let entry = TableEntry {
            name: "t".into(),
            schema: schema.clone(),
            source: TableSource::Memory(vec![
                batch(
                    vec![Some(5), Some(1), None],
                    vec![Some("b"), Some("a"), Some("b")],
                ),
                batch(vec![Some(9), Some(1)], vec![None, Some("c")]),
            ]),
            statistics: Default::default(),
        };
        let stats = compute_statistics(&entry).unwrap();
        assert_eq!(stats.row_count, 5);
        let k = &stats.columns[0];
        assert_eq!((k.null_count, k.distinct_count), (1, 3));
        assert_eq!(
            (k.min.clone(), k.max.clone()),
            (Some(ScalarValue::Int64(1)), Some(ScalarValue::Int64(9)))
        );
        let s = &stats.columns[1];
        assert_eq!((s.null_count, s.distinct_count), (1, 3));
        assert_eq!(s.max, Some(ScalarValue::Utf8("c".into())));
    }
}
