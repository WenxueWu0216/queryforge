//! Row format for tables stored in the key-value engine.
//!
//! A row is the concatenation of its column values in schema order. Each value is a tag
//! byte (0 = NULL, 1 = present) followed by a fixed- or length-prefixed payload:
//! BIGINT and DOUBLE 8 bytes, DATE 4 bytes, BOOLEAN 1 byte, DECIMAL 16 bytes, VARCHAR a
//! u32 length and UTF-8 bytes. All little-endian.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanBuilder, Date32Builder, Decimal128Builder, Float64Builder,
    Int64Builder, StringBuilder,
};
use arrow::datatypes::{DataType, Date32Type, Decimal128Type, Float64Type, Int64Type};

use crate::error::{QfError, Result};

/// Column types a stored table can have.
pub fn is_supported(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Int64
            | DataType::Float64
            | DataType::Utf8
            | DataType::Boolean
            | DataType::Date32
            | DataType::Decimal128(_, _)
    )
}

/// Encode every row of `columns` (all the same length, types from `is_supported`).
pub fn encode_rows(columns: &[ArrayRef]) -> Result<Vec<Vec<u8>>> {
    let n = columns.first().map_or(0, |c| c.len());
    let mut rows: Vec<Vec<u8>> = (0..n).map(|_| Vec::with_capacity(64)).collect();
    for col in columns {
        macro_rules! fixed {
            ($t:ty) => {{
                let a = col.as_primitive::<$t>();
                for (i, row) in rows.iter_mut().enumerate() {
                    if a.is_null(i) {
                        row.push(0);
                    } else {
                        row.push(1);
                        row.extend_from_slice(&a.value(i).to_le_bytes());
                    }
                }
            }};
        }
        match col.data_type() {
            DataType::Int64 => fixed!(Int64Type),
            DataType::Float64 => fixed!(Float64Type),
            DataType::Date32 => fixed!(Date32Type),
            DataType::Decimal128(_, _) => fixed!(Decimal128Type),
            DataType::Boolean => {
                let a = col.as_boolean();
                for (i, row) in rows.iter_mut().enumerate() {
                    if a.is_null(i) {
                        row.push(0);
                    } else {
                        row.extend_from_slice(&[1, a.value(i) as u8]);
                    }
                }
            }
            DataType::Utf8 => {
                let a = col.as_string::<i32>();
                for (i, row) in rows.iter_mut().enumerate() {
                    if a.is_null(i) {
                        row.push(0);
                    } else {
                        let s = a.value(i).as_bytes();
                        row.push(1);
                        row.extend_from_slice(&(s.len() as u32).to_le_bytes());
                        row.extend_from_slice(s);
                    }
                }
            }
            other => {
                return Err(QfError::NotImplemented(format!(
                    "storing columns of type {other}"
                )))
            }
        }
    }
    Ok(rows)
}

enum ColumnBuilder {
    Int64(Int64Builder),
    Float64(Float64Builder),
    Date32(Date32Builder),
    Decimal(Decimal128Builder),
    Boolean(BooleanBuilder),
    Utf8(StringBuilder),
}

/// Decodes rows into Arrow columns, keeping only the projected columns.
pub struct RowDecoder {
    types: Vec<DataType>,
    /// For each table column, the output position if it is projected.
    output: Vec<Option<usize>>,
    builders: Vec<ColumnBuilder>,
}

fn corrupt(msg: &str) -> QfError {
    QfError::Internal(format!("corrupt stored row: {msg}"))
}

impl RowDecoder {
    /// `projection` lists table column indices in output order.
    pub fn new(types: Vec<DataType>, projection: &[usize]) -> Self {
        let mut output = vec![None; types.len()];
        for (pos, &i) in projection.iter().enumerate() {
            output[i] = Some(pos);
        }
        let builders = projection
            .iter()
            .map(|&i| match &types[i] {
                DataType::Int64 => ColumnBuilder::Int64(Int64Builder::new()),
                DataType::Float64 => ColumnBuilder::Float64(Float64Builder::new()),
                DataType::Date32 => ColumnBuilder::Date32(Date32Builder::new()),
                DataType::Decimal128(p, s) => ColumnBuilder::Decimal(
                    Decimal128Builder::new().with_data_type(DataType::Decimal128(*p, *s)),
                ),
                DataType::Boolean => ColumnBuilder::Boolean(BooleanBuilder::new()),
                _ => ColumnBuilder::Utf8(StringBuilder::new()),
            })
            .collect();
        Self {
            types,
            output,
            builders,
        }
    }

    pub fn push(&mut self, row: &[u8]) -> Result<()> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            let end = *pos + n;
            let s = row.get(*pos..end).ok_or_else(|| corrupt("truncated"))?;
            *pos = end;
            Ok(s)
        };
        for (i, t) in self.types.iter().enumerate() {
            let present = take(&mut pos, 1)?[0] == 1;
            let width = match t {
                DataType::Int64 | DataType::Float64 => 8,
                DataType::Date32 => 4,
                DataType::Decimal128(_, _) => 16,
                DataType::Boolean => 1,
                _ => {
                    if present {
                        u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize
                    } else {
                        0
                    }
                }
            };
            let bytes = if present { take(&mut pos, width)? } else { &[] };
            let Some(out) = self.output[i] else {
                continue;
            };
            macro_rules! put {
                ($b:expr, $v:expr) => {
                    if present {
                        $b.append_value($v)
                    } else {
                        $b.append_null()
                    }
                };
            }
            match &mut self.builders[out] {
                ColumnBuilder::Int64(b) => {
                    put!(b, i64::from_le_bytes(bytes.try_into().unwrap_or_default()))
                }
                ColumnBuilder::Float64(b) => {
                    put!(b, f64::from_le_bytes(bytes.try_into().unwrap_or_default()))
                }
                ColumnBuilder::Date32(b) => {
                    put!(b, i32::from_le_bytes(bytes.try_into().unwrap_or_default()))
                }
                ColumnBuilder::Decimal(b) => {
                    put!(b, i128::from_le_bytes(bytes.try_into().unwrap_or_default()))
                }
                ColumnBuilder::Boolean(b) => put!(b, bytes.first() == Some(&1)),
                ColumnBuilder::Utf8(b) => put!(
                    b,
                    std::str::from_utf8(bytes).map_err(|_| corrupt("invalid UTF-8"))?
                ),
            }
        }
        if pos != row.len() {
            return Err(corrupt("trailing bytes"));
        }
        Ok(())
    }

    /// The decoded columns so far; resets the builders.
    pub fn finish(&mut self) -> Vec<ArrayRef> {
        self.builders
            .iter_mut()
            .map(|b| -> ArrayRef {
                match b {
                    ColumnBuilder::Int64(b) => Arc::new(b.finish()),
                    ColumnBuilder::Float64(b) => Arc::new(b.finish()),
                    ColumnBuilder::Date32(b) => Arc::new(b.finish()),
                    ColumnBuilder::Decimal(b) => Arc::new(b.finish()),
                    ColumnBuilder::Boolean(b) => Arc::new(b.finish()),
                    ColumnBuilder::Utf8(b) => Arc::new(b.finish()),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, Date32Array, Decimal128Array, Float64Array, Int64Array, StringArray,
    };

    #[test]
    fn round_trip_with_nulls_and_projection() {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(1), None, Some(-3)])),
            Arc::new(StringArray::from(vec![Some("a"), Some(""), None])),
            Arc::new(Float64Array::from(vec![None, Some(2.5), Some(-0.0)])),
            Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
            Arc::new(Date32Array::from(vec![Some(19000), Some(-1), None])),
            Arc::new(
                Decimal128Array::from(vec![Some(12345), None, Some(-1)])
                    .with_precision_and_scale(12, 2)
                    .unwrap(),
            ),
        ];
        let types: Vec<DataType> = columns.iter().map(|c| c.data_type().clone()).collect();
        let rows = encode_rows(&columns).unwrap();
        let mut all = RowDecoder::new(types.clone(), &[0, 1, 2, 3, 4, 5]);
        for r in &rows {
            all.push(r).unwrap();
        }
        let decoded = all.finish();
        for (a, b) in decoded.iter().zip(&columns) {
            assert_eq!(a.as_ref(), b.as_ref());
        }
        let mut some = RowDecoder::new(types, &[5, 1]);
        for r in &rows {
            some.push(r).unwrap();
        }
        let decoded = some.finish();
        assert_eq!(decoded[0].as_ref(), columns[5].as_ref());
        assert_eq!(decoded[1].as_ref(), columns[1].as_ref());
        assert!(RowDecoder::new(vec![DataType::Int64], &[0])
            .push(&[1, 2, 3])
            .is_err());
    }
}
