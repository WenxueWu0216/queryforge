//! Kernels for the built-in scalar functions. Arguments arrive already cast to the types
//! `ScalarFunc::return_type` accepted; every function returns NULL for NULL input unless
//! noted (COALESCE).

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Decimal128Array, Float64Array, Int64Array, StringArray,
};
use arrow::compute::kernels::zip::zip;
use arrow::compute::{cast, date_part, is_not_null, DatePart};
use arrow::datatypes::{DataType, Decimal128Type, Float64Type, Int64Type};

use crate::error::{QfError, Result};
use crate::expr::{DateField, ScalarFunc};

fn strings(a: &ArrayRef) -> Result<&StringArray> {
    a.as_string_opt::<i32>()
        .ok_or_else(|| QfError::Internal(format!("expected Utf8, got {}", a.data_type())))
}

fn ints(a: &ArrayRef) -> Result<Int64Array> {
    Ok(cast(a, &DataType::Int64)?
        .as_primitive::<Int64Type>()
        .clone())
}

fn map_strings(a: &ArrayRef, f: impl Fn(&str) -> String) -> Result<ArrayRef> {
    let out: StringArray = strings(a)?.iter().map(|v| v.map(&f)).collect();
    Ok(Arc::new(out))
}

/// SQL `SUBSTRING(s FROM start FOR len)` on characters: positions before 1 are cut off,
/// so `SUBSTRING('abc' FROM 0 FOR 2)` is `'a'`.
fn substring(s: &str, start: i64, len: Option<i64>) -> Result<String> {
    let end = match len {
        Some(l) if l < 0 => {
            return Err(QfError::Plan(
                "negative substring length not allowed".into(),
            ))
        }
        Some(l) => start.saturating_add(l),
        None => i64::MAX,
    };
    let from = start.max(1);
    if end <= from {
        return Ok(String::new());
    }
    let skip = (from - 1) as usize;
    let take = (end - from) as usize;
    if s.is_ascii() {
        let begin = skip.min(s.len());
        let stop = begin.saturating_add(take).min(s.len());
        return Ok(s[begin..stop].to_string());
    }
    Ok(s.chars().skip(skip).take(take).collect())
}

/// Evaluate `func` over `args` (all of length `num_rows`).
pub fn evaluate(
    func: ScalarFunc,
    args: &[ArrayRef],
    return_type: &DataType,
    num_rows: usize,
) -> Result<ArrayRef> {
    let out: ArrayRef = match func {
        ScalarFunc::Substring => {
            let s = strings(&args[0])?;
            let start = ints(&args[1])?;
            let len = args.get(2).map(ints).transpose()?;
            let mut out = Vec::with_capacity(num_rows);
            for i in 0..num_rows {
                let len_null = len.as_ref().is_some_and(|l| l.is_null(i));
                if s.is_null(i) || start.is_null(i) || len_null {
                    out.push(None);
                    continue;
                }
                let l = len.as_ref().map(|l| l.value(i));
                out.push(Some(substring(s.value(i), start.value(i), l)?));
            }
            Arc::new(StringArray::from(out))
        }
        ScalarFunc::Upper => map_strings(&args[0], str::to_uppercase)?,
        ScalarFunc::Lower => map_strings(&args[0], str::to_lowercase)?,
        ScalarFunc::Trim => map_strings(&args[0], |s| s.trim_matches(' ').to_string())?,
        ScalarFunc::Ltrim => map_strings(&args[0], |s| s.trim_start_matches(' ').to_string())?,
        ScalarFunc::Rtrim => map_strings(&args[0], |s| s.trim_end_matches(' ').to_string())?,
        ScalarFunc::CharLength => {
            let out: Int64Array = strings(&args[0])?
                .iter()
                .map(|v| v.map(|s| s.chars().count() as i64))
                .collect();
            Arc::new(out)
        }
        ScalarFunc::Concat => {
            let (a, b) = (strings(&args[0])?, strings(&args[1])?);
            let out: StringArray = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| Some(format!("{}{}", x?, y?)))
                .collect();
            Arc::new(out)
        }
        ScalarFunc::Abs => match args[0].data_type() {
            DataType::Int64 => {
                let a = args[0].as_primitive::<Int64Type>();
                Arc::new(a.try_unary::<_, Int64Type, _>(|v| {
                    v.checked_abs().ok_or_else(|| {
                        arrow::error::ArrowError::ComputeError("integer overflow in ABS".into())
                    })
                })?)
            }
            DataType::Float64 => Arc::new(
                args[0]
                    .as_primitive::<Float64Type>()
                    .unary::<_, Float64Type>(f64::abs),
            ),
            DataType::Decimal128(p, s) => {
                let a: Decimal128Array = args[0]
                    .as_primitive::<Decimal128Type>()
                    .unary::<_, Decimal128Type>(i128::abs);
                Arc::new(a.with_precision_and_scale(*p, *s)?)
            }
            DataType::Null => args[0].clone(),
            other => return Err(QfError::Internal(format!("ABS over {other}"))),
        },
        ScalarFunc::Round => {
            let digits = args.get(1).map(ints).transpose()?;
            if *return_type == DataType::Int64 {
                args[0].clone()
            } else {
                let x = cast(&args[0], &DataType::Float64)?;
                let x = x.as_primitive::<Float64Type>();
                let out: Float64Array = (0..num_rows)
                    .map(|i| {
                        if x.is_null(i) || digits.as_ref().is_some_and(|d| d.is_null(i)) {
                            return None;
                        }
                        let d = digits.as_ref().map_or(0, |d| d.value(i)).clamp(-30, 30);
                        Some(round_float(x.value(i), d as i32))
                    })
                    .collect();
                Arc::new(out)
            }
        }
        ScalarFunc::Coalesce => {
            let mut result = args[0].clone();
            for next in &args[1..] {
                result = zip(&is_not_null(&result)?, &result, next)?;
            }
            result
        }
        ScalarFunc::DatePart(field) => {
            let part = match field {
                DateField::Year => DatePart::Year,
                DateField::Month => DatePart::Month,
                DateField::Day => DatePart::Day,
            };
            cast(&date_part(&args[0], part)?, &DataType::Int64)?
        }
        ScalarFunc::NullIf => {
            return Err(QfError::Internal(
                "NULLIF is planned as a CASE expression".into(),
            ))
        }
    };
    if out.data_type() == return_type {
        Ok(out)
    } else {
        Ok(cast(&out, return_type)?)
    }
}

/// ROUND for DOUBLE: half away from zero, with ties judged on the exact binary value, so
/// `ROUND(3.65, 1)` is 3.6 (3.65 is stored as 3.6499999...), as in SQLite.
fn round_float(x: f64, digits: i32) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if digits < 0 {
        let m = 10f64.powi(-digits);
        return (x / m).round() * m;
    }
    let m = 10f64.powi(digits);
    let scaled = x * m;
    // `x * m` is rounded, so only results within a few ulps of a .5 tie can be wrong.
    let frac = (scaled - scaled.trunc()).abs();
    if (frac - 0.5).abs() > 8.0 * f64::EPSILON * scaled.abs().max(1.0) {
        return scaled.round() / m;
    }
    // Near a tie: decide on the exact decimal expansion of x.
    let d = digits as usize;
    let text = format!("{:.*}", d + 40, x.abs());
    let (int_part, frac_part) = text.split_once('.').unwrap_or((&text, ""));
    let mut kept: Vec<u8> = int_part.bytes().chain(frac_part.bytes().take(d)).collect();
    if frac_part.as_bytes().get(d).is_some_and(|&c| c >= b'5') {
        // Increment the kept decimal digits, carrying.
        let mut i = kept.len();
        loop {
            if i == 0 {
                kept.insert(0, b'1');
                break;
            }
            i -= 1;
            if kept[i] == b'9' {
                kept[i] = b'0';
            } else {
                kept[i] += 1;
                break;
            }
        }
    }
    let split = kept.len() - d;
    let rounded = format!(
        "{}.{}",
        std::str::from_utf8(&kept[..split]).unwrap(),
        std::str::from_utf8(&kept[split..]).unwrap()
    );
    let v: f64 = rounded.parse().unwrap_or(scaled.round() / m);
    if x < 0.0 {
        -v
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn round_decides_ties_on_the_exact_value() {
        use super::round_float;
        assert_eq!(round_float(3.65, 1), 3.6); // stored as 3.64999...
        assert_eq!(round_float(-2.55, 1), -2.5); // -2.54999...
        assert_eq!(round_float(0.125, 2), 0.13); // exact tie: away from zero
        assert_eq!(round_float(-0.125, 2), -0.13);
        assert_eq!(round_float(2.5, 0), 3.0);
        assert_eq!(round_float(9.995, 2), 9.99); // 9.99499...
        assert_eq!(round_float(99.95, 1), 100.0); // 99.9500000000000028...
        assert_eq!(round_float(1250.0, -2), 1300.0);
        assert_eq!(round_float(1.23456, 3), 1.235);
    }

    use super::*;

    #[test]
    fn substring_follows_sql_positions() {
        assert_eq!(substring("hello", 1, Some(2)).unwrap(), "he");
        assert_eq!(substring("hello", 0, Some(2)).unwrap(), "h");
        assert_eq!(substring("hello", 4, None).unwrap(), "lo");
        assert_eq!(substring("hello", 9, Some(2)).unwrap(), "");
        assert_eq!(substring("héllo", 2, Some(2)).unwrap(), "él");
        assert!(substring("hello", 1, Some(-1)).is_err());
    }

    #[test]
    fn coalesce_picks_first_non_null() {
        let a: ArrayRef = Arc::new(Int64Array::from(vec![None, Some(2), None]));
        let b: ArrayRef = Arc::new(Int64Array::from(vec![Some(10), Some(20), None]));
        let out = evaluate(ScalarFunc::Coalesce, &[a, b], &DataType::Int64, 3).unwrap();
        let v: Vec<Option<i64>> = out.as_primitive::<Int64Type>().iter().collect();
        assert_eq!(v, vec![Some(10), Some(2), None]);
    }
}
