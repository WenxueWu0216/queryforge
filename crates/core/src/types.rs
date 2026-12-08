//! Type coercion rules shared by the binder (type inference) and the physical planner
//! (which inserts the casts). Keeping them in one place guarantees that the type an
//! expression is declared to have is the type its kernel actually produces.

use arrow::datatypes::{DataType, IntervalUnit};

use crate::error::{QfError, Result};
use crate::expr::Operator;

/// Largest precision a Decimal128 can hold.
pub const MAX_DECIMAL_PRECISION: u8 = 38;

/// The interval type used for `INTERVAL '...'` literals.
pub const INTERVAL_TYPE: DataType = DataType::Interval(IntervalUnit::MonthDayNano);

/// Precision and scale of a decimal, treating Int64 as DECIMAL(19, 0).
pub fn decimal_parts(t: &DataType) -> Option<(u8, i8)> {
    match t {
        DataType::Decimal128(p, s) => Some((*p, *s)),
        DataType::Int64 => Some((19, 0)),
        _ => None,
    }
}

fn is_numeric(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Int64 | DataType::Float64 | DataType::Decimal128(..)
    )
}

/// Smallest decimal type that holds every value of both inputs (capped at 38 digits).
fn wider_decimal(l: &DataType, r: &DataType) -> DataType {
    let (p1, s1) = decimal_parts(l).unwrap_or((19, 0));
    let (p2, s2) = decimal_parts(r).unwrap_or((19, 0));
    let scale = s1.max(s2);
    let int_digits = (p1 as i16 - s1 as i16).max(p2 as i16 - s2 as i16);
    let precision = (int_digits + scale as i16).clamp(1, MAX_DECIMAL_PRECISION as i16) as u8;
    DataType::Decimal128(precision, scale)
}

/// The type two values are converted to before they are compared, or before they are
/// merged into one column (CASE branches, COALESCE, IN lists). `None` if incompatible.
pub fn common_type(l: &DataType, r: &DataType) -> Option<DataType> {
    if l == r {
        return Some(l.clone());
    }
    match (l, r) {
        (DataType::Null, other) | (other, DataType::Null) => Some(other.clone()),
        _ if is_numeric(l) && is_numeric(r) => {
            if *l == DataType::Float64 || *r == DataType::Float64 {
                Some(DataType::Float64)
            } else if matches!(l, DataType::Decimal128(..)) || matches!(r, DataType::Decimal128(..))
            {
                Some(wider_decimal(l, r))
            } else {
                Some(DataType::Int64)
            }
        }
        _ => None,
    }
}

/// Types for one arithmetic operation: what each operand is cast to, and the result type.
#[derive(Debug, Clone, PartialEq)]
pub struct ArithmeticTypes {
    pub left: DataType,
    pub right: DataType,
    pub result: DataType,
}

impl ArithmeticTypes {
    fn same(t: DataType) -> Self {
        Self {
            left: t.clone(),
            right: t.clone(),
            result: t,
        }
    }
}

/// Coercion for `l op r` where `op` is `+ - * / %`.
///
/// - integers stay integers; `/` truncates toward zero, as in PostgreSQL and SQLite;
/// - DECIMAL `+ - *` stay exact (Hive/Arrow precision rules), DECIMAL `/` and `%` give DOUBLE;
/// - anything with DOUBLE is DOUBLE;
/// - `date ± interval` is a date, `date - date` is a number of days.
pub fn arithmetic_types(l: &DataType, op: Operator, r: &DataType) -> Result<ArithmeticTypes> {
    use DataType::*;
    // NULL takes the type of the other side.
    let (l, r) = match (l, r) {
        (Null, Null) => (&Int64, &Int64),
        (Null, other) | (other, Null) => (other, other),
        _ => (l, r),
    };
    match (l, op, r) {
        (Date32, Operator::Plus | Operator::Minus, Interval(_)) => {
            return Ok(ArithmeticTypes {
                left: Date32,
                right: INTERVAL_TYPE,
                result: Date32,
            })
        }
        (Interval(_), Operator::Plus, Date32) => {
            return Ok(ArithmeticTypes {
                left: INTERVAL_TYPE,
                right: Date32,
                result: Date32,
            })
        }
        (Date32, Operator::Minus, Date32) => return Ok(ArithmeticTypes::same(Int64)),
        (Interval(_), Operator::Plus | Operator::Minus, Interval(_)) => {
            return Ok(ArithmeticTypes::same(INTERVAL_TYPE))
        }
        _ => {}
    }
    if !is_numeric(l) || !is_numeric(r) {
        return Err(QfError::Plan(format!("cannot apply {op} to {l} and {r}")));
    }
    let any_float = *l == Float64 || *r == Float64;
    let any_decimal = matches!(l, Decimal128(..)) || matches!(r, Decimal128(..));
    if any_float || (any_decimal && matches!(op, Operator::Divide | Operator::Modulo)) {
        return Ok(ArithmeticTypes::same(Float64));
    }
    if !any_decimal {
        return Ok(ArithmeticTypes::same(Int64));
    }
    let (p1, s1) = decimal_parts(l).expect("numeric");
    let (p2, s2) = decimal_parts(r).expect("numeric");
    let result = match op {
        Operator::Plus | Operator::Minus => {
            let scale = s1.max(s2);
            let int_digits = (p1 as i16 - s1 as i16).max(p2 as i16 - s2 as i16);
            let precision = (scale as i16 + int_digits + 1).min(MAX_DECIMAL_PRECISION as i16);
            Decimal128(precision as u8, scale)
        }
        Operator::Multiply => {
            let scale = s1 as i16 + s2 as i16;
            if scale > MAX_DECIMAL_PRECISION as i16 {
                return Ok(ArithmeticTypes::same(Float64));
            }
            let precision = (p1 as u16 + p2 as u16 + 1).min(MAX_DECIMAL_PRECISION as u16);
            Decimal128(precision as u8, scale as i8)
        }
        _ => unreachable!("divide and modulo handled above"),
    };
    Ok(ArithmeticTypes {
        left: Decimal128(p1, s1),
        right: Decimal128(p2, s2),
        result,
    })
}

/// Convert the types readers may produce (Int32, Utf8View, ...) to the small set the
/// engine computes with: Boolean, Int64, Float64, Decimal128, Utf8, Date32.
pub fn canonical_type(t: &DataType) -> DataType {
    use DataType::*;
    match t {
        Int8 | Int16 | Int32 | UInt8 | UInt16 | UInt32 => Int64,
        Float16 | Float32 => Float64,
        Utf8View | LargeUtf8 => Utf8,
        Decimal32(p, s) | Decimal64(p, s) => Decimal128(*p, *s),
        Date64 => Date32,
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::*;

    #[test]
    fn decimal_arithmetic_follows_arrow_rules() {
        let d = Decimal128(15, 2);
        let t = arithmetic_types(&Int64, Operator::Minus, &d).unwrap();
        assert_eq!(t.result, Decimal128(22, 2));
        let t = arithmetic_types(&d, Operator::Multiply, &d).unwrap();
        assert_eq!(t.result, Decimal128(31, 4));
        let t = arithmetic_types(&d, Operator::Divide, &d).unwrap();
        assert_eq!(t.result, Float64);
        let t = arithmetic_types(&d, Operator::Plus, &Float64).unwrap();
        assert_eq!(t.result, Float64);
    }

    #[test]
    fn common_types() {
        assert_eq!(
            common_type(&Decimal128(15, 2), &Decimal128(3, 3)),
            Some(Decimal128(16, 3))
        );
        assert_eq!(
            common_type(&Int64, &Decimal128(3, 2)),
            Some(Decimal128(21, 2))
        );
        assert_eq!(common_type(&Utf8, &Int64), None);
        assert_eq!(common_type(&Null, &Date32), Some(Date32));
    }

    #[test]
    fn date_interval_arithmetic() {
        let t = arithmetic_types(&Date32, Operator::Minus, &INTERVAL_TYPE).unwrap();
        assert_eq!(t.result, Date32);
        let t = arithmetic_types(&Date32, Operator::Minus, &Date32).unwrap();
        assert_eq!(t.result, Int64);
        assert!(arithmetic_types(&Date32, Operator::Multiply, &INTERVAL_TYPE).is_err());
    }
}
