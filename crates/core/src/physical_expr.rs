//! Physical expressions: logical `Expr`s bound to column positions and evaluated
//! one RecordBatch at a time with Arrow compute kernels.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Datum, Scalar};
use arrow::compute::kernels::zip::zip;
use arrow::compute::kernels::{boolean, cmp, comparison, numeric};
use arrow::compute::{cast, filter_record_batch, prep_null_mask_filter};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;

use crate::error::{QfError, Result};
use crate::expr::{Expr, Operator, ScalarFunc, ScalarValue};
use crate::functions;
use crate::schema::QfSchema;
use crate::types::{arithmetic_types, common_type};

/// Result of evaluating an expression on a batch: a full column or a single constant.
/// Keeping constants as scalars avoids materializing `n` copies of a literal.
#[derive(Debug, Clone)]
pub enum ColumnarValue {
    Array(ArrayRef),
    Scalar(ScalarValue, DataType),
}

impl ColumnarValue {
    /// Turn -0.0 into 0.0: Arrow compares floats by total order, SQL says they are equal.
    fn normalize_zero(self) -> Self {
        match self {
            ColumnarValue::Scalar(ScalarValue::Float64(v), t) => {
                ColumnarValue::Scalar(ScalarValue::Float64(v + 0.0), t)
            }
            ColumnarValue::Array(a) => {
                ColumnarValue::Array(crate::physical_plan::normalize_float_key(a))
            }
            other => other,
        }
    }

    /// Materialize as an array of `num_rows` rows.
    pub fn into_array(self, num_rows: usize) -> Result<ArrayRef> {
        match self {
            ColumnarValue::Array(a) => Ok(a),
            ColumnarValue::Scalar(v, t) => v.to_array_of_type(num_rows, &t),
        }
    }

    fn data_type(&self) -> DataType {
        match self {
            ColumnarValue::Array(a) => a.data_type().clone(),
            ColumnarValue::Scalar(_, t) => t.clone(),
        }
    }

    /// Arrow `Datum`: either a full array or a length-1 array flagged as a scalar.
    fn to_datum(&self) -> Result<Box<dyn Datum>> {
        Ok(match self {
            ColumnarValue::Array(a) => Box::new(a.clone()),
            ColumnarValue::Scalar(v, t) => Box::new(Scalar::new(v.to_array_of_type(1, t)?)),
        })
    }

    fn is_scalar(&self) -> bool {
        matches!(self, ColumnarValue::Scalar(..))
    }
}

/// A bound, type-coerced expression tree.
#[derive(Debug, Clone)]
pub enum PhysicalExpr {
    Column {
        index: usize,
        name: String,
    },
    Literal(ScalarValue, DataType),
    Binary {
        left: Box<PhysicalExpr>,
        op: Operator,
        right: Box<PhysicalExpr>,
    },
    Not(Box<PhysicalExpr>),
    Negative(Box<PhysicalExpr>),
    IsNull(Box<PhysicalExpr>),
    IsNotNull(Box<PhysicalExpr>),
    Like {
        expr: Box<PhysicalExpr>,
        pattern: Box<PhysicalExpr>,
        negated: bool,
    },
    InList {
        expr: Box<PhysicalExpr>,
        list: Vec<PhysicalExpr>,
        negated: bool,
    },
    Cast {
        expr: Box<PhysicalExpr>,
        to: DataType,
    },
    /// Branches are already cast to `data_type`.
    Case {
        when_then: Vec<(PhysicalExpr, PhysicalExpr)>,
        else_expr: Option<Box<PhysicalExpr>>,
        data_type: DataType,
    },
    ScalarFunction {
        func: ScalarFunc,
        args: Vec<PhysicalExpr>,
        return_type: DataType,
    },
}

/// Common type two operands are cast to before a comparison.
pub(crate) fn comparison_type(l: &DataType, r: &DataType) -> Result<DataType> {
    common_type(l, r).ok_or_else(|| QfError::Plan(format!("cannot compare {l} with {r}")))
}

pub(crate) fn cast_if_needed(expr: PhysicalExpr, from: &DataType, to: &DataType) -> PhysicalExpr {
    if from == to {
        return expr;
    }
    // Cast literals once, at planning time.
    if let PhysicalExpr::Literal(v, _) = &expr {
        if v.is_null() {
            return PhysicalExpr::Literal(ScalarValue::Null, to.clone());
        }
        if let Ok(array) = v.to_array_of_type(1, to) {
            if let Ok(converted) = ScalarValue::try_from_array(&array, 0) {
                if !converted.is_null() {
                    return PhysicalExpr::Literal(converted, to.clone());
                }
            }
        }
    }
    PhysicalExpr::Cast {
        expr: Box::new(expr),
        to: to.clone(),
    }
}

/// Compile a logical expression against the schema of the operator's input.
pub fn create_physical_expr(expr: &Expr, schema: &QfSchema) -> Result<PhysicalExpr> {
    let compile = |e: &Expr| create_physical_expr(e, schema).map(Box::new);
    Ok(match expr {
        Expr::Column(c) => PhysicalExpr::Column {
            index: schema.index_of_column(c)?,
            name: c.name.clone(),
        },
        Expr::Literal(v) => PhysicalExpr::Literal(v.clone(), v.data_type()),
        Expr::Alias(e, _) => create_physical_expr(e, schema)?,
        Expr::BinaryExpr { left, op, right } => {
            let lt = left.data_type(schema)?;
            let rt = right.data_type(schema)?;
            let (l_target, r_target) = if op.is_logical() {
                (DataType::Boolean, DataType::Boolean)
            } else if op.is_comparison() {
                let t = comparison_type(&lt, &rt)?;
                (t.clone(), t)
            } else {
                let t = arithmetic_types(&lt, *op, &rt)?;
                (t.left, t.right)
            };
            let l = cast_if_needed(create_physical_expr(left, schema)?, &lt, &l_target);
            let r = cast_if_needed(create_physical_expr(right, schema)?, &rt, &r_target);
            PhysicalExpr::Binary {
                left: Box::new(l),
                op: *op,
                right: Box::new(r),
            }
        }
        Expr::Not(e) => {
            let t = e.data_type(schema)?;
            let inner = cast_if_needed(create_physical_expr(e, schema)?, &t, &DataType::Boolean);
            PhysicalExpr::Not(Box::new(inner))
        }
        Expr::Negative(e) => PhysicalExpr::Negative(compile(e)?),
        Expr::IsNull(e) => PhysicalExpr::IsNull(compile(e)?),
        Expr::IsNotNull(e) => PhysicalExpr::IsNotNull(compile(e)?),
        Expr::Between {
            expr: e,
            negated,
            low,
            high,
        } => {
            // x BETWEEN a AND b  ==  x >= a AND x <= b
            let range = Expr::BinaryExpr {
                left: Box::new(Expr::BinaryExpr {
                    left: e.clone(),
                    op: Operator::GtEq,
                    right: low.clone(),
                }),
                op: Operator::And,
                right: Box::new(Expr::BinaryExpr {
                    left: e.clone(),
                    op: Operator::LtEq,
                    right: high.clone(),
                }),
            };
            let compiled = create_physical_expr(&range, schema)?;
            if *negated {
                PhysicalExpr::Not(Box::new(compiled))
            } else {
                compiled
            }
        }
        Expr::Like {
            expr: e,
            negated,
            pattern,
        } => PhysicalExpr::Like {
            expr: compile(e)?,
            pattern: compile(pattern)?,
            negated: *negated,
        },
        Expr::InList {
            expr: e,
            list,
            negated,
        } => {
            let et = e.data_type(schema)?;
            let mut target = et.clone();
            for item in list {
                target = comparison_type(&target, &item.data_type(schema)?)?;
            }
            let compiled_list = list
                .iter()
                .map(|item| {
                    let t = item.data_type(schema)?;
                    Ok(cast_if_needed(
                        create_physical_expr(item, schema)?,
                        &t,
                        &target,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            PhysicalExpr::InList {
                expr: Box::new(cast_if_needed(
                    create_physical_expr(e, schema)?,
                    &et,
                    &target,
                )),
                list: compiled_list,
                negated: *negated,
            }
        }
        Expr::Cast { expr: e, data_type } => {
            let from = e.data_type(schema)?;
            cast_if_needed(create_physical_expr(e, schema)?, &from, data_type)
        }
        Expr::Case {
            when_then,
            else_expr,
        } => {
            let data_type = expr.data_type(schema)?;
            let branch = |e: &Expr| -> Result<PhysicalExpr> {
                let t = e.data_type(schema)?;
                Ok(cast_if_needed(
                    create_physical_expr(e, schema)?,
                    &t,
                    &data_type,
                ))
            };
            let when_then = when_then
                .iter()
                .map(|(w, t)| {
                    let wt = w.data_type(schema)?;
                    let w =
                        cast_if_needed(create_physical_expr(w, schema)?, &wt, &DataType::Boolean);
                    Ok((w, branch(t)?))
                })
                .collect::<Result<Vec<_>>>()?;
            let else_expr = else_expr
                .as_deref()
                .map(|e| branch(e).map(Box::new))
                .transpose()?;
            PhysicalExpr::Case {
                when_then,
                else_expr,
                data_type,
            }
        }
        Expr::ScalarFunction {
            func: ScalarFunc::NullIf,
            args,
        } => {
            // NULLIF(a, b) == CASE WHEN a = b THEN NULL ELSE a END
            let rewritten = Expr::Case {
                when_then: vec![(
                    Expr::BinaryExpr {
                        left: Box::new(args[0].clone()),
                        op: Operator::Eq,
                        right: Box::new(args[1].clone()),
                    },
                    Expr::Literal(ScalarValue::Null),
                )],
                else_expr: Some(Box::new(args[0].clone())),
            };
            create_physical_expr(&rewritten, schema)?
        }
        Expr::ScalarFunction { func, args } => {
            let return_type = expr.data_type(schema)?;
            let types = args
                .iter()
                .map(|a| a.data_type(schema))
                .collect::<Result<Vec<_>>>()?;
            // COALESCE merges its arguments into one column; everything else takes its
            // arguments as they are (NULL literals get the type the function expects).
            let compiled = args
                .iter()
                .zip(&types)
                .enumerate()
                .map(|(i, (a, t))| {
                    let target = match func {
                        ScalarFunc::Coalesce => return_type.clone(),
                        _ if *t != DataType::Null => t.clone(),
                        ScalarFunc::Substring | ScalarFunc::Round if i > 0 => DataType::Int64,
                        ScalarFunc::Abs | ScalarFunc::Round => return_type.clone(),
                        ScalarFunc::DatePart(_) => DataType::Date32,
                        _ => DataType::Utf8,
                    };
                    Ok(cast_if_needed(create_physical_expr(a, schema)?, t, &target))
                })
                .collect::<Result<Vec<_>>>()?;
            PhysicalExpr::ScalarFunction {
                func: *func,
                args: compiled,
                return_type,
            }
        }
        Expr::OuterColumn { .. }
        | Expr::Exists { .. }
        | Expr::InSubquery { .. }
        | Expr::ScalarSubquery(_) => {
            return Err(QfError::NotImplemented(format!(
                "subquery expression in this position (could not decorrelate): {expr}"
            )))
        }
        Expr::AggregateFunction { .. } => {
            return Err(QfError::Internal(format!(
                "aggregate {expr} must be planned by an aggregate operator"
            )))
        }
    })
}

fn as_boolean(v: ColumnarValue, num_rows: usize) -> Result<BooleanArray> {
    let array = v.into_array(num_rows)?;
    match array.data_type() {
        DataType::Boolean => Ok(array.as_boolean().clone()),
        DataType::Null => Ok(BooleanArray::new_null(num_rows)),
        other => Err(QfError::Internal(format!(
            "expected boolean array, got {other}"
        ))),
    }
}

/// If every input was a scalar, the 1-row result is also a scalar.
fn wrap(result: ArrayRef, scalar: bool) -> Result<ColumnarValue> {
    if scalar {
        let t = result.data_type().clone();
        Ok(ColumnarValue::Scalar(
            ScalarValue::try_from_array(&result, 0)?,
            t,
        ))
    } else {
        Ok(ColumnarValue::Array(result))
    }
}

impl PhysicalExpr {
    /// Evaluate against one batch.
    pub fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let n = batch.num_rows();
        match self {
            PhysicalExpr::Column { index, .. } => {
                Ok(ColumnarValue::Array(batch.column(*index).clone()))
            }
            PhysicalExpr::Literal(v, t) => Ok(ColumnarValue::Scalar(v.clone(), t.clone())),
            PhysicalExpr::Binary { left, op, right } => {
                let l = left.evaluate(batch)?;
                let r = right.evaluate(batch)?;
                let scalar = l.is_scalar() && r.is_scalar();
                if op.is_logical() {
                    let (len, l, r) = if scalar { (1, l, r) } else { (n, l, r) };
                    let lb = as_boolean(l, len)?;
                    let rb = as_boolean(r, len)?;
                    let out = match op {
                        Operator::And => boolean::and_kleene(&lb, &rb)?,
                        _ => boolean::or_kleene(&lb, &rb)?,
                    };
                    return wrap(Arc::new(out), scalar);
                }
                if l.data_type() == DataType::Null || r.data_type() == DataType::Null {
                    let t = if op.is_comparison() {
                        DataType::Boolean
                    } else {
                        arithmetic_types(&l.data_type(), *op, &r.data_type())?.result
                    };
                    return Ok(ColumnarValue::Scalar(ScalarValue::Null, t));
                }
                let (l, r) = if op.is_comparison() {
                    (l.normalize_zero(), r.normalize_zero())
                } else {
                    (l, r)
                };
                let (ld, rd) = (l.to_datum()?, r.to_datum()?);
                let (ld, rd) = (ld.as_ref(), rd.as_ref());
                let out: ArrayRef = match op {
                    Operator::Eq => Arc::new(cmp::eq(ld, rd)?),
                    Operator::NotEq => Arc::new(cmp::neq(ld, rd)?),
                    Operator::Lt => Arc::new(cmp::lt(ld, rd)?),
                    Operator::LtEq => Arc::new(cmp::lt_eq(ld, rd)?),
                    Operator::Gt => Arc::new(cmp::gt(ld, rd)?),
                    Operator::GtEq => Arc::new(cmp::gt_eq(ld, rd)?),
                    Operator::Plus => numeric::add(ld, rd)?,
                    Operator::Minus => numeric::sub(ld, rd)?,
                    Operator::Multiply => numeric::mul(ld, rd)?,
                    Operator::Divide => numeric::div(ld, rd)?,
                    Operator::Modulo => numeric::rem(ld, rd)?,
                    Operator::And | Operator::Or => unreachable!("handled above"),
                };
                wrap(out, scalar)
            }
            PhysicalExpr::Not(e) => {
                let v = e.evaluate(batch)?;
                let scalar = v.is_scalar();
                let b = as_boolean(v, if scalar { 1 } else { n })?;
                wrap(Arc::new(boolean::not(&b)?), scalar)
            }
            PhysicalExpr::Negative(e) => {
                let v = e.evaluate(batch)?;
                let scalar = v.is_scalar();
                if v.data_type() == DataType::Null {
                    return Ok(v);
                }
                let a = v.into_array(if scalar { 1 } else { n })?;
                wrap(numeric::neg(&a)?, scalar)
            }
            PhysicalExpr::IsNull(e) | PhysicalExpr::IsNotNull(e) => {
                let v = e.evaluate(batch)?;
                let scalar = v.is_scalar();
                let a = v.into_array(if scalar { 1 } else { n })?;
                let out = if matches!(self, PhysicalExpr::IsNull(_)) {
                    boolean::is_null(&a)?
                } else {
                    boolean::is_not_null(&a)?
                };
                wrap(Arc::new(out), scalar)
            }
            PhysicalExpr::Like {
                expr,
                pattern,
                negated,
            } => {
                let v = expr.evaluate(batch)?;
                let p = pattern.evaluate(batch)?;
                let scalar = v.is_scalar() && p.is_scalar();
                if v.data_type() == DataType::Null || p.data_type() == DataType::Null {
                    return Ok(ColumnarValue::Scalar(ScalarValue::Null, DataType::Boolean));
                }
                let (vd, pd) = (v.to_datum()?, p.to_datum()?);
                let out = if *negated {
                    comparison::nlike(vd.as_ref(), pd.as_ref())?
                } else {
                    comparison::like(vd.as_ref(), pd.as_ref())?
                };
                wrap(Arc::new(out), scalar)
            }
            PhysicalExpr::InList {
                expr,
                list,
                negated,
            } => {
                // x IN (a, b) == x = a OR x = b, with SQL three-valued logic from or_kleene.
                let mut acc: Option<ColumnarValue> = None;
                for item in list {
                    let eq = PhysicalExpr::Binary {
                        left: expr.clone(),
                        op: Operator::Eq,
                        right: Box::new(item.clone()),
                    }
                    .evaluate(batch)?;
                    acc = Some(match acc {
                        None => eq,
                        Some(prev) => {
                            let scalar = prev.is_scalar() && eq.is_scalar();
                            let len = if scalar { 1 } else { n };
                            let out =
                                boolean::or_kleene(&as_boolean(prev, len)?, &as_boolean(eq, len)?)?;
                            wrap(Arc::new(out), scalar)?
                        }
                    });
                }
                let result = acc.unwrap_or(ColumnarValue::Scalar(
                    ScalarValue::Boolean(false),
                    DataType::Boolean,
                ));
                if *negated {
                    let scalar = result.is_scalar();
                    let b = as_boolean(result, if scalar { 1 } else { n })?;
                    wrap(Arc::new(boolean::not(&b)?), scalar)
                } else {
                    Ok(result)
                }
            }
            PhysicalExpr::Case {
                when_then,
                else_expr,
                data_type,
            } => {
                // Branches are evaluated over the whole batch; the first true WHEN wins,
                // so the masks are applied from the last branch to the first.
                let mut result = match else_expr {
                    Some(e) => e.evaluate(batch)?.into_array(n)?,
                    None => arrow::array::new_null_array(data_type, n),
                };
                for (when, then) in when_then.iter().rev() {
                    let mask = as_boolean(when.evaluate(batch)?, n)?;
                    let mask = if mask.null_count() > 0 {
                        prep_null_mask_filter(&mask)
                    } else {
                        mask
                    };
                    let then = then.evaluate(batch)?.to_datum()?;
                    result = zip(&mask, then.as_ref(), &result)?;
                }
                Ok(ColumnarValue::Array(result))
            }
            PhysicalExpr::ScalarFunction {
                func,
                args,
                return_type,
            } => {
                let values = args
                    .iter()
                    .map(|a| a.evaluate(batch))
                    .collect::<Result<Vec<_>>>()?;
                let scalar = values.iter().all(ColumnarValue::is_scalar);
                let len = if scalar { 1 } else { n };
                let arrays = values
                    .into_iter()
                    .map(|v| v.into_array(len))
                    .collect::<Result<Vec<_>>>()?;
                let out = functions::evaluate(*func, &arrays, return_type, len)?;
                wrap(out, scalar)
            }
            PhysicalExpr::Cast { expr, to } => {
                let v = expr.evaluate(batch)?;
                match v {
                    ColumnarValue::Scalar(s, _) if s.is_null() => {
                        Ok(ColumnarValue::Scalar(s, to.clone()))
                    }
                    ColumnarValue::Scalar(s, t) => {
                        let a = cast(&s.to_array_of_type(1, &t)?, to)?;
                        wrap(a, true)
                    }
                    ColumnarValue::Array(a) => Ok(ColumnarValue::Array(cast(&a, to)?)),
                }
            }
        }
    }

    /// Evaluate and materialize as a full column.
    pub fn evaluate_to_array(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        self.evaluate(batch)?.into_array(batch.num_rows())
    }

    /// Evaluate a predicate and keep only the rows where it is true (NULL counts as false).
    pub fn filter_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let mask = as_boolean(self.evaluate(batch)?, batch.num_rows())?;
        Ok(filter_record_batch(batch, &mask)?)
    }
}

impl fmt::Display for PhysicalExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PhysicalExpr::Column { index, name } => write!(f, "{name}@{index}"),
            PhysicalExpr::Literal(v, _) => write!(f, "{v}"),
            PhysicalExpr::Binary { left, op, right } => write!(f, "({left} {op} {right})"),
            PhysicalExpr::Not(e) => write!(f, "NOT {e}"),
            PhysicalExpr::Negative(e) => write!(f, "-{e}"),
            PhysicalExpr::IsNull(e) => write!(f, "{e} IS NULL"),
            PhysicalExpr::IsNotNull(e) => write!(f, "{e} IS NOT NULL"),
            PhysicalExpr::Like {
                expr,
                pattern,
                negated,
            } => {
                let not = if *negated { "NOT " } else { "" };
                write!(f, "{expr} {not}LIKE {pattern}")
            }
            PhysicalExpr::InList {
                expr,
                list,
                negated,
            } => {
                let not = if *negated { "NOT " } else { "" };
                let items: Vec<String> = list.iter().map(ToString::to_string).collect();
                write!(f, "{expr} {not}IN ({})", items.join(", "))
            }
            PhysicalExpr::Cast { expr, to } => write!(f, "CAST({expr} AS {to})"),
            PhysicalExpr::Case {
                when_then,
                else_expr,
                ..
            } => {
                write!(f, "CASE")?;
                for (w, t) in when_then {
                    write!(f, " WHEN {w} THEN {t}")?;
                }
                if let Some(e) = else_expr {
                    write!(f, " ELSE {e}")?;
                }
                write!(f, " END")
            }
            PhysicalExpr::ScalarFunction { func, args, .. } => {
                let items: Vec<String> = args.iter().map(ToString::to_string).collect();
                write!(f, "{func}({})", items.join(", "))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{binary, col, lit};
    use arrow::array::{Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};

    fn batch() -> (QfSchema, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Float64, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![Some(1), Some(2), None, Some(4)])),
                Arc::new(Float64Array::from(vec![
                    Some(0.5),
                    Some(2.0),
                    Some(3.0),
                    None,
                ])),
                Arc::new(StringArray::from(vec![
                    Some("apple"),
                    Some("banana"),
                    None,
                    Some("avocado"),
                ])),
            ],
        )
        .unwrap();
        (QfSchema::from_arrow("t", &schema).unwrap(), batch)
    }

    fn eval(e: &Expr) -> ArrayRef {
        let (schema, batch) = batch();
        create_physical_expr(e, &schema)
            .unwrap()
            .evaluate_to_array(&batch)
            .unwrap()
    }

    fn bools(a: &ArrayRef) -> Vec<Option<bool>> {
        a.as_boolean().iter().collect()
    }

    #[test]
    fn int_float_comparison_is_coerced() {
        let e = binary(col(Some("t"), "a"), Operator::Gt, col(Some("t"), "b"));
        assert_eq!(bools(&eval(&e)), vec![Some(true), Some(false), None, None]);
    }

    #[test]
    fn arithmetic_with_literal_stays_vectorized() {
        let e = binary(
            col(Some("t"), "a"),
            Operator::Multiply,
            lit(ScalarValue::Int64(10)),
        );
        let out = eval(&e);
        let v: Vec<Option<i64>> = out
            .as_primitive::<arrow::datatypes::Int64Type>()
            .iter()
            .collect();
        assert_eq!(v, vec![Some(10), Some(20), None, Some(40)]);
    }

    #[test]
    fn and_or_follow_three_valued_logic() {
        let a_gt_1 = binary(
            col(Some("t"), "a"),
            Operator::Gt,
            lit(ScalarValue::Int64(1)),
        );
        let and_false = binary(
            a_gt_1.clone(),
            Operator::And,
            lit(ScalarValue::Boolean(false)),
        );
        assert_eq!(bools(&eval(&and_false)), vec![Some(false); 4]);
        let or_true = binary(a_gt_1, Operator::Or, lit(ScalarValue::Boolean(true)));
        assert_eq!(bools(&eval(&or_true)), vec![Some(true); 4]);
    }

    #[test]
    fn like_and_in_list() {
        let like = Expr::Like {
            expr: Box::new(col(Some("t"), "s")),
            negated: false,
            pattern: Box::new(lit(ScalarValue::Utf8("a%".into()))),
        };
        assert_eq!(
            bools(&eval(&like)),
            vec![Some(true), Some(false), None, Some(true)]
        );
        let in_list = Expr::InList {
            expr: Box::new(col(Some("t"), "a")),
            list: vec![lit(ScalarValue::Int64(2)), lit(ScalarValue::Int64(4))],
            negated: true,
        };
        assert_eq!(
            bools(&eval(&in_list)),
            vec![Some(true), Some(false), None, Some(false)]
        );
    }

    #[test]
    fn between_and_is_null() {
        let between = Expr::Between {
            expr: Box::new(col(Some("t"), "b")),
            negated: false,
            low: Box::new(lit(ScalarValue::Int64(1))),
            high: Box::new(lit(ScalarValue::Int64(3))),
        };
        assert_eq!(
            bools(&eval(&between)),
            vec![Some(false), Some(true), Some(true), None]
        );
        let is_null = Expr::IsNull(Box::new(col(Some("t"), "s")));
        assert_eq!(
            bools(&eval(&is_null)),
            vec![Some(false), Some(false), Some(true), Some(false)]
        );
    }

    #[test]
    fn filter_drops_false_and_null_rows() {
        let (schema, batch) = batch();
        let pred = binary(
            col(Some("t"), "a"),
            Operator::GtEq,
            lit(ScalarValue::Int64(2)),
        );
        let out = create_physical_expr(&pred, &schema)
            .unwrap()
            .filter_batch(&batch)
            .unwrap();
        assert_eq!(out.num_rows(), 2);
    }
}
