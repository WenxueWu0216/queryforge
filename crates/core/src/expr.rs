//! Logical expressions: the tree form of everything that appears in SELECT, WHERE, ON, ...

use std::fmt;
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, AsArray, BooleanArray, Date32Array, Decimal128Array,
    Float64Array, Int64Array, IntervalMonthDayNanoArray, StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{
    DataType, Date32Type, Decimal128Type, Field, Float64Type, Int64Type, IntervalMonthDayNano,
    IntervalMonthDayNanoType, IntervalUnit,
};

use crate::error::{QfError, Result};
use crate::logical_plan::LogicalPlan;
use crate::schema::{QfField, QfSchema};
use crate::types::{arithmetic_types, common_type, INTERVAL_TYPE, MAX_DECIMAL_PRECISION};

/// A constant value.
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue {
    Null,
    Boolean(bool),
    Int64(i64),
    Float64(f64),
    Utf8(String),
    /// Days since 1970-01-01.
    Date32(i32),
    /// Unscaled value, precision, scale: `Decimal128(12345, 10, 2)` is `123.45`.
    Decimal128(i128, u8, i8),
    /// `INTERVAL '...'`: months, days and nanoseconds are kept apart (a month has no fixed length).
    Interval(IntervalMonthDayNano),
}

impl ScalarValue {
    /// Arrow type of this constant.
    pub fn data_type(&self) -> DataType {
        match self {
            ScalarValue::Null => DataType::Null,
            ScalarValue::Boolean(_) => DataType::Boolean,
            ScalarValue::Int64(_) => DataType::Int64,
            ScalarValue::Float64(_) => DataType::Float64,
            ScalarValue::Utf8(_) => DataType::Utf8,
            ScalarValue::Date32(_) => DataType::Date32,
            ScalarValue::Decimal128(_, p, s) => DataType::Decimal128(*p, *s),
            ScalarValue::Interval(_) => INTERVAL_TYPE,
        }
    }

    /// True for SQL NULL.
    pub fn is_null(&self) -> bool {
        matches!(self, ScalarValue::Null)
    }

    /// A typed NULL is represented by `ScalarValue::Null`; arrays of it get the requested type.
    pub fn to_array(&self, len: usize) -> ArrayRef {
        match self {
            ScalarValue::Null => new_null_array(&DataType::Null, len),
            ScalarValue::Boolean(v) => Arc::new(BooleanArray::from(vec![*v; len])),
            ScalarValue::Int64(v) => Arc::new(Int64Array::from_value(*v, len)),
            ScalarValue::Float64(v) => Arc::new(Float64Array::from_value(*v, len)),
            ScalarValue::Utf8(v) => {
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(v, len)))
            }
            ScalarValue::Date32(v) => Arc::new(Date32Array::from_value(*v, len)),
            ScalarValue::Decimal128(v, p, s) => Arc::new(
                Decimal128Array::from_value(*v, len)
                    .with_precision_and_scale(*p, *s)
                    .expect("valid decimal type"),
            ),
            ScalarValue::Interval(v) => Arc::new(IntervalMonthDayNanoArray::from_value(*v, len)),
        }
    }

    /// Array of `len` copies of this value, cast to `data_type` (used for typed NULLs).
    pub fn to_array_of_type(&self, len: usize, data_type: &DataType) -> Result<ArrayRef> {
        if self.is_null() {
            return Ok(new_null_array(data_type, len));
        }
        let array = self.to_array(len);
        if array.data_type() == data_type {
            Ok(array)
        } else {
            Ok(cast(&array, data_type)?)
        }
    }

    /// Read element `i` of an array as a scalar.
    pub fn try_from_array(array: &dyn Array, i: usize) -> Result<Self> {
        if array.is_null(i) {
            return Ok(ScalarValue::Null);
        }
        Ok(match array.data_type() {
            DataType::Null => ScalarValue::Null,
            DataType::Boolean => ScalarValue::Boolean(array.as_boolean().value(i)),
            DataType::Int64 => ScalarValue::Int64(array.as_primitive::<Int64Type>().value(i)),
            DataType::Float64 => ScalarValue::Float64(array.as_primitive::<Float64Type>().value(i)),
            DataType::Utf8 => ScalarValue::Utf8(array.as_string::<i32>().value(i).to_string()),
            DataType::Date32 => ScalarValue::Date32(array.as_primitive::<Date32Type>().value(i)),
            DataType::Decimal128(p, s) => {
                ScalarValue::Decimal128(array.as_primitive::<Decimal128Type>().value(i), *p, *s)
            }
            DataType::Interval(IntervalUnit::MonthDayNano) => {
                ScalarValue::Interval(array.as_primitive::<IntervalMonthDayNanoType>().value(i))
            }
            other => {
                return Err(QfError::NotImplemented(format!("scalar of type {other}")));
            }
        })
    }
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScalarValue::Null => write!(f, "NULL"),
            ScalarValue::Boolean(b) => write!(f, "{b}"),
            ScalarValue::Int64(v) => write!(f, "{v}"),
            ScalarValue::Float64(v) => write!(f, "{v:?}"),
            ScalarValue::Utf8(s) => write!(f, "'{s}'"),
            ScalarValue::Date32(d) => match Date32Type::to_naive_date_opt(*d) {
                Some(date) => write!(f, "DATE '{date}'"),
                None => write!(f, "DATE({d})"),
            },
            ScalarValue::Decimal128(v, _, s) => write!(f, "{}", format_decimal(*v, *s)),
            ScalarValue::Interval(v) => {
                let mut parts = Vec::new();
                if v.months != 0 {
                    parts.push(format!("{} months", v.months));
                }
                if v.days != 0 || (v.months == 0 && v.nanoseconds == 0) {
                    parts.push(format!("{} days", v.days));
                }
                if v.nanoseconds != 0 {
                    parts.push(format!("{} ns", v.nanoseconds));
                }
                write!(f, "INTERVAL '{}'", parts.join(" "))
            }
        }
    }
}

/// `12345` with scale 2 -> `"123.45"`.
pub fn format_decimal(value: i128, scale: i8) -> String {
    if scale <= 0 {
        return (value * 10i128.pow((-scale) as u32)).to_string();
    }
    let digits = value.unsigned_abs().to_string();
    let scale = scale as usize;
    let padded = format!("{digits:0>width$}", width = scale + 1);
    let (int, frac) = padded.split_at(padded.len() - scale);
    let sign = if value < 0 { "-" } else { "" };
    format!("{sign}{int}.{frac}")
}

/// Parse an exact numeric literal such as `0.06` into (unscaled value, precision, scale).
/// `None` if it has an exponent or more than 38 significant digits.
pub fn parse_decimal(text: &str) -> Option<(i128, u8, i8)> {
    let (int, frac) = text.split_once('.').unwrap_or((text, ""));
    if int.is_empty() && frac.is_empty() {
        return None;
    }
    if !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let digits = format!("{int}{frac}");
    let significant = digits.trim_start_matches('0');
    let scale = frac.len();
    let precision = significant.len().max(scale).max(1);
    if precision > MAX_DECIMAL_PRECISION as usize {
        return None;
    }
    let value: i128 = if significant.is_empty() {
        0
    } else {
        significant.parse().ok()?
    };
    Some((value, precision as u8, scale as i8))
}

/// A (possibly qualified) column reference such as `o.o_orderkey`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Column {
    /// Table name or alias; `None` if the user wrote a bare column name.
    pub relation: Option<String>,
    /// Column name.
    pub name: String,
}

impl Column {
    /// `relation.name`.
    pub fn new(relation: Option<&str>, name: &str) -> Self {
        Self {
            relation: relation.map(str::to_string),
            name: name.to_string(),
        }
    }

    /// Unqualified column.
    pub fn from_name(name: &str) -> Self {
        Self::new(None, name)
    }
}

impl fmt::Display for Column {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.relation {
            Some(r) => write!(f, "{r}.{}", self.name),
            None => write!(f, "{}", self.name),
        }
    }
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operator {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    Minus,
    Multiply,
    Divide,
    Modulo,
    And,
    Or,
}

impl Operator {
    /// `=`, `<>`, `<`, `<=`, `>`, `>=`.
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
        )
    }

    /// `AND`, `OR`.
    pub fn is_logical(self) -> bool {
        matches!(self, Operator::And | Operator::Or)
    }
}

impl fmt::Display for Operator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Operator::Eq => "=",
            Operator::NotEq => "<>",
            Operator::Lt => "<",
            Operator::LtEq => "<=",
            Operator::Gt => ">",
            Operator::GtEq => ">=",
            Operator::Plus => "+",
            Operator::Minus => "-",
            Operator::Multiply => "*",
            Operator::Divide => "/",
            Operator::Modulo => "%",
            Operator::And => "AND",
            Operator::Or => "OR",
        };
        write!(f, "{s}")
    }
}

/// Supported aggregate functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateFunc {
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

impl AggregateFunc {
    /// Look up an aggregate by its (lowercase) SQL name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "count" => Some(AggregateFunc::Count),
            "sum" => Some(AggregateFunc::Sum),
            "avg" => Some(AggregateFunc::Avg),
            "min" => Some(AggregateFunc::Min),
            "max" => Some(AggregateFunc::Max),
            _ => None,
        }
    }
}

impl fmt::Display for AggregateFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            AggregateFunc::Count => "count",
            AggregateFunc::Sum => "sum",
            AggregateFunc::Avg => "avg",
            AggregateFunc::Min => "min",
            AggregateFunc::Max => "max",
        };
        write!(f, "{s}")
    }
}

/// Fields `EXTRACT` can take from a date.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DateField {
    Year,
    Month,
    Day,
}

/// Built-in scalar (row-by-row) functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarFunc {
    /// `SUBSTRING(s FROM start [FOR len])`, 1-based like SQL.
    Substring,
    Upper,
    Lower,
    /// Length in characters.
    CharLength,
    Trim,
    Ltrim,
    Rtrim,
    Abs,
    /// `ROUND(x [, digits])`.
    Round,
    /// First non-NULL argument.
    Coalesce,
    /// `NULLIF(a, b)`: NULL if a = b, else a.
    NullIf,
    /// `a || b`: NULL if either side is NULL.
    Concat,
    /// `EXTRACT(field FROM date)`.
    DatePart(DateField),
}

impl ScalarFunc {
    /// Look up a function by its (lowercase) SQL name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "substring" | "substr" => ScalarFunc::Substring,
            "upper" => ScalarFunc::Upper,
            "lower" => ScalarFunc::Lower,
            "length" | "char_length" | "character_length" => ScalarFunc::CharLength,
            "trim" => ScalarFunc::Trim,
            "ltrim" => ScalarFunc::Ltrim,
            "rtrim" => ScalarFunc::Rtrim,
            "abs" => ScalarFunc::Abs,
            "round" => ScalarFunc::Round,
            "coalesce" => ScalarFunc::Coalesce,
            "nullif" => ScalarFunc::NullIf,
            "concat" => ScalarFunc::Concat,
            _ => return None,
        })
    }

    /// Allowed number of arguments (inclusive range).
    fn arity(self) -> (usize, usize) {
        match self {
            ScalarFunc::Substring => (2, 3),
            ScalarFunc::Round => (1, 2),
            ScalarFunc::Coalesce => (1, usize::MAX),
            ScalarFunc::NullIf | ScalarFunc::Concat => (2, 2),
            _ => (1, 1),
        }
    }

    /// Result type for the given argument types (also checks argument types).
    pub fn return_type(self, args: &[DataType]) -> Result<DataType> {
        let (lo, hi) = self.arity();
        if args.len() < lo || args.len() > hi {
            return Err(type_err(format!(
                "{self} takes {lo}..{} arguments, got {}",
                if hi == usize::MAX {
                    "n".into()
                } else {
                    hi.to_string()
                },
                args.len()
            )));
        }
        let is_string = |t: &DataType| matches!(t, DataType::Utf8 | DataType::Null);
        let is_int = |t: &DataType| matches!(t, DataType::Int64 | DataType::Null);
        let numeric = |t: &DataType| t.is_numeric() || *t == DataType::Null;
        let ok = match self {
            ScalarFunc::Substring => is_string(&args[0]) && args[1..].iter().all(is_int),
            ScalarFunc::Upper
            | ScalarFunc::Lower
            | ScalarFunc::CharLength
            | ScalarFunc::Trim
            | ScalarFunc::Ltrim
            | ScalarFunc::Rtrim => is_string(&args[0]),
            ScalarFunc::Concat => args.iter().all(is_string),
            ScalarFunc::Abs => numeric(&args[0]),
            ScalarFunc::Round => numeric(&args[0]) && args[1..].iter().all(is_int),
            ScalarFunc::DatePart(_) => matches!(args[0], DataType::Date32 | DataType::Null),
            ScalarFunc::Coalesce | ScalarFunc::NullIf => true,
        };
        if !ok {
            let types: Vec<String> = args.iter().map(ToString::to_string).collect();
            return Err(type_err(format!(
                "{self} does not accept ({})",
                types.join(", ")
            )));
        }
        Ok(match self {
            ScalarFunc::Substring
            | ScalarFunc::Upper
            | ScalarFunc::Lower
            | ScalarFunc::Trim
            | ScalarFunc::Ltrim
            | ScalarFunc::Rtrim
            | ScalarFunc::Concat => DataType::Utf8,
            ScalarFunc::CharLength | ScalarFunc::DatePart(_) => DataType::Int64,
            ScalarFunc::Abs => match &args[0] {
                DataType::Null => DataType::Int64,
                t => t.clone(),
            },
            ScalarFunc::Round => match &args[0] {
                DataType::Int64 => DataType::Int64,
                _ => DataType::Float64,
            },
            ScalarFunc::Coalesce => {
                let mut t = DataType::Null;
                for a in args {
                    t = common_type(&t, a).ok_or_else(|| {
                        type_err(format!("COALESCE arguments {t} and {a} are incompatible"))
                    })?;
                }
                t
            }
            ScalarFunc::NullIf => {
                common_type(&args[0], &args[1]).ok_or_else(|| {
                    type_err(format!(
                        "NULLIF arguments {} and {} are incompatible",
                        args[0], args[1]
                    ))
                })?;
                args[0].clone()
            }
        })
    }
}

impl fmt::Display for ScalarFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ScalarFunc::Substring => "substring",
            ScalarFunc::Upper => "upper",
            ScalarFunc::Lower => "lower",
            ScalarFunc::CharLength => "char_length",
            ScalarFunc::Trim => "trim",
            ScalarFunc::Ltrim => "ltrim",
            ScalarFunc::Rtrim => "rtrim",
            ScalarFunc::Abs => "abs",
            ScalarFunc::Round => "round",
            ScalarFunc::Coalesce => "coalesce",
            ScalarFunc::NullIf => "nullif",
            ScalarFunc::Concat => "concat",
            ScalarFunc::DatePart(DateField::Year) => "extract_year",
            ScalarFunc::DatePart(DateField::Month) => "extract_month",
            ScalarFunc::DatePart(DateField::Day) => "extract_day",
        };
        write!(f, "{s}")
    }
}

/// A logical expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Column(Column),
    Literal(ScalarValue),
    Alias(Box<Expr>, String),
    BinaryExpr {
        left: Box<Expr>,
        op: Operator,
        right: Box<Expr>,
    },
    Not(Box<Expr>),
    Negative(Box<Expr>),
    IsNull(Box<Expr>),
    IsNotNull(Box<Expr>),
    Between {
        expr: Box<Expr>,
        negated: bool,
        low: Box<Expr>,
        high: Box<Expr>,
    },
    Like {
        expr: Box<Expr>,
        negated: bool,
        pattern: Box<Expr>,
    },
    InList {
        expr: Box<Expr>,
        list: Vec<Expr>,
        negated: bool,
    },
    Cast {
        expr: Box<Expr>,
        data_type: DataType,
    },
    /// `args` is empty for `COUNT(*)`.
    AggregateFunction {
        func: AggregateFunc,
        args: Vec<Expr>,
        distinct: bool,
    },
    /// A column of an enclosing query, referenced from inside a subquery (correlation).
    OuterColumn {
        column: Column,
        data_type: DataType,
        nullable: bool,
    },
    /// `[NOT] EXISTS (subquery)`.
    Exists {
        subquery: Arc<LogicalPlan>,
        negated: bool,
    },
    /// `expr [NOT] IN (subquery)`; the subquery returns one column.
    InSubquery {
        expr: Box<Expr>,
        subquery: Arc<LogicalPlan>,
        negated: bool,
    },
    /// `(subquery)` used as a value; returns one column and at most one row.
    ScalarSubquery(Arc<LogicalPlan>),
    /// Searched CASE: the first `when` that is true picks its `then`; otherwise `else_expr`
    /// (NULL if absent). A simple `CASE x WHEN v ...` is bound as `WHEN x = v`.
    Case {
        when_then: Vec<(Expr, Expr)>,
        else_expr: Option<Box<Expr>>,
    },
    ScalarFunction {
        func: ScalarFunc,
        args: Vec<Expr>,
    },
}

/// Split `a AND b AND c` into `[a, b, c]`.
pub fn split_conjunction(expr: &Expr) -> Vec<&Expr> {
    match expr {
        Expr::BinaryExpr {
            left,
            op: Operator::And,
            right,
        } => {
            let mut out = split_conjunction(left);
            out.extend(split_conjunction(right));
            out
        }
        Expr::Alias(inner, _) => split_conjunction(inner),
        other => vec![other],
    }
}

/// Combine predicates with AND (`None` for an empty list).
pub fn conjunction(exprs: impl IntoIterator<Item = Expr>) -> Option<Expr> {
    exprs.into_iter().reduce(|a, b| Expr::BinaryExpr {
        left: Box::new(a),
        op: Operator::And,
        right: Box::new(b),
    })
}

/// True if `expr` references at least one column and all of them resolve in `schema`.
pub fn refers_only_to(expr: &Expr, schema: &QfSchema) -> bool {
    let cols = expr.columns();
    !cols.is_empty() && cols.iter().all(|c| schema.index_of_column(c).is_ok())
}

/// Column reference by (optional) qualifier and name.
pub fn col(relation: Option<&str>, name: &str) -> Expr {
    Expr::Column(Column::new(relation, name))
}

/// Constant expression.
pub fn lit(value: ScalarValue) -> Expr {
    Expr::Literal(value)
}

/// `left op right`.
pub fn binary(left: Expr, op: Operator, right: Expr) -> Expr {
    Expr::BinaryExpr {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }
}

impl Expr {
    /// Wrap in `AS name`.
    pub fn alias(self, name: &str) -> Expr {
        Expr::Alias(Box::new(self), name.to_string())
    }

    /// Strip a top-level alias, if any.
    pub fn unalias(&self) -> &Expr {
        match self {
            Expr::Alias(inner, _) => inner,
            other => other,
        }
    }

    /// Name of the column this expression produces.
    pub fn output_name(&self) -> String {
        match self {
            Expr::Alias(_, name) => name.clone(),
            Expr::Column(c) => c.name.clone(),
            other => other.to_string(),
        }
    }

    /// Direct sub-expressions, left to right.
    pub fn children(&self) -> Vec<&Expr> {
        match self {
            Expr::Column(_)
            | Expr::Literal(_)
            | Expr::OuterColumn { .. }
            | Expr::Exists { .. }
            | Expr::ScalarSubquery(_) => vec![],
            Expr::InSubquery { expr, .. } => vec![expr.as_ref()],
            Expr::Alias(e, _)
            | Expr::Not(e)
            | Expr::Negative(e)
            | Expr::IsNull(e)
            | Expr::IsNotNull(e)
            | Expr::Cast { expr: e, .. } => vec![e.as_ref()],
            Expr::BinaryExpr { left, right, .. } => vec![left.as_ref(), right.as_ref()],
            Expr::Between {
                expr, low, high, ..
            } => vec![expr.as_ref(), low.as_ref(), high.as_ref()],
            Expr::Like { expr, pattern, .. } => vec![expr.as_ref(), pattern.as_ref()],
            Expr::InList { expr, list, .. } => {
                let mut v = vec![expr.as_ref()];
                v.extend(list.iter());
                v
            }
            Expr::AggregateFunction { args, .. } | Expr::ScalarFunction { args, .. } => {
                args.iter().collect()
            }
            Expr::Case {
                when_then,
                else_expr,
            } => {
                let mut v: Vec<&Expr> = when_then.iter().flat_map(|(w, t)| [w, t]).collect();
                v.extend(else_expr.as_deref());
                v
            }
        }
    }

    /// Same node, with its children replaced (same order as `children()`).
    pub fn with_new_children(&self, children: Vec<Expr>) -> Expr {
        let mut it = children.into_iter();
        let mut next = || Box::new(it.next().expect("child count mismatch"));
        match self {
            Expr::Column(_)
            | Expr::Literal(_)
            | Expr::OuterColumn { .. }
            | Expr::Exists { .. }
            | Expr::ScalarSubquery(_) => self.clone(),
            Expr::InSubquery {
                subquery, negated, ..
            } => Expr::InSubquery {
                expr: next(),
                subquery: subquery.clone(),
                negated: *negated,
            },
            Expr::Alias(_, name) => Expr::Alias(next(), name.clone()),
            Expr::Not(_) => Expr::Not(next()),
            Expr::Negative(_) => Expr::Negative(next()),
            Expr::IsNull(_) => Expr::IsNull(next()),
            Expr::IsNotNull(_) => Expr::IsNotNull(next()),
            Expr::Cast { data_type, .. } => Expr::Cast {
                expr: next(),
                data_type: data_type.clone(),
            },
            Expr::BinaryExpr { op, .. } => Expr::BinaryExpr {
                left: next(),
                op: *op,
                right: next(),
            },
            Expr::Between { negated, .. } => Expr::Between {
                expr: next(),
                negated: *negated,
                low: next(),
                high: next(),
            },
            Expr::Like { negated, .. } => Expr::Like {
                expr: next(),
                negated: *negated,
                pattern: next(),
            },
            Expr::InList { negated, .. } => {
                let expr = next();
                Expr::InList {
                    expr,
                    list: it.collect(),
                    negated: *negated,
                }
            }
            Expr::AggregateFunction { func, distinct, .. } => Expr::AggregateFunction {
                func: *func,
                args: it.collect(),
                distinct: *distinct,
            },
            Expr::ScalarFunction { func, .. } => Expr::ScalarFunction {
                func: *func,
                args: it.collect(),
            },
            Expr::Case {
                when_then,
                else_expr,
            } => {
                let pairs = (0..when_then.len()).map(|_| (*next(), *next())).collect();
                Expr::Case {
                    when_then: pairs,
                    else_expr: else_expr.as_ref().map(|_| next()),
                }
            }
        }
    }

    /// Pre-order visit. `f` returns `false` to skip a node's children.
    pub fn apply<F: FnMut(&Expr) -> bool>(&self, f: &mut F) {
        if f(self) {
            for child in self.children() {
                child.apply(f);
            }
        }
    }

    /// Top-down rewrite. If `f` returns `Some(new)`, the node is replaced
    /// and its children are not visited; otherwise children are rewritten.
    pub fn transform_down<F: FnMut(&Expr) -> Option<Expr>>(&self, f: &mut F) -> Expr {
        if let Some(replacement) = f(self) {
            return replacement;
        }
        let children = self
            .children()
            .into_iter()
            .map(|c| c.transform_down(f))
            .collect();
        self.with_new_children(children)
    }

    /// Bottom-up rewrite: children first, then `f` on the rebuilt node.
    pub fn transform_up<F: FnMut(Expr) -> Expr>(&self, f: &mut F) -> Expr {
        let children = self
            .children()
            .into_iter()
            .map(|c| c.transform_up(f))
            .collect();
        f(self.with_new_children(children))
    }

    /// True if any sub-expression satisfies `pred`.
    pub fn exists(&self, mut pred: impl FnMut(&Expr) -> bool) -> bool {
        let mut found = false;
        self.apply(&mut |e| {
            if !found && pred(e) {
                found = true;
            }
            !found
        });
        found
    }

    /// True if this expression contains a subquery.
    pub fn contains_subquery(&self) -> bool {
        self.exists(|e| {
            matches!(
                e,
                Expr::Exists { .. } | Expr::InSubquery { .. } | Expr::ScalarSubquery(_)
            )
        })
    }

    /// True if this expression references a column of an outer query.
    pub fn contains_outer_column(&self) -> bool {
        self.exists(|e| matches!(e, Expr::OuterColumn { .. }))
    }

    /// Subquery plans referenced directly by this expression.
    pub fn subqueries(&self) -> Vec<&LogicalPlan> {
        fn walk<'a>(e: &'a Expr, out: &mut Vec<&'a LogicalPlan>) {
            match e {
                Expr::Exists { subquery, .. }
                | Expr::InSubquery { subquery, .. }
                | Expr::ScalarSubquery(subquery) => out.push(subquery.as_ref()),
                _ => {}
            }
            for c in e.children() {
                walk(c, out);
            }
        }
        let mut out = Vec::new();
        walk(self, &mut out);
        out
    }

    /// True if any sub-expression is an aggregate function.
    pub fn contains_aggregate(&self) -> bool {
        let mut found = false;
        self.apply(&mut |e| {
            if matches!(e, Expr::AggregateFunction { .. }) {
                found = true;
            }
            !found
        });
        found
    }

    /// All column references in this expression.
    pub fn columns(&self) -> Vec<Column> {
        let mut out = Vec::new();
        self.apply(&mut |e| {
            if let Expr::Column(c) = e {
                out.push(c.clone());
            }
            true
        });
        out
    }

    /// Infer the result type against an input schema (also type-checks children).
    pub fn data_type(&self, schema: &QfSchema) -> Result<DataType> {
        match self {
            Expr::Column(c) => Ok(schema.field_for_column(c)?.data_type().clone()),
            Expr::Literal(v) => Ok(v.data_type()),
            Expr::Alias(e, _) => e.data_type(schema),
            Expr::Cast { expr, data_type } => {
                expr.data_type(schema)?;
                Ok(data_type.clone())
            }
            Expr::Negative(e) => {
                let t = e.data_type(schema)?;
                if t.is_numeric() || t == DataType::Null {
                    Ok(t)
                } else {
                    Err(type_err(format!("cannot negate {t}: {self}")))
                }
            }
            Expr::Not(e) => {
                expect_boolean(&e.data_type(schema)?, self)?;
                Ok(DataType::Boolean)
            }
            Expr::IsNull(e) | Expr::IsNotNull(e) => {
                e.data_type(schema)?;
                Ok(DataType::Boolean)
            }
            Expr::BinaryExpr { left, op, right } => binary_type(
                &left.data_type(schema)?,
                *op,
                &right.data_type(schema)?,
                self,
            ),
            Expr::Between {
                expr, low, high, ..
            } => {
                let t = expr.data_type(schema)?;
                for bound in [low, high] {
                    let b = bound.data_type(schema)?;
                    if !comparable(&t, &b) {
                        return Err(type_err(format!("cannot compare {t} with {b}: {self}")));
                    }
                }
                Ok(DataType::Boolean)
            }
            Expr::Like { expr, pattern, .. } => {
                for e in [expr, pattern] {
                    let t = e.data_type(schema)?;
                    if !matches!(t, DataType::Utf8 | DataType::Null) {
                        return Err(type_err(format!("LIKE needs strings, got {t}: {self}")));
                    }
                }
                Ok(DataType::Boolean)
            }
            Expr::InList { expr, list, .. } => {
                let t = expr.data_type(schema)?;
                for item in list {
                    let i = item.data_type(schema)?;
                    if !comparable(&t, &i) {
                        return Err(type_err(format!("cannot compare {t} with {i}: {self}")));
                    }
                }
                Ok(DataType::Boolean)
            }
            Expr::AggregateFunction { func, args, .. } => {
                let input = match args.first() {
                    Some(arg) => arg.data_type(schema)?,
                    None => DataType::Int64,
                };
                aggregate_type(*func, &input, self)
            }
            Expr::OuterColumn { data_type, .. } => Ok(data_type.clone()),
            Expr::Exists { .. } => Ok(DataType::Boolean),
            Expr::InSubquery { expr, subquery, .. } => {
                let t = expr.data_type(schema)?;
                let s = subquery.schema().field(0).data_type().clone();
                if !comparable(&t, &s) {
                    return Err(type_err(format!("cannot compare {t} with {s}: {self}")));
                }
                Ok(DataType::Boolean)
            }
            Expr::ScalarSubquery(subquery) => Ok(subquery.schema().field(0).data_type().clone()),
            Expr::Case {
                when_then,
                else_expr,
            } => {
                let mut t = DataType::Null;
                for (when, then) in when_then {
                    expect_boolean(&when.data_type(schema)?, self)?;
                    let b = then.data_type(schema)?;
                    t = common_type(&t, &b).ok_or_else(|| {
                        type_err(format!("CASE branches have types {t} and {b}: {self}"))
                    })?;
                }
                if let Some(e) = else_expr {
                    let b = e.data_type(schema)?;
                    t = common_type(&t, &b).ok_or_else(|| {
                        type_err(format!("CASE branches have types {t} and {b}: {self}"))
                    })?;
                }
                Ok(t)
            }
            Expr::ScalarFunction { func, args } => {
                let types = args
                    .iter()
                    .map(|a| a.data_type(schema))
                    .collect::<Result<Vec<_>>>()?;
                func.return_type(&types)
                    .map_err(|e| type_err(format!("{e}: {self}")))
            }
        }
    }

    /// Whether the result may be NULL.
    pub fn nullable(&self, schema: &QfSchema) -> Result<bool> {
        match self {
            Expr::Column(c) => Ok(schema.field_for_column(c)?.is_nullable()),
            Expr::Literal(v) => Ok(*v == ScalarValue::Null),
            Expr::IsNull(_) | Expr::IsNotNull(_) => Ok(false),
            Expr::AggregateFunction {
                func: AggregateFunc::Count,
                ..
            } => Ok(false),
            Expr::AggregateFunction { .. } => Ok(true),
            Expr::OuterColumn { nullable, .. } => Ok(*nullable),
            Expr::Exists { .. } => Ok(false),
            Expr::ScalarSubquery(_) => Ok(true),
            Expr::InSubquery { expr, subquery, .. } => {
                Ok(expr.nullable(schema)? || subquery.schema().field(0).is_nullable())
            }
            Expr::Case {
                when_then,
                else_expr,
            } => match else_expr {
                None => Ok(true),
                Some(e) => {
                    for (_, then) in when_then {
                        if then.nullable(schema)? {
                            return Ok(true);
                        }
                    }
                    e.nullable(schema)
                }
            },
            Expr::ScalarFunction {
                func: ScalarFunc::NullIf,
                ..
            } => Ok(true),
            Expr::ScalarFunction {
                func: ScalarFunc::Coalesce,
                args,
            } => {
                for a in args {
                    if !a.nullable(schema)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            other => {
                for child in other.children() {
                    if child.nullable(schema)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    /// The output field this expression produces in a Projection/Aggregate.
    pub fn to_field(&self, schema: &QfSchema) -> Result<QfField> {
        let qualifier = match self {
            Expr::Column(c) => c.relation.as_deref(),
            _ => None,
        };
        let field = Field::new(
            self.output_name(),
            self.data_type(schema)?,
            self.nullable(schema)?,
        );
        Ok(QfField::new(qualifier, field))
    }
}

fn type_err(msg: String) -> QfError {
    QfError::Plan(msg)
}

fn expect_boolean(t: &DataType, expr: &Expr) -> Result<()> {
    if matches!(t, DataType::Boolean | DataType::Null) {
        Ok(())
    } else {
        Err(type_err(format!("expected boolean, got {t}: {expr}")))
    }
}

/// Two types can be compared if they have a common type (equal, both numeric, or one NULL).
fn comparable(l: &DataType, r: &DataType) -> bool {
    common_type(l, r).is_some()
}

/// Result type of `l op r`.
fn binary_type(l: &DataType, op: Operator, r: &DataType, expr: &Expr) -> Result<DataType> {
    if op.is_logical() {
        expect_boolean(l, expr)?;
        expect_boolean(r, expr)?;
        return Ok(DataType::Boolean);
    }
    if op.is_comparison() {
        return if comparable(l, r) {
            Ok(DataType::Boolean)
        } else {
            Err(type_err(format!("cannot compare {l} with {r}: {expr}")))
        };
    }
    arithmetic_types(l, op, r)
        .map(|t| t.result)
        .map_err(|e| type_err(format!("{e}: {expr}")))
}

/// Result type of an aggregate over an input of type `input`.
fn aggregate_type(func: AggregateFunc, input: &DataType, expr: &Expr) -> Result<DataType> {
    match func {
        AggregateFunc::Count => Ok(DataType::Int64),
        AggregateFunc::Min | AggregateFunc::Max => Ok(input.clone()),
        AggregateFunc::Sum if input.is_integer() => Ok(DataType::Int64),
        AggregateFunc::Sum => match input {
            DataType::Decimal128(_, s) => Ok(DataType::Decimal128(MAX_DECIMAL_PRECISION, *s)),
            DataType::Float64 | DataType::Null => Ok(DataType::Float64),
            _ => Err(type_err(format!("{func} does not accept {input}: {expr}"))),
        },
        AggregateFunc::Avg if input.is_numeric() || *input == DataType::Null => {
            Ok(DataType::Float64)
        }
        _ => Err(type_err(format!("{func} does not accept {input}: {expr}"))),
    }
}

/// Parenthesize compound sub-expressions so the printed form is unambiguous.
fn paren(e: &Expr) -> String {
    match e {
        Expr::Column(_)
        | Expr::Literal(_)
        | Expr::Cast { .. }
        | Expr::AggregateFunction { .. }
        | Expr::Negative(_)
        | Expr::OuterColumn { .. }
        | Expr::ScalarSubquery(_)
        | Expr::Case { .. }
        | Expr::ScalarFunction { .. } => e.to_string(),
        compound => format!("({compound})"),
    }
}

fn not_kw(negated: bool) -> &'static str {
    if negated {
        "NOT "
    } else {
        ""
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Column(c) => write!(f, "{c}"),
            Expr::Literal(v) => write!(f, "{v}"),
            Expr::Alias(e, name) => write!(f, "{e} AS {name}"),
            Expr::BinaryExpr { left, op, right } => {
                write!(f, "{} {op} {}", paren(left), paren(right))
            }
            Expr::Not(e) => write!(f, "NOT {}", paren(e)),
            Expr::Negative(e) => write!(f, "-{}", paren(e)),
            Expr::IsNull(e) => write!(f, "{} IS NULL", paren(e)),
            Expr::IsNotNull(e) => write!(f, "{} IS NOT NULL", paren(e)),
            Expr::Between {
                expr,
                negated,
                low,
                high,
            } => write!(f, "{expr} {}BETWEEN {low} AND {high}", not_kw(*negated)),
            Expr::Like {
                expr,
                negated,
                pattern,
            } => write!(f, "{expr} {}LIKE {pattern}", not_kw(*negated)),
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let items: Vec<String> = list.iter().map(ToString::to_string).collect();
                write!(f, "{expr} {}IN ({})", not_kw(*negated), items.join(", "))
            }
            Expr::Cast { expr, data_type } => write!(f, "CAST({expr} AS {data_type})"),
            Expr::AggregateFunction {
                func,
                args,
                distinct,
            } => {
                if args.is_empty() {
                    return write!(f, "{func}(*)");
                }
                let items: Vec<String> = args.iter().map(ToString::to_string).collect();
                let d = if *distinct { "DISTINCT " } else { "" };
                write!(f, "{func}({d}{})", items.join(", "))
            }
            Expr::OuterColumn { column, .. } => write!(f, "outer_ref({column})"),
            Expr::Exists { negated, .. } => write!(f, "{}EXISTS (<subquery>)", not_kw(*negated)),
            Expr::InSubquery { expr, negated, .. } => {
                write!(f, "{expr} {}IN (<subquery>)", not_kw(*negated))
            }
            Expr::ScalarSubquery(_) => write!(f, "(<subquery>)"),
            Expr::Case {
                when_then,
                else_expr,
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
            Expr::ScalarFunction {
                func: ScalarFunc::Concat,
                args,
            } => write!(f, "{} || {}", paren(&args[0]), paren(&args[1])),
            Expr::ScalarFunction { func, args } => {
                let items: Vec<String> = args.iter().map(ToString::to_string).collect();
                write!(f, "{func}({})", items.join(", "))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Schema;

    fn schema() -> QfSchema {
        let s = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Float64, true),
            Field::new("s", DataType::Utf8, false),
        ]);
        QfSchema::from_arrow("t", &s).unwrap()
    }

    #[test]
    fn display_parenthesizes_nested_binary() {
        let e = binary(
            binary(col(None, "a"), Operator::Plus, lit(ScalarValue::Int64(1))),
            Operator::Multiply,
            col(Some("t"), "b"),
        );
        assert_eq!(e.to_string(), "(a + 1) * t.b");
    }

    #[test]
    fn arithmetic_type_promotion() {
        let s = schema();
        let int_plus_int = binary(col(None, "a"), Operator::Plus, lit(ScalarValue::Int64(1)));
        assert_eq!(int_plus_int.data_type(&s).unwrap(), DataType::Int64);
        let int_plus_float = binary(col(None, "a"), Operator::Plus, col(None, "b"));
        assert_eq!(int_plus_float.data_type(&s).unwrap(), DataType::Float64);
        let int_div_int = binary(col(None, "a"), Operator::Divide, col(None, "a"));
        assert_eq!(int_div_int.data_type(&s).unwrap(), DataType::Float64);
    }

    #[test]
    fn type_errors_are_reported() {
        let s = schema();
        let bad = binary(col(None, "s"), Operator::Plus, lit(ScalarValue::Int64(1)));
        assert!(bad.data_type(&s).is_err());
        let bad_and = binary(col(None, "a"), Operator::And, col(None, "a"));
        assert!(bad_and.data_type(&s).is_err());
    }

    #[test]
    fn nullability_propagates() {
        let s = schema();
        let e = binary(col(None, "a"), Operator::Plus, col(None, "b"));
        assert!(e.nullable(&s).unwrap());
        assert!(!Expr::IsNull(Box::new(col(None, "b"))).nullable(&s).unwrap());
    }

    #[test]
    fn transform_replaces_matching_subtrees() {
        let e = binary(col(None, "a"), Operator::Plus, lit(ScalarValue::Int64(1)));
        let out = e.transform_down(&mut |x| match x {
            Expr::Column(_) => Some(lit(ScalarValue::Int64(41))),
            _ => None,
        });
        assert_eq!(out.to_string(), "41 + 1");
    }

    #[test]
    fn detects_aggregates() {
        let agg = Expr::AggregateFunction {
            func: AggregateFunc::Sum,
            args: vec![col(None, "a")],
            distinct: false,
        };
        assert!(binary(agg, Operator::Plus, lit(ScalarValue::Int64(1))).contains_aggregate());
        assert!(!col(None, "a").contains_aggregate());
    }
}
