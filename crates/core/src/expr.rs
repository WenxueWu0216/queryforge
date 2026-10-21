//! Logical expressions: the tree form of everything that appears in SELECT, WHERE, ON, ...

use std::fmt;
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, AsArray, BooleanArray, Date32Array, Float64Array, Int64Array,
    StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Date32Type, Field, Float64Type, Int64Type};

use crate::error::{QfError, Result};
use crate::logical_plan::LogicalPlan;
use crate::schema::{QfField, QfSchema};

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
        }
    }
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
            Expr::AggregateFunction { args, .. } => args.iter().collect(),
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

/// Two types can be compared if equal, both numeric, or one is NULL.
fn comparable(l: &DataType, r: &DataType) -> bool {
    l == r || (l.is_numeric() && r.is_numeric()) || *l == DataType::Null || *r == DataType::Null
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
    let numeric = |t: &DataType| t.is_numeric() || *t == DataType::Null;
    if !numeric(l) || !numeric(r) {
        return Err(type_err(format!(
            "cannot apply {op} to {l} and {r}: {expr}"
        )));
    }
    if op == Operator::Divide || *l == DataType::Float64 || *r == DataType::Float64 {
        Ok(DataType::Float64)
    } else {
        Ok(DataType::Int64)
    }
}

/// Result type of an aggregate over an input of type `input`.
fn aggregate_type(func: AggregateFunc, input: &DataType, expr: &Expr) -> Result<DataType> {
    match func {
        AggregateFunc::Count => Ok(DataType::Int64),
        AggregateFunc::Min | AggregateFunc::Max => Ok(input.clone()),
        AggregateFunc::Sum if input.is_integer() => Ok(DataType::Int64),
        AggregateFunc::Sum | AggregateFunc::Avg if input.is_numeric() => Ok(DataType::Float64),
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
        | Expr::ScalarSubquery(_) => e.to_string(),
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
