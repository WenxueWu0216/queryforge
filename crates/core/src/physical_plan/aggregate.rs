//! HashAggregateExec: GROUP BY with vectorized, per-group accumulators.
//!
//! Group keys are row-encoded with Arrow's RowConverter (one comparable byte string per
//! row), looked up in a hash table, and mapped to a dense group index. Accumulators then
//! update their per-group state from a whole column + group-index vector at once.

use std::collections::HashSet;
use std::hash::BuildHasher;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, Float64Array, Int64Array, PrimitiveArray,
    StringArray,
};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Date32Type, Decimal128Type, Float64Type, Int64Type, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{RowConverter, Rows, SortField};
use hashbrown::{DefaultHashBuilder, HashTable};

use super::{BatchStream, ExecutionPlan, BATCH_SIZE};
use crate::error::{QfError, Result};
use crate::expr::AggregateFunc;
use crate::physical_expr::PhysicalExpr;

/// One aggregate call, bound to the input schema.
#[derive(Debug, Clone)]
pub struct AggregateExpr {
    pub func: AggregateFunc,
    /// `None` for COUNT(*).
    pub arg: Option<PhysicalExpr>,
    pub distinct: bool,
    /// Type of the argument (Int64 for COUNT(*)).
    pub input_type: DataType,
}

impl std::fmt::Display for AggregateExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = if self.distinct { "DISTINCT " } else { "" };
        match &self.arg {
            Some(a) => write!(f, "{}({d}{a})", self.func),
            None => write!(f, "{}(*)", self.func),
        }
    }
}

/// Per-group state for one aggregate, updated a batch at a time.
trait GroupsAccumulator: Send {
    /// `values[i]` belongs to group `groups[i]`; `num_groups` is the current group count.
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()>;
    /// Make room for `num_groups` groups (new groups start empty).
    fn resize(&mut self, num_groups: usize);
    /// Final value for every group, in group-index order.
    fn evaluate(&mut self) -> Result<ArrayRef>;
}

struct CountAcc {
    counts: Vec<i64>,
}

impl GroupsAccumulator for CountAcc {
    fn resize(&mut self, n: usize) {
        self.counts.resize(n, 0);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        match values {
            Some(v) if v.null_count() > 0 => {
                for (i, g) in groups.iter().enumerate() {
                    if v.is_valid(i) {
                        self.counts[*g as usize] += 1;
                    }
                }
            }
            _ => {
                for g in groups {
                    self.counts[*g as usize] += 1;
                }
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        Ok(Arc::new(Int64Array::from(std::mem::take(&mut self.counts))))
    }
}

/// SUM over Int64, Float64 or Decimal128; a group with only NULLs sums to NULL.
struct SumAcc<T: ArrowPrimitiveType> {
    sums: Vec<T::Native>,
    seen: Vec<bool>,
    /// Output type (carries precision and scale for decimals).
    data_type: DataType,
}

impl<T: ArrowPrimitiveType> SumAcc<T> {
    fn new(data_type: DataType) -> Self {
        Self {
            sums: vec![],
            seen: vec![],
            data_type,
        }
    }
}

impl<T: ArrowPrimitiveType> GroupsAccumulator for SumAcc<T>
where
    T::Native: std::ops::Add<Output = T::Native>,
{
    fn resize(&mut self, n: usize) {
        self.sums.resize(n, T::Native::default());
        self.seen.resize(n, false);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        let v = values.expect("SUM has an argument");
        if v.data_type() == &DataType::Null {
            return Ok(()); // SUM(NULL): every value is NULL
        }
        let v = v.as_primitive::<T>();
        let raw = v.values();
        for (i, g) in groups.iter().enumerate() {
            if v.is_valid(i) {
                let g = *g as usize;
                self.sums[g] = self.sums[g] + raw[i];
                self.seen[g] = true;
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        let sums = std::mem::take(&mut self.sums);
        let seen = std::mem::take(&mut self.seen);
        let out: PrimitiveArray<T> = sums
            .into_iter()
            .zip(seen)
            .map(|(s, ok)| ok.then_some(s))
            .collect();
        Ok(Arc::new(out.with_data_type(self.data_type.clone())))
    }
}

struct AvgAcc {
    sums: Vec<f64>,
    counts: Vec<i64>,
}

impl GroupsAccumulator for AvgAcc {
    fn resize(&mut self, n: usize) {
        self.sums.resize(n, 0.0);
        self.counts.resize(n, 0);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        let v = cast(values.expect("AVG has an argument"), &DataType::Float64)?;
        let v = v.as_primitive::<Float64Type>();
        let raw = v.values();
        for (i, g) in groups.iter().enumerate() {
            if v.is_valid(i) {
                self.sums[*g as usize] += raw[i];
                self.counts[*g as usize] += 1;
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        let out: Float64Array = self
            .sums
            .iter()
            .zip(&self.counts)
            .map(|(s, c)| (*c > 0).then(|| s / *c as f64))
            .collect();
        Ok(Arc::new(out))
    }
}

/// MIN / MAX over a primitive type.
struct MinMaxAcc<T: ArrowPrimitiveType> {
    best: Vec<Option<T::Native>>,
    is_min: bool,
    data_type: DataType,
}

impl<T: ArrowPrimitiveType> MinMaxAcc<T> {
    fn new(is_min: bool, data_type: DataType) -> Self {
        Self {
            best: vec![],
            is_min,
            data_type,
        }
    }
}

impl<T: ArrowPrimitiveType> GroupsAccumulator for MinMaxAcc<T>
where
    T::Native: PartialOrd,
{
    fn resize(&mut self, n: usize) {
        self.best.resize(n, None);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        let v = values.expect("MIN/MAX has an argument").as_primitive::<T>();
        for (i, g) in groups.iter().enumerate() {
            if v.is_null(i) {
                continue;
            }
            let x = v.value(i);
            let slot = &mut self.best[*g as usize];
            let better = match slot {
                None => true,
                Some(cur) => {
                    if self.is_min {
                        x < *cur
                    } else {
                        x > *cur
                    }
                }
            };
            if better {
                *slot = Some(x);
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        let out: PrimitiveArray<T> = std::mem::take(&mut self.best).into_iter().collect();
        Ok(Arc::new(out.with_data_type(self.data_type.clone())))
    }
}

/// MIN / MAX over strings.
struct MinMaxStringAcc {
    best: Vec<Option<String>>,
    is_min: bool,
}

impl GroupsAccumulator for MinMaxStringAcc {
    fn resize(&mut self, n: usize) {
        self.best.resize(n, None);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        let v = values.expect("MIN/MAX has an argument").as_string::<i32>();
        for (i, g) in groups.iter().enumerate() {
            if v.is_null(i) {
                continue;
            }
            let x = v.value(i);
            let slot = &mut self.best[*g as usize];
            let better = match slot {
                None => true,
                Some(cur) => {
                    if self.is_min {
                        x < cur.as_str()
                    } else {
                        x > cur.as_str()
                    }
                }
            };
            if better {
                *slot = Some(x.to_string());
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        let out: StringArray = std::mem::take(&mut self.best).into_iter().collect();
        Ok(Arc::new(out))
    }
}

/// COUNT(DISTINCT x): a set of row-encoded values per group.
struct CountDistinctAcc {
    converter: RowConverter,
    sets: Vec<HashSet<Box<[u8]>>>,
}

impl GroupsAccumulator for CountDistinctAcc {
    fn resize(&mut self, n: usize) {
        self.sets.resize_with(n, HashSet::new);
    }
    fn update(
        &mut self,
        values: Option<&ArrayRef>,
        groups: &[u32],
        num_groups: usize,
    ) -> Result<()> {
        self.resize(num_groups);
        let v = values.expect("COUNT DISTINCT has an argument");
        let rows = self
            .converter
            .convert_columns(&[super::normalize_float_key(v.clone())])?;
        for (i, g) in groups.iter().enumerate() {
            if v.is_valid(i) {
                self.sets[*g as usize].insert(rows.row(i).as_ref().into());
            }
        }
        Ok(())
    }
    fn evaluate(&mut self) -> Result<ArrayRef> {
        let counts: Vec<i64> = self.sets.iter().map(|s| s.len() as i64).collect();
        Ok(Arc::new(Int64Array::from(counts)))
    }
}

fn create_accumulator(agg: &AggregateExpr) -> Result<Box<dyn GroupsAccumulator>> {
    use AggregateFunc::*;
    let t = &agg.input_type;
    if agg.distinct && agg.func == Count {
        return Ok(Box::new(CountDistinctAcc {
            converter: RowConverter::new(vec![SortField::new(t.clone())])?,
            sets: vec![],
        }));
    }
    if agg.distinct && matches!(agg.func, Sum | Avg) {
        return Err(QfError::NotImplemented(format!(
            "{}(DISTINCT ...)",
            agg.func
        )));
    }
    let is_min = agg.func == Min;
    Ok(match (agg.func, t) {
        (Count, _) => Box::new(CountAcc { counts: vec![] }),
        (Sum, DataType::Int64) => Box::new(SumAcc::<Int64Type>::new(DataType::Int64)),
        (Sum, DataType::Float64 | DataType::Null) => {
            Box::new(SumAcc::<Float64Type>::new(DataType::Float64))
        }
        (Sum, DataType::Decimal128(_, s)) => {
            Box::new(SumAcc::<Decimal128Type>::new(DataType::Decimal128(38, *s)))
        }
        (Avg, _) => Box::new(AvgAcc {
            sums: vec![],
            counts: vec![],
        }),
        (Min | Max, DataType::Int64) => Box::new(MinMaxAcc::<Int64Type>::new(is_min, t.clone())),
        (Min | Max, DataType::Float64) => {
            Box::new(MinMaxAcc::<Float64Type>::new(is_min, t.clone()))
        }
        (Min | Max, DataType::Date32) => Box::new(MinMaxAcc::<Date32Type>::new(is_min, t.clone())),
        (Min | Max, DataType::Decimal128(..)) => {
            Box::new(MinMaxAcc::<Decimal128Type>::new(is_min, t.clone()))
        }
        (Min | Max, DataType::Utf8) => Box::new(MinMaxStringAcc {
            best: vec![],
            is_min,
        }),
        (f, t) => return Err(QfError::NotImplemented(format!("{f} over {t}"))),
    })
}

/// Maps row-encoded group keys to dense group indices 0, 1, 2, ...
struct GroupTable {
    converter: RowConverter,
    keys: Rows,
    hasher: DefaultHashBuilder,
    table: HashTable<(u64, u32)>,
}

impl GroupTable {
    fn new(types: Vec<DataType>) -> Result<Self> {
        let converter = RowConverter::new(types.into_iter().map(SortField::new).collect())?;
        let keys = converter.empty_rows(0, 0);
        Ok(Self {
            converter,
            keys,
            hasher: DefaultHashBuilder::default(),
            table: HashTable::new(),
        })
    }

    fn len(&self) -> usize {
        self.keys.num_rows()
    }

    /// Group index of every row of `columns`, inserting unseen keys.
    fn intern(&mut self, columns: &[ArrayRef], out: &mut Vec<u32>) -> Result<()> {
        let columns: Vec<ArrayRef> = columns
            .iter()
            .cloned()
            .map(super::normalize_float_key)
            .collect();
        let rows = self.converter.convert_columns(&columns)?;
        out.clear();
        for row in rows.iter() {
            let hash = self.hasher.hash_one(row.as_ref());
            let keys = &self.keys;
            let group = match self
                .table
                .find(hash, |(h, g)| *h == hash && keys.row(*g as usize) == row)
            {
                Some((_, g)) => *g,
                None => {
                    let g = self.keys.num_rows() as u32;
                    self.keys.push(row);
                    self.table.insert_unique(hash, (hash, g), |(h, _)| *h);
                    g
                }
            };
            out.push(group);
        }
        Ok(())
    }

    fn key_columns(&self) -> Result<Vec<ArrayRef>> {
        Ok(self.converter.convert_rows(self.keys.iter())?)
    }
}

#[derive(Debug, Clone)]
pub struct HashAggregateExec {
    input: Arc<dyn ExecutionPlan>,
    group_exprs: Vec<PhysicalExpr>,
    aggs: Vec<AggregateExpr>,
    schema: SchemaRef,
}

impl HashAggregateExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        group_exprs: Vec<PhysicalExpr>,
        aggs: Vec<AggregateExpr>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            input,
            group_exprs,
            aggs,
            schema,
        }
    }

    fn run(&self) -> Result<RecordBatch> {
        let group_types: Vec<DataType> = self.schema.fields()[..self.group_exprs.len()]
            .iter()
            .map(|f| f.data_type().clone())
            .collect();
        let mut groups = GroupTable::new(group_types)?;
        let mut accs = self
            .aggs
            .iter()
            .map(create_accumulator)
            .collect::<Result<Vec<_>>>()?;
        let global = self.group_exprs.is_empty();
        let mut group_idx: Vec<u32> = Vec::new();

        for batch in self.input.execute()? {
            let batch = batch?;
            let n = batch.num_rows();
            let num_groups = if global {
                group_idx.clear();
                group_idx.resize(n, 0);
                1
            } else {
                let keys = self
                    .group_exprs
                    .iter()
                    .map(|e| e.evaluate_to_array(&batch))
                    .collect::<Result<Vec<_>>>()?;
                groups.intern(&keys, &mut group_idx)?;
                groups.len()
            };
            for (acc, agg) in accs.iter_mut().zip(&self.aggs) {
                let values = match &agg.arg {
                    Some(arg) => Some(arg.evaluate_to_array(&batch)?),
                    None => None,
                };
                acc.update(values.as_ref(), &group_idx, num_groups)?;
            }
        }

        // A global aggregate always produces exactly one row, even over empty input.
        let num_groups = if global { 1 } else { groups.len() };
        let mut columns = if global {
            vec![]
        } else {
            groups.key_columns()?
        };
        for acc in accs.iter_mut() {
            acc.resize(num_groups);
            columns.push(acc.evaluate()?);
        }
        // Make each column match the declared output type (e.g. typed NULL columns).
        let columns = columns
            .into_iter()
            .zip(self.schema.fields())
            .map(|(c, f)| {
                if c.data_type() == f.data_type() {
                    Ok(c)
                } else {
                    Ok(cast(&c, f.data_type())?)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let options = RecordBatchOptions::new().with_row_count(Some(num_groups));
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &options,
        )?)
    }
}

impl ExecutionPlan for HashAggregateExec {
    fn name(&self) -> &'static str {
        "HashAggregateExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![self.input.clone()]
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = super::take_children(children)?;
        Ok(Arc::new(Self {
            input,
            ..self.clone()
        }))
    }
    fn details(&self) -> String {
        let g: Vec<String> = self.group_exprs.iter().map(ToString::to_string).collect();
        let a: Vec<String> = self.aggs.iter().map(ToString::to_string).collect();
        format!("groupBy=[{}], aggr=[{}]", g.join(", "), a.join(", "))
    }
    fn execute(&self) -> Result<BatchStream> {
        let result = self.run()?;
        let n = result.num_rows();
        let chunks: Vec<RecordBatch> = (0..n)
            .step_by(BATCH_SIZE)
            .map(|start| result.slice(start, BATCH_SIZE.min(n - start)))
            .collect();
        Ok(Box::new(chunks.into_iter().map(Ok)))
    }
}
