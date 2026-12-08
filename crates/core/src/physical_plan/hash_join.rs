//! HashJoinExec: equi-join. The left input is the build side, the right input is streamed.

use std::fmt;
use std::hash::BuildHasher;
use std::sync::Arc;

use arrow::array::{new_null_array, Array, ArrayRef, BooleanArray, UInt32Array};
use arrow::compute::{concat_batches, filter_record_batch, take};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{RowConverter, Rows, SortField};
use hashbrown::{DefaultHashBuilder, HashTable};

use super::{BatchStream, ExecutionPlan};
use crate::error::Result;
use crate::physical_expr::PhysicalExpr;

/// Join types at the physical level. "Left" always means the build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashJoinType {
    Inner,
    /// All build rows, padded with NULLs when unmatched.
    Left,
    /// All probe rows, padded with NULLs when unmatched.
    Right,
    Full,
    /// Build rows with at least one match (output: build columns only).
    LeftSemi,
    /// Build rows with no match (output: build columns only).
    LeftAnti,
    /// Probe rows with at least one match (output: probe columns only).
    RightSemi,
    /// Probe rows with no match (output: probe columns only).
    RightAnti,
}

impl HashJoinType {
    /// The same join with build and probe sides exchanged.
    pub fn swap(self) -> Self {
        match self {
            HashJoinType::Inner => HashJoinType::Inner,
            HashJoinType::Left => HashJoinType::Right,
            HashJoinType::Right => HashJoinType::Left,
            HashJoinType::Full => HashJoinType::Full,
            HashJoinType::LeftSemi => HashJoinType::RightSemi,
            HashJoinType::LeftAnti => HashJoinType::RightAnti,
            HashJoinType::RightSemi => HashJoinType::LeftSemi,
            HashJoinType::RightAnti => HashJoinType::LeftAnti,
        }
    }

    /// Does the output contain build-side columns? probe-side columns?
    pub fn output_sides(self) -> (bool, bool) {
        match self {
            HashJoinType::LeftSemi | HashJoinType::LeftAnti => (true, false),
            HashJoinType::RightSemi | HashJoinType::RightAnti => (false, true),
            _ => (true, true),
        }
    }

    fn tracks_build_matches(self) -> bool {
        matches!(
            self,
            HashJoinType::Left
                | HashJoinType::Full
                | HashJoinType::LeftSemi
                | HashJoinType::LeftAnti
        )
    }
}

impl fmt::Display for HashJoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Debug, Clone)]
pub struct HashJoinExec {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    /// (build key, probe key) pairs, already cast to a common type.
    on: Vec<(PhysicalExpr, PhysicalExpr)>,
    /// Non-equi part of the join condition, evaluated over [build columns, probe columns].
    filter: Option<PhysicalExpr>,
    join_type: HashJoinType,
    /// SQL `NOT IN` semantics for anti joins: a NULL on the subquery side means "unknown".
    null_aware: bool,
    schema: SchemaRef,
}

impl HashJoinExec {
    pub fn new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: Vec<(PhysicalExpr, PhysicalExpr)>,
        filter: Option<PhysicalExpr>,
        join_type: HashJoinType,
        null_aware: bool,
        schema: SchemaRef,
    ) -> Self {
        Self {
            left,
            right,
            on,
            filter,
            join_type,
            null_aware,
            schema,
        }
    }
}

impl ExecutionPlan for HashJoinExec {
    fn name(&self) -> &'static str {
        "HashJoinExec"
    }
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn children(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        vec![self.left.clone(), self.right.clone()]
    }
    fn with_new_children(
        &self,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [left, right] = super::take_children(children)?;
        Ok(Arc::new(Self {
            left,
            right,
            ..self.clone()
        }))
    }
    fn details(&self) -> String {
        let keys: Vec<String> = self.on.iter().map(|(l, r)| format!("({l}, {r})")).collect();
        let mut s = format!("type={}, on=[{}]", self.join_type, keys.join(", "));
        if let Some(f) = &self.filter {
            s.push_str(&format!(", filter={f}"));
        }
        if self.null_aware {
            s.push_str(", null_aware");
        }
        s
    }
    fn execute(&self) -> Result<BatchStream> {
        let build = BuildSide::new(&self.left, &self.on)?;
        let probe = self.right.execute()?;
        let probe_schema = self.right.schema();
        let mut state = ProbeState {
            build,
            probe,
            probe_schema,
            on: self.on.iter().map(|(_, r)| r.clone()).collect(),
            filter: self.filter.clone(),
            join_type: self.join_type,
            null_aware: self.null_aware,
            schema: self.schema.clone(),
            probe_has_null: false,
            probe_nonempty: false,
            finished: false,
        };
        Ok(Box::new(std::iter::from_fn(move || {
            state.next_batch().transpose()
        })))
    }
}

const NONE: u32 = u32::MAX;

/// The hash table over the build input.
///
/// Rows with equal keys form a linked list: `table` maps a key to the most recently
/// inserted row, and `next[row]` points to the previous row with the same key.
struct BuildSide {
    batch: RecordBatch,
    converter: RowConverter,
    rows: Rows,
    hasher: DefaultHashBuilder,
    table: HashTable<(u64, u32)>,
    next: Vec<u32>,
    matched: Vec<bool>,
    /// Row `i` has a NULL in some key column (such rows are not in the hash table).
    null_key: Vec<bool>,
    has_null_key: bool,
}

/// Row-encode the key columns of a batch. Returns the rows and a per-row "has a NULL key" flag.
fn encode_keys(
    converter: &RowConverter,
    keys: &[PhysicalExpr],
    batch: &RecordBatch,
) -> Result<(Rows, Vec<bool>)> {
    let arrays = keys
        .iter()
        .map(|k| k.evaluate_to_array(batch).map(super::normalize_float_key))
        .collect::<Result<Vec<ArrayRef>>>()?;
    let mut null = vec![false; batch.num_rows()];
    for a in &arrays {
        if a.null_count() > 0 {
            for (i, flag) in null.iter_mut().enumerate() {
                *flag |= a.is_null(i);
            }
        }
    }
    Ok((converter.convert_columns(&arrays)?, null))
}

impl BuildSide {
    fn new(input: &Arc<dyn ExecutionPlan>, on: &[(PhysicalExpr, PhysicalExpr)]) -> Result<Self> {
        let schema = input.schema();
        let batches = super::collect(input.as_ref())?;
        let batch = concat_batches(&schema, &batches)?;
        let keys: Vec<PhysicalExpr> = on.iter().map(|(l, _)| l.clone()).collect();
        let key_types = keys
            .iter()
            .map(|k| {
                Ok(k.evaluate(&batch.slice(0, 0))?
                    .into_array(0)?
                    .data_type()
                    .clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let converter = RowConverter::new(key_types.into_iter().map(SortField::new).collect())?;
        let (rows, null) = encode_keys(&converter, &keys, &batch)?;
        let hasher = DefaultHashBuilder::default();
        let n = batch.num_rows();
        let mut table: HashTable<(u64, u32)> = HashTable::with_capacity(n);
        let mut next = vec![NONE; n];
        let has_null_key = null.iter().any(|x| *x);
        for i in 0..n {
            if null[i] {
                continue; // NULL never equals anything
            }
            let row = rows.row(i);
            let hash = hasher.hash_one(row.as_ref());
            match table.find_mut(hash, |(h, head)| {
                *h == hash && rows.row(*head as usize) == row
            }) {
                Some((_, head)) => {
                    next[i] = *head;
                    *head = i as u32;
                }
                None => {
                    table.insert_unique(hash, (hash, i as u32), |(h, _)| *h);
                }
            }
        }
        Ok(Self {
            batch,
            converter,
            rows,
            hasher,
            table,
            next,
            matched: vec![false; n],
            null_key: null,
            has_null_key,
        })
    }
}

struct ProbeState {
    build: BuildSide,
    probe: BatchStream,
    probe_schema: SchemaRef,
    on: Vec<PhysicalExpr>,
    filter: Option<PhysicalExpr>,
    join_type: HashJoinType,
    null_aware: bool,
    schema: SchemaRef,
    probe_has_null: bool,
    probe_nonempty: bool,
    finished: bool,
}

/// Columns of `batch` gathered by `indices` (a NULL index produces a NULL row).
fn take_columns(batch: &RecordBatch, indices: &UInt32Array) -> Result<Vec<ArrayRef>> {
    batch
        .columns()
        .iter()
        .map(|c| Ok(take(c.as_ref(), indices, None)?))
        .collect()
}

fn null_columns(schema: &SchemaRef, len: usize) -> Vec<ArrayRef> {
    schema
        .fields()
        .iter()
        .map(|f| new_null_array(f.data_type(), len))
        .collect()
}

impl ProbeState {
    fn output(&self, columns: Vec<ArrayRef>, rows: usize) -> Result<RecordBatch> {
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &options,
        )?)
    }

    /// Produce the next non-empty output batch, or `None` when done.
    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        while !self.finished {
            match self.probe.next() {
                Some(batch) => {
                    let out = self.probe_batch(&batch?)?;
                    if let Some(b) = out {
                        if b.num_rows() > 0 {
                            return Ok(Some(b));
                        }
                    }
                }
                None => {
                    self.finished = true;
                    return self.emit_build_side();
                }
            }
        }
        Ok(None)
    }

    fn probe_batch(&mut self, probe: &RecordBatch) -> Result<Option<RecordBatch>> {
        let n = probe.num_rows();
        if n > 0 {
            self.probe_nonempty = true;
        }
        let (rows, null) = encode_keys(&self.build.converter, &self.on, probe)?;
        if null.iter().any(|x| *x) {
            self.probe_has_null = true;
        }

        // 1. Candidate pairs from the hash table.
        let mut build_idx: Vec<u32> = Vec::new();
        let mut probe_idx: Vec<u32> = Vec::new();
        for (j, is_null) in null.iter().enumerate() {
            if *is_null {
                continue;
            }
            let row = rows.row(j);
            let hash = self.build.hasher.hash_one(row.as_ref());
            let b = &self.build;
            if let Some((_, head)) = b.table.find(hash, |(h, head)| {
                *h == hash && b.rows.row(*head as usize) == row
            }) {
                let mut i = *head;
                while i != NONE {
                    build_idx.push(i);
                    probe_idx.push(j as u32);
                    i = b.next[i as usize];
                }
            }
        }

        // 2. Residual (non-equi) condition.
        let mut build_idx = UInt32Array::from(build_idx);
        let mut probe_idx = UInt32Array::from(probe_idx);
        if let Some(filter) = &self.filter {
            if !build_idx.is_empty() {
                let mut cols = take_columns(&self.build.batch, &build_idx)?;
                cols.extend(take_columns(probe, &probe_idx)?);
                let candidates = RecordBatch::try_new_with_options(
                    joined_schema(&self.build.batch.schema(), &self.probe_schema),
                    cols,
                    &RecordBatchOptions::new().with_row_count(Some(build_idx.len())),
                )?;
                let mask = filter.evaluate_to_array(&candidates)?;
                let mask = match mask.as_any().downcast_ref::<BooleanArray>() {
                    Some(m) => m.clone(),
                    None => BooleanArray::new_null(build_idx.len()), // NULL literal filter
                };
                let pairs = RecordBatch::try_from_iter(vec![
                    ("b", Arc::new(build_idx) as ArrayRef),
                    ("p", Arc::new(probe_idx) as ArrayRef),
                ])?;
                let kept = filter_record_batch(&pairs, &mask)?;
                build_idx = kept
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .clone();
                probe_idx = kept
                    .column(1)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .clone();
            }
        }

        // 3. Remember which rows matched.
        if self.join_type.tracks_build_matches() {
            for i in build_idx.values() {
                self.build.matched[*i as usize] = true;
            }
        }
        let mut probe_matched = vec![false; n];
        for j in probe_idx.values() {
            probe_matched[*j as usize] = true;
        }

        // 4. Assemble output for this probe batch.
        match self.join_type {
            HashJoinType::Inner | HashJoinType::Left => {
                let mut cols = take_columns(&self.build.batch, &build_idx)?;
                cols.extend(take_columns(probe, &probe_idx)?);
                Ok(Some(self.output(cols, build_idx.len())?))
            }
            HashJoinType::Right | HashJoinType::Full => {
                // matched pairs, then unmatched probe rows with a NULL build index
                let mut b: Vec<Option<u32>> = build_idx.values().iter().map(|v| Some(*v)).collect();
                let mut p: Vec<u32> = probe_idx.values().to_vec();
                for (j, m) in probe_matched.iter().enumerate() {
                    if !m {
                        b.push(None);
                        p.push(j as u32);
                    }
                }
                let b = UInt32Array::from(b);
                let p = UInt32Array::from(p);
                let mut cols = take_columns(&self.build.batch, &b)?;
                cols.extend(take_columns(probe, &p)?);
                Ok(Some(self.output(cols, b.len())?))
            }
            HashJoinType::RightSemi | HashJoinType::RightAnti => {
                let want = self.join_type == HashJoinType::RightSemi;
                let build_empty = self.build.batch.num_rows() == 0;
                let keep: Vec<bool> = (0..n)
                    .map(|j| {
                        if want {
                            return probe_matched[j];
                        }
                        if probe_matched[j] {
                            return false;
                        }
                        if self.null_aware && !build_empty {
                            // x NOT IN (..., NULL) is never true; NULL NOT IN (non-empty) is unknown
                            return !self.build.has_null_key && !null[j];
                        }
                        true
                    })
                    .collect();
                let out = filter_record_batch(probe, &BooleanArray::from(keep))?;
                Ok(Some(self.relabel(out)?))
            }
            HashJoinType::LeftSemi | HashJoinType::LeftAnti => Ok(None),
        }
    }

    /// After the probe input is exhausted, emit build rows for outer / semi / anti joins.
    fn emit_build_side(&mut self) -> Result<Option<RecordBatch>> {
        let build = &self.build;
        let n = build.batch.num_rows();
        match self.join_type {
            HashJoinType::Left | HashJoinType::Full => {
                let unmatched: Vec<u32> = (0..n as u32)
                    .filter(|i| !build.matched[*i as usize])
                    .collect();
                if unmatched.is_empty() {
                    return Ok(None);
                }
                let len = unmatched.len();
                let mut cols = take_columns(&build.batch, &UInt32Array::from(unmatched))?;
                cols.extend(null_columns(&self.probe_schema, len));
                Ok(Some(self.output(cols, len)?))
            }
            HashJoinType::LeftSemi => {
                let mask = BooleanArray::from(build.matched.clone());
                let out = filter_record_batch(&build.batch, &mask)?;
                Ok(Some(self.relabel(out)?))
            }
            HashJoinType::LeftAnti => {
                if self.null_aware && self.probe_nonempty && self.probe_has_null {
                    return Ok(None); // x NOT IN (..., NULL) is never true
                }
                // Under NOT IN, a NULL build key is "unknown" unless the subquery was empty.
                let drop_null_keys = self.null_aware && self.probe_nonempty;
                let keep: Vec<bool> = (0..n)
                    .map(|i| !build.matched[i] && !(drop_null_keys && build.null_key[i]))
                    .collect();
                let out = filter_record_batch(&build.batch, &BooleanArray::from(keep))?;
                Ok(Some(self.relabel(out)?))
            }
            _ => Ok(None),
        }
    }

    /// Same columns, with this operator's output schema.
    fn relabel(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let rows = batch.num_rows();
        self.output(batch.columns().to_vec(), rows)
    }
}

/// Schema of [build columns, probe columns] used to evaluate the residual filter.
fn joined_schema(build: &SchemaRef, probe: &SchemaRef) -> SchemaRef {
    let fields: Vec<_> = build
        .fields()
        .iter()
        .chain(probe.fields().iter())
        .map(|f| f.as_ref().clone().with_nullable(true))
        .collect();
    Arc::new(arrow::datatypes::Schema::new(fields))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical_plan::collect;
    use crate::physical_plan::scan::MemoryExec;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};

    /// A one-key table: (k, tag).
    fn table(name: &str, keys: Vec<Option<i64>>, tags: Vec<&str>) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(keys)),
                Arc::new(StringArray::from(tags)),
            ],
        )
        .unwrap();
        Arc::new(MemoryExec::new(
            name,
            vec![batch],
            schema.clone(),
            None,
            schema,
        ))
    }

    fn key() -> PhysicalExpr {
        PhysicalExpr::Column {
            index: 0,
            name: "k".into(),
        }
    }

    /// Run a join and return the sorted `tag` values of every output row.
    fn run(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        t: HashJoinType,
        null_aware: bool,
    ) -> Vec<String> {
        let (l, r) = t.output_sides();
        let mut fields = vec![];
        if l {
            fields.extend(
                left.schema()
                    .fields()
                    .iter()
                    .map(|f| f.as_ref().clone().with_nullable(true)),
            );
        }
        if r {
            fields.extend(
                right
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.as_ref().clone().with_nullable(true)),
            );
        }
        let schema = Arc::new(Schema::new(fields));
        let join = HashJoinExec::new(
            left,
            right,
            vec![(key(), key())],
            None,
            t,
            null_aware,
            schema,
        );
        let mut out = vec![];
        for b in collect(&join).unwrap() {
            for row in 0..b.num_rows() {
                let tags: Vec<String> = (0..b.num_columns())
                    .filter(|c| b.schema().field(*c).name() == "tag")
                    .map(|c| {
                        let a = b.column(c).as_any().downcast_ref::<StringArray>().unwrap();
                        if a.is_null(row) {
                            "-".to_string()
                        } else {
                            a.value(row).to_string()
                        }
                    })
                    .collect();
                out.push(tags.join("|"));
            }
        }
        out.sort();
        out
    }

    fn build() -> Arc<dyn ExecutionPlan> {
        table(
            "b",
            vec![Some(1), Some(2), Some(2), None],
            vec!["b1", "b2", "b2x", "bnull"],
        )
    }

    fn probe() -> Arc<dyn ExecutionPlan> {
        table("p", vec![Some(2), Some(3), None], vec!["p2", "p3", "pnull"])
    }

    #[test]
    fn inner_and_outer_joins() {
        assert_eq!(
            run(build(), probe(), HashJoinType::Inner, false),
            ["b2x|p2", "b2|p2"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::Left, false),
            ["b1|-", "b2x|p2", "b2|p2", "bnull|-"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::Right, false),
            ["-|p3", "-|pnull", "b2x|p2", "b2|p2"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::Full, false),
            ["-|p3", "-|pnull", "b1|-", "b2x|p2", "b2|p2", "bnull|-"]
        );
    }

    #[test]
    fn semi_and_anti_joins() {
        assert_eq!(
            run(build(), probe(), HashJoinType::LeftSemi, false),
            ["b2", "b2x"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::LeftAnti, false),
            ["b1", "bnull"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::RightSemi, false),
            ["p2"]
        );
        assert_eq!(
            run(build(), probe(), HashJoinType::RightAnti, false),
            ["p3", "pnull"]
        );
    }

    #[test]
    fn null_aware_anti_join_follows_not_in_semantics() {
        // probe NOT IN (build keys): build contains NULL, so nothing qualifies.
        assert!(run(build(), probe(), HashJoinType::RightAnti, true).is_empty());
        // build without NULLs: 3 qualifies, NULL does not.
        let clean = table("b", vec![Some(1), Some(2)], vec!["b1", "b2"]);
        assert_eq!(run(clean, probe(), HashJoinType::RightAnti, true), ["p3"]);
        // empty subquery: everything qualifies, even NULL.
        let empty = table("b", vec![], vec![]);
        assert_eq!(
            run(empty, probe(), HashJoinType::RightAnti, true),
            ["p2", "p3", "pnull"]
        );
        // LeftAnti variant (outer side is the build side): probe has NULL -> nothing.
        assert!(run(build(), probe(), HashJoinType::LeftAnti, true).is_empty());
        let no_null_probe = table("p", vec![Some(2)], vec!["p2"]);
        assert_eq!(
            run(build(), no_null_probe, HashJoinType::LeftAnti, true),
            ["b1"]
        );
    }
}
