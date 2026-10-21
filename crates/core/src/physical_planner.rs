//! Physical planner: maps each logical operator to an executable operator.

use std::sync::Arc;

use arrow::compute::SortOptions;

use crate::catalog::{Catalog, TableSource};
use crate::error::{QfError, Result};
use crate::expr::{split_conjunction, Expr, Operator};
use crate::logical_plan::{JoinType, LogicalPlan};
use crate::physical_expr::{cast_if_needed, comparison_type, create_physical_expr, PhysicalExpr};
use crate::physical_plan::aggregate::{AggregateExpr, HashAggregateExec};
use crate::physical_plan::filter::FilterExec;
use crate::physical_plan::hash_join::{HashJoinExec, HashJoinType};
use crate::physical_plan::limit::LimitExec;
use crate::physical_plan::nested_loop_join::NestedLoopJoinExec;
use crate::physical_plan::projection::ProjectionExec;
use crate::physical_plan::scan::{CsvExec, MemoryExec, ParquetExec};
use crate::physical_plan::sort::{PhysicalSortExpr, SortExec, TopKExec};
use crate::physical_plan::ExecutionPlan;
use crate::schema::QfSchema;

/// Combine predicates with AND.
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

/// Split a join condition into equi-join key pairs `(left_expr, right_expr)` and the rest.
pub fn extract_equi_keys(
    on: Option<&Expr>,
    left: &QfSchema,
    right: &QfSchema,
) -> (Vec<(Expr, Expr)>, Vec<Expr>) {
    let mut keys = Vec::new();
    let mut residual = Vec::new();
    let Some(on) = on else {
        return (keys, residual);
    };
    for conjunct in split_conjunction(on) {
        if let Expr::BinaryExpr {
            left: a,
            op: Operator::Eq,
            right: b,
        } = conjunct
        {
            if refers_only_to(a, left) && refers_only_to(b, right) {
                keys.push((a.as_ref().clone(), b.as_ref().clone()));
                continue;
            }
            if refers_only_to(b, left) && refers_only_to(a, right) {
                keys.push((b.as_ref().clone(), a.as_ref().clone()));
                continue;
            }
        }
        residual.push(conjunct.clone());
    }
    (keys, residual)
}

/// Turns logical plans into physical plans.
pub struct PhysicalPlanner<'a> {
    catalog: &'a dyn Catalog,
}

impl<'a> PhysicalPlanner<'a> {
    pub fn new(catalog: &'a dyn Catalog) -> Self {
        Self { catalog }
    }

    pub fn create_physical_plan(&self, plan: &LogicalPlan) -> Result<Arc<dyn ExecutionPlan>> {
        match plan {
            LogicalPlan::TableScan {
                table_name,
                source_schema,
                projection,
                filters,
                schema,
                ..
            } => {
                let entry = self.catalog.table(table_name)?;
                let out_schema = schema.to_arrow();
                let scan: Arc<dyn ExecutionPlan> = match &entry.source {
                    TableSource::Memory(batches) => Arc::new(MemoryExec::new(
                        table_name,
                        batches.clone(),
                        source_schema.clone(),
                        projection.clone(),
                        out_schema,
                    )),
                    TableSource::Csv {
                        path,
                        has_header,
                        delimiter,
                    } => Arc::new(CsvExec::new(
                        path.clone(),
                        *has_header,
                        *delimiter,
                        source_schema.clone(),
                        projection.clone(),
                        out_schema,
                    )),
                    TableSource::Parquet { path } => Arc::new(ParquetExec::new(
                        path.clone(),
                        source_schema.clone(),
                        projection.clone(),
                        out_schema,
                    )),
                };
                // Filters pushed into the scan are still evaluated exactly, right above it.
                match conjunction(filters.iter().cloned()) {
                    Some(pred) => {
                        let pred = create_physical_expr(&pred, schema)?;
                        Ok(Arc::new(FilterExec::new(scan, pred)))
                    }
                    None => Ok(scan),
                }
            }
            LogicalPlan::SubqueryAlias { input, .. } => self.create_physical_plan(input),
            LogicalPlan::Filter { input, predicate } => {
                let child = self.create_physical_plan(input)?;
                let pred = create_physical_expr(predicate, input.schema())?;
                Ok(Arc::new(FilterExec::new(child, pred)))
            }
            LogicalPlan::Projection {
                input,
                exprs,
                schema,
            } => {
                let child = self.create_physical_plan(input)?;
                let exprs = exprs
                    .iter()
                    .map(|e| create_physical_expr(e, input.schema()))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(ProjectionExec::new(
                    child,
                    exprs,
                    schema.to_arrow(),
                )))
            }
            LogicalPlan::Join {
                left,
                right,
                join_type,
                on,
                schema,
            } => self.plan_join(left, right, *join_type, on.as_ref(), schema),
            LogicalPlan::Aggregate {
                input,
                group_expr,
                aggr_expr,
                schema,
            } => {
                let child = self.create_physical_plan(input)?;
                let in_schema = input.schema();
                let groups = group_expr
                    .iter()
                    .map(|e| create_physical_expr(e, in_schema))
                    .collect::<Result<Vec<_>>>()?;
                let aggs = aggr_expr
                    .iter()
                    .map(|e| self.plan_aggregate_expr(e, in_schema))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(HashAggregateExec::new(
                    child,
                    groups,
                    aggs,
                    schema.to_arrow(),
                )))
            }
            LogicalPlan::Sort { input, exprs } => {
                let child = self.create_physical_plan(input)?;
                let keys = self.plan_sort_keys(exprs, input.schema())?;
                Ok(Arc::new(SortExec::new(child, keys)))
            }
            LogicalPlan::Limit { input, skip, fetch } => {
                if let Some(fetch) = fetch {
                    if let Some(topk) = self.try_plan_topk(input, skip + fetch)? {
                        return Ok(Arc::new(LimitExec::new(topk, *skip, Some(*fetch))));
                    }
                }
                let child = self.create_physical_plan(input)?;
                Ok(Arc::new(LimitExec::new(child, *skip, *fetch)))
            }
        }
    }

    /// `ORDER BY ... LIMIT k` => TopK(k) instead of a full sort. Projections between the
    /// Limit and the Sort (e.g. dropping hidden sort columns) do not change row order,
    /// so they are kept above the TopK.
    fn try_plan_topk(
        &self,
        input: &LogicalPlan,
        k: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let mut projections = Vec::new();
        let mut node = input;
        while let LogicalPlan::Projection { input, .. } = node {
            projections.push(node);
            node = input;
        }
        let LogicalPlan::Sort {
            input: sort_input,
            exprs,
        } = node
        else {
            return Ok(None);
        };
        let child = self.create_physical_plan(sort_input)?;
        let keys = self.plan_sort_keys(exprs, sort_input.schema())?;
        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(TopKExec::new(child, keys, k));
        for p in projections.into_iter().rev() {
            if let LogicalPlan::Projection {
                input,
                exprs,
                schema,
            } = p
            {
                let exprs = exprs
                    .iter()
                    .map(|e| create_physical_expr(e, input.schema()))
                    .collect::<Result<Vec<_>>>()?;
                plan = Arc::new(ProjectionExec::new(plan, exprs, schema.to_arrow()));
            }
        }
        Ok(Some(plan))
    }

    fn plan_sort_keys(
        &self,
        exprs: &[crate::logical_plan::SortExpr],
        schema: &QfSchema,
    ) -> Result<Vec<PhysicalSortExpr>> {
        exprs
            .iter()
            .map(|s| {
                Ok(PhysicalSortExpr {
                    expr: create_physical_expr(&s.expr, schema)?,
                    options: SortOptions {
                        descending: !s.asc,
                        nulls_first: s.nulls_first,
                    },
                })
            })
            .collect()
    }

    fn plan_aggregate_expr(&self, expr: &Expr, schema: &QfSchema) -> Result<AggregateExpr> {
        match expr.unalias() {
            Expr::AggregateFunction {
                func,
                args,
                distinct,
            } => {
                let (arg, input_type) = match args.first() {
                    Some(a) => (Some(create_physical_expr(a, schema)?), a.data_type(schema)?),
                    None => (None, arrow::datatypes::DataType::Int64),
                };
                Ok(AggregateExpr {
                    func: *func,
                    arg,
                    distinct: *distinct,
                    input_type,
                })
            }
            other => Err(QfError::Internal(format!(
                "expected an aggregate function, got {other}"
            ))),
        }
    }

    fn plan_join(
        &self,
        left: &LogicalPlan,
        right: &LogicalPlan,
        join_type: JoinType,
        on: Option<&Expr>,
        schema: &QfSchema,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (l_schema, r_schema) = (left.schema(), right.schema());
        let (keys, residual) = extract_equi_keys(on, l_schema, r_schema);
        let combined = l_schema.join(r_schema)?;
        let l_plan = self.create_physical_plan(left)?;
        let r_plan = self.create_physical_plan(right)?;

        if keys.is_empty() {
            return self.plan_nested_loop_join(l_plan, r_plan, left, right, join_type, on, schema);
        }

        let mut phys_keys = Vec::new();
        for (lk, rk) in &keys {
            let (lt, rt) = (lk.data_type(l_schema)?, rk.data_type(r_schema)?);
            let target = comparison_type(&lt, &rt)?;
            let l = cast_if_needed(create_physical_expr(lk, l_schema)?, &lt, &target);
            let r = cast_if_needed(create_physical_expr(rk, r_schema)?, &rt, &target);
            phys_keys.push((l, r));
        }
        let filter = conjunction(residual)
            .map(|f| create_physical_expr(&f, &combined))
            .transpose()?;
        let hj_type = match join_type {
            JoinType::Inner => HashJoinType::Inner,
            JoinType::Left => HashJoinType::Left,
            JoinType::Right => HashJoinType::Right,
            JoinType::Full => HashJoinType::Full,
        };
        Ok(Arc::new(HashJoinExec::new(
            l_plan,
            r_plan,
            phys_keys,
            filter,
            hj_type,
            false,
            schema.to_arrow(),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_nested_loop_join(
        &self,
        l_plan: Arc<dyn ExecutionPlan>,
        r_plan: Arc<dyn ExecutionPlan>,
        left: &LogicalPlan,
        right: &LogicalPlan,
        join_type: JoinType,
        on: Option<&Expr>,
        schema: &QfSchema,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match join_type {
            JoinType::Inner | JoinType::Left => {
                let combined = left.schema().join(right.schema())?;
                let filter = on.map(|f| create_physical_expr(f, &combined)).transpose()?;
                Ok(Arc::new(NestedLoopJoinExec::new(
                    l_plan,
                    r_plan,
                    filter,
                    join_type == JoinType::Left,
                    schema.to_arrow(),
                )))
            }
            JoinType::Right => {
                // a RIGHT JOIN b == b LEFT JOIN a, then restore the column order
                let swapped = right
                    .schema()
                    .join(&left.schema().clone().into_nullable())?;
                let filter = on.map(|f| create_physical_expr(f, &swapped)).transpose()?;
                let nlj = Arc::new(NestedLoopJoinExec::new(
                    r_plan,
                    l_plan,
                    filter,
                    true,
                    swapped.to_arrow(),
                ));
                let (nl, nr) = (left.schema().len(), right.schema().len());
                let exprs = (0..nl)
                    .map(|i| (nr + i, swapped.field(nr + i).name().to_string()))
                    .chain((0..nr).map(|i| (i, swapped.field(i).name().to_string())))
                    .map(|(index, name)| PhysicalExpr::Column { index, name })
                    .collect();
                Ok(Arc::new(ProjectionExec::new(nlj, exprs, schema.to_arrow())))
            }
            JoinType::Full => Err(QfError::NotImplemented(
                "FULL JOIN without an equality condition".into(),
            )),
        }
    }
}
