//! Physical planner: maps each logical operator to an executable operator.

use std::sync::Arc;

use crate::catalog::{Catalog, TableSource};
use crate::error::{QfError, Result};
use crate::expr::{Expr, Operator};
use crate::logical_plan::LogicalPlan;
use crate::physical_expr::create_physical_expr;
use crate::physical_plan::filter::FilterExec;
use crate::physical_plan::limit::LimitExec;
use crate::physical_plan::projection::ProjectionExec;
use crate::physical_plan::scan::{CsvExec, MemoryExec, ParquetExec};
use crate::physical_plan::ExecutionPlan;

/// Combine predicates with AND.
pub fn conjunction(exprs: impl IntoIterator<Item = Expr>) -> Option<Expr> {
    exprs.into_iter().reduce(|a, b| Expr::BinaryExpr {
        left: Box::new(a),
        op: Operator::And,
        right: Box::new(b),
    })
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
            LogicalPlan::Limit { input, skip, fetch } => {
                let child = self.create_physical_plan(input)?;
                Ok(Arc::new(LimitExec::new(child, *skip, *fetch)))
            }
            other => Err(QfError::NotImplemented(format!(
                "physical operator for: {}",
                other.display_indent().lines().next().unwrap_or_default()
            ))),
        }
    }
}
