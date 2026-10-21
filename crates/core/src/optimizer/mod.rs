//! Rule-based logical optimizer. Each rule rewrites a LogicalPlan into an equivalent one.

use std::fmt::Debug;

use crate::error::Result;
use crate::logical_plan::LogicalPlan;

pub mod constant_folding;
pub mod decorrelate;
pub mod predicate_pushdown;
pub mod projection_pushdown;

pub use constant_folding::ConstantFolding;
pub use decorrelate::DecorrelateSubqueries;
pub use predicate_pushdown::PredicatePushdown;
pub use projection_pushdown::ProjectionPushdown;

/// A logical-plan rewrite that must preserve query results.
pub trait OptimizerRule: Debug + Send + Sync {
    fn name(&self) -> &'static str;
    fn rewrite(&self, plan: &LogicalPlan) -> Result<LogicalPlan>;
}

/// Runs a fixed sequence of rules.
#[derive(Debug)]
pub struct Optimizer {
    rules: Vec<Box<dyn OptimizerRule>>,
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::new(vec![
            Box::new(DecorrelateSubqueries),
            Box::new(ConstantFolding),
            Box::new(PredicatePushdown),
            Box::new(ProjectionPushdown),
        ])
    }
}

impl Optimizer {
    pub fn new(rules: Vec<Box<dyn OptimizerRule>>) -> Self {
        Self { rules }
    }

    pub fn rule_names(&self) -> Vec<&'static str> {
        self.rules.iter().map(|r| r.name()).collect()
    }

    pub fn optimize(&self, plan: &LogicalPlan) -> Result<LogicalPlan> {
        let mut plan = plan.clone();
        for rule in &self.rules {
            plan = rule.rewrite(&plan)?;
        }
        Ok(plan)
    }

    /// The plan after each rule, for `EXPLAIN VERBOSE`.
    pub fn optimize_with_trace(
        &self,
        plan: &LogicalPlan,
    ) -> Result<Vec<(&'static str, LogicalPlan)>> {
        let mut out = Vec::new();
        let mut plan = plan.clone();
        for rule in &self.rules {
            plan = rule.rewrite(&plan)?;
            out.push((rule.name(), plan.clone()));
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use crate::catalog::demo_catalog;
    use crate::logical_plan::LogicalPlan;
    use crate::planner::SqlToRel;

    pub fn plan(sql: &str) -> LogicalPlan {
        let catalog = demo_catalog();
        SqlToRel::new(&catalog).sql_to_plan(sql).unwrap()
    }

    /// Apply `rule` and compare the result with `expected` (EXPLAIN text).
    #[track_caller]
    pub fn assert_rule(rule: &dyn super::OptimizerRule, sql: &str, expected: &str) {
        let before = plan(sql);
        let after = rule.rewrite(&before).unwrap();
        assert_eq!(
            after.to_string().trim(),
            expected.trim(),
            "\nbefore:\n{before}\nafter:\n{after}\n"
        );
    }
}
