# QueryForge

A vectorized SQL query engine in Rust, built on Apache Arrow.

SQL text is parsed by [sqlparser-rs](https://github.com/apache/datafusion-sqlparser-rs); everything after
the AST (binding, logical planning, optimization, physical operators) is implemented here.

```
SQL ──parse──> AST ──bind──> LogicalPlan ──plan──> ExecutionPlan ──execute──> Arrow RecordBatches
```

## Status

| Stage | Feature | Status |
|---|---|---|
| 0 | Workspace, CI, Arrow/Parquet smoke tests | done |
| 1 | `Expr`, `LogicalPlan`, SQL binder with type checking | done |
| 2 | Vectorized executor: CSV/Parquet/memory scan, filter, projection, limit | done |

## Layout

```
crates/
  core/
    src/
      catalog.rs          tables: name -> schema + source (memory / CSV / Parquet)
      schema.rs           QfSchema: Arrow fields + table qualifiers
      expr.rs             logical expressions, type inference
      logical_plan.rs     logical operators
      planner.rs          SQL AST -> LogicalPlan (binder)
      physical_expr.rs    expressions bound to column indices, evaluated with Arrow kernels
      physical_plan/      physical operators (pull-based iterators of RecordBatches)
      physical_planner.rs LogicalPlan -> ExecutionPlan
      context.rs          SessionContext: register tables, run SQL
  cli/                    `qf` command-line binary
data/sample/              small TPC-H-like CSV files (scripts/gen_sample_data.py)
```

## Build & run

```bash
cargo build
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# run a query against data/sample (the default data directory)
cargo run -q -p queryforge-cli -- "SELECT o_orderkey, o_totalprice FROM orders WHERE o_totalprice > 250000 LIMIT 5"

# show logical + physical plans
cargo run -q -p queryforge-cli -- --explain "SELECT o_orderkey FROM orders WHERE o_totalprice > 250000"
```
