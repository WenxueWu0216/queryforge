# QueryForge

A vectorized SQL query engine in Rust, built on Apache Arrow.

> Status: Stage 0 — project skeleton, CI, Arrow/Parquet/sqlparser smoke tests.

## Layout

```
crates/
  core/   # engine library: SQL -> logical plan -> optimizer -> physical execution
  cli/    # `qf` command-line binary
```

## Build & test

```bash
cargo build
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p queryforge-cli -- "SELECT a FROM t WHERE a > 1"
```
