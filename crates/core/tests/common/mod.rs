//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::PathBuf;

use arrow::record_batch::RecordBatch;
use arrow::util::pretty::pretty_format_batches;
use queryforge_core::catalog::sample_catalog;
use queryforge_core::SessionContext;

/// Path to `data/sample` at the repository root.
pub fn sample_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/sample")
}

/// Context over the sample CSV files.
pub fn sample_context() -> SessionContext {
    SessionContext::with_catalog(sample_catalog(sample_dir()).expect("sample data present"))
}

/// Pretty-printed batches as one string.
pub fn format(batches: &[RecordBatch]) -> String {
    pretty_format_batches(batches).unwrap().to_string()
}

/// Run a query and return the pretty-printed result.
pub fn run(ctx: &SessionContext, sql: &str) -> String {
    let batches = ctx
        .sql(sql)
        .unwrap_or_else(|e| panic!("query failed: {sql}\n{e}"));
    format(&batches)
}

/// Lines of a pretty-printed table, data rows sorted (for order-insensitive comparison).
pub fn sorted_rows(table: &str) -> Vec<String> {
    let lines: Vec<&str> = table.lines().collect();
    if lines.len() < 4 {
        return lines.iter().map(|s| s.to_string()).collect();
    }
    let mut body: Vec<String> = lines[3..lines.len() - 1]
        .iter()
        .map(|s| s.to_string())
        .collect();
    body.sort();
    let mut out: Vec<String> = lines[..3].iter().map(|s| s.to_string()).collect();
    out.extend(body);
    out.push(lines[lines.len() - 1].to_string());
    out
}

/// Assert a query's result equals `expected` (both pretty tables).
#[track_caller]
pub fn assert_query(ctx: &SessionContext, sql: &str, expected: &str) {
    let actual = run(ctx, sql);
    assert_eq!(
        actual.trim(),
        expected.trim(),
        "\nquery: {sql}\nactual:\n{actual}\n"
    );
}
