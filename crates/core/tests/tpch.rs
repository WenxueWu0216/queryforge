//! All 22 TPC-H queries, compared value by value with answers computed by DuckDB.
//!
//! Data and answers are produced by `scripts/tpch_reference.py`; by default the test looks
//! for `data/tpch/sf0.01` and `data/tpch/answers-sf0.01` (override with `QF_TPCH_DATA` and
//! `QF_TPCH_ANSWERS`). If they are missing the test is skipped with a message.

use std::path::{Path, PathBuf};

use arrow::record_batch::RecordBatch;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use queryforge_core::catalog::MemoryCatalog;
use queryforge_core::{tpch, SessionContext};

fn dir(var: &str, default: &str) -> PathBuf {
    std::env::var(var).map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(default)
    })
}

/// Minimal CSV parser (quoted fields, doubled quotes).
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => row.push(std::mem::take(&mut field)),
            ('\n', false) => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            ('\r', false) => {}
            (c, _) => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn to_strings(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let options = FormatOptions::default().with_null("NULL");
    let mut out = Vec::new();
    for b in batches {
        let formatters: Vec<_> = b
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for i in 0..b.num_rows() {
            out.push(formatters.iter().map(|f| f.value(i).to_string()).collect());
        }
    }
    out
}

/// Numbers match within a relative 1e-9 (DOUBLE results such as AVG may differ in the last
/// bits); everything else must be identical.
fn values_match(actual: &str, expected: &str) -> bool {
    if actual == expected {
        return true;
    }
    match (actual.parse::<f64>(), expected.parse::<f64>()) {
        (Ok(a), Ok(e)) => (a - e).abs() <= 1e-9 * e.abs().max(1.0),
        _ => false,
    }
}

fn check_query(ctx: &SessionContext, n: usize, answers: &Path) -> Result<(), String> {
    let sql = tpch::query(n).unwrap();
    let batches = ctx.sql(sql).map_err(|e| format!("q{n:02} failed: {e}"))?;
    let actual = to_strings(&batches);
    let text = std::fs::read_to_string(answers.join(format!("q{n:02}.csv")))
        .map_err(|e| format!("q{n:02}: no answer file: {e}"))?;
    let expected = &parse_csv(&text)[1..];
    if actual.len() != expected.len() {
        return Err(format!(
            "q{n:02}: {} rows, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let ok = a.len() == e.len() && a.iter().zip(e).all(|(x, y)| values_match(x, y));
        if !ok {
            return Err(format!("q{n:02} row {i}: got {a:?}, expected {e:?}"));
        }
    }
    Ok(())
}

#[test]
fn tpch_queries_match_duckdb() {
    let data = dir("QF_TPCH_DATA", "data/tpch/sf0.01");
    let answers = dir("QF_TPCH_ANSWERS", "data/tpch/answers-sf0.01");
    if !data.join("lineitem.parquet").exists() || !answers.is_dir() {
        eprintln!(
            "skipping TPC-H test: {} or {} missing (see scripts/tpch_reference.py)",
            data.display(),
            answers.display()
        );
        return;
    }
    let mut catalog = MemoryCatalog::new();
    tpch::register_tables(&mut catalog, &data, true).unwrap();
    let ctx = SessionContext::with_catalog(catalog);
    let failures: Vec<String> = (1..=22)
        .filter_map(|n| check_query(&ctx, n, &answers).err())
        .collect();
    assert!(
        failures.is_empty(),
        "{} of 22 queries failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The same queries over tables stored in the LSM engine (loaded with CREATE TABLE AS).
#[test]
fn tpch_queries_on_stored_tables_match_duckdb() {
    let data = dir("QF_TPCH_DATA", "data/tpch/sf0.01");
    let answers = dir("QF_TPCH_ANSWERS", "data/tpch/answers-sf0.01");
    if !data.join("lineitem.parquet").exists() || !answers.is_dir() {
        eprintln!("skipping stored-table TPC-H test: data missing");
        return;
    }
    let db = tempfile::tempdir().unwrap();
    let options = queryforge_storage::Options {
        sync: false,
        ..Default::default()
    };
    let mut ctx = SessionContext::open_with_options(db.path(), options.clone()).unwrap();
    tpch::load_into_database(&mut ctx, &data).unwrap();
    drop(ctx);
    // Reopen so the queries read what was persisted.
    let ctx = SessionContext::open_with_options(db.path(), options).unwrap();
    let failures: Vec<String> = (1..=22)
        .filter_map(|n| check_query(&ctx, n, &answers).err())
        .collect();
    assert!(
        failures.is_empty(),
        "{} of 22 queries failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Per-query wall time on the test data (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn tpch_query_times() {
    let data = dir("QF_TPCH_DATA", "data/tpch/sf0.01");
    let mut catalog = MemoryCatalog::new();
    tpch::register_tables(&mut catalog, &data, true).unwrap();
    let ctx = SessionContext::with_catalog(catalog);
    for n in 1..=22 {
        let start = std::time::Instant::now();
        let rows: usize = ctx
            .sql(tpch::query(n).unwrap())
            .unwrap()
            .iter()
            .map(|b| b.num_rows())
            .sum();
        println!(
            "q{n:02}: {rows:>5} rows {:>9.1} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
}
