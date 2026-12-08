//! TPC-H benchmark: each of the 22 queries over tables held in memory.
//!
//! Data comes from `QF_TPCH_DATA` (default `data/tpch/sf1`, generated with `tpchgen-cli`
//! or `scripts/tpch_reference.py generate`). Run with `cargo bench -p queryforge-core --bench tpch`;
//! select queries with a filter, e.g. `-- q01`.

use std::path::PathBuf;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};
use queryforge_core::catalog::MemoryCatalog;
use queryforge_core::{tpch, SessionContext};

fn bench_tpch(c: &mut Criterion) {
    let data = std::env::var("QF_TPCH_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/tpch/sf1"));
    if !data.join("lineitem.parquet").exists() {
        eprintln!("no TPC-H data in {}; skipping", data.display());
        return;
    }
    let mut catalog = MemoryCatalog::new();
    tpch::register_tables(&mut catalog, &data, true).expect("load TPC-H tables");
    let ctx = SessionContext::with_catalog(catalog);
    // Table statistics are computed on first use; do it before measuring.
    for n in 1..=22 {
        ctx.sql(tpch::query(n).unwrap()).expect("query runs");
    }
    let mut group = c.benchmark_group("tpch");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5));
    for n in 1..=22 {
        let sql = tpch::query(n).unwrap();
        group.bench_function(format!("q{n:02}"), |b| b.iter(|| ctx.sql(sql).unwrap()));
    }
    group.finish();
}

criterion_group!(benches, bench_tpch);
criterion_main!(benches);
