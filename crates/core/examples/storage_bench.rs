//! Storage engine benchmark: bulk load, TPC-H over stored tables, single-row commits and
//! WAL recovery. All numbers are measured on this machine when it runs.
//!
//! usage: cargo run --release --example storage_bench -- [tpch_dir] [work_dir]
//! (defaults: data/tpch/sf0.1 and target/storage-bench)

use std::path::{Path, PathBuf};
use std::time::Instant;

use queryforge_core::catalog::MemoryCatalog;
use queryforge_core::{tpch, Result, SessionContext};
use queryforge_storage::Options;

fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)]
}

fn time_query(ctx: &SessionContext, n: usize, runs: usize) -> Result<f64> {
    let sql = tpch::query(n)?;
    ctx.sql(sql)?;
    let mut times = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        ctx.sql(sql)?;
        times.push(ms(start));
    }
    Ok(median(times))
}

fn fresh(dir: &Path) -> PathBuf {
    let _ = std::fs::remove_dir_all(dir);
    dir.to_path_buf()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(args.first().map_or("data/tpch/sf0.1", String::as_str));
    let work = PathBuf::from(args.get(1).map_or("target/storage-bench", String::as_str));
    std::fs::create_dir_all(&work)?;

    // 1. Bulk load with CREATE TABLE AS (WAL fsync on, background compaction).
    let db_dir = fresh(&work.join("tpch"));
    let mut ctx = SessionContext::open(&db_dir)?;
    let start = Instant::now();
    let rows = tpch::load_into_database(&mut ctx, &data)?;
    let load_ms = ms(start);
    let stats = ctx.database().unwrap().kv().stats();
    println!("== bulk load ({}) ==", data.display());
    println!(
        "rows={rows} time={load_ms:.0}ms rate={:.0} rows/s",
        rows as f64 / (load_ms / 1e3)
    );
    println!(
        "flushes={} compactions={} trivial_moves={} flush_mb={:.1} compaction_written_mb={:.1} files_per_level={:?}",
        stats.flushes,
        stats.compactions,
        stats.trivial_moves,
        stats.flush_bytes_written as f64 / 1e6,
        stats.compaction_bytes_written as f64 / 1e6,
        stats.files_per_level
    );
    drop(ctx);
    println!("on_disk_mb={:.1}", dir_bytes(&db_dir) as f64 / 1e6);

    // 2. Clean reopen.
    let start = Instant::now();
    let ctx = SessionContext::open(&db_dir)?;
    println!("reopen_ms={:.1}", ms(start));

    // 3. TPC-H over stored tables vs the same data in memory and in Parquet files.
    let mut mem = MemoryCatalog::new();
    tpch::register_tables(&mut mem, &data, true)?;
    let mem_ctx = SessionContext::with_catalog(mem);
    let mut files = MemoryCatalog::new();
    tpch::register_tables(&mut files, &data, false)?;
    let file_ctx = SessionContext::with_catalog(files);
    println!("\n== TPC-H, median of 3 runs (ms) ==");
    println!("| Query | stored (LSM) | Parquet files | in-memory Arrow |");
    println!("|---|---:|---:|---:|");
    let (mut ts, mut tf, mut tm) = (0.0, 0.0, 0.0);
    for n in 1..=22 {
        let s = time_query(&ctx, n, 3)?;
        let f = time_query(&file_ctx, n, 3)?;
        let m = time_query(&mem_ctx, n, 3)?;
        ts += s;
        tf += f;
        tm += m;
        println!("| Q{n:02} | {s:.1} | {f:.1} | {m:.1} |");
    }
    println!("| Total | {ts:.0} | {tf:.0} | {tm:.0} |");
    drop(ctx);

    // 4. Single-row INSERT statements, each its own commit.
    println!("\n== single-row commits ==");
    for sync in [true, false] {
        let dir = fresh(&work.join(format!("commits-{sync}")));
        let ctx = SessionContext::open_with_options(
            &dir,
            Options {
                sync,
                ..Options::default()
            },
        )?;
        ctx.sql("CREATE TABLE kv (k BIGINT NOT NULL, v VARCHAR)")?;
        let n = 5000;
        let mut lat = Vec::with_capacity(n);
        let start = Instant::now();
        for i in 0..n {
            let t = Instant::now();
            ctx.sql(&format!("INSERT INTO kv VALUES ({i}, 'value number {i}')"))?;
            lat.push(ms(t));
        }
        let total = ms(start);
        println!(
            "fsync={sync} commits={n} rate={:.0}/s p50={:.3}ms p99={:.3}ms",
            n as f64 / (total / 1e3),
            percentile(&mut lat, 0.5),
            percentile(&mut lat, 0.99)
        );
    }

    // 5. Recovery: commit rows that stay in the WAL only (memtable never flushed), close
    //    without flushing, reopen and replay.
    println!("\n== WAL recovery ==");
    let dir = fresh(&work.join("recovery"));
    let opts = Options {
        memtable_bytes: 4 << 30,
        ..Options::default()
    };
    let statements = 1000;
    let per_statement = 1000;
    {
        let ctx = SessionContext::open_with_options(&dir, opts.clone())?;
        ctx.sql("CREATE TABLE events (id BIGINT NOT NULL, kind VARCHAR, amount DOUBLE)")?;
        for s in 0..statements {
            let values: Vec<String> = (0..per_statement)
                .map(|i| {
                    let id = s * per_statement + i;
                    format!("({id}, 'kind-{}', {}.5)", id % 17, id % 1000)
                })
                .collect();
            ctx.sql(&format!("INSERT INTO events VALUES {}", values.join(", ")))?;
        }
    }
    let wal_bytes = dir_bytes(&dir);
    let start = Instant::now();
    let ctx = SessionContext::open_with_options(&dir, opts)?;
    let recovery_ms = ms(start);
    let stats = ctx.database().unwrap().kv().stats();
    let count = ctx.sql("SELECT count(*) FROM events")?;
    let restored = count[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .unwrap()
        .value(0);
    println!(
        "rows_committed={} rows_after_recovery={restored} wal_records={} wal_mb={:.1} recovery_ms={recovery_ms:.0} ({:.0} MB/s)",
        statements * per_statement,
        stats.recovered_wal_records,
        wal_bytes as f64 / 1e6,
        wal_bytes as f64 / 1e6 / (recovery_ms / 1e3)
    );
    Ok(())
}
