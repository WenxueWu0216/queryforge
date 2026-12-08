//! Transaction benchmark: concurrent bank transfers under snapshot isolation, and commit
//! latency with and without a concurrent long-running reader.
//!
//! usage: cargo run --release --example txn_bench -- [work_dir]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arrow::array::AsArray;
use arrow::datatypes::Int64Type;
use queryforge_core::{QfError, Result, SessionContext};

fn scalar(ctx: &SessionContext, sql: &str) -> Result<i64> {
    Ok(ctx.sql(sql)?[0]
        .column(0)
        .as_primitive::<Int64Type>()
        .value(0))
}

/// xorshift, so runs need no extra crates and are repeatable.
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)]
}

fn transfers(work: &std::path::Path, threads: usize, accounts: u64, seconds: f64) -> Result<()> {
    let dir = work.join(format!("bank-{threads}-{accounts}"));
    let _ = std::fs::remove_dir_all(&dir);
    let ctx = SessionContext::open(&dir)?;
    ctx.sql("CREATE TABLE acct (id BIGINT NOT NULL, bal BIGINT NOT NULL)")?;
    let rows: Vec<String> = (0..accounts).map(|i| format!("({i}, 1000)")).collect();
    ctx.sql(&format!("INSERT INTO acct VALUES {}", rows.join(", ")))?;
    let expected = 1000 * accounts as i64;

    let committed = AtomicU64::new(0);
    let aborted = AtomicU64::new(0);
    let audits = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let start = Instant::now();
    std::thread::scope(|s| -> Result<()> {
        let auditor = {
            let session = ctx.new_session();
            let (stop, audits) = (&stop, &audits);
            s.spawn(move || -> Result<()> {
                while !stop.load(Ordering::Relaxed) {
                    let sum = scalar(&session, "SELECT sum(bal) FROM acct")?;
                    assert_eq!(sum, expected, "snapshot saw a partial transfer");
                    audits.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            })
        };
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let session = ctx.new_session();
                let (stop, committed, aborted) = (&stop, &committed, &aborted);
                s.spawn(move || -> Result<()> {
                    let mut rng = Rng(0x9e3779b97f4a7c15 ^ (t as u64 + 1));
                    while !stop.load(Ordering::Relaxed) {
                        let a = rng.next(accounts);
                        let b = (a + 1 + rng.next(accounts - 1)) % accounts;
                        let amount = 1 + rng.next(50);
                        let sql = format!(
                            "BEGIN; UPDATE acct SET bal = bal - {amount} WHERE id = {a}; \
                             UPDATE acct SET bal = bal + {amount} WHERE id = {b}; COMMIT"
                        );
                        match session.sql(&sql) {
                            Ok(_) => committed.fetch_add(1, Ordering::Relaxed),
                            Err(QfError::Conflict(_)) => aborted.fetch_add(1, Ordering::Relaxed),
                            Err(e) => return Err(e),
                        };
                    }
                    Ok(())
                })
            })
            .collect();
        std::thread::sleep(Duration::from_secs_f64(seconds));
        stop.store(true, Ordering::Relaxed);
        for w in workers {
            w.join().unwrap()?;
        }
        auditor.join().unwrap()
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let c = committed.load(Ordering::Relaxed);
    let a = aborted.load(Ordering::Relaxed);
    assert_eq!(scalar(&ctx, "SELECT sum(bal) FROM acct")?, expected);
    println!(
        "threads={threads} accounts={accounts} committed={c} ({:.0}/s) aborted={a} ({:.1}%) audits={} all_consistent=true",
        c as f64 / elapsed,
        100.0 * a as f64 / (a + c).max(1) as f64,
        audits.load(Ordering::Relaxed)
    );
    Ok(())
}

fn commit_latency(work: &std::path::Path, with_reader: bool) -> Result<()> {
    let dir = work.join(format!("latency-{with_reader}"));
    let _ = std::fs::remove_dir_all(&dir);
    let ctx = SessionContext::open(&dir)?;
    ctx.sql("CREATE TABLE big (id BIGINT NOT NULL, payload VARCHAR)")?;
    for chunk in 0..20 {
        let rows: Vec<String> = (0..10_000)
            .map(|i| format!("({}, 'payload payload payload {i}')", chunk * 10_000 + i))
            .collect();
        ctx.sql(&format!("INSERT INTO big VALUES {}", rows.join(", ")))?;
    }
    ctx.sql("CREATE TABLE log (id BIGINT NOT NULL)")?;
    let stop = AtomicBool::new(false);
    let scans = AtomicU64::new(0);
    let mut lat = Vec::new();
    std::thread::scope(|s| -> Result<()> {
        let reader = with_reader.then(|| {
            let session = ctx.new_session();
            let (stop, scans) = (&stop, &scans);
            s.spawn(move || -> Result<()> {
                session.sql("BEGIN")?;
                while !stop.load(Ordering::Relaxed) {
                    scalar(
                        &session,
                        "SELECT count(*) FROM big WHERE payload LIKE '%9%'",
                    )?;
                    scans.fetch_add(1, Ordering::Relaxed);
                }
                session.sql("COMMIT")?;
                Ok(())
            })
        });
        std::thread::sleep(Duration::from_millis(200));
        for i in 0..2000 {
            let t = Instant::now();
            ctx.sql(&format!("INSERT INTO log VALUES ({i})"))?;
            lat.push(t.elapsed().as_secs_f64() * 1e3);
        }
        stop.store(true, Ordering::Relaxed);
        if let Some(r) = reader {
            r.join().unwrap()?;
        }
        Ok(())
    })?;
    println!(
        "reader={with_reader} commits=2000 p50={:.3}ms p99={:.3}ms max={:.3}ms reader_full_scans_of_200k_rows={}",
        percentile(&mut lat, 0.5),
        percentile(&mut lat, 0.99),
        percentile(&mut lat, 1.0),
        scans.load(Ordering::Relaxed)
    );
    Ok(())
}

fn main() -> Result<()> {
    let work = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/txn-bench".into()),
    );
    std::fs::create_dir_all(&work)?;
    println!("== transfers (BEGIN; 2 UPDATEs; COMMIT), 5 s each, fsync on ==");
    for (threads, accounts) in [(1, 1000), (4, 1000), (4, 10)] {
        transfers(&work, threads, accounts, 5.0)?;
    }
    println!("\n== single-row commit latency, with and without a concurrent snapshot reader ==");
    commit_latency(&work, false)?;
    commit_latency(&work, true)?;
    Ok(())
}
