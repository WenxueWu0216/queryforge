//! Time TPC-H queries over a stored database (built by `storage_bench` or
//! `tpch::load_into_database`), for profiling and before/after comparisons.
//!
//! usage: cargo run --release --example query_times -- <db_dir> [runs] [query numbers...]

use std::time::Instant;

use queryforge_core::{tpch, Result, SessionContext};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .expect("usage: query_times <db_dir> [runs] [queries...]");
    let runs: usize = args.get(1).map_or(5, |r| r.parse().unwrap());
    let queries: Vec<usize> = if args.len() > 2 {
        args[2..].iter().map(|q| q.parse().unwrap()).collect()
    } else {
        (1..=22).collect()
    };
    let ctx = SessionContext::open(dir)?;
    let mut total = 0.0;
    for n in queries {
        let sql = tpch::query(n)?;
        ctx.sql(sql)?;
        let mut times: Vec<f64> = (0..runs)
            .map(|_| {
                let start = Instant::now();
                ctx.sql(sql).unwrap();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[times.len() / 2];
        total += median;
        println!("Q{n:02} {median:.1} ms");
    }
    println!("total {total:.0} ms");
    Ok(())
}
