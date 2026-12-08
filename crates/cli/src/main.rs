//! `qf` command-line entry point.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use arrow::util::pretty::pretty_format_batches;
use queryforge_core::catalog::{demo_catalog, MemoryCatalog};
use queryforge_core::sql::parse_sql;
use queryforge_core::tpch::load_into_memory;
use queryforge_core::{Result, SessionContext};

const USAGE: &str = "\
usage: qf [OPTIONS] \"<SQL>\"

options:
  --db <DIR>     open (or create) a database in DIR: CREATE TABLE, INSERT, UPDATE, DELETE
                 store tables there, and committed writes survive restarts
  --data <DIR>   register every .csv/.parquet file in DIR as a table (default: data/sample)
  --mem          decode the tables once and serve them from memory
  -f <FILE>      read the SQL from FILE
  --explain      print the logical, optimized and physical plans instead of running
                 the query (also: prefix the query with EXPLAIN or EXPLAIN VERBOSE)
  --no-optimize  run the plan exactly as the binder produced it
  --logical      print only the (unoptimized) logical plan
  --ast          print the parsed SQL syntax tree";

#[derive(Default)]
struct Args {
    db: Option<PathBuf>,
    data: Option<PathBuf>,
    mem: bool,
    explain: bool,
    no_optimize: bool,
    logical: bool,
    ast: bool,
    sql: String,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut args = Args::default();
    let mut sql_parts = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--db" => args.db = Some(it.next().ok_or("--db needs a directory")?.into()),
            "--data" => args.data = Some(it.next().ok_or("--data needs a directory")?.into()),
            "--mem" => args.mem = true,
            "-f" | "--file" => {
                let path = it.next().ok_or("-f needs a file")?;
                let sql = std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {path}: {e}"))?;
                sql_parts.push(sql);
            }
            "--explain" => args.explain = true,
            "--no-optimize" => args.no_optimize = true,
            "--logical" => args.logical = true,
            "--ast" => args.ast = true,
            "-h" | "--help" => return Err(String::new()),
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => sql_parts.push(other.to_string()),
        }
    }
    args.sql = sql_parts.join(" ");
    if args.sql.trim().is_empty() {
        return Err("missing SQL".into());
    }
    Ok(args)
}

fn build_context(data: Option<PathBuf>, mem: bool) -> Result<SessionContext> {
    let dir = data.or_else(|| {
        let default = PathBuf::from("data/sample");
        default.is_dir().then_some(default)
    });
    let catalog = match dir {
        Some(dir) => {
            let mut catalog = MemoryCatalog::new();
            let names = catalog.register_dir(&dir)?;
            if mem {
                for name in names {
                    load_into_memory(&mut catalog, &name)?;
                }
            }
            catalog
        }
        None => demo_catalog(),
    };
    Ok(SessionContext::with_catalog(catalog))
}

fn run(args: Args) -> Result<()> {
    if args.ast {
        println!("{:#?}", parse_sql(&args.sql)?);
        return Ok(());
    }
    let mut ctx = build_context(args.data, args.mem)?;
    if let Some(db) = &args.db {
        ctx.attach_database(db, Default::default())?;
    }
    ctx.set_optimizer_enabled(!args.no_optimize);
    let is_explain = args
        .sql
        .trim_start()
        .to_ascii_uppercase()
        .starts_with("EXPLAIN");
    if args.explain || is_explain {
        println!("{}", ctx.explain(&args.sql)?);
        return Ok(());
    }
    if args.logical {
        println!("{}", ctx.create_logical_plan(&args.sql)?);
        return Ok(());
    }
    let start = Instant::now();
    let batches = ctx.sql(&args.sql)?;
    let elapsed = start.elapsed();
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    if !batches.is_empty() {
        println!("{}", pretty_format_batches(&batches)?);
    }
    println!("{rows} row(s) in {:.3} ms", elapsed.as_secs_f64() * 1000.0);
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("error: {msg}\n");
            }
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
