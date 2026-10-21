//! `qf` command-line entry point.

use std::process::ExitCode;

use queryforge_core::catalog::demo_catalog;
use queryforge_core::planner::SqlToRel;
use queryforge_core::sql::parse_sql;
use queryforge_core::Result;

fn run(sql: &str, show_ast: bool) -> Result<()> {
    if show_ast {
        let statement = parse_sql(sql)?;
        println!("{statement:#?}");
        return Ok(());
    }
    let catalog = demo_catalog();
    let planner = SqlToRel::new(&catalog);
    let plan = planner.sql_to_plan(sql)?;
    println!("{plan}");
    Ok(())
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let show_ast = args.first().is_some_and(|a| a == "--ast");
    if show_ast {
        args.remove(0);
    }
    let sql = args.join(" ");
    if sql.trim().is_empty() {
        eprintln!("usage: qf [--ast] \"<SQL>\"");
        return ExitCode::from(2);
    }
    match run(&sql, show_ast) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
