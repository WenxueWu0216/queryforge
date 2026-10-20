//! `qf` command-line entry point.

use std::process::ExitCode;

use queryforge_core::sql::parse_sql;

fn main() -> ExitCode {
    let sql: String = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    if sql.trim().is_empty() {
        eprintln!("usage: qf \"<SQL>\"");
        return ExitCode::from(2);
    }
    match parse_sql(&sql) {
        Ok(stmt) => {
            println!("Parsed OK:\n{stmt}\n\nAST:\n{stmt:#?}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
