//! Thin wrapper around sqlparser-rs.

use sqlparser::ast::Statement;
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

use crate::error::{QfError, Result};

/// Parse a script of `;`-separated statements.
pub fn parse_statements(sql: &str) -> Result<Vec<Statement>> {
    Ok(Parser::parse_sql(&GenericDialect {}, sql)?)
}

/// Parse exactly one SQL statement into an AST.
pub fn parse_sql(sql: &str) -> Result<Statement> {
    let dialect = GenericDialect {};
    let mut statements = Parser::parse_sql(&dialect, sql)?;
    match statements.len() {
        1 => Ok(statements.remove(0)),
        0 => Err(QfError::Internal("empty SQL input".to_string())),
        n => Err(QfError::NotImplemented(format!(
            "expected 1 statement, got {n}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_select() {
        let stmt = parse_sql("SELECT a, b FROM t WHERE a > 1").unwrap();
        assert!(matches!(stmt, Statement::Query(_)));
    }

    #[test]
    fn rejects_garbage() {
        let err = parse_sql("SELEKT oops").unwrap_err();
        assert!(matches!(err, QfError::Parse(_)));
    }

    #[test]
    fn rejects_multiple_statements() {
        let err = parse_sql("SELECT 1; SELECT 2").unwrap_err();
        assert!(matches!(err, QfError::NotImplemented(_)));
    }
}
