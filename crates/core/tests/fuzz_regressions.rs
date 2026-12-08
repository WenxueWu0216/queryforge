//! Regression tests for mismatches the SQLite differential fuzzer (`fuzz_sqlite.rs`) found.
//! Each query runs on QueryForge (stored tables) and on SQLite, and the results must agree.

use arrow::array::{Array, AsArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use queryforge_core::SessionContext;
use queryforge_storage::Options;
use rusqlite::types::ValueRef;
use rusqlite::Connection;

fn setup(statements: &[&str]) -> (tempfile::TempDir, SessionContext, Connection) {
    let dir = tempfile::tempdir().unwrap();
    let ctx = SessionContext::open_with_options(
        dir.path(),
        Options {
            sync: false,
            ..Options::default()
        },
    )
    .unwrap();
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("PRAGMA case_sensitive_like = ON;")
        .unwrap();
    for s in statements {
        ctx.sql(s).unwrap_or_else(|e| panic!("{s}: {e}"));
        let lite = s
            .replace("BIGINT", "INTEGER")
            .replace("DOUBLE", "REAL")
            .replace("VARCHAR", "TEXT");
        conn.execute_batch(&lite).unwrap();
    }
    (dir, ctx, conn)
}

/// Rows as display strings; numbers are compared as f64 with -0.0 shown as 0.
fn ours(ctx: &SessionContext, sql: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for b in ctx.sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}")) {
        let cols: Vec<_> = b
            .columns()
            .iter()
            .map(|c| match c.data_type() {
                DataType::Utf8 => c.clone(),
                DataType::Boolean => {
                    cast(&cast(c, &DataType::Int64).unwrap(), &DataType::Float64).unwrap()
                }
                _ => cast(c, &DataType::Float64).unwrap(),
            })
            .collect();
        for r in 0..b.num_rows() {
            out.push(
                cols.iter()
                    .map(|c| {
                        if c.is_null(r) {
                            "NULL".into()
                        } else if let Some(f) = c.as_primitive_opt::<Float64Type>() {
                            format!("{}", f.value(r) + 0.0)
                        } else {
                            c.as_string::<i32>().value(r).to_string()
                        }
                    })
                    .collect(),
            );
        }
    }
    out
}

fn sqlite(conn: &Connection, sql: &str) -> Vec<Vec<String>> {
    let mut stmt = conn.prepare(sql).unwrap();
    let width = stmt.column_count();
    let mut rows = stmt.query([]).unwrap();
    let mut out = Vec::new();
    while let Some(row) = rows.next().unwrap() {
        out.push(
            (0..width)
                .map(|i| match row.get_ref(i).unwrap() {
                    ValueRef::Null => "NULL".into(),
                    ValueRef::Integer(v) => format!("{}", v as f64),
                    ValueRef::Real(v) => format!("{}", v + 0.0),
                    ValueRef::Text(t) => String::from_utf8_lossy(t).into(),
                    ValueRef::Blob(_) => unreachable!(),
                })
                .collect(),
        );
    }
    out
}

#[track_caller]
fn same(ctx: &SessionContext, conn: &Connection, sql: &str, ordered: bool) {
    let (mut a, mut b) = (ours(ctx, sql), sqlite(conn, sql));
    if !ordered {
        a.sort();
        b.sort();
    }
    assert_eq!(a, b, "\n{sql}");
}

const FLOATS: &[&str] = &[
    "CREATE TABLE f (id BIGINT, x DOUBLE)",
    // -0.0 is produced by arithmetic (SQLite normalizes a stored -0.0 literal).
    "INSERT INTO f VALUES (1, 0.0), (2, 0.5), (3, 3.65), (4, -2.55), (5, 9.995), (6, NULL)",
    "UPDATE f SET x = x * -1.0 WHERE id = 1",
];

#[test]
fn integer_division_truncates_toward_zero() {
    let (_d, ctx, conn) = setup(&[
        "CREATE TABLE t (a BIGINT, b BIGINT)",
        "INSERT INTO t VALUES (7, 2), (-7, 2), (7, -2), (-3, -2), (1, 4), (NULL, 3)",
    ]);
    same(&ctx, &conn, "SELECT a / b, a % b, a / 2.0 FROM t", false);
    same(&ctx, &conn, "SELECT SUM(a / 3) FROM t", false);
    same(&ctx, &conn, "SELECT (- 3) / -2, 4 / -3 - 6 % -3", false);
}

#[test]
fn like_binds_tighter_than_comparison_and_supports_escape() {
    let (_d, ctx, conn) = setup(&[
        "CREATE TABLE s (v VARCHAR)",
        "INSERT INTO s VALUES ('x_y'), ('xay'), ('a%b'), ('apple'), (NULL)",
    ]);
    same(&ctx, &conn, "SELECT v, v LIKE 'a%' = TRUE FROM s", false);
    same(
        &ctx,
        &conn,
        "SELECT v FROM s WHERE v NOT LIKE '%' = FALSE",
        false,
    );
    same(
        &ctx,
        &conn,
        "SELECT v, v LIKE 'x!_y' ESCAPE '!' FROM s",
        false,
    );
    same(
        &ctx,
        &conn,
        "SELECT v, v LIKE '%!%%' ESCAPE '!' FROM s",
        false,
    );
    same(
        &ctx,
        &conn,
        "SELECT v, v LIKE '%\\_%' ESCAPE '\\' FROM s",
        false,
    );
    same(
        &ctx,
        &conn,
        "SELECT v FROM s WHERE v LIKE '%\\_%' ESCAPE '\\' = FALSE",
        false,
    );
}

#[test]
fn negative_zero_equals_zero() {
    let (_d, ctx, conn) = setup(FLOATS);
    // comparison
    same(
        &ctx,
        &conn,
        "SELECT id, x = 0.0, x < 0.0, x >= 0.0, x IN (0.0), x BETWEEN 0.0 AND 0.0 FROM f",
        false,
    );
    // DISTINCT and GROUP BY see one value
    same(&ctx, &conn, "SELECT DISTINCT x * 0.0 FROM f", false);
    same(
        &ctx,
        &conn,
        "SELECT x * 0.0, COUNT(*) FROM f GROUP BY x * 0.0",
        false,
    );
    same(&ctx, &conn, "SELECT COUNT(DISTINCT x * 0.0) FROM f", false);
    // ORDER BY treats them as ties, so the second key decides
    same(
        &ctx,
        &conn,
        "SELECT x * 0.0 AS z, id FROM f WHERE x IS NOT NULL ORDER BY z, id DESC",
        true,
    );
    // hash join on -0.0 = 0.0
    same(
        &ctx,
        &conn,
        "SELECT a.id, b.id FROM f a JOIN f b ON a.x * 0.0 = b.x * -1.0",
        false,
    );
}

#[test]
fn round_decides_ties_on_the_exact_value() {
    let (_d, ctx, conn) = setup(FLOATS);
    same(
        &ctx,
        &conn,
        "SELECT id, ROUND(x, 1), ROUND(x, 2), ROUND(x), ROUND(x / -4.0, 1) FROM f",
        false,
    );
    same(
        &ctx,
        &conn,
        "SELECT COUNT(*) FROM f WHERE x >= ROUND(x, 1)",
        false,
    );
}

#[test]
fn update_and_delete_keep_expressions_intact() {
    let (_d, ctx, conn) = setup(&[
        "CREATE TABLE t (id BIGINT, a BIGINT, b BIGINT)",
        "INSERT INTO t VALUES (1, 1, 1), (2, 2, 2), (3, 3, 3)",
    ]);
    // `- -2` used to be printed as `--2` (a comment) when the statement was re-planned.
    for stmt in [
        "UPDATE t SET a = a + (- -1) WHERE id <> (- -2)",
        // Two identical SET expressions used to clash as output column names.
        "UPDATE t SET b = id % 50, a = id % 50 WHERE id > 1",
        "DELETE FROM t WHERE (- -2) IN (-2, 3) OR id = - -3",
    ] {
        ctx.sql(stmt).unwrap_or_else(|e| panic!("{stmt}: {e}"));
        conn.execute(stmt, []).unwrap();
        same(&ctx, &conn, "SELECT * FROM t", false);
    }
}
