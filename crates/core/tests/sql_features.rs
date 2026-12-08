//! DECIMAL, DATE/INTERVAL arithmetic, CASE, scalar functions, CTEs and EXPLAIN ANALYZE.

mod common;

use std::sync::Arc;

use arrow::array::{Date32Array, Decimal128Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use common::{assert_query, run};
use queryforge_core::SessionContext;

/// `items(id, name, price DECIMAL(10,2), qty, day)` with a NULL in every nullable column.
fn items() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("price", DataType::Decimal128(10, 2), true),
        Field::new("qty", DataType::Int64, true),
        Field::new("day", DataType::Date32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec![
                Some("  apple "),
                Some("Banana"),
                None,
                Some("cherry"),
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(150), Some(1999), Some(5), None])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(Int64Array::from(vec![Some(3), Some(1), None, Some(7)])),
            // 2024-01-31, 2024-02-29, NULL, 2023-12-25
            Arc::new(Date32Array::from(vec![
                Some(19753),
                Some(19782),
                None,
                Some(19716),
            ])),
        ],
    )
    .unwrap();
    let mut ctx = SessionContext::new();
    ctx.register_batches("items", schema, vec![batch]).unwrap();
    ctx
}

#[test]
fn decimal_arithmetic_is_exact() {
    let ctx = items();
    // 0.1 + 0.2 is exactly 0.3 with DECIMAL literals (it would not be with DOUBLE).
    assert_query(
        &ctx,
        "SELECT id, price * qty AS total, price + 0.1 + 0.2 AS p FROM items WHERE 0.1 + 0.2 = 0.3 ORDER BY id",
        "
+----+-------+-------+
| id | total | p     |
+----+-------+-------+
| 1  | 4.50  | 1.80  |
| 2  | 19.99 | 20.29 |
| 3  |       | 0.35  |
| 4  |       |       |
+----+-------+-------+",
    );
    assert_query(
        &ctx,
        "SELECT sum(price) AS s, min(price) AS lo, max(price) AS hi, avg(price) AS a, sum(price) / 4 AS q FROM items",
        "
+-------+------+-------+------+-------+
| s     | lo   | hi    | a    | q     |
+-------+------+-------+------+-------+
| 21.54 | 0.05 | 19.99 | 7.18 | 5.385 |
+-------+------+-------+------+-------+",
    );
}

#[test]
fn decimal_comparisons_mix_with_integers_and_floats() {
    let ctx = items();
    assert_query(
        &ctx,
        "SELECT id FROM items WHERE price BETWEEN 0.05 AND 2 AND price < CAST(1.6 AS DOUBLE) ORDER BY id",
        "
+----+
| id |
+----+
| 1  |
| 3  |
+----+",
    );
}

#[test]
fn date_interval_arithmetic() {
    let ctx = items();
    assert_query(
        &ctx,
        "SELECT id, day + INTERVAL '1' MONTH AS next_month, day - INTERVAL '1 year 2 days' AS earlier, \
         extract(year FROM day) AS y, extract(month FROM day) AS m, DATE '2024-03-01' - day AS days \
         FROM items ORDER BY id",
        "
+----+------------+------------+------+----+------+
| id | next_month | earlier    | y    | m  | days |
+----+------------+------------+------+----+------+
| 1  | 2024-02-29 | 2023-01-29 | 2024 | 1  | 30   |
| 2  | 2024-03-29 | 2023-02-26 | 2024 | 2  | 1    |
| 3  |            |            |      |    |      |
| 4  | 2024-01-25 | 2022-12-23 | 2023 | 12 | 67   |
+----+------------+------------+------+----+------+",
    );
}

#[test]
fn case_when_forms() {
    let ctx = items();
    assert_query(
        &ctx,
        "SELECT id, \
           CASE WHEN qty > 5 THEN 'many' WHEN qty > 1 THEN 'some' ELSE 'few' END AS bucket, \
           CASE id WHEN 1 THEN 10 WHEN 2 THEN 20.5 END AS simple, \
           sum(CASE WHEN price IS NULL THEN 1 ELSE 0 END) AS missing \
         FROM items GROUP BY id, qty ORDER BY id",
        "
+----+--------+--------+---------+
| id | bucket | simple | missing |
+----+--------+--------+---------+
| 1  | some   | 10.0   | 0       |
| 2  | few    | 20.5   | 0       |
| 3  | few    |        | 0       |
| 4  | many   |        | 1       |
+----+--------+--------+---------+",
    );
}

#[test]
fn string_functions() {
    let ctx = items();
    assert_query(
        &ctx,
        "SELECT id, substring(name FROM 2 FOR 3) AS s, upper(trim(name)) AS u, lower(name) AS l, \
         length(name) AS n, name || '!' AS c, coalesce(name, 'none') AS d, nullif(qty, 1) AS q \
         FROM items ORDER BY id",
        "
+----+-----+--------+----------+---+-----------+----------+---+
| id | s   | u      | l        | n | c         | d        | q |
+----+-----+--------+----------+---+-----------+----------+---+
| 1  |  ap | APPLE  |   apple  | 8 |   apple ! |   apple  | 3 |
| 2  | ana | BANANA | banana   | 6 | Banana!   | Banana   |   |
| 3  |     |        |          |   |           | none     |   |
| 4  | her | CHERRY | cherry   | 6 | cherry!   | cherry   | 7 |
+----+-----+--------+----------+---+-----------+----------+---+",
    );
    assert_query(
        &ctx,
        "SELECT id FROM items WHERE name LIKE '%an%' OR substring(name, 1, 1) = 'c' ORDER BY id",
        "
+----+
| id |
+----+
| 2  |
| 4  |
+----+",
    );
}

#[test]
fn common_table_expressions() {
    let ctx = items();
    assert_query(
        &ctx,
        "WITH priced AS (SELECT id, price FROM items WHERE price IS NOT NULL), \
              top(k, p) AS (SELECT id, price FROM priced WHERE price > 1) \
         SELECT t.k, t.p, (SELECT count(*) FROM priced) AS n FROM top t ORDER BY t.k",
        "
+---+-------+---+
| k | p     | n |
+---+-------+---+
| 1 | 1.50  | 3 |
| 2 | 19.99 | 3 |
+---+-------+---+",
    );
    // An inner WITH shadows an outer CTE of the same name.
    assert_query(
        &ctx,
        "WITH t AS (SELECT 1 AS v FROM items) \
         SELECT count(*) AS c FROM (WITH t AS (SELECT id FROM items WHERE id > 2) SELECT * FROM t) x",
        "
+---+
| c |
+---+
| 2 |
+---+",
    );
}

#[test]
fn group_by_alias_and_position() {
    let ctx = items();
    assert_query(
        &ctx,
        "SELECT qty > 2 AS big, count(*) AS n FROM items GROUP BY big ORDER BY 2 DESC",
        "
+-------+---+
| big   | n |
+-------+---+
| true  | 2 |
| false | 1 |
|       | 1 |
+-------+---+",
    );
    assert_query(
        &ctx,
        "SELECT extract(year FROM day) AS y, count(*) AS n FROM items GROUP BY 1 ORDER BY y",
        "
+------+---+
| y    | n |
+------+---+
| 2023 | 1 |
| 2024 | 2 |
|      | 1 |
+------+---+",
    );
}

#[test]
fn explain_analyze_reports_actual_rows() {
    let ctx = common::sample_context();
    let text = ctx
        .explain_analyze(
            "EXPLAIN ANALYZE SELECT c_name, count(*) FROM customer JOIN orders ON c_custkey = o_custkey \
             GROUP BY c_name",
        )
        .unwrap();
    let customers: usize = run(&ctx, "SELECT count(*) FROM customer")
        .lines()
        .nth(3)
        .unwrap()
        .trim_matches(|c| c == '|' || c == ' ')
        .parse()
        .unwrap();
    assert!(text.contains("HashJoinExec"), "{text}");
    assert!(text.contains("HashAggregateExec"), "{text}");
    assert!(
        text.contains(&format!("rows={customers} ")),
        "scan of customer should report {customers} rows:\n{text}"
    );
    assert!(text.contains("est_rows="), "{text}");
    assert!(text.contains("self="), "{text}");
    assert!(text.contains("execution:"), "{text}");
    // Through SQL, EXPLAIN ANALYZE returns the plan as a table.
    let table = run(&ctx, "EXPLAIN ANALYZE SELECT count(*) FROM orders");
    assert!(table.contains("analyzed_plan"), "{table}");
    assert!(table.contains("total_time"), "{table}");
}
