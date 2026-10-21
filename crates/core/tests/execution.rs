//! End-to-end execution tests: SQL in, rows out.

mod common;

use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use common::{assert_query, run, sample_context};
use parquet::arrow::ArrowWriter;
use queryforge_core::SessionContext;

/// A table split into three batches, with NULLs, to exercise batch boundaries.
fn people() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("age", DataType::Int64, true),
        Field::new("score", DataType::Float64, true),
    ]));
    let batch = |ids: Vec<i64>,
                 names: Vec<Option<&str>>,
                 ages: Vec<Option<i64>>,
                 scores: Vec<Option<f64>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(names)),
                Arc::new(Int64Array::from(ages)),
                Arc::new(Float64Array::from(scores)),
            ],
        )
        .unwrap()
    };
    let batches = vec![
        batch(
            vec![1, 2],
            vec![Some("ann"), Some("bob")],
            vec![Some(31), None],
            vec![Some(9.5), Some(7.0)],
        ),
        batch(
            vec![3, 4, 5],
            vec![Some("cat"), None, Some("dan")],
            vec![Some(25), Some(40), Some(18)],
            vec![None, Some(6.5), Some(8.0)],
        ),
        batch(vec![6], vec![Some("eve")], vec![Some(52)], vec![Some(9.9)]),
    ];
    let mut ctx = SessionContext::new();
    ctx.register_batches("people", schema, batches).unwrap();
    ctx
}

#[test]
fn filter_and_project_csv() {
    let ctx = sample_context();
    assert_query(
        &ctx,
        "SELECT o_orderkey, o_custkey, o_orderpriority FROM orders \
         WHERE o_orderstatus = 'F' AND o_totalprice < 100000",
        "
+------------+-----------+-----------------+
| o_orderkey | o_custkey | o_orderpriority |
+------------+-----------+-----------------+
| 4          | 11        | 3-MEDIUM        |
| 7          | 9         | 5-LOW           |
| 14         | 11        | 4-NOT SPECIFIED |
| 24         | 15        | 3-MEDIUM        |
| 36         | 3         | 4-NOT SPECIFIED |
| 40         | 5         | 5-LOW           |
| 48         | 11        | 1-URGENT        |
| 59         | 1         | 5-LOW           |
+------------+-----------+-----------------+",
    );
}

#[test]
fn in_list_and_alias() {
    let ctx = sample_context();
    assert_query(
        &ctx,
        "SELECT c_name AS name, c_acctbal FROM customer \
         WHERE c_mktsegment IN ('BUILDING', 'MACHINERY') AND c_acctbal > 5000",
        "
+--------------+-----------+
| name         | c_acctbal |
+--------------+-----------+
| Customer#012 | 7551.2    |
+--------------+-----------+",
    );
}

#[test]
fn date_literal_comparison() {
    let ctx = sample_context();
    let out = run(
        &ctx,
        "SELECT o_orderkey, o_orderdate FROM orders \
         WHERE o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1995-02-28'",
    );
    for line in out.lines().skip(3).filter(|l| l.starts_with("| ")) {
        assert!(
            line.contains("1995-01") || line.contains("1995-02"),
            "{line}"
        );
    }
}

#[test]
fn null_semantics_in_filter() {
    let ctx = people();
    // age IS NULL for bob; NULL > 20 is NULL, which a filter treats as false.
    assert_query(
        &ctx,
        "SELECT id, name FROM people WHERE age > 20",
        "
+----+------+
| id | name |
+----+------+
| 1  | ann  |
| 3  | cat  |
| 4  |      |
| 6  | eve  |
+----+------+",
    );
    assert_query(
        &ctx,
        "SELECT id FROM people WHERE name IS NULL OR score IS NULL",
        "
+----+
| id |
+----+
| 3  |
| 4  |
+----+",
    );
}

#[test]
fn computed_columns_with_nulls() {
    let ctx = people();
    assert_query(
        &ctx,
        "SELECT id, age + 1 AS next_age, score * 10 AS s, -age AS neg FROM people WHERE id <= 3",
        "
+----+----------+------+-----+
| id | next_age | s    | neg |
+----+----------+------+-----+
| 1  | 32       | 95.0 | -31 |
| 2  |          | 70.0 |     |
| 3  | 26       |      | -25 |
+----+----------+------+-----+",
    );
}

#[test]
fn limit_offset_across_batches() {
    let ctx = people();
    assert_query(
        &ctx,
        "SELECT id FROM people LIMIT 3 OFFSET 1",
        "
+----+
| id |
+----+
| 2  |
| 3  |
| 4  |
+----+",
    );
    assert_query(&ctx, "SELECT id FROM people LIMIT 0", "++\n++");
}

#[test]
fn derived_table_executes() {
    let ctx = people();
    assert_query(
        &ctx,
        "SELECT t.n, t.double_age FROM (SELECT name AS n, age * 2 AS double_age FROM people WHERE age < 30) AS t \
         WHERE t.double_age > 40",
        "
+-----+------------+
| n   | double_age |
+-----+------------+
| cat | 50         |
+-----+------------+",
    );
}

#[test]
fn parquet_matches_csv() {
    let csv_ctx = sample_context();
    let sql =
        "SELECT o_orderkey, o_totalprice, o_orderdate FROM orders WHERE o_totalprice > 200000";
    let expected = run(&csv_ctx, sql);

    // Write the whole orders table to Parquet, then query it.
    let all = csv_ctx.sql("SELECT * FROM orders").unwrap();
    let path = std::env::temp_dir().join("queryforge_orders_test.parquet");
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), all[0].schema(), None).unwrap();
    for b in &all {
        writer.write(b).unwrap();
    }
    writer.close().unwrap();

    let mut pq_ctx = SessionContext::new();
    pq_ctx.register_parquet("orders", &path).unwrap();
    assert_eq!(run(&pq_ctx, sql), expected);
}

#[test]
fn explain_shows_all_plans() {
    let ctx = sample_context();
    let text = ctx
        .explain("SELECT o_orderkey FROM orders WHERE o_totalprice > 1 LIMIT 2")
        .unwrap();
    assert!(text.contains("== logical_plan =="), "{text}");
    assert!(text.contains("== optimized_logical_plan =="), "{text}");
    assert!(
        text.contains("FilterExec: predicate=(o_totalprice@1 > 1.0)"),
        "{text}"
    );
    assert!(
        text.contains("projection=[o_orderkey, o_totalprice]"),
        "{text}"
    );
}

#[test]
fn group_by_with_null_keys_and_counts() {
    let ctx = people();
    // age IS NULL for bob: NULL forms its own group; COUNT(col) skips NULLs.
    assert_query(
        &ctx,
        "SELECT age > 30 AS senior, COUNT(*) AS n, COUNT(score) AS scored, MAX(name) AS last \
         FROM people GROUP BY age > 30 ORDER BY senior",
        "
+--------+---+--------+------+
| senior | n | scored | last |
+--------+---+--------+------+
| false  | 2 | 1      | dan  |
| true   | 3 | 3      | eve  |
|        | 1 | 1      | bob  |
+--------+---+--------+------+",
    );
}

#[test]
fn null_join_keys_never_match() {
    let ctx = people();
    assert_query(
        &ctx,
        "SELECT a.id, b.id FROM people a JOIN people b ON a.age = b.age ORDER BY a.id",
        "
+----+----+
| id | id |
+----+----+
| 1  | 1  |
| 3  | 3  |
| 4  | 4  |
| 5  | 5  |
| 6  | 6  |
+----+----+",
    );
}

#[test]
fn top_k_uses_bounded_operator() {
    let ctx = sample_context();
    let text = ctx
        .explain("SELECT o_orderkey FROM orders ORDER BY o_totalprice DESC LIMIT 3")
        .unwrap();
    assert!(text.contains("TopKExec: k=3"), "{text}");
    assert!(!text.contains("SortExec"), "{text}");
}

#[test]
fn equi_join_uses_hash_join_and_theta_join_uses_nested_loop() {
    let ctx = sample_context();
    let hash = ctx
        .explain("SELECT * FROM customer c JOIN nation n ON c.c_nationkey = n.n_nationkey")
        .unwrap();
    assert!(
        hash.contains("HashJoinExec: type=Inner, on=[(n_nationkey@0, c_nationkey@2)]"),
        "{hash}"
    );
    let theta = ctx
        .explain("SELECT * FROM nation a JOIN nation b ON a.n_nationkey < b.n_nationkey")
        .unwrap();
    assert!(theta.contains("NestedLoopJoinExec"), "{theta}");
}

#[test]
fn not_in_with_nulls_follows_sql_semantics() {
    let ctx = people();
    // ages: 31, NULL, 25, 40, 18, 52. The subquery contains a NULL, so NOT IN is never true.
    assert_query(
        &ctx,
        "SELECT id FROM people WHERE id NOT IN (SELECT age FROM people)",
        "++\n++",
    );
    // Without the NULL, ids 1..6 are all absent from {31, 25, 40, 18, 52}.
    let out = run(
        &ctx,
        "SELECT id FROM people WHERE id NOT IN (SELECT age FROM people WHERE age IS NOT NULL)",
    );
    assert_eq!(out.lines().count(), 4 + 6, "{out}");
    // A NULL on the outer side: bob's age is NULL, so bob is not returned.
    assert_query(
        &ctx,
        "SELECT name FROM people WHERE age NOT IN (SELECT id FROM people) ORDER BY name",
        "
+------+
| name |
+------+
| ann  |
| cat  |
| dan  |
| eve  |
|      |
+------+",
    );
}

#[test]
fn explain_shows_cardinality_estimates() {
    let ctx = sample_context();
    let text = ctx
        .explain("SELECT o_orderkey FROM orders WHERE o_orderstatus = 'F'")
        .unwrap();
    // 60 orders, 3 distinct statuses -> about 20 rows
    assert!(
        text.contains("filters=[orders.o_orderstatus = 'F']  [est_rows=20]"),
        "{text}"
    );
}
