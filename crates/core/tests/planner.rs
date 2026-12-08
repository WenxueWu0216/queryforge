//! End-to-end tests for SQL -> LogicalPlan.

use queryforge_core::catalog::demo_catalog;
use queryforge_core::planner::SqlToRel;

fn plan(sql: &str) -> String {
    let catalog = demo_catalog();
    SqlToRel::new(&catalog)
        .sql_to_plan(sql)
        .unwrap_or_else(|e| panic!("planning failed for {sql}: {e}"))
        .to_string()
}

fn plan_error(sql: &str) -> String {
    let catalog = demo_catalog();
    match SqlToRel::new(&catalog).sql_to_plan(sql) {
        Ok(p) => panic!("expected an error for {sql}, got plan:\n{p}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn select_where() {
    let actual = plan(
        "SELECT o_orderkey, o_totalprice * 2 AS double_price FROM orders \
         WHERE o_totalprice > 100 AND o_orderstatus = 'F'",
    );
    let expected = "\
Projection: orders.o_orderkey, orders.o_totalprice * 2 AS double_price
  Filter: (orders.o_totalprice > 100) AND (orders.o_orderstatus = 'F')
    TableScan: orders";
    assert_eq!(actual, expected);
}

#[test]
fn explicit_join_with_aliases() {
    let actual = plan(
        "SELECT c.c_name, o.o_totalprice FROM customer c \
         JOIN orders o ON c.c_custkey = o.o_custkey WHERE c.c_mktsegment = 'BUILDING'",
    );
    let expected = "\
Projection: c.c_name, o.o_totalprice
  Filter: c.c_mktsegment = 'BUILDING'
    Join: type=Inner, on=c.c_custkey = o.o_custkey
      TableScan: customer AS c
      TableScan: orders AS o";
    assert_eq!(actual, expected);
}

#[test]
fn comma_join_becomes_cross_join_plus_filter() {
    let actual =
        plan("SELECT c_name, o_orderkey FROM customer, orders WHERE c_custkey = o_custkey");
    let expected = "\
Projection: customer.c_name, orders.o_orderkey
  Filter: customer.c_custkey = orders.o_custkey
    Join: type=Inner, on=<cross>
      TableScan: customer
      TableScan: orders";
    assert_eq!(actual, expected);
}

#[test]
fn group_by_having_order_limit() {
    let actual = plan(
        "SELECT l_returnflag, SUM(l_extendedprice * (1 - l_discount)) AS revenue, COUNT(*) AS cnt \
         FROM lineitem WHERE l_quantity < 24 GROUP BY l_returnflag \
         HAVING SUM(l_quantity) > 100 ORDER BY revenue DESC LIMIT 10",
    );
    let expected = "\
Limit: skip=0, fetch=10
  Sort: revenue DESC NULLS FIRST
    Projection: lineitem.l_returnflag, sum(lineitem.l_extendedprice * (1 - lineitem.l_discount)) AS revenue, count(*) AS cnt
      Filter: sum(lineitem.l_quantity) > 100
        Aggregate: groupBy=[lineitem.l_returnflag], aggr=[sum(lineitem.l_extendedprice * (1 - lineitem.l_discount)), count(*), sum(lineitem.l_quantity)]
          Filter: lineitem.l_quantity < 24
            TableScan: lineitem";
    assert_eq!(actual, expected);
}

#[test]
fn order_by_aggregate_and_ordinal() {
    let actual =
        plan("SELECT o_custkey, COUNT(*) FROM orders GROUP BY o_custkey ORDER BY COUNT(*) DESC, 1");
    let expected = "\
Sort: count(*) DESC NULLS FIRST, orders.o_custkey ASC NULLS LAST
  Projection: orders.o_custkey, count(*)
    Aggregate: groupBy=[orders.o_custkey], aggr=[count(*)]
      TableScan: orders";
    assert_eq!(actual, expected);
}

#[test]
fn distinct_becomes_aggregate() {
    let actual = plan("SELECT DISTINCT c_mktsegment FROM customer ORDER BY c_mktsegment");
    let expected = "\
Sort: customer.c_mktsegment ASC NULLS LAST
  Aggregate: groupBy=[customer.c_mktsegment], aggr=[]
    Projection: customer.c_mktsegment
      TableScan: customer";
    assert_eq!(actual, expected);
}

#[test]
fn derived_table() {
    let actual = plan(
        "SELECT t.o_custkey, t.total FROM \
         (SELECT o_custkey, SUM(o_totalprice) AS total FROM orders GROUP BY o_custkey) AS t \
         WHERE t.total > 1000",
    );
    let expected = "\
Projection: t.o_custkey, t.total
  Filter: t.total > 1000
    SubqueryAlias: t
      Projection: orders.o_custkey, sum(orders.o_totalprice) AS total
        Aggregate: groupBy=[orders.o_custkey], aggr=[sum(orders.o_totalprice)]
          TableScan: orders";
    assert_eq!(actual, expected);
}

#[test]
fn qualified_wildcard_and_offset() {
    let actual = plan(
        "SELECT o.* FROM customer c JOIN orders o ON c.c_custkey = o.o_custkey LIMIT 5 OFFSET 10",
    );
    let expected = "\
Limit: skip=10, fetch=5
  Projection: o.o_orderkey, o.o_custkey, o.o_orderstatus, o.o_totalprice, o.o_orderdate, o.o_orderpriority
    Join: type=Inner, on=c.c_custkey = o.o_custkey
      TableScan: customer AS c
      TableScan: orders AS o";
    assert_eq!(actual, expected);
}

#[test]
fn predicates_between_in_like_not() {
    let actual = plan(
        "SELECT c_name FROM customer WHERE c_acctbal BETWEEN 0 AND 100 \
         AND c_mktsegment IN ('A', 'B') AND c_name LIKE '%x%' AND NOT c_custkey IS NULL",
    );
    let expected = "\
Projection: customer.c_name
  Filter: (((customer.c_acctbal BETWEEN 0 AND 100) AND (customer.c_mktsegment IN ('A', 'B'))) AND (customer.c_name LIKE '%x%')) AND (NOT (customer.c_custkey IS NULL))
    TableScan: customer";
    assert_eq!(actual, expected);
}

#[test]
fn identifiers_are_case_insensitive() {
    assert_eq!(
        plan("SELECT O_ORDERKEY FROM ORDERS"),
        plan("select o_orderkey from orders")
    );
}

#[test]
fn left_join_makes_right_side_nullable() {
    let catalog = demo_catalog();
    let p = SqlToRel::new(&catalog)
        .sql_to_plan("SELECT c.c_custkey, o.o_orderkey FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey")
        .unwrap();
    let schema = p.schema();
    assert!(!schema.field(0).is_nullable());
    assert!(schema.field(1).is_nullable());
}

#[test]
fn semantic_errors() {
    let cases = [
        ("SELECT zzz FROM orders", "column zzz not found"),
        ("SELECT * FROM nope", "table 'nope' not found"),
        (
            "SELECT x.c_custkey FROM customer c",
            "column x.c_custkey not found",
        ),
        ("SELECT * FROM orders, orders", "duplicate column"),
        (
            "SELECT o_custkey, o_totalprice FROM orders GROUP BY o_custkey",
            "must appear in GROUP BY",
        ),
        (
            "SELECT o_orderkey FROM orders WHERE SUM(o_totalprice) > 1",
            "not allowed in WHERE",
        ),
        (
            "SELECT o_orderkey FROM orders WHERE o_orderstatus + 1 > 2",
            "cannot apply +",
        ),
        (
            "SELECT o_orderkey FROM orders WHERE o_totalprice",
            "must be boolean",
        ),
        (
            "SELECT SUM(COUNT(o_orderkey)) FROM orders",
            "cannot be nested",
        ),
        (
            "SELECT SUM(c_name) FROM customer",
            "sum does not accept Utf8",
        ),
        ("SELECT o_orderkey FROM orders ORDER BY 5", "out of range"),
    ];
    for (sql, needle) in cases {
        let err = plan_error(sql);
        assert!(
            err.contains(needle),
            "{sql}\n  expected error containing {needle:?}\n  got: {err}"
        );
    }
}

#[test]
fn ambiguous_column_in_join() {
    let err = plan_error("SELECT o_orderkey FROM orders a, orders b");
    assert!(err.contains("ambiguous"), "{err}");
}

#[test]
fn unsupported_features_are_reported() {
    for sql in [
        "SELECT o_orderkey FROM orders UNION SELECT o_custkey FROM orders",
        "SELECT soundex(c_name) FROM customer",
        "WITH RECURSIVE t AS (SELECT 1) SELECT * FROM t",
    ] {
        assert!(plan_error(sql).starts_with("Not implemented"), "{sql}");
    }
}

#[test]
fn order_by_column_not_in_select_list() {
    let actual = plan("SELECT o_orderkey FROM orders ORDER BY o_totalprice DESC");
    let expected = "\
Projection: orders.o_orderkey
  Sort: __qf_sort_0 DESC NULLS FIRST
    Projection: orders.o_orderkey, orders.o_totalprice AS __qf_sort_0
      TableScan: orders";
    assert_eq!(actual, expected);
    let err = plan_error("SELECT DISTINCT o_custkey FROM orders ORDER BY o_totalprice");
    assert!(err.contains("must appear in the select list"), "{err}");
}
