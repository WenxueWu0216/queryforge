//! Differential tests: run the same SQL on QueryForge and on SQLite and compare results.

mod common;

use arrow::array::{Array, AsArray};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use common::{sample_context, sample_dir};
use rusqlite::types::ValueRef;
use rusqlite::Connection;

#[derive(Debug, Clone, PartialEq)]
enum Val {
    Null,
    Num(f64),
    Text(String),
}

impl Val {
    fn sort_key(&self) -> String {
        match self {
            Val::Null => "\u{0}".into(),
            Val::Num(n) => format!("{n:020.2}"),
            Val::Text(s) => s.clone(),
        }
    }
    fn approx_eq(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::Num(a), Val::Num(b)) => (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0),
            _ => self == other,
        }
    }
}

/// Load data/sample/*.csv into an in-memory SQLite database.
fn sqlite() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    let tables = [
        ("customer", "c_custkey INTEGER, c_name TEXT, c_nationkey INTEGER, c_acctbal REAL, c_mktsegment TEXT"),
        ("orders", "o_orderkey INTEGER, o_custkey INTEGER, o_orderstatus TEXT, o_totalprice REAL, o_orderdate TEXT, o_orderpriority TEXT"),
        ("lineitem", "l_orderkey INTEGER, l_quantity REAL, l_extendedprice REAL, l_discount REAL, l_returnflag TEXT, l_shipdate TEXT"),
        ("nation", "n_nationkey INTEGER, n_name TEXT, n_regionkey INTEGER"),
    ];
    for (name, columns) in tables {
        conn.execute(&format!("CREATE TABLE {name} ({columns})"), [])
            .unwrap();
        let text = std::fs::read_to_string(sample_dir().join(format!("{name}.csv"))).unwrap();
        let mut lines = text.lines();
        let width = lines.next().unwrap().split(',').count();
        let placeholders = vec!["?"; width].join(", ");
        let mut stmt = conn
            .prepare(&format!("INSERT INTO {name} VALUES ({placeholders})"))
            .unwrap();
        for line in lines {
            let fields: Vec<&str> = line.split(',').collect();
            stmt.execute(rusqlite::params_from_iter(fields)).unwrap();
        }
    }
    conn
}

fn sqlite_rows(conn: &Connection, sql: &str) -> Vec<Vec<Val>> {
    let sql = sql.replace("DATE '", "'");
    let mut stmt = conn
        .prepare(&sql)
        .unwrap_or_else(|e| panic!("sqlite rejected {sql}: {e}"));
    let width = stmt.column_count();
    let mut rows = stmt.query([]).unwrap();
    let mut out = Vec::new();
    while let Some(row) = rows.next().unwrap() {
        let vals = (0..width)
            .map(|i| match row.get_ref(i).unwrap() {
                ValueRef::Null => Val::Null,
                ValueRef::Integer(v) => Val::Num(v as f64),
                ValueRef::Real(v) => Val::Num(v),
                ValueRef::Text(t) => Val::Text(String::from_utf8_lossy(t).into()),
                ValueRef::Blob(_) => panic!("unexpected blob"),
            })
            .collect();
        out.push(vals);
    }
    out
}

fn engine_rows(batches: &[RecordBatch]) -> Vec<Vec<Val>> {
    let mut out = Vec::new();
    for b in batches {
        let cols: Vec<_> = b
            .columns()
            .iter()
            .map(|c| match c.data_type() {
                DataType::Int64 | DataType::Float64 => cast(c, &DataType::Float64).unwrap(),
                _ => cast(c, &DataType::Utf8).unwrap(),
            })
            .collect();
        for r in 0..b.num_rows() {
            let row = cols
                .iter()
                .map(|c| {
                    if c.is_null(r) {
                        Val::Null
                    } else if c.data_type() == &DataType::Float64 {
                        Val::Num(c.as_primitive::<arrow::datatypes::Float64Type>().value(r))
                    } else {
                        Val::Text(c.as_string::<i32>().value(r).to_string())
                    }
                })
                .collect();
            out.push(row);
        }
    }
    out
}

fn sorted(mut rows: Vec<Vec<Val>>) -> Vec<Vec<Val>> {
    rows.sort_by_key(|r| r.iter().map(Val::sort_key).collect::<Vec<_>>());
    rows
}

fn check(sql: &str, ordered: bool) {
    let mut ctx = sample_context();
    let conn = sqlite();
    let ours = engine_rows(&ctx.sql(sql).unwrap_or_else(|e| panic!("{sql}\n{e}")));
    let theirs = sqlite_rows(&conn, sql);
    // Queries without subqueries can also run unoptimized: the optimizer must not change results.
    if !sql.contains("(SELECT") {
        ctx.set_optimizer_enabled(false);
        let unoptimized = engine_rows(&ctx.sql(sql).unwrap());
        let (a, b) = if ordered {
            (ours.clone(), unoptimized)
        } else {
            (sorted(ours.clone()), sorted(unoptimized))
        };
        assert_eq!(a.len(), b.len(), "optimizer changed the row count of {sql}");
        for (x, y) in a.iter().zip(&b) {
            let same = x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.approx_eq(q));
            assert!(
                same,
                "optimizer changed results of {sql}\noptimized:   {x:?}\nunoptimized: {y:?}"
            );
        }
    }
    let (ours, theirs) = if ordered {
        (ours, theirs)
    } else {
        (sorted(ours), sorted(theirs))
    };
    assert_eq!(
        ours.len(),
        theirs.len(),
        "row count differs for {sql}\nours: {ours:?}\nsqlite: {theirs:?}"
    );
    for (a, b) in ours.iter().zip(&theirs) {
        let same = a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.approx_eq(y));
        assert!(same, "row differs for {sql}\nours:   {a:?}\nsqlite: {b:?}");
    }
}

const UNORDERED: &[&str] = &[
    "SELECT * FROM nation",
    "SELECT o_orderkey, o_totalprice * (1 - 0.1) FROM orders WHERE o_orderstatus <> 'F'",
    "SELECT c_name FROM customer WHERE c_acctbal BETWEEN 1000 AND 5000 OR c_mktsegment LIKE 'B%'",
    "SELECT o_orderkey FROM orders WHERE o_orderdate >= DATE '1996-01-01' AND o_orderdate < DATE '1997-01-01'",
    "SELECT o_orderkey FROM orders WHERE o_orderpriority NOT IN ('1-URGENT', '2-HIGH')",
    // joins
    "SELECT c.c_name, o.o_orderkey FROM customer c JOIN orders o ON c.c_custkey = o.o_custkey",
    "SELECT c_name, n_name FROM customer, nation WHERE c_nationkey = n_nationkey AND n_regionkey = 0",
    "SELECT o.o_orderkey, l.l_quantity FROM orders o, lineitem l WHERE o.o_orderkey = l.l_orderkey AND l.l_discount > o.o_totalprice / 10000000",
    "SELECT c.c_custkey, o.o_orderkey FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey",
    "SELECT c.c_custkey, o.o_orderkey FROM orders o RIGHT JOIN customer c ON c.c_custkey = o.o_custkey",
    "SELECT o.o_orderkey, l.l_orderkey FROM orders o FULL OUTER JOIN lineitem l ON o.o_orderkey = l.l_orderkey AND l.l_quantity > 45",
    "SELECT c.c_custkey, o.o_orderkey FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey AND o.o_totalprice > 200000",
    "SELECT a.n_name, b.n_name FROM nation a, nation b WHERE a.n_regionkey = b.n_regionkey AND a.n_nationkey < b.n_nationkey",
    "SELECT a.n_name, b.n_name FROM nation a JOIN nation b ON a.n_nationkey < b.n_nationkey",
    "SELECT a.n_name, b.n_name FROM nation a LEFT JOIN nation b ON a.n_nationkey + 3 < b.n_nationkey",
    "SELECT c.c_name, n.n_name, o.o_orderkey FROM customer c JOIN nation n ON c.c_nationkey = n.n_nationkey JOIN orders o ON o.o_custkey = c.c_custkey WHERE o.o_orderstatus = 'O'",
    // aggregates
    "SELECT COUNT(*), SUM(l_quantity), AVG(l_extendedprice), MIN(l_shipdate), MAX(l_returnflag) FROM lineitem",
    "SELECT COUNT(*), SUM(l_quantity), MIN(l_shipdate) FROM lineitem WHERE l_quantity > 1000",
    "SELECT l_returnflag, COUNT(*), SUM(l_extendedprice * (1 - l_discount)) FROM lineitem GROUP BY l_returnflag",
    "SELECT o_custkey, COUNT(*), MAX(o_totalprice) FROM orders GROUP BY o_custkey HAVING COUNT(*) >= 5",
    "SELECT o_orderstatus, o_orderpriority, COUNT(*) FROM orders GROUP BY o_orderstatus, o_orderpriority",
    "SELECT COUNT(DISTINCT o_custkey), COUNT(DISTINCT o_orderstatus) FROM orders",
    "SELECT o_orderstatus, COUNT(DISTINCT o_custkey) FROM orders GROUP BY o_orderstatus",
    "SELECT DISTINCT c_mktsegment FROM customer",
    "SELECT c.c_custkey, COUNT(o.o_orderkey) FROM customer c LEFT JOIN orders o ON c.c_custkey = o.o_custkey GROUP BY c.c_custkey",
    "SELECT n.n_name, SUM(l.l_extendedprice) AS revenue FROM nation n, customer c, orders o, lineitem l \
     WHERE n.n_nationkey = c.c_nationkey AND c.c_custkey = o.o_custkey AND o.o_orderkey = l.l_orderkey \
     GROUP BY n.n_name",
    "SELECT t.status, t.cnt FROM (SELECT o_orderstatus AS status, COUNT(*) AS cnt FROM orders GROUP BY o_orderstatus) AS t WHERE t.cnt > 10",
];

const SUBQUERIES: &[&str] = &[
    "SELECT o_orderkey FROM orders WHERE EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey AND l_quantity > 45)",
    "SELECT o_orderkey FROM orders WHERE NOT EXISTS (SELECT * FROM lineitem WHERE l_orderkey = o_orderkey)",
    "SELECT c_custkey FROM customer WHERE NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey AND o_orderstatus = 'F')",
    "SELECT c_name FROM customer WHERE c_custkey IN (SELECT o_custkey FROM orders WHERE o_totalprice > 250000)",
    "SELECT c_name FROM customer WHERE c_custkey NOT IN (SELECT o_custkey FROM orders WHERE o_orderpriority = '1-URGENT')",
    "SELECT o_orderkey FROM orders WHERE o_orderkey IN (SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING SUM(l_quantity) > 120)",
    "SELECT o_orderkey, o_totalprice FROM orders WHERE o_totalprice > (SELECT AVG(o_totalprice) FROM orders)",
    "SELECT l_orderkey, l_quantity FROM lineitem, orders WHERE l_orderkey = o_orderkey      AND l_quantity > (SELECT AVG(l2.l_quantity) FROM lineitem l2 WHERE l2.l_orderkey = o_orderkey)",
    "SELECT c_custkey FROM customer WHERE c_acctbal > (SELECT MIN(o_totalprice) / 100 FROM orders WHERE o_custkey = c_custkey)",
    "SELECT o_custkey, SUM(o_totalprice) FROM orders GROUP BY o_custkey HAVING SUM(o_totalprice) > (SELECT AVG(o_totalprice) * 3 FROM orders)",
    // nested: IN subquery that contains a correlated scalar subquery
    "SELECT c_name FROM customer WHERE c_custkey IN (SELECT o.o_custkey FROM orders o WHERE o.o_totalprice >      (SELECT AVG(o2.o_totalprice) FROM orders o2 WHERE o2.o_custkey = o.o_custkey))",
    // EXISTS + NOT EXISTS together, as in TPC-H Q21
    "SELECT l1.l_orderkey FROM lineitem l1 WHERE EXISTS (SELECT * FROM lineitem l2 WHERE l2.l_orderkey = l1.l_orderkey      AND l2.l_returnflag <> l1.l_returnflag) AND NOT EXISTS (SELECT * FROM lineitem l3 WHERE l3.l_orderkey = l1.l_orderkey      AND l3.l_shipdate > l1.l_shipdate AND l3.l_returnflag = 'R')",
];

const ORDERED: &[&str] = &[
    "SELECT o_orderkey, o_totalprice FROM orders ORDER BY o_totalprice DESC",
    "SELECT o_orderkey, o_totalprice FROM orders ORDER BY o_totalprice DESC LIMIT 5",
    "SELECT o_orderkey FROM orders ORDER BY o_orderdate, o_orderkey LIMIT 7 OFFSET 3",
    "SELECT o_custkey, COUNT(*) AS n FROM orders GROUP BY o_custkey ORDER BY n DESC, o_custkey LIMIT 4",
    "SELECT c_mktsegment, AVG(c_acctbal) AS a FROM customer GROUP BY c_mktsegment ORDER BY a",
    "SELECT l_orderkey, l_quantity FROM lineitem ORDER BY l_quantity DESC, l_orderkey, l_shipdate LIMIT 10",
];

#[test]
fn unordered_queries_match_sqlite() {
    for sql in UNORDERED {
        check(sql, false);
    }
}

#[test]
fn ordered_queries_match_sqlite() {
    for sql in ORDERED {
        check(sql, true);
    }
}

#[test]
fn subqueries_match_sqlite() {
    for sql in SUBQUERIES {
        check(sql, false);
    }
}
