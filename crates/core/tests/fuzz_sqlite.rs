//! Differential fuzzing against SQLite: generate random, well-typed SQL over small tables
//! with NULLs, run it on QueryForge (stored tables) and on SQLite, and compare the results.
//!
//! CI runs a short, fixed-seed version. A long local run:
//!   QF_FUZZ_QUERIES=200000 QF_FUZZ_SEED=1 cargo test --release --test fuzz_sqlite -- --nocapture
//! QF_FUZZ_KEEP_GOING=1 collects every mismatch instead of stopping at the first.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use arrow::array::{Array, AsArray};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use arrow::record_batch::RecordBatch;
use queryforge_core::{QfError, SessionContext};
use queryforge_storage::Options;
use rusqlite::types::ValueRef;
use rusqlite::Connection;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ty {
    Int,
    Float,
    Str,
    Bool,
}

#[derive(Clone)]
struct Col {
    table: String,
    name: &'static str,
    ty: Ty,
}

impl Col {
    fn sql(&self) -> String {
        format!("{}.{}", self.table, self.name)
    }
}

const WORDS: &[&str] = &[
    "apple",
    "Apple",
    "banana",
    "cherry",
    "",
    "apple pie",
    "x_y",
    "a%b",
    "date",
    "Zed",
];

/// (name, columns) for the three fuzz tables; `id` is never NULL.
const TABLES: &[(&str, &[(&str, Ty)])] = &[
    (
        "t1",
        &[
            ("id", Ty::Int),
            ("a", Ty::Int),
            ("b", Ty::Int),
            ("f", Ty::Float),
            ("s", Ty::Str),
        ],
    ),
    (
        "t2",
        &[
            ("id", Ty::Int),
            ("a", Ty::Int),
            ("g", Ty::Float),
            ("s", Ty::Str),
        ],
    ),
    ("t3", &[("k", Ty::Int), ("s", Ty::Str)]),
];

fn table_columns(table: &str, alias: &str) -> Vec<Col> {
    let (_, cols) = TABLES.iter().find(|(t, _)| *t == table).unwrap();
    cols.iter()
        .map(|(name, ty)| Col {
            table: alias.to_string(),
            name,
            ty: *ty,
        })
        .collect()
}

fn random_rows(rng: &mut Rng, table: &str, rows: usize) -> Vec<Vec<String>> {
    let (_, cols) = TABLES.iter().find(|(t, _)| *t == table).unwrap();
    (0..rows)
        .map(|i| {
            cols.iter()
                .map(|(name, ty)| {
                    if *name == "id" {
                        return (i as i64 + 1).to_string();
                    }
                    if rng.chance(15) {
                        return "NULL".into();
                    }
                    match ty {
                        Ty::Int => rng.range(-4, 9).to_string(),
                        Ty::Float => format!("{:.2}", rng.range(-40, 40) as f64 * 0.25),
                        Ty::Str => format!("'{}'", rng.pick(WORDS)),
                        Ty::Bool => unreachable!(),
                    }
                })
                .collect()
        })
        .collect()
}

struct Gen<'a> {
    rng: &'a mut Rng,
    /// Allow aggregate calls (only in the select list / HAVING of grouped queries).
    aggregates: bool,
    /// Allow subqueries in predicates.
    subqueries: bool,
}

impl Gen<'_> {
    fn column(&mut self, scope: &[Col], ty: Ty) -> Option<String> {
        let matching: Vec<&Col> = scope.iter().filter(|c| c.ty == ty).collect();
        if matching.is_empty() {
            None
        } else {
            Some(self.rng.pick(&matching).sql())
        }
    }

    fn literal(&mut self, ty: Ty) -> String {
        match ty {
            Ty::Int => self.rng.range(-3, 10).to_string(),
            Ty::Float => format!("{:.2}", self.rng.range(-20, 20) as f64 * 0.25),
            Ty::Str => format!("'{}'", self.rng.pick(WORDS)),
            Ty::Bool => self.rng.pick(&["TRUE", "FALSE"]).to_string(),
        }
    }

    fn expr(&mut self, scope: &[Col], ty: Ty, depth: u32) -> String {
        if ty == Ty::Bool {
            return self.predicate(scope, depth);
        }
        if depth == 0 || self.rng.chance(35) {
            if self.rng.chance(75) {
                if let Some(c) = self.column(scope, ty) {
                    return c;
                }
            }
            if ty == Ty::Float && self.rng.chance(50) {
                if let Some(c) = self.column(scope, Ty::Int) {
                    return format!("{c} * 0.5");
                }
            }
            return self.literal(ty);
        }
        let d = depth - 1;
        match ty {
            Ty::Int => match self.rng.below(10) {
                0 | 1 => {
                    let op = self.rng.pick(&["+", "-", "*"]);
                    format!(
                        "({} {op} {})",
                        self.expr(scope, ty, d),
                        self.expr(scope, ty, d)
                    )
                }
                2 => {
                    let op = self.rng.pick(&["/", "%"]);
                    let divisor = *self.rng.pick(&[-3, -2, 1, 2, 3, 4, 7]);
                    format!("({} {op} {divisor})", self.expr(scope, ty, d))
                }
                3 => format!("ABS({})", self.expr(scope, ty, d)),
                4 => format!("(- {})", self.expr(scope, ty, d)),
                5 => format!("LENGTH({})", self.expr(scope, Ty::Str, d)),
                6 => self.case(scope, ty, d),
                7 => format!(
                    "COALESCE({}, {})",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                ),
                8 => format!(
                    "NULLIF({}, {})",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                ),
                _ => self.aggregate_or(scope, ty, d),
            },
            Ty::Float => match self.rng.below(8) {
                0 | 1 => {
                    let op = self.rng.pick(&["+", "-", "*"]);
                    let other = if self.rng.chance(50) {
                        Ty::Int
                    } else {
                        Ty::Float
                    };
                    format!(
                        "({} {op} {})",
                        self.expr(scope, ty, d),
                        self.expr(scope, other, d)
                    )
                }
                2 => {
                    let divisor = *self.rng.pick(&["2.0", "0.5", "-4.0", "3.0"]);
                    format!("({} / {divisor})", self.expr(scope, ty, d))
                }
                3 => format!("ABS({})", self.expr(scope, ty, d)),
                4 => format!(
                    "ROUND({}, {})",
                    self.expr(scope, ty, d),
                    self.rng.range(0, 1)
                ),
                5 => self.case(scope, ty, d),
                6 => format!(
                    "COALESCE({}, {})",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                ),
                _ => self.aggregate_or(scope, ty, d),
            },
            Ty::Str => match self.rng.below(8) {
                0 => format!("UPPER({})", self.expr(scope, ty, d)),
                1 => format!("LOWER({})", self.expr(scope, ty, d)),
                2 => format!(
                    "SUBSTRING({}, {}, {})",
                    self.expr(scope, ty, d),
                    self.rng.range(1, 4),
                    self.rng.range(0, 4)
                ),
                3 => format!(
                    "({} || {})",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                ),
                4 => format!("TRIM({})", self.expr(scope, ty, d)),
                5 => self.case(scope, ty, d),
                6 => format!(
                    "COALESCE({}, {})",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                ),
                _ => self.aggregate_or(scope, ty, d),
            },
            Ty::Bool => unreachable!(),
        }
    }

    fn case(&mut self, scope: &[Col], ty: Ty, depth: u32) -> String {
        let mut s = String::from("CASE");
        for _ in 0..self.rng.range(1, 2) {
            s += &format!(
                " WHEN {} THEN {}",
                self.predicate(scope, depth),
                self.expr(scope, ty, depth)
            );
        }
        if self.rng.chance(70) {
            s += &format!(" ELSE {}", self.expr(scope, ty, depth));
        }
        s + " END"
    }

    fn aggregate_or(&mut self, scope: &[Col], ty: Ty, depth: u32) -> String {
        if !self.aggregates {
            return self.expr(scope, ty, depth);
        }
        // No nested aggregates.
        self.aggregates = false;
        let out = match ty {
            Ty::Int => match self.rng.below(5) {
                0 => "COUNT(*)".to_string(),
                1 => format!("COUNT({})", self.expr(scope, Ty::Int, depth)),
                2 => {
                    let arg = *self.rng.pick(&[Ty::Int, Ty::Str]);
                    format!("COUNT(DISTINCT {})", self.expr(scope, arg, depth))
                }
                3 => format!("SUM({})", self.expr(scope, Ty::Int, depth)),
                _ => format!(
                    "{}({})",
                    self.rng.pick(&["MIN", "MAX"]),
                    self.expr(scope, Ty::Int, depth)
                ),
            },
            Ty::Float => {
                let f = self.rng.pick(&["SUM", "AVG", "MIN", "MAX"]).to_string();
                let arg_ty = if f == "AVG" && self.rng.chance(50) {
                    Ty::Int
                } else {
                    Ty::Float
                };
                format!("{f}({})", self.expr(scope, arg_ty, depth))
            }
            _ => format!(
                "{}({})",
                self.rng.pick(&["MIN", "MAX"]),
                self.expr(scope, Ty::Str, depth)
            ),
        };
        self.aggregates = true;
        out
    }

    fn predicate(&mut self, scope: &[Col], depth: u32) -> String {
        let d = depth.saturating_sub(1);
        let choice = if depth == 0 {
            self.rng.below(3)
        } else {
            self.rng.below(13)
        };
        match choice {
            0 | 1 => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Int, Ty::Float, Ty::Str]);
                let op = self.rng.pick(&["=", "<>", "<", "<=", ">", ">="]);
                format!(
                    "{} {op} {}",
                    self.expr(scope, ty, d),
                    self.expr(scope, ty, d)
                )
            }
            2 => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Float, Ty::Str]);
                let not = if self.rng.chance(50) { " NOT" } else { "" };
                format!("{} IS{not} NULL", self.expr(scope, ty, d))
            }
            3 => format!(
                "({} AND {})",
                self.predicate(scope, d),
                self.predicate(scope, d)
            ),
            4 => format!(
                "({} OR {})",
                self.predicate(scope, d),
                self.predicate(scope, d)
            ),
            5 => format!("NOT ({})", self.predicate(scope, d)),
            6 => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Float]);
                let lo = self.expr(scope, ty, 0);
                let hi = self.expr(scope, ty, 0);
                let not = if self.rng.chance(30) { " NOT" } else { "" };
                format!("{}{not} BETWEEN {lo} AND {hi}", self.expr(scope, ty, d))
            }
            7 => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Str]);
                let n = self.rng.range(1, 4);
                let items: Vec<String> = (0..n)
                    .map(|_| {
                        if self.rng.chance(10) {
                            "NULL".into()
                        } else {
                            self.literal(ty)
                        }
                    })
                    .collect();
                let not = if self.rng.chance(30) { " NOT" } else { "" };
                format!("{}{not} IN ({})", self.expr(scope, ty, d), items.join(", "))
            }
            8 => {
                // SQLite has no default escape character, so escapes are always explicit.
                let pattern = self.rng.pick(&[
                    "'a%'",
                    "'%e%'",
                    "'_a%'",
                    "'%'",
                    "'apple'",
                    "'%pie'",
                    "'A%'",
                    "'x_y'",
                    "'%\\_%' ESCAPE '\\'",
                    "'%!%%' ESCAPE '!'",
                    "'x!_y' ESCAPE '!'",
                ]);
                let not = if self.rng.chance(30) { " NOT" } else { "" };
                format!("{}{not} LIKE {pattern}", self.expr(scope, Ty::Str, d))
            }
            9 => format!(
                "{} = {}",
                self.expr(scope, Ty::Bool, d),
                self.rng.pick(&["TRUE", "FALSE"])
            ),
            _ if self.subqueries && !self.aggregates => self.subquery_predicate(scope),
            _ => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Float]);
                let op = self.rng.pick(&["<", ">="]);
                format!("{} {op} {}", self.expr(scope, ty, d), self.literal(ty))
            }
        }
    }

    /// IN / NOT IN / EXISTS / scalar subqueries, optionally correlated with the outer scope.
    fn subquery_predicate(&mut self, outer: &[Col]) -> String {
        let (table, alias) = *self.rng.pick(&[("t2", "sq2"), ("t3", "sq3")]);
        let inner = table_columns(table, alias);
        self.subqueries = false;
        let mut conds = Vec::new();
        if self.rng.chance(50) {
            conds.push(self.predicate(&inner, 1));
        }
        if self.rng.chance(50) {
            // correlation
            let ic = self.column(&inner, Ty::Int).unwrap();
            let oc = self.column(outer, Ty::Int).unwrap();
            let op = self.rng.pick(&["=", "=", "<", ">"]);
            conds.push(format!("{ic} {op} {oc}"));
        }
        let where_clause = if conds.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", conds.join(" AND "))
        };
        let out = match self.rng.below(4) {
            0 => {
                let not = if self.rng.chance(40) { "NOT " } else { "" };
                format!("{not}EXISTS (SELECT 1 FROM {table} {alias}{where_clause})")
            }
            1 => {
                let ty = *self.rng.pick(&[Ty::Int, Ty::Str]);
                let ic = self.column(&inner, ty).unwrap();
                let not = if self.rng.chance(40) { " NOT" } else { "" };
                format!(
                    "{}{not} IN (SELECT {ic} FROM {table} {alias}{where_clause})",
                    self.expr(outer, ty, 1)
                )
            }
            _ => {
                let ic = self.column(&inner, Ty::Int).unwrap();
                let agg = self.rng.pick(&["MAX", "MIN", "COUNT", "SUM"]);
                let op = self.rng.pick(&["=", "<", ">="]);
                format!(
                    "{} {op} (SELECT {agg}({ic}) FROM {table} {alias}{where_clause})",
                    self.expr(outer, Ty::Int, 1)
                )
            }
        };
        self.subqueries = true;
        out
    }
}

struct Query {
    sql: String,
    /// The ORDER BY covers every output column, so row order must match too.
    ordered: bool,
}

fn from_clause(rng: &mut Rng) -> (String, Vec<Col>) {
    match rng.below(6) {
        0..=2 => ("t1".into(), table_columns("t1", "t1")),
        3 => {
            let kind = rng.pick(&["JOIN", "LEFT JOIN"]);
            let on = rng.pick(&[
                "t1.a = t2.a",
                "t1.id = t2.id",
                "t1.s = t2.s",
                "t1.b = t2.id",
            ]);
            let mut cols = table_columns("t1", "t1");
            cols.extend(table_columns("t2", "t2"));
            (format!("t1 {kind} t2 ON {on}"), cols)
        }
        4 => {
            let mut cols = table_columns("t2", "t2");
            cols.extend(table_columns("t3", "t3"));
            ("t2, t3".into(), cols)
        }
        _ => {
            let mut cols = table_columns("t1", "t1");
            cols.extend(table_columns("t3", "t3"));
            let on = rng.pick(&["t1.a = t3.k", "t1.s = t3.s", "t1.b > t3.k"]);
            (format!("t1 LEFT JOIN t3 ON {on}"), cols)
        }
    }
}

fn random_query(rng: &mut Rng) -> Query {
    let (from, scope) = from_clause(rng);
    let grouped = rng.chance(35);
    let mut g = Gen {
        rng,
        aggregates: false,
        subqueries: true,
    };
    let where_clause = if g.rng.chance(65) {
        format!(" WHERE {}", g.predicate(&scope, 3))
    } else {
        String::new()
    };
    g.subqueries = false;
    let mut items = Vec::new();
    let mut group_by = Vec::new();
    let mut having = String::new();
    if grouped {
        for _ in 0..g.rng.range(0, 2) {
            let ty = *g.rng.pick(&[Ty::Int, Ty::Str, Ty::Float]);
            let key = g.column(&scope, ty).unwrap();
            if !group_by.contains(&key) {
                group_by.push(key);
            }
        }
        items.extend(group_by.iter().cloned());
        g.aggregates = true;
        for _ in 0..g.rng.range(1, 3) {
            let ty = *g.rng.pick(&[Ty::Int, Ty::Float, Ty::Str]);
            items.push(g.aggregate_or(&scope, ty, 1));
        }
        if g.rng.chance(30) {
            let ty = *g.rng.pick(&[Ty::Int, Ty::Float]);
            let agg = g.aggregate_or(&scope, ty, 1);
            let op = g.rng.pick(&[">", "<=", "<>"]);
            having = format!(" HAVING {agg} {op} {}", g.literal(ty));
        }
    } else {
        for _ in 0..g.rng.range(1, 4) {
            let ty = *g.rng.pick(&[Ty::Int, Ty::Float, Ty::Str, Ty::Bool]);
            items.push(g.expr(&scope, ty, 2));
        }
    }
    if items.is_empty() {
        items.push("COUNT(*)".into());
    }
    let distinct = if !grouped && g.rng.chance(15) {
        "DISTINCT "
    } else {
        ""
    };
    let select: Vec<String> = items
        .iter()
        .enumerate()
        .map(|(i, e)| format!("{e} AS c{i}"))
        .collect();
    let mut sql = format!(
        "SELECT {distinct}{} FROM {from}{where_clause}",
        select.join(", ")
    );
    if !group_by.is_empty() {
        sql += &format!(" GROUP BY {}", group_by.join(", "));
    }
    sql += &having;
    let mut ordered = false;
    if g.rng.chance(30) {
        let keys: Vec<String> = (0..items.len())
            .map(|i| {
                format!(
                    "c{i} {} NULLS {}",
                    g.rng.pick(&["ASC", "DESC"]),
                    g.rng.pick(&["FIRST", "LAST"])
                )
            })
            .collect();
        sql += &format!(" ORDER BY {}", keys.join(", "));
        ordered = true;
        if g.rng.chance(50) {
            sql += &format!(" LIMIT {}", g.rng.range(0, 12));
            if g.rng.chance(30) {
                sql += &format!(" OFFSET {}", g.rng.range(0, 5));
            }
        }
    }
    if g.rng.chance(10) {
        // The same query through a CTE.
        sql = format!("WITH q AS ({sql}) SELECT * FROM q");
        ordered = false;
    }
    Query { sql, ordered }
}

/// A random INSERT, UPDATE or DELETE on one of the tables; returns the table and statement.
fn random_dml(rng: &mut Rng) -> (&'static str, String) {
    let table = *rng.pick(&["t1", "t2", "t3"]);
    let scope = table_columns(table, table);
    match rng.below(4) {
        0 => {
            let n = rng.range(1, 4) as usize;
            let rows: Vec<String> = random_rows(rng, table, n)
                .into_iter()
                .map(|r| format!("({})", r.join(", ")))
                .collect();
            (
                table,
                format!("INSERT INTO {table} VALUES {}", rows.join(", ")),
            )
        }
        1 => {
            let mut g = Gen {
                rng,
                aggregates: false,
                subqueries: true,
            };
            let pred = g.predicate(&scope, 2);
            (table, format!("DELETE FROM {table} WHERE {pred}"))
        }
        _ => {
            let mut g = Gen {
                rng,
                aggregates: false,
                subqueries: false,
            };
            let targets: Vec<&Col> = scope.iter().filter(|c| c.name != "id").collect();
            let mut sets = Vec::new();
            for _ in 0..g.rng.range(1, 2) {
                let col = (*g.rng.pick(&targets)).clone();
                if sets.iter().any(|(n, _)| *n == col.name) {
                    continue;
                }
                let e = g.expr(&scope, col.ty, 2);
                // Keep integers small so repeated updates never overflow.
                let e = if col.ty == Ty::Int {
                    format!("({e}) % 50")
                } else {
                    e
                };
                sets.push((col.name, e));
            }
            let sets: Vec<String> = sets.iter().map(|(n, e)| format!("{n} = {e}")).collect();
            g.subqueries = true;
            let where_clause = if g.rng.chance(80) {
                format!(" WHERE {}", g.predicate(&scope, 2))
            } else {
                String::new()
            };
            (
                table,
                format!("UPDATE {table} SET {}{where_clause}", sets.join(", ")),
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    Null,
    Num(f64),
    Text(String),
}

impl Val {
    fn approx_eq(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::Num(a), Val::Num(b)) => (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0),
            _ => self == other,
        }
    }
    fn sort_key(&self) -> String {
        match self {
            Val::Null => "\u{0}".into(),
            // + 0.0 turns -0.0 into 0.0, which compare equal anyway.
            Val::Num(n) => format!("{:+030.6}", n + 0.0),
            Val::Text(s) => format!("\u{1}{s}"),
        }
    }
}

fn sqlite_rows(conn: &Connection, sql: &str) -> rusqlite::Result<Vec<Vec<Val>>> {
    let mut stmt = conn.prepare(sql)?;
    let width = stmt.column_count();
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        out.push(
            (0..width)
                .map(|i| match row.get_ref(i).unwrap() {
                    ValueRef::Null => Val::Null,
                    ValueRef::Integer(v) => Val::Num(v as f64),
                    ValueRef::Real(v) => Val::Num(v),
                    ValueRef::Text(t) => Val::Text(String::from_utf8_lossy(t).into()),
                    ValueRef::Blob(_) => panic!("unexpected blob"),
                })
                .collect(),
        );
    }
    Ok(out)
}

fn engine_rows(batches: &[RecordBatch]) -> Vec<Vec<Val>> {
    let mut out = Vec::new();
    for b in batches {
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
                            Val::Null
                        } else if c.data_type() == &DataType::Float64 {
                            Val::Num(c.as_primitive::<Float64Type>().value(r))
                        } else {
                            Val::Text(c.as_string::<i32>().value(r).to_string())
                        }
                    })
                    .collect(),
            );
        }
    }
    out
}

fn same_rows(mut ours: Vec<Vec<Val>>, mut theirs: Vec<Vec<Val>>, ordered: bool) -> bool {
    if !ordered {
        let key = |r: &Vec<Val>| r.iter().map(Val::sort_key).collect::<Vec<_>>();
        ours.sort_by_key(key);
        theirs.sort_by_key(key);
    }
    ours.len() == theirs.len()
        && ours
            .iter()
            .zip(&theirs)
            .all(|(a, b)| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.approx_eq(y)))
}

struct Fixture {
    _dir: tempfile::TempDir,
    ctx: SessionContext,
    sqlite: Connection,
}

fn fixture(seed: u64) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let ctx = SessionContext::open_with_options(
        dir.path(),
        Options {
            sync: false,
            ..Options::default()
        },
    )
    .unwrap();
    let sqlite = Connection::open_in_memory().unwrap();
    sqlite
        .execute_batch("PRAGMA case_sensitive_like = ON;")
        .unwrap();
    let mut rng = Rng(seed ^ 0xdead_beef);
    for (table, cols) in TABLES {
        let ours: Vec<String> = cols
            .iter()
            .map(|(name, ty)| {
                let t = match ty {
                    Ty::Int => "BIGINT",
                    Ty::Float => "DOUBLE",
                    _ => "VARCHAR",
                };
                format!("{name} {t}")
            })
            .collect();
        let theirs: Vec<String> = cols
            .iter()
            .map(|(name, ty)| {
                let t = match ty {
                    Ty::Int => "INTEGER",
                    Ty::Float => "REAL",
                    _ => "TEXT",
                };
                format!("{name} {t}")
            })
            .collect();
        ctx.sql(&format!("CREATE TABLE {table} ({})", ours.join(", ")))
            .unwrap();
        sqlite
            .execute(&format!("CREATE TABLE {table} ({})", theirs.join(", ")), [])
            .unwrap();
        let n = match *table {
            "t1" => 40,
            "t2" => 30,
            _ => 8,
        };
        let rows: Vec<String> = random_rows(&mut rng, table, n)
            .into_iter()
            .map(|r| format!("({})", r.join(", ")))
            .collect();
        let insert = format!("INSERT INTO {table} VALUES {}", rows.join(", "));
        ctx.sql(&insert).unwrap();
        sqlite.execute(&insert, []).unwrap();
    }
    Fixture {
        _dir: dir,
        ctx,
        sqlite,
    }
}

#[derive(Default)]
struct Report {
    queries: u64,
    dml: u64,
    compared: u64,
    sqlite_rejected: u64,
    unsupported: BTreeMap<String, u64>,
    mismatches: Vec<String>,
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Errors QueryForge reports for SQL it deliberately does not support; anything else that
/// SQLite accepts is a bug.
fn unsupported_kind(e: &QfError) -> Option<String> {
    match e {
        QfError::NotImplemented(m) => Some(m.chars().take(60).collect()),
        _ => None,
    }
}

#[test]
fn random_queries_match_sqlite() {
    let queries = env_u64("QF_FUZZ_QUERIES", 3000);
    let seed = env_u64("QF_FUZZ_SEED", 42);
    let keep_going = std::env::var("QF_FUZZ_KEEP_GOING").is_ok();
    let start = std::time::Instant::now();
    let mut report = Report::default();
    // A fresh data set every 500 queries.
    let mut fx = fixture(seed);
    let mut rng = Rng(seed);
    for i in 0..queries {
        if i > 0 && i % 500 == 0 {
            fx = fixture(seed.wrapping_add(i));
        }
        if rng.chance(5) {
            let (table, stmt) = random_dml(&mut rng);
            let ours = catch_unwind(AssertUnwindSafe(|| fx.ctx.sql(&stmt)));
            let problem = match ours {
                Err(_) => Some("panicked".to_string()),
                Ok(Err(e)) if unsupported_kind(&e).is_some() => {
                    *report
                        .unsupported
                        .entry(unsupported_kind(&e).unwrap())
                        .or_default() += 1;
                    None
                }
                Ok(Err(e)) => Some(format!("error: {e}")),
                Ok(Ok(_)) => {
                    report.dml += 1;
                    if fx.sqlite.execute(&stmt, []).is_err() {
                        // SQLite refused what we applied: the tables differ now, start over.
                        report.sqlite_rejected += 1;
                        fx = fixture(seed.wrapping_add(i).wrapping_mul(31));
                        None
                    } else {
                        let check = format!("SELECT * FROM {table}");
                        let ours = engine_rows(&fx.ctx.sql(&check).unwrap());
                        let theirs = sqlite_rows(&fx.sqlite, &check).unwrap();
                        (!same_rows(ours.clone(), theirs.clone(), false)).then(|| {
                            format!(
                                "table {table} differs\n  ours:   {ours:?}\n  sqlite: {theirs:?}"
                            )
                        })
                    }
                }
            };
            if let Some(p) = problem {
                let msg = format!("statement #{i} (seed {seed}): {stmt}\n  {p}");
                if !keep_going {
                    panic!("{msg}");
                }
                report.mismatches.push(msg);
                fx = fixture(seed.wrapping_add(i).wrapping_mul(31));
            }
        }
        let q = random_query(&mut rng);
        report.queries += 1;
        let theirs = match sqlite_rows(&fx.sqlite, &q.sql) {
            Ok(rows) => rows,
            Err(_) => {
                report.sqlite_rejected += 1;
                continue;
            }
        };
        let result = catch_unwind(AssertUnwindSafe(|| fx.ctx.sql(&q.sql)));
        let problem = match result {
            Err(_) => Some("panicked".to_string()),
            Ok(Err(e)) => match unsupported_kind(&e) {
                Some(kind) => {
                    *report.unsupported.entry(kind).or_default() += 1;
                    continue;
                }
                None => Some(format!("error: {e}")),
            },
            Ok(Ok(batches)) => {
                report.compared += 1;
                let ours = engine_rows(&batches);
                if same_rows(ours.clone(), theirs.clone(), q.ordered) {
                    None
                } else {
                    Some(format!(
                        "different results\n  ours:   {ours:?}\n  sqlite: {theirs:?}"
                    ))
                }
            }
        };
        if let Some(p) = problem {
            let msg = format!("query #{i} (seed {seed}): {}\n  {p}", q.sql);
            if !keep_going {
                panic!("{msg}");
            }
            report.mismatches.push(msg);
        }
    }
    println!(
        "fuzz: {} queries and {} INSERT/UPDATE/DELETE statements in {:.1}s, {} queries compared with SQLite, {} rejected by SQLite, {} mismatches",
        report.queries,
        report.dml,
        start.elapsed().as_secs_f64(),
        report.compared,
        report.sqlite_rejected,
        report.mismatches.len()
    );
    for (kind, n) in &report.unsupported {
        println!("  unsupported ({n}): {kind}");
    }
    for m in &report.mismatches {
        println!("{m}\n");
    }
    assert!(report.mismatches.is_empty());
}
