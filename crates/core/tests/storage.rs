//! Stored tables: DDL, INSERT / UPDATE / DELETE, persistence and recovery.

mod common;

use arrow::array::AsArray;
use common::{assert_query, run, sample_dir};
use queryforge_core::SessionContext;
use queryforge_storage::Options;

fn small_options() -> Options {
    Options {
        sync: false,
        memtable_bytes: 32 << 10,
        l0_compaction_trigger: 3,
        level_base_bytes: 128 << 10,
        target_file_bytes: 32 << 10,
        ..Options::default()
    }
}

#[test]
fn create_insert_update_delete() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = SessionContext::open(dir.path()).unwrap();
    run(
        &ctx,
        "CREATE TABLE accounts (id BIGINT NOT NULL, owner VARCHAR, balance DECIMAL(12, 2), \
         opened DATE, active BOOLEAN, score DOUBLE)",
    );
    assert_query(
        &ctx,
        "INSERT INTO accounts VALUES \
           (1, 'ann', 100.50, DATE '2024-01-02', true, 1.5), \
           (2, 'bob', 20, DATE '2024-02-03', false, NULL), \
           (3, NULL, 0.01, NULL, true, -2)",
        "
+-------+
| count |
+-------+
| 3     |
+-------+",
    );
    run(&ctx, "INSERT INTO accounts (owner, id) VALUES ('cid', 4)");
    assert_query(
        &ctx,
        "SELECT * FROM accounts ORDER BY id",
        "
+----+-------+---------+------------+--------+-------+
| id | owner | balance | opened     | active | score |
+----+-------+---------+------------+--------+-------+
| 1  | ann   | 100.50  | 2024-01-02 | true   | 1.5   |
| 2  | bob   | 20.00   | 2024-02-03 | false  |       |
| 3  |       | 0.01    |            | true   | -2.0  |
| 4  | cid   |         |            |        |       |
+----+-------+---------+------------+--------+-------+",
    );
    assert_query(
        &ctx,
        "UPDATE accounts SET balance = balance * 2, owner = upper(owner) WHERE active",
        "
+-------+
| count |
+-------+
| 2     |
+-------+",
    );
    run(
        &ctx,
        "DELETE FROM accounts a WHERE a.id = 2 OR a.owner IS NULL",
    );
    assert_query(
        &ctx,
        "SELECT id, owner, balance FROM accounts ORDER BY id",
        "
+----+-------+---------+
| id | owner | balance |
+----+-------+---------+
| 1  | ANN   | 201.00  |
| 4  | cid   |         |
+----+-------+---------+",
    );
    // Errors leave the table unchanged.
    for bad in [
        "INSERT INTO accounts (owner) VALUES ('no id')",
        "UPDATE accounts SET id = NULL",
        "INSERT INTO accounts (id) VALUES ('not a number')",
        "INSERT INTO accounts VALUES (1, 2)",
        "CREATE TABLE accounts (x BIGINT)",
        "UPDATE accounts SET nope = 1",
    ] {
        assert!(ctx.sql(bad).is_err(), "{bad} should fail");
    }
    assert_query(
        &ctx,
        "SELECT count(*) AS n FROM accounts",
        "
+---+
| n |
+---+
| 2 |
+---+",
    );
    run(&ctx, "DROP TABLE accounts");
    assert!(ctx.sql("SELECT * FROM accounts").is_err());
    run(&ctx, "DROP TABLE IF EXISTS accounts");
}

#[test]
fn tables_and_rows_survive_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let ctx = SessionContext::open_with_options(dir.path(), small_options()).unwrap();
        run(&ctx, "CREATE TABLE t (k BIGINT NOT NULL, v VARCHAR)");
        // Enough rows to flush several memtables and compact.
        for chunk in 0..20 {
            let values: Vec<String> = (0..200)
                .map(|i| format!("({}, 'value-{}')", chunk * 200 + i, chunk * 200 + i))
                .collect();
            run(&ctx, &format!("INSERT INTO t VALUES {}", values.join(", ")));
        }
        run(&ctx, "UPDATE t SET v = 'even' WHERE k % 2 = 0");
        run(&ctx, "DELETE FROM t WHERE k % 10 = 9");
        let stats = ctx.database().unwrap().kv().stats();
        assert!(stats.flushes > 0, "{stats:?}");
    }
    let ctx = SessionContext::open_with_options(dir.path(), small_options()).unwrap();
    assert_query(
        &ctx,
        "SELECT count(*) AS n, count(DISTINCT v) AS d, sum(k) AS s FROM t",
        "
+------+------+---------+
| n    | d    | s       |
+------+------+---------+
| 3600 | 1601 | 7196400 |
+------+------+---------+",
    );
    // New rows get fresh row ids after reopening.
    run(&ctx, "INSERT INTO t VALUES (-1, 'new')");
    assert_query(
        &ctx,
        "SELECT count(*) AS n FROM t",
        "
+------+
| n    |
+------+
| 3601 |
+------+",
    );
}

#[test]
fn stored_tables_mix_with_files() {
    let dir = tempfile::tempdir().unwrap();
    let mut ctx = SessionContext::open(dir.path()).unwrap();
    ctx.catalog_mut().register_dir(sample_dir()).unwrap();
    run(&ctx, "CREATE TABLE big_customers AS SELECT c_custkey, c_name FROM customer WHERE c_acctbal > 5000");
    let from_file = run(
        &ctx,
        "SELECT count(*) AS n FROM orders o JOIN customer c ON o.o_custkey = c.c_custkey WHERE c.c_acctbal > 5000",
    );
    let from_table = run(
        &ctx,
        "SELECT count(*) AS n FROM orders o JOIN big_customers b ON o.o_custkey = b.c_custkey",
    );
    assert_eq!(from_file, from_table);
    let plan = ctx
        .explain("SELECT c_name FROM big_customers WHERE c_custkey < 10")
        .unwrap();
    assert!(plan.contains("StorageScanExec"), "{plan}");
}

/// Runs only as a child process of the crash tests: commits two-row INSERT statements
/// (`i` and `-i`), reports each acknowledged commit on stdout, then aborts without closing.
#[test]
fn crash_child() {
    let Ok(dir) = std::env::var("QF_TEST_CRASH_DIR") else {
        return;
    };
    let first: i64 = std::env::var("QF_TEST_FIRST").unwrap().parse().unwrap();
    let ctx = SessionContext::open_with_options(
        &dir,
        Options {
            memtable_bytes: 8 << 10,
            l0_compaction_trigger: 2,
            level_base_bytes: 32 << 10,
            target_file_bytes: 8 << 10,
            ..Options::default()
        },
    )
    .unwrap();
    run(
        &ctx,
        "CREATE TABLE IF NOT EXISTS log (i BIGINT NOT NULL, note VARCHAR)",
    );
    for i in first..first + 150 {
        run(
            &ctx,
            &format!("INSERT INTO log VALUES ({i}, 'row {i}'), ({}, 'pair')", -i),
        );
        println!("committed {i}");
    }
    std::process::abort();
}

fn row_ids(ctx: &SessionContext) -> Vec<i64> {
    let mut ids = Vec::new();
    if ctx.database().unwrap().table("log").is_none() {
        return ids; // crashed before CREATE TABLE committed
    }
    for b in ctx.sql("SELECT i FROM log ORDER BY i").unwrap() {
        ids.extend(
            b.column(0)
                .as_primitive::<arrow::datatypes::Int64Type>()
                .values(),
        );
    }
    ids
}

/// Crash a SQL session at random crash points (WAL writes, flushes, compactions, recovery)
/// over and over; after each crash every acknowledged INSERT is present in full, and the
/// one in flight is either complete or absent.
#[test]
fn committed_writes_survive_crashes() {
    let dir = tempfile::tempdir().unwrap();
    let mut acknowledged: Vec<i64> = Vec::new();
    let mut first = 1i64;
    for iteration in 0..12u64 {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "crash_child", "--nocapture", "--test-threads=1"])
            .env("QF_TEST_CRASH_DIR", dir.path())
            .env("QF_TEST_FIRST", first.to_string())
            .env("QF_CRASH_AT", (1 + iteration * 97 % 900).to_string())
            .env("QF_CRASH_SEED", iteration.to_string())
            .output()
            .unwrap();
        assert!(!out.status.success(), "the child should have crashed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let committed: Vec<i64> = stdout
            .split("committed ")
            .skip(1)
            .map(|s| s.split_whitespace().next().unwrap().parse().unwrap())
            .collect();
        acknowledged.extend(&committed);
        let ctx = SessionContext::open(dir.path()).unwrap();
        let mut ids = row_ids(&ctx);
        let in_flight = committed.last().map_or(first, |c| c + 1);
        // The statement cut short may be durable; if so, both of its rows are.
        if ids.contains(&in_flight) || ids.contains(&-in_flight) {
            assert!(
                ids.contains(&in_flight) && ids.contains(&-in_flight),
                "partial statement {in_flight}"
            );
            acknowledged.push(in_flight);
        }
        let mut want: Vec<i64> = acknowledged.iter().flat_map(|i| [*i, -*i]).collect();
        want.sort_unstable();
        ids.sort_unstable();
        assert_eq!(ids, want, "iteration {iteration}");
        first = in_flight + 1;
    }
    assert!(
        acknowledged.len() > 100,
        "only {} commits",
        acknowledged.len()
    );
}
