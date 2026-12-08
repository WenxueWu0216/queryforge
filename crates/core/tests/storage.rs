//! Stored tables: DDL, INSERT / UPDATE / DELETE, persistence and recovery.

mod common;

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

/// Runs only as a child process of `committed_writes_survive_a_crash`: commits rows one
/// statement at a time, reports each commit on stdout, then aborts without closing.
#[test]
fn crash_child() {
    let Ok(dir) = std::env::var("QF_TEST_CRASH_DIR") else {
        return;
    };
    let ctx = SessionContext::open(&dir).unwrap();
    run(
        &ctx,
        "CREATE TABLE IF NOT EXISTS log (i BIGINT NOT NULL, note VARCHAR)",
    );
    for i in 0..200 {
        run(&ctx, &format!("INSERT INTO log VALUES ({i}, 'row {i}')"));
        if i % 7 == 0 {
            run(
                &ctx,
                &format!("UPDATE log SET note = 'updated' WHERE i = {i}"),
            );
        }
        println!("committed {i}");
    }
    std::process::abort();
}

#[test]
fn committed_writes_survive_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "crash_child", "--nocapture", "--test-threads=1"])
        .env("QF_TEST_CRASH_DIR", dir.path())
        .output()
        .unwrap();
    assert!(!out.status.success(), "the child should have aborted");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let committed = stdout.matches("committed ").count();
    assert_eq!(committed, 200, "{stdout}");

    let ctx = SessionContext::open(dir.path()).unwrap();
    let stats = ctx.database().unwrap().kv().stats();
    assert!(stats.recovered_wal_records > 200, "{stats:?}");
    assert_query(
        &ctx,
        "SELECT count(*) AS n, count(DISTINCT i) AS d, sum(CASE WHEN note = 'updated' THEN 1 ELSE 0 END) AS u FROM log",
        "
+-----+-----+----+
| n   | d   | u  |
+-----+-----+----+
| 200 | 200 | 29 |
+-----+-----+----+",
    );
}
