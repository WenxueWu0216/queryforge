//! BEGIN / COMMIT / ROLLBACK with snapshot isolation over stored tables.

mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use arrow::array::{AsArray, Int64Array};
use arrow::datatypes::Int64Type;
use common::{assert_query, run};
use queryforge_core::{QfError, SessionContext};
use queryforge_storage::Options;

fn open(dir: &std::path::Path) -> SessionContext {
    SessionContext::open_with_options(
        dir,
        Options {
            sync: false,
            ..Options::default()
        },
    )
    .unwrap()
}

fn scalar(ctx: &SessionContext, sql: &str) -> i64 {
    let batches = ctx.sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    batches[0].column(0).as_primitive::<Int64Type>().value(0)
}

#[test]
fn commit_rollback_and_own_writes() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = open(dir.path());
    run(&ctx, "CREATE TABLE t (k BIGINT NOT NULL, v VARCHAR)");
    run(&ctx, "INSERT INTO t VALUES (1, 'one'), (2, 'two')");

    run(&ctx, "BEGIN");
    run(&ctx, "INSERT INTO t VALUES (3, 'three')");
    run(&ctx, "UPDATE t SET v = 'ONE' WHERE k = 1");
    run(&ctx, "DELETE FROM t WHERE k = 2");
    // The transaction sees its own writes; other sessions do not.
    assert_query(
        &ctx,
        "SELECT k, v FROM t ORDER BY k",
        "
+---+-------+
| k | v     |
+---+-------+
| 1 | ONE   |
| 3 | three |
+---+-------+",
    );
    let other = ctx.new_session();
    assert_query(
        &other,
        "SELECT k, v FROM t ORDER BY k",
        "
+---+-----+
| k | v   |
+---+-----+
| 1 | one |
| 2 | two |
+---+-----+",
    );
    run(&ctx, "ROLLBACK");
    assert_eq!(scalar(&ctx, "SELECT count(*) FROM t"), 2);

    ctx.sql("BEGIN; UPDATE t SET v = 'uno' WHERE k = 1; INSERT INTO t VALUES (4, 'four'); COMMIT")
        .unwrap();
    assert_query(
        &other,
        "SELECT k, v FROM t ORDER BY k",
        "
+---+------+
| k | v    |
+---+------+
| 1 | uno  |
| 2 | two  |
| 4 | four |
+---+------+",
    );

    // Misuse is reported.
    assert!(matches!(ctx.sql("COMMIT"), Err(QfError::Transaction(_))));
    run(&ctx, "BEGIN");
    assert!(matches!(ctx.sql("BEGIN"), Err(QfError::Transaction(_))));
    assert!(matches!(
        ctx.sql("CREATE TABLE u (x BIGINT)"),
        Err(QfError::Transaction(_))
    ));
    run(&ctx, "ROLLBACK");
}

#[test]
fn snapshot_isolation_between_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let a = open(dir.path());
    run(
        &a,
        "CREATE TABLE acct (id BIGINT NOT NULL, bal BIGINT NOT NULL)",
    );
    run(&a, "INSERT INTO acct VALUES (1, 100), (2, 100)");
    let b = a.new_session();

    run(&a, "BEGIN");
    assert_eq!(scalar(&a, "SELECT sum(bal) FROM acct"), 200);
    // b commits a transfer while a's transaction is open.
    b.sql("BEGIN; UPDATE acct SET bal = bal - 30 WHERE id = 1; UPDATE acct SET bal = bal + 30 WHERE id = 2; COMMIT")
        .unwrap();
    b.sql("INSERT INTO acct VALUES (3, 1000)").unwrap();
    // a keeps reading its snapshot: no new row, old balances.
    assert_eq!(scalar(&a, "SELECT count(*) FROM acct"), 2);
    assert_eq!(scalar(&a, "SELECT bal FROM acct WHERE id = 1"), 100);
    run(&a, "COMMIT");
    assert_eq!(scalar(&a, "SELECT bal FROM acct WHERE id = 1"), 70);
    assert_eq!(scalar(&a, "SELECT sum(bal) FROM acct"), 1200);
}

#[test]
fn write_write_conflict_aborts_the_later_committer() {
    let dir = tempfile::tempdir().unwrap();
    let a = open(dir.path());
    run(&a, "CREATE TABLE c (id BIGINT NOT NULL, n BIGINT NOT NULL)");
    run(&a, "INSERT INTO c VALUES (1, 0), (2, 0)");
    let b = a.new_session();

    run(&a, "BEGIN");
    run(&b, "BEGIN");
    run(&a, "UPDATE c SET n = n + 1 WHERE id = 1");
    run(&b, "UPDATE c SET n = n + 10 WHERE id = 1");
    run(&b, "UPDATE c SET n = n + 10 WHERE id = 2");
    run(&a, "COMMIT");
    let err = b.sql("COMMIT").unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, QfError::Conflict(_)), "{msg}");
    assert!(msg.contains("table c"), "{msg}");
    assert!(msg.contains("rolled back"), "{msg}");
    assert!(!b.in_transaction());
    // Only a's write is visible; none of b's.
    assert_query(
        &a,
        "SELECT id, n FROM c ORDER BY id",
        "
+----+---+
| id | n |
+----+---+
| 1  | 1 |
| 2  | 0 |
+----+---+",
    );

    // A single-statement UPDATE is its own transaction and conflicts the same way.
    run(&a, "BEGIN");
    run(&a, "UPDATE c SET n = 5 WHERE id = 2");
    run(&b, "UPDATE c SET n = 7 WHERE id = 2");
    assert!(matches!(a.sql("COMMIT"), Err(QfError::Conflict(_))));
    assert_eq!(scalar(&a, "SELECT n FROM c WHERE id = 2"), 7);
}

/// Concurrent increments with retry on conflict never lose an update.
#[test]
fn no_lost_updates_under_concurrency() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = open(dir.path());
    run(
        &ctx,
        "CREATE TABLE counter (id BIGINT NOT NULL, n BIGINT NOT NULL)",
    );
    run(&ctx, "INSERT INTO counter VALUES (1, 0)");
    let threads = 4;
    let per_thread = 50;
    let conflicts = Arc::new(AtomicU64::new(0));
    std::thread::scope(|s| {
        for _ in 0..threads {
            let session = ctx.new_session();
            let conflicts = conflicts.clone();
            s.spawn(move || {
                for _ in 0..per_thread {
                    loop {
                        match session.sql("UPDATE counter SET n = n + 1 WHERE id = 1") {
                            Ok(_) => break,
                            Err(QfError::Conflict(_)) => {
                                conflicts.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => panic!("{e}"),
                        }
                    }
                }
            });
        }
    });
    assert_eq!(scalar(&ctx, "SELECT n FROM counter"), threads * per_thread);
    println!(
        "{} increments, {} conflicts retried",
        threads * per_thread,
        conflicts.load(Ordering::Relaxed)
    );
}

/// A long-running reader does not delay commits, and sees one consistent snapshot.
#[test]
fn readers_never_block_writers() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = open(dir.path());
    run(
        &ctx,
        "CREATE TABLE acct (id BIGINT NOT NULL, bal BIGINT NOT NULL)",
    );
    let values: Vec<String> = (0..1000).map(|i| format!("({i}, 100)")).collect();
    run(
        &ctx,
        &format!("INSERT INTO acct VALUES {}", values.join(", ")),
    );

    let reader = ctx.new_session();
    let writer = ctx.new_session();
    run(&reader, "BEGIN");
    let start_sum = scalar(&reader, "SELECT sum(bal) FROM acct");
    let barrier = Arc::new(Barrier::new(2));
    let stop = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        let (b, st) = (barrier.clone(), stop.clone());
        let reader = &reader;
        let r = s.spawn(move || {
            b.wait();
            let mut reads = 0;
            while !st.load(Ordering::Relaxed) {
                assert_eq!(scalar(reader, "SELECT sum(bal) FROM acct"), start_sum);
                assert_eq!(scalar(reader, "SELECT count(*) FROM acct"), 1000);
                reads += 1;
            }
            reads
        });
        barrier.wait();
        let start = Instant::now();
        let mut worst = Duration::ZERO;
        for i in 0..200 {
            let t = Instant::now();
            writer
                .sql(&format!(
                    "UPDATE acct SET bal = bal + 1 WHERE id = {}",
                    i % 1000
                ))
                .unwrap();
            worst = worst.max(t.elapsed());
        }
        let total = start.elapsed();
        stop.store(true, Ordering::Relaxed);
        let reads = r.join().unwrap();
        println!("200 commits in {total:?} (worst {worst:?}) while the reader ran {reads} snapshot queries");
    });
    run(&reader, "COMMIT");
    assert_eq!(
        scalar(&reader, "SELECT sum(bal) FROM acct"),
        start_sum + 200
    );
}

#[test]
fn garbage_collection_keeps_versions_for_open_transactions() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = SessionContext::open_with_options(
        dir.path(),
        Options {
            sync: false,
            background: false,
            memtable_bytes: 16 << 10,
            l0_compaction_trigger: 2,
            level_base_bytes: 64 << 10,
            ..Options::default()
        },
    )
    .unwrap();
    run(
        &ctx,
        "CREATE TABLE v (id BIGINT NOT NULL, x BIGINT NOT NULL)",
    );
    let values: Vec<String> = (0..300).map(|i| format!("({i}, 0)")).collect();
    run(&ctx, &format!("INSERT INTO v VALUES {}", values.join(", ")));
    let old = ctx.new_session();
    run(&old, "BEGIN");
    assert_eq!(scalar(&old, "SELECT sum(x) FROM v"), 0);
    let db = ctx.database().unwrap().kv().clone();
    for round in 1..=30 {
        run(&ctx, &format!("UPDATE v SET x = {round}"));
    }
    db.flush().unwrap();
    let while_open = db.stats();
    // The open transaction still reads the original versions.
    assert_eq!(scalar(&old, "SELECT sum(x) FROM v"), 0);
    run(&old, "COMMIT");
    run(&ctx, "UPDATE v SET x = 31");
    db.flush().unwrap();
    for _ in 0..4 {
        run(&ctx, "UPDATE v SET x = x WHERE id < 10");
        db.flush().unwrap();
    }
    let after = db.stats();
    assert!(
        after.versions_dropped > while_open.versions_dropped,
        "{after:?}"
    );
    // A full compaction with no open snapshot keeps exactly one version per live key.
    db.compact_all().unwrap();
    let full = db.stats();
    let live = db.snapshot().scan(b"", None).count() as u64;
    assert_eq!(full.table_entries, live, "{full:?}");
    println!(
        "versions in table files: {} while a snapshot was open, {} after full compaction ({} live keys)",
        while_open.table_entries, full.table_entries, live
    );
    assert_eq!(scalar(&ctx, "SELECT sum(x) FROM v"), 31 * 300);
    let ids: Vec<i64> = ctx.sql("SELECT id FROM v ORDER BY id").unwrap()[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(ids, (0..300).collect::<Vec<i64>>());
    println!(
        "versions dropped while a snapshot was open: {}, after it closed: {}",
        while_open.versions_dropped, after.versions_dropped
    );
}
