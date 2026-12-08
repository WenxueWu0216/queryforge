# QueryForge

A small but complete database in Rust: a vectorized SQL engine on Apache Arrow, an LSM-tree
storage engine with a write-ahead log, MVCC transactions with snapshot isolation, and the
tests that check it is correct — TPC-H against DuckDB, crash and fault injection, and
differential fuzzing against SQLite.

SQL text is parsed by [sqlparser-rs](https://github.com/apache/datafusion-sqlparser-rs);
everything after the AST (binding, optimization, execution, storage, transactions, recovery)
is implemented in this repository.

| | |
|---|---|
| TPC-H | all 22 queries match DuckDB at SF1; 5.0 s single-threaded vs 10.7 s for pandas (2.1x faster) and 1.8 s for single-threaded DuckDB |
| Crash testing | 10,000 kill/restart cycles with 8,630 kills at 22 crash points or by SIGKILL; 1.8M acknowledged transactions verified, 0 lost, 0 partial; 500 of 500 bit flips detected |
| Fuzzing | 500,000 random queries + 22,356 random DML statements compared with SQLite, 0 mismatches after fixing the 7 bugs the fuzzer found |
| Storage | 1M committed rows recovered from a 51 MB WAL in 0.57 s; 7.7-9.6K fsynced commits/s on this VM |
| Profiling | TPC-H over stored tables 27% faster after fixing the scan path found with perf |

Numbers are from a 4 vCPU Intel Xeon @ 2.30 GHz VM; every result file says how it was produced.

## Architecture

```mermaid
flowchart TB
    subgraph query["Query processing (crates/core)"]
        SQL["SQL text"] --> P["sqlparser AST"]
        P --> B["Binder / LogicalPlan<br/>types, CTEs, subqueries"]
        B --> O["Optimizer<br/>decorrelation, constant folding,<br/>predicate/projection pushdown,<br/>DP join ordering on statistics"]
        O --> PP["Physical planner"]
        PP --> X["Vectorized operators on Arrow batches<br/>scan, filter, project, hash join,<br/>hash aggregate, sort / top-k"]
    end

    subgraph txn["Transactions"]
        S["SessionContext<br/>BEGIN / COMMIT / ROLLBACK"] --> T["Transaction<br/>snapshot ts + write buffer"]
    end

    subgraph storage["Storage engine (crates/storage)"]
        W["WAL<br/>len + CRC32 records, fsync"]
        M["Memtable<br/>skip list of (key, ts) versions"]
        SST["SSTables L0..L6<br/>4 KB CRC'd blocks, index, bloom filter"]
        C["Background flush,<br/>leveled compaction, version GC"]
        MF["MANIFEST<br/>atomic rename"]
    end

    X -- "StorageScanExec (read view)" --> T
    X -- "Parquet / CSV / memory" --> F["Files"]
    S -- "INSERT / UPDATE / DELETE<br/>planned as queries over _rowid" --> T
    T -- "commit: conflict check,<br/>one WAL record" --> W
    W --> M
    M -- "flush" --> SST
    SST --> C
    C --> SST
    C --> MF
    T -- "snapshot reads merge<br/>memtables and SSTables" --> M
    T --> SST
```

- **Query processing.** The binder type-checks expressions (DECIMAL, DATE/INTERVAL, strings,
  CASE) and turns correlated subqueries into plans that the optimizer decorrelates into
  semi/anti/outer joins. Table statistics (row counts, min/max, HyperLogLog distinct counts)
  drive cardinality estimates and a dynamic-programming join order. Operators are pull-based
  iterators over Arrow `RecordBatch`es built on Arrow compute kernels. `EXPLAIN ANALYZE` shows
  each operator's estimated vs actual rows and its time.
- **Storage.** A table row is a key `r | table id | row id` mapped to the encoded row. Every
  commit is one checksummed WAL record, fsynced before it is acknowledged, then applied to
  the memtable. Full memtables become SSTables, which a background thread compacts level by
  level. Each key holds versions tagged with commit timestamps.
- **Transactions.** A transaction reads the snapshot at its start timestamp and buffers its
  writes. At commit, under a short lock, it checks whether any key it wrote has a newer
  committed version (first committer wins); if not, its writes become one WAL record at a new
  timestamp. Statements outside BEGIN/COMMIT run as single-statement transactions.
- **Recovery.** On open: load the MANIFEST, delete files it does not list, replay the WAL
  (a torn last record is truncated; a bad checksum anywhere else is reported), flush.

## Design tradeoffs

**LSM tree rather than a B-tree.** Writes are sequential: a commit appends one WAL record and
updates an in-memory skip list, and data reaches disk in large sorted runs, which suits
write-heavy work and bulk loads (TPC-H SF0.1 loads at 400-536K rows/s). Versions come
naturally: an update writes a new `(key, ts)` entry instead of overwriting a page, which is
what MVCC needs, and compaction doubles as the garbage collector for old versions. Immutable
files also make crash safety simpler: no page is modified in place, so there are no torn
pages, only torn appends, which checksums catch. The costs are read and space amplification:
a read may consult the memtable, every L0 file and one file per deeper level (bloom filters
skip most files for point lookups), scans merge several sorted runs, space comes back only
when compaction runs, and compaction rewrites data more than once. A B-tree would give
cheaper point reads and in-place updates, but needs a buffer pool, latching, logging of page
changes to survive torn pages, and a separate version store for MVCC.

**Snapshot isolation rather than serializability.** Readers take no locks and never block or
wait for writers: commit latency stayed at p50 0.104 ms while another session ran full-table
scans in an open transaction. Conflicts are checked once, at commit, on the keys written
(first committer wins), so lost updates cannot happen (200 concurrent increments with retries
always end at exactly 200). The price is write skew: two transactions that read overlapping
data and write disjoint rows can both commit. Serializable snapshot isolation would also
track read sets, costing memory and more aborts; for this engine SI was the better balance.

**Row-format storage under a columnar executor.** Stored rows are encoded row by row and
decoded into Arrow batches during the scan. That keeps UPDATE and DELETE simple (one key per
row) but makes scans slower: TPC-H over stored tables takes about 5x as long as over
Parquet. Columnar SSTable blocks would close most of that gap.

**Other choices.** Every commit fsyncs (no group commit), which keeps durability simple and is
fast on this VM's ~0.1 ms fsync but would limit throughput on slower disks. SSTables are read
through a memory map, which is safe because they are never modified. Execution is
single-threaded.

## Results

### TPC-H SF1 (in memory, single-threaded QueryForge)

Every QueryForge result is checked against DuckDB. Medians in ms; method in
[benchmarks/tpch/results-sf1.md](benchmarks/tpch/results-sf1.md).

| Query | QueryForge | pandas | vs pandas | DuckDB 1 thread | DuckDB 4 threads |
|---|---:|---:|---:|---:|---:|
| Q01 | 504.6 | 1381.8 | 2.74x | 198.3 | 67.0 |
| Q02 | 40.7 | 68.4 | 1.68x | 10.5 | 10.7 |
| Q03 | 137.2 | 787.4 | 5.74x | 80.7 | 27.3 |
| Q04 | 91.7 | 752.6 | 8.21x | 56.5 | 21.7 |
| Q05 | 243.3 | 532.6 | 2.19x | 68.2 | 28.5 |
| Q06 | 62.5 | 135.0 | 2.16x | 29.8 | 11.4 |
| Q07 | 449.2 | 572.6 | 1.27x | 67.9 | 28.0 |
| Q08 | 94.0 | 207.1 | 2.20x | 58.4 | 23.7 |
| Q09 | 380.3 | 595.5 | 1.57x | 186.7 | 76.4 |
| Q10 | 207.4 | 709.8 | 3.42x | 136.9 | 62.4 |
| Q11 | 47.0 | 31.8 | 0.68x | 7.9 | 7.2 |
| Q12 | 129.6 | 319.4 | 2.46x | 61.3 | 22.2 |
| Q13 | 294.0 | 468.9 | 1.60x | 124.3 | 56.6 |
| Q14 | 31.7 | 203.4 | 6.41x | 32.6 | 18.4 |
| Q15 | 53.1 | 220.8 | 4.16x | 33.9 | 12.0 |
| Q16 | 43.9 | 176.7 | 4.02x | 46.9 | 32.3 |
| Q17 | 475.0 | 115.8 | 0.24x | 43.2 | 21.8 |
| Q18 | 983.0 | 447.6 | 0.46x | 200.9 | 62.2 |
| Q19 | 162.5 | 316.8 | 1.95x | 120.8 | 38.5 |
| Q20 | 161.9 | 474.2 | 2.93x | 58.1 | 21.5 |
| Q21 | 276.7 | 2124.7 | 7.68x | 180.6 | 52.6 |
| Q22 | 156.4 | 25.3 | 0.16x | 31.7 | 23.1 |
| **Total** | **5026** | **10668** | **2.12x** | **1836** | **725** |

QueryForge beats pandas on 18 of 22 queries and loses on Q11, Q17, Q18 and Q22. DuckDB is 2.7x
faster single-threaded and 6.9x faster with 4 threads.

### Storage and transactions

TPC-H SF0.1 (866,602 rows), fsync on. Sources: [storage](benchmarks/storage/results-sf0.1.md),
[transactions](benchmarks/transactions/results.md).

| Measurement | Result |
|---|---|
| bulk load (CREATE TABLE AS from Parquet) | 535,661 rows/s, 184 MB on disk |
| WAL recovery | 1,000,000 rows from 51.4 MB of WAL in 567 ms, all rows back |
| single-row INSERT commits | 7,743-9,597/s with fsync (p50 ~0.1 ms); 94-123K/s without |
| 22 TPC-H queries, stored tables vs Parquet | 5.0x slower (6.2x before the Stage 10 scan fixes) |
| bank transfers, 4 threads, 1,000 accounts | 696 txn/s, 1.0% aborted by conflicts, every audit balanced |
| bank transfers, 4 threads, 10 hot accounts | 620 txn/s, 46.1% aborted, every audit balanced |
| version GC | 9,303 versions while an old snapshot was open; 303 (one per live key) after it closed |

### Crash and fault injection

`crates/storage/src/bin/crashtest.rs` runs random multi-key transactions in a child process
and kills it, either at one of 22 named crash points or by SIGKILL at a random moment. The
crash points cover WAL appends before and after fsync, SSTable block and footer writes, and
MANIFEST writes and renames, during flush, compaction and recovery; several of them leave a
torn, partially written record. After each kill the harness reopens the database and checks
that every acknowledged transaction is present, the in-flight one is all or nothing, and
every value passes its own checksum. ([details](benchmarks/crash/results.md))

| Run | Iterations | Kills (crash point + SIGKILL) | Acknowledged txns verified | Lost / partial | Torn WAL tails repaired | Bit flips detected |
|---|---:|---:|---:|---:|---:|---:|
| local | 10,000 | 7,482 + 1,148 | 1,803,051 | 0 / 0 | 480 | 500 / 500 |
| CI | 150 | 109 + 12 | 30,885 | 0 / 0 | 4 | 22 / 22 |

### Differential fuzzing against SQLite

`crates/core/tests/fuzz_sqlite.rs` generates random typed SQL (joins, aggregates, HAVING,
DISTINCT, ORDER BY with NULLS FIRST/LAST and LIMIT, CTEs, correlated subqueries, CASE, LIKE,
string and math functions) plus random INSERT/UPDATE/DELETE, and runs it on QueryForge and
SQLite. It found 7 bugs, all fixed, each with a regression test in
[`fuzz_regressions.rs`](crates/core/tests/fuzz_regressions.rs):
- integer division returned DOUBLE;
- `LIKE ... = TRUE` was mis-parsed;
- `LIKE ... ESCAPE` was missing;
- -0.0 was not equal to 0.0 in comparisons, grouping, sorting and joins;
- `ROUND` was wrong near ties;
- `- -2` turned into a comment inside UPDATE/DELETE;
- duplicate SET expressions were rejected.

After the fixes it ran 500,000 queries and 22,356 DML statements; 437,451 of the queries were
compared, with 0 mismatches. ([details](benchmarks/fuzz/results.md))

### Profiling

perf and flame graphs of TPC-H Q6 over stored tables showed:
- 71% of the time in the storage iterators;
- 11% copying blocks out of the page cache, with one `pread` per 4 KB block;
- 7% in binary-heap push/pop in the k-way merge.

Two fixes followed: the merge now refills the heap top in place, and SSTables are
memory-mapped. TPC-H over stored tables went from 4,661 ms to 3,422 ms (-27%, median of
interleaved runs). ([details and flame graphs](benchmarks/profiling/results.md))

## Limitations

- Snapshot isolation, not serializable: write skew is possible.
- No secondary indexes or key lookups from SQL: UPDATE and DELETE scan the table.
- A statement's writes are buffered in memory and committed as one WAL record, so a statement
  that writes a very large table needs memory for all of it (SF0.1 loads fine; SF1 `lineitem`
  was not loaded into stored tables).
- Stored-table scans decode rows one by one and are about 5x slower than Parquet.
- Single-threaded execution; DuckDB is 2.7x (1 thread) to 6.9x (4 threads) faster on TPC-H SF1.
- One fsync per commit (no group commit); the commit rates above rely on this VM's ~0.1 ms fsync.
- Crash tests kill the process, not the machine, so they do not model a power loss that drops
  data the OS had not yet written to disk; a corrupted last WAL record is treated as a torn
  write and truncated.
- DDL is not allowed inside an explicit transaction.
- Not implemented: UNION, window functions, and some subquery forms (EXISTS/IN under OR,
  non-equality correlation in scalar subqueries). LIKE's default escape is backslash, as in
  PostgreSQL, and division by zero is an error.

## Status

| Stage | Feature | Status |
|---|---|---|
| 0 | Workspace, CI, Arrow/Parquet smoke tests | done |
| 1 | `Expr`, `LogicalPlan`, SQL binder with type checking | done |
| 2 | Vectorized executor: CSV/Parquet/memory scan, filter, projection, limit | done |
| 3 | Hash join (inner/outer/semi/anti), nested-loop join, hash aggregate, sort, top-k | done |
| 4 | Rule optimizer: subquery decorrelation, constant folding, predicate & projection pushdown, EXPLAIN | done |
| 5 | Column statistics (HyperLogLog NDV), cardinality estimation, DP join reordering, build-side selection | done |
| 6 | DECIMAL, DATE/INTERVAL, CASE, string functions, CTEs; all 22 TPC-H queries verified against DuckDB; EXPLAIN ANALYZE | done |
| 7 | LSM-tree storage engine (WAL, SSTables, bloom filters, leveled compaction), CREATE/DROP TABLE, INSERT/UPDATE/DELETE, crash recovery | done |
| 8 | BEGIN/COMMIT/ROLLBACK with snapshot isolation (MVCC), write-write conflict detection, version GC | done |
| 9 | Crash and fault-injection harness: injected crash points, torn writes, random SIGKILL, bit flips | done |
| 10 | Differential fuzzing against SQLite, perf profiling and scan-path fixes | done |

Per-stage numbers: [RESULTS.md](RESULTS.md).

## Usage

```bash
# a persistent database
cargo run -q -p queryforge-cli -- --db mydb "CREATE TABLE acct (id BIGINT NOT NULL, bal BIGINT NOT NULL)"
cargo run -q -p queryforge-cli -- --db mydb "INSERT INTO acct VALUES (1, 100), (2, 100)"
cargo run -q -p queryforge-cli -- --db mydb "BEGIN; UPDATE acct SET bal = bal - 10 WHERE id = 1; UPDATE acct SET bal = bal + 10 WHERE id = 2; COMMIT"
cargo run -q -p queryforge-cli -- --db mydb "SELECT * FROM acct"

# queries over the CSV files in data/sample (the default data directory)
cargo run -q -p queryforge-cli -- "SELECT o_orderkey, o_totalprice FROM orders WHERE o_totalprice > 250000 LIMIT 5"
cargo run -q -p queryforge-cli -- "EXPLAIN ANALYZE SELECT c_name FROM customer WHERE c_custkey IN (SELECT o_custkey FROM orders)"
```

Optimizer example (`EXPLAIN`):

```
SELECT c_name FROM customer WHERE c_custkey IN (SELECT o_custkey FROM orders WHERE o_totalprice > 250000)

== logical_plan ==                                == optimized_logical_plan ==
Projection: customer.c_name                       Projection: customer.c_name
  Filter: customer.c_custkey IN (<subquery>)        Join: type=LeftSemi, on=customer.c_custkey = __sq_1.o_custkey
    Subquery:                                         TableScan: customer projection=[c_custkey, c_name]
      Projection: orders.o_custkey                    SubqueryAlias: __sq_1
        Filter: orders.o_totalprice > 250000            Projection: orders.o_custkey
          TableScan: orders                               TableScan: orders projection=[o_custkey, o_totalprice]
    TableScan: customer                                                     filters=[orders.o_totalprice > 250000]
```

## Testing

```bash
cargo test --workspace                       # everything CI runs
cargo clippy --workspace --all-targets -- -D warnings
```

- Unit tests next to operators, optimizer rules, the row codec and every storage component
  (WAL torn tails and mid-file corruption, SSTable checksums, bloom filters, merge and GC,
  flush and compaction with open snapshots).
- `tests/execution.rs`, `tests/sql_features.rs`: end-to-end SQL with expected results.
- `tests/sqlite_oracle.rs`: fixed differential queries against SQLite, also run with the
  optimizer disabled to check that optimization never changes results.
- `tests/fuzz_sqlite.rs` (3,000 random queries in CI) and `tests/fuzz_regressions.rs`.
- `tests/tpch.rs`: all 22 TPC-H queries against DuckDB answers, in memory and over stored
  tables (SF0.01 in CI; set `QF_TPCH_DATA` and `QF_TPCH_ANSWERS` to absolute paths for other
  scale factors).
- `tests/storage.rs`, `tests/transactions.rs`: DML, reopen, crashes during SQL statements,
  snapshot isolation, conflicts, concurrent increments, readers alongside writers, GC.
- `crates/storage/tests/crash.rs`: 150 crash/restart iterations in CI. The long run:
  `cargo run --release -p queryforge-storage --bin crashtest -- --iterations 10000 --corrupt 500`.

## Layout

```
crates/
  core/                   SQL engine
    src/
      planner.rs          SQL AST -> LogicalPlan (binder, incl. correlated subqueries)
      expr.rs, types.rs   logical expressions, type inference and coercion
      optimizer/          decorrelation, constant folding, pushdown, DP join reordering
      statistics.rs       row count, NULLs, min/max, NDV (HyperLogLog) per column
      cost.rs             cardinality estimation
      physical_expr.rs    expressions evaluated with Arrow kernels
      functions.rs        scalar functions (string, math, date)
      physical_plan/      scan, filter, projection, hash join, nested-loop join,
                          hash aggregate, sort/top-k, EXPLAIN ANALYZE
      database/           stored tables: catalog, row codec, scan, INSERT/UPDATE/DELETE
      context.rs          SessionContext: run SQL, BEGIN/COMMIT/ROLLBACK
      tpch.rs             TPC-H tables and queries
    tests/                integration, differential, fuzz, TPC-H, storage and transaction tests
    examples/             storage_bench, txn_bench, query_times
    benches/tpch.rs       criterion TPC-H benchmark
  storage/                LSM-tree key-value store
    src/
      wal.rs              write-ahead log: [len][crc32][payload] records, fsync, torn-tail repair
      memtable.rs         skip-list memtable of versioned entries
      sstable.rs          immutable sorted files: checksummed blocks, index, bloom filter, mmap reads
      merge.rs            k-way merge, snapshot visibility, garbage collection of old versions
      txn.rs              snapshot-isolation transactions, write-write conflict check
      manifest.rs         atomically replaced list of live files per level
      db.rs               write path, flush, leveled compaction, recovery
      failpoint.rs        named crash points and torn writes for fault injection
      bin/crashtest.rs    crash/restart harness
  cli/                    `qf` command-line binary
benchmarks/               results and scripts: tpch, storage, transactions, crash, fuzz, profiling
data/sample/              small TPC-H-like CSV files
```
