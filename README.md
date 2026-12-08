# QueryForge

A vectorized SQL query engine in Rust, built on Apache Arrow.

SQL text is parsed by [sqlparser-rs](https://github.com/apache/datafusion-sqlparser-rs); everything after
the AST (binding, logical planning, optimization, physical operators) is implemented here.

```
SQL ──parse──> AST ──bind──> LogicalPlan ──plan──> ExecutionPlan ──execute──> Arrow RecordBatches
```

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

## TPC-H

All 22 TPC-H queries run and return the same results as DuckDB at SF1 and SF0.01 (CI checks SF0.01).
At SF1, single-threaded QueryForge takes 5.0 s for the 22 queries against 10.7 s for pandas and 1.8 s / 0.7 s
for DuckDB with 1 / 4 threads. Per-query numbers and how to reproduce them are in
[benchmarks/tpch/results-sf1.md](benchmarks/tpch/results-sf1.md).

`EXPLAIN ANALYZE <query>` runs the query and prints each operator with the optimizer's row estimate,
the actual row and batch counts, and inclusive and self time.

## Storage

`qf --db <dir>` (or `SessionContext::open(dir)`) stores tables in `crates/storage`, an LSM tree:
every commit is one checksummed WAL record, fsynced before it is acknowledged, then inserted
into a skip-list memtable; full memtables are flushed to SSTables (4 KB checksummed blocks,
block index, bloom filter) and a background thread compacts them level by level. On open, the
WAL is replayed, so every acknowledged write comes back after a crash. Measurements:
[benchmarks/storage/results-sf0.1.md](benchmarks/storage/results-sf0.1.md).

```
qf --db mydb "CREATE TABLE t (id BIGINT NOT NULL, name VARCHAR, price DECIMAL(10,2))"
qf --db mydb "INSERT INTO t VALUES (1, 'a', 9.99), (2, 'b', 5); UPDATE t SET price = price * 2 WHERE id = 2"
qf --db mydb "SELECT * FROM t"
```

## Transactions

Every row version carries the commit timestamp of the transaction that wrote it. A
transaction reads the snapshot at its start timestamp and buffers its writes; readers never
lock. At COMMIT the engine checks, under a short commit lock, whether any key it wrote has a
version newer than its snapshot; if so it aborts with a clear error (first committer wins),
otherwise its writes go to the WAL as one record. Statements outside BEGIN/COMMIT run as
single-statement transactions. Compaction drops versions older than the oldest open
snapshot. Measurements: [benchmarks/transactions/results.md](benchmarks/transactions/results.md).

```
qf --db mydb "BEGIN; UPDATE acct SET bal = bal - 10 WHERE id = 1; UPDATE acct SET bal = bal + 10 WHERE id = 2; COMMIT"
```

## Layout

```
crates/
  core/
    src/
      catalog.rs          tables: name -> schema + source (memory / CSV / Parquet)
      schema.rs           QfSchema: Arrow fields + table qualifiers
      expr.rs             logical expressions, type inference
      logical_plan.rs     logical operators
      planner.rs          SQL AST -> LogicalPlan (binder, incl. correlated subqueries)
      statistics.rs       row count, NULLs, min/max, NDV (HyperLogLog) per column
      cost.rs             cardinality estimation (selectivity, join size)
      optimizer/          rewrites of the logical plan
        decorrelate.rs          EXISTS / IN / scalar subqueries -> semi/anti/left joins
        constant_folding.rs     evaluate constant expressions, simplify boolean logic
        predicate_pushdown.rs   filters into joins and scans, outer -> inner join
        join_reorder.rs         cost-based join order: DP over subsets (greedy above 12 tables)
        projection_pushdown.rs  read and carry only the columns that are used
      physical_expr.rs    expressions bound to column indices, evaluated with Arrow kernels
      physical_plan/      physical operators (pull-based iterators of RecordBatches)
        hash_join.rs        build/probe hash join, row-encoded keys, outer/semi/anti/null-aware
        nested_loop_join.rs joins without equality keys
        aggregate.rs        hash aggregation with vectorized per-group accumulators
        sort.rs             full sort and bounded-memory top-k
      physical_planner.rs LogicalPlan -> ExecutionPlan
      context.rs          SessionContext: register tables, run SQL
      database/           stored tables: catalog, row codec, scan, INSERT/UPDATE/DELETE
  storage/                LSM-tree key-value store
    src/
      wal.rs              write-ahead log: [len][crc32][payload] records, fsync, torn-tail repair
      memtable.rs         skip-list memtable of versioned entries
      sstable.rs          immutable sorted files: checksummed blocks, index, bloom filter
      merge.rs            k-way merge, snapshot visibility, garbage collection of old versions
      txn.rs              snapshot-isolation transactions, write-write conflict check
      manifest.rs         atomically replaced list of live files per level
      db.rs               write path, flush, leveled compaction, recovery
      failpoint.rs        crash points for fault-injection tests
  cli/                    `qf` command-line binary
data/sample/              small TPC-H-like CSV files (scripts/gen_sample_data.py)
```

## Optimizer example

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

## Cost-based join ordering

Statistics are collected per table on first use (one scan): row count, NULL count, min/max,
and distinct counts estimated with a HyperLogLog sketch (2^14 registers, ~1% error).

Cardinality estimation uses the classic assumptions — uniform values in [min, max],
independent predicates, and key containment for joins (`|L ⋈ R| = |L|·|R| / max(ndv_L, ndv_R)`,
with composite-key NDVs capped by the input size).

A tree of inner joins is flattened into a join graph and ordered with dynamic programming over
subsets of relations, minimizing C_out (the sum of intermediate result sizes) and avoiding cross
products. The physical planner builds each hash table on the side with fewer estimated rows.
`EXPLAIN` prints the estimate of every node:

```
Join: type=Inner, on=c.c_nationkey = n.n_nationkey  [est_rows=20]
  TableScan: nation AS n projection=[n_nationkey, n_name]  [est_rows=5]
  TableScan: customer AS c projection=[c_name, c_nationkey]  [est_rows=20]
```

## Crash testing

`crates/storage/src/bin/crashtest.rs` runs random transactions in a child process and kills it,
either at one of 22 named crash points (WAL append and fsync, SSTable block/footer writes,
MANIFEST write and rename, in flush, compaction and recovery; some points leave a torn,
partially written record) or by SIGKILL at a random time. After each kill it reopens the
database and checks that every acknowledged transaction is present, the in-flight one is all
or nothing, and every value passes its checksum. A 10,000-iteration local run killed the engine
8,630 times and verified 1.8M acknowledged transactions with no loss and no partial commit;
500 of 500 random bit flips in SSTables and the MANIFEST were detected. CI runs 150 iterations.
Details: [benchmarks/crash/results.md](benchmarks/crash/results.md).

## Testing

- Unit tests next to each operator (join types, NULL semantics, top-k across batches).
- `tests/execution.rs`: end-to-end SQL tests with expected tables.
- Unit tests for every optimizer rule, comparing the plan before and after the rule.
- `tests/sqlite_oracle.rs`: differential tests — the same queries (joins, aggregates, subqueries)
  run on QueryForge and on SQLite (via `rusqlite`) over `data/sample`, and the results are
  compared row by row. Queries without subqueries also run with the optimizer disabled, to
  check that optimization never changes results.

## Build & run

```bash
cargo build
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# run a query against data/sample (the default data directory)
cargo run -q -p queryforge-cli -- "SELECT o_orderkey, o_totalprice FROM orders WHERE o_totalprice > 250000 LIMIT 5"

# show logical, optimized and physical plans (EXPLAIN VERBOSE shows the plan after every rule)
cargo run -q -p queryforge-cli -- "EXPLAIN SELECT o_orderkey FROM orders WHERE o_totalprice > 250000"
cargo run -q -p queryforge-cli -- "EXPLAIN VERBOSE SELECT c_name FROM customer WHERE c_custkey IN (SELECT o_custkey FROM orders)"
```
