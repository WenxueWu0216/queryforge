# Results

Measured results for each stage. Hardware for all numbers: 4 vCPU Intel Xeon @ 2.30 GHz VM.

### Stage 6 — TPC-H and EXPLAIN ANALYZE
- Tests: 106 passing, 0 failing (1 ignored timing test); 91 before this stage. CI runs all 22 TPC-H queries at SF0.01 against DuckDB answers.
- Key numbers: all 22 TPC-H queries run and match DuckDB at SF1 (6.0M lineitem rows) and SF0.01. Total of the 22 SF1 medians: QueryForge 5,026 ms single-threaded (fastest Q14 31.7 ms, slowest Q18 983 ms). Q19 went from 9,025 ms to 2.1 ms at SF0.01 after factoring common join conjuncts out of OR predicates.
- Comparison: pandas 10,668 ms total, so QueryForge is 2.12x faster overall and faster on 18 of 22 queries (slower on Q11, Q17, Q18, Q22). DuckDB is 1,836 ms single-threaded (2.7x faster than QueryForge) and 725 ms with 4 threads (6.9x faster). Full table: benchmarks/tpch/results-sf1.md.
- Differences from the goal: none for features (DATE/INTERVAL, LIKE/SUBSTRING, CASE, CTEs, DECIMAL, EXPLAIN ANALYZE with estimated vs actual rows are all in). QueryForge is single-threaded and does not beat DuckDB on any query; it loses to pandas on 4 of 22 (Q17 4.1x slower, Q18 2.2x, Q22 6.2x, Q11 1.5x).
- Resume bullet draft: Ran all 22 TPC-H queries at SF1 with results verified against DuckDB, executing them 2.1x faster than pandas in total (5.0 s vs 10.7 s, faster on 18 of 22) on a single thread, and added EXPLAIN ANALYZE with per-operator time and estimated vs actual row counts.

### Stage 7 — Storage engine with write-ahead log
- Tests: 130 passing, 0 failing (1 ignored timing test); 106 before this stage. New: 17 storage-engine unit tests (WAL torn tail / mid-file corruption, SSTable checksums, bloom filter, merge/GC, flush + compaction + snapshots, orphan-file cleanup), row codec, SQL DDL/DML, reopen, a child-process crash test, and all 22 TPC-H queries over stored tables checked against DuckDB.
- Key numbers (TPC-H SF0.1, 866,602 rows, fsync on): bulk load 535,661 rows/s (1.62 s, 184 MB on disk); WAL recovery of 1,000,000 committed rows (51.4 MB WAL, 1,201 records) in 567 ms (91 MB/s) with all 1,000,000 rows back; single-row INSERT commits 7,743/s with fsync (p50 0.116 ms, p99 0.352 ms) and 123,083/s without; clean reopen 7.6 ms; crash test: 200 of 200 acknowledged commits present after abort().
- Comparison: the 22 TPC-H queries take 4,234 ms over stored tables vs 681 ms over the same data in Parquet files and 345 ms in memory (stored is 6.2x slower than Parquet).
- Differences from the goal: none for features (memtable, WAL with CRC32 + fsync, SSTables with block index and bloom filters, background leveled compaction, INSERT/UPDATE/DELETE, WAL replay; CSV/Parquet still work). Scans of stored tables are 6.2x slower than Parquet; a statement's writes are one WAL record held in memory until commit, so loading a large table in one statement needs RAM for the whole batch (SF0.1 loads fine; SF1 lineitem was not loaded); fsync on this VM is ~0.1 ms, so the fsync commit rate is optimistic for real disks.
- Resume bullet draft: Built an LSM-tree storage engine in Rust (checksummed, fsynced WAL; SSTables with block index and bloom filters; background leveled compaction) under a SQL engine with INSERT/UPDATE/DELETE, recovering 1M committed rows from a 51 MB WAL in 0.57 s and bulk-loading TPC-H at 536K rows/s.
