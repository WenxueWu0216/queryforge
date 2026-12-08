# Results

Measured results for each stage. Hardware for all numbers: 4 vCPU Intel Xeon @ 2.30 GHz VM.

### Stage 6 — TPC-H and EXPLAIN ANALYZE
- Tests: 106 passing, 0 failing (1 ignored timing test); 91 before this stage. CI runs all 22 TPC-H queries at SF0.01 against DuckDB answers.
- Key numbers: all 22 TPC-H queries run and match DuckDB at SF1 (6.0M lineitem rows) and SF0.01. Total of the 22 SF1 medians: QueryForge 5,026 ms single-threaded (fastest Q14 31.7 ms, slowest Q18 983 ms). Q19 went from 9,025 ms to 2.1 ms at SF0.01 after factoring common join conjuncts out of OR predicates.
- Comparison: pandas 10,668 ms total, so QueryForge is 2.12x faster overall and faster on 18 of 22 queries (slower on Q11, Q17, Q18, Q22). DuckDB is 1,836 ms single-threaded (2.7x faster than QueryForge) and 725 ms with 4 threads (6.9x faster). Full table: benchmarks/tpch/results-sf1.md.
- Differences from the goal: none for features (DATE/INTERVAL, LIKE/SUBSTRING, CASE, CTEs, DECIMAL, EXPLAIN ANALYZE with estimated vs actual rows are all in). QueryForge is single-threaded and does not beat DuckDB on any query; it loses to pandas on 4 of 22 (Q17 4.1x slower, Q18 2.2x, Q22 6.2x, Q11 1.5x).
- Resume bullet draft: Ran all 22 TPC-H queries at SF1 with results verified against DuckDB, executing them 2.1x faster than pandas in total (5.0 s vs 10.7 s, faster on 18 of 22) on a single thread, and added EXPLAIN ANALYZE with per-operator time and estimated vs actual row counts.
