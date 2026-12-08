# TPC-H SF1 results

Measured on a 4 vCPU Intel Xeon @ 2.30 GHz VM, Linux, rustc 1.97 (release build), pandas 3.0.5,
DuckDB 2.0.1. Data: TPC-H SF1 (6.0M lineitem rows) generated with tpchgen-cli and stored as Parquet.
All engines read the tables into memory before timing. Times are medians in milliseconds:
QueryForge from criterion (`cargo bench --bench tpch`, 10 samples), pandas and DuckDB from
`bench_pandas.py` (5 runs after one warm-up). QueryForge executes each query on a single thread.

Every QueryForge and pandas result was checked against DuckDB's answer for the same data
(`crates/core/tests/tpch.rs`, `bench_pandas.py`).

| Query | QueryForge (1 thread) | pandas | QF speedup vs pandas | DuckDB (1 thread) | DuckDB (4 threads) |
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

QueryForge is faster than pandas on 18 of 22 queries; total 5026 ms vs 10668 ms (2.12x). DuckDB is 2.7x faster than QueryForge single-threaded and 6.9x with 4 threads.

Reproduce:

```
tpchgen-cli parquet -s 1 --output-dir=data/tpch/sf1
python scripts/tpch_reference.py answers data/tpch/sf1 data/tpch/answers-sf1
QF_TPCH_DATA=$PWD/data/tpch/sf1 QF_TPCH_ANSWERS=$PWD/data/tpch/answers-sf1 cargo test --release --test tpch
QF_TPCH_DATA=$PWD/data/tpch/sf1 cargo bench --bench tpch
python benchmarks/tpch/bench_pandas.py data/tpch/sf1 data/tpch/answers-sf1 --json results.json
python benchmarks/tpch/report.py target/criterion/tpch results.json
```
