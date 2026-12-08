# Storage engine results (TPC-H SF0.1)

Measured with `cargo run --release --example storage_bench -- data/tpch/sf0.1` on a 4 vCPU
Intel Xeon @ 2.30 GHz VM with 15 GB RAM (Linux, ext4 on a virtio disk). fsync on this VM
returns in about 0.1 ms, much faster than on typical consumer SSDs, so the fsync=true commit
rate below is optimistic for real hardware. Default options: 8 MB memtable, 4 KB blocks, 10 bloom bits per
key, WAL fsync on every commit, background compaction.

## Bulk load (`CREATE TABLE ... AS SELECT` from Parquet)

rows=866602 time=1618ms rate=535661 rows/s
flushes=2 compactions=0 trivial_moves=0 flush_mb=163.2 compaction_written_mb=0.0 files_per_level=[2, 0, 0, 0, 0, 0, 0]
on_disk_mb=183.7
reopen_ms=7.6

## TPC-H, median of 3 runs (ms)

| Query | stored (LSM) | Parquet files | in-memory Arrow |
|---|---:|---:|---:|
| Q01 | 296.1 | 111.5 | 49.1 |
| Q02 | 41.2 | 8.7 | 5.3 |
| Q03 | 187.4 | 20.8 | 8.2 |
| Q04 | 170.6 | 13.6 | 5.6 |
| Q05 | 188.6 | 30.4 | 17.7 |
| Q06 | 140.6 | 13.2 | 4.6 |
| Q07 | 216.7 | 57.4 | 26.0 |
| Q08 | 187.5 | 22.8 | 7.3 |
| Q09 | 214.3 | 37.8 | 19.8 |
| Q10 | 193.2 | 30.3 | 13.6 |
| Q11 | 36.3 | 12.0 | 8.0 |
| Q12 | 202.7 | 25.3 | 11.9 |
| Q13 | 58.4 | 26.1 | 16.9 |
| Q14 | 152.7 | 15.6 | 3.5 |
| Q15 | 288.0 | 22.5 | 4.0 |
| Q16 | 23.9 | 5.2 | 4.1 |
| Q17 | 313.0 | 29.8 | 16.0 |
| Q18 | 379.1 | 74.9 | 57.8 |
| Q19 | 191.2 | 43.6 | 14.9 |
| Q20 | 175.3 | 20.7 | 12.2 |
| Q21 | 523.6 | 40.6 | 22.2 |
| Q22 | 53.0 | 18.0 | 16.2 |
| Total | 4234 | 681 | 345 |

## single-row commits

fsync=true commits=5000 rate=7743/s p50=0.116ms p99=0.352ms
fsync=false commits=5000 rate=123083/s p50=0.008ms p99=0.026ms

## WAL recovery

rows_committed=1000000 rows_after_recovery=1000000 wal_records=1201 wal_mb=51.4 recovery_ms=567 (91 MB/s)


Notes:
- Each `CREATE TABLE AS` is one atomic write batch, so a whole table goes through one WAL
  record and one memtable before it is flushed (2 flushes, no compactions during the load).
- Scanning stored tables is 6.2x slower than scanning the Parquet files in total: rows are
  stored row-wise and every version goes through the merge iterator and the row decoder.
- `wal_records` is higher than the 1000 INSERT statements because row-id reservations are
  separate small commits.

## After the Stage 10 scan fixes

Same benchmark, run again after the merge-iterator and memory-mapped SSTable changes
(`benchmarks/profiling/results.md`). The VM was slower overall in this run than in the one
above (in-memory Arrow total 517 ms vs 345 ms), so compare ratios, not absolute times:
stored tables went from 6.2x to 5.0x the Parquet time. The interleaved before/after run in
the profiling results (stored total 4,661 -> 3,422 ms, -27%) is the controlled comparison.

```
== bulk load (data/tpch/sf0.1) ==
rows=866602 time=2123ms rate=408248 rows/s
flushes=2 compactions=0 trivial_moves=0 flush_mb=163.2 compaction_written_mb=0.0 files_per_level=[2, 0, 0, 0, 0, 0, 0]
on_disk_mb=183.7
reopen_ms=7.8

== TPC-H, median of 3 runs (ms) ==
| Query | stored (LSM) | Parquet files | in-memory Arrow |
|---|---:|---:|---:|
| Q01 | 184.9 | 69.1 | 52.1 |
| Q02 | 35.8 | 13.6 | 5.7 |
| Q03 | 165.3 | 26.0 | 14.3 |
| Q04 | 149.0 | 19.8 | 9.8 |
| Q05 | 189.0 | 30.8 | 20.2 |
| Q06 | 152.3 | 14.7 | 6.7 |
| Q07 | 233.8 | 60.8 | 40.5 |
| Q08 | 210.1 | 33.3 | 12.4 |
| Q09 | 199.1 | 47.4 | 31.2 |
| Q10 | 217.6 | 43.9 | 22.2 |
| Q11 | 29.9 | 10.3 | 6.2 |
| Q12 | 162.4 | 26.2 | 13.6 |
| Q13 | 70.9 | 35.5 | 24.7 |
| Q14 | 162.5 | 19.7 | 4.0 |
| Q15 | 308.2 | 30.2 | 6.9 |
| Q16 | 28.8 | 7.1 | 6.2 |
| Q17 | 292.1 | 44.8 | 35.0 |
| Q18 | 447.7 | 148.2 | 121.0 |
| Q19 | 184.2 | 48.2 | 20.6 |
| Q20 | 152.0 | 27.8 | 15.0 |
| Q21 | 501.8 | 42.1 | 25.3 |
| Q22 | 45.0 | 26.1 | 23.3 |
| Total | 4122 | 825 | 517 |

== single-row commits ==
fsync=true commits=5000 rate=9597/s p50=0.099ms p99=0.178ms
fsync=false commits=5000 rate=94514/s p50=0.010ms p99=0.036ms

== WAL recovery ==
rows_committed=1000000 rows_after_recovery=1000000 wal_records=1201 wal_mb=51.4 recovery_ms=688 (75 MB/s)
```
