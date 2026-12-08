# Profiling: scans of stored tables

Hardware: 4 vCPU Intel Xeon @ 2.30 GHz VM. Data: TPC-H SF0.1 loaded into a stored database
(866,602 rows) with `storage_bench`.

## Method

```
cargo build --release --example query_times
perf record -F 999 -g --call-graph dwarf,16384 -- ./target/release/examples/query_times <db> 10 6
perf script --no-inline | inferno-collapse-perf > q6.folded
inferno-flamegraph q6.folded > q6.svg
```

TPC-H Q6 (a filter and a sum over `lineitem`) spends almost all of its time in the scan, so
it shows the storage read path clearly. Flame graphs: [before](q6-stored-before.svg),
[after](q6-stored-after.svg).

## What the profile showed

Share of Q6 CPU samples (inclusive), before:

| Where | Share |
|---|---:|
| storage iterators (overlay, visibility, merge, table) | 71% |
| reading SSTable blocks (`TableIter` / `read_block`) | 40% |
| kernel copy from the page cache (`_copy_to_iter`, one `pread` per 4 KB block) | 11% |
| `BinaryHeap` push/pop in the k-way merge | 7% |
| malloc/free | 19% |
| decoding rows into Arrow builders (`RowDecoder::push`) | 17% |

## Fixes

1. **K-way merge**: the merge iterator popped the smallest entry and pushed the next entry of
   the same source for every row (two O(log n) heap operations and an allocation for the
   copied "last key"). It now replaces the heap top in place (`PeekMut`), which costs one
   comparison while the same source keeps producing the smallest keys, as it does in a scan,
   and reuses key buffers in the merge and visibility iterators.
2. **SSTable reads**: blocks were read with one `pread` into a fresh zeroed buffer per 4 KB
   block, and the checksum error message was formatted for every block, even valid ones.
   Table files are immutable, so they are now memory-mapped (`memmap2`): a block is a slice
   of the map, still CRC-checked on every read.

After: `BinaryHeap` 7% -> 0.1%, kernel copy 11% -> 0%, and Q6 needed 31% fewer CPU samples
for the same 10 runs (1,840 -> 1,268 at 999 Hz).

## Before / after

Median of 3 interleaved runs (each run is itself the median of 5 executions per query);
"before" is `main` before these changes, built and run on the same machine at the same time.

| Query | before (ms) | after (ms) | change |
|---|---:|---:|---:|
| Q01 | 247.6 | 183.1 | -26% |
| Q02 | 45.4 | 41.4 | -9% |
| Q03 | 196.4 | 139.0 | -29% |
| Q04 | 218.8 | 136.5 | -38% |
| Q05 | 202.5 | 153.2 | -24% |
| Q06 | 214.5 | 117.4 | -45% |
| Q07 | 303.6 | 185.5 | -39% |
| Q08 | 274.0 | 150.7 | -45% |
| Q09 | 235.7 | 220.0 | -7% |
| Q10 | 200.1 | 163.7 | -18% |
| Q11 | 39.2 | 34.6 | -12% |
| Q12 | 202.6 | 156.3 | -23% |
| Q13 | 60.1 | 50.9 | -15% |
| Q14 | 173.7 | 122.0 | -30% |
| Q15 | 306.8 | 242.1 | -21% |
| Q16 | 27.6 | 21.0 | -24% |
| Q17 | 338.6 | 264.4 | -22% |
| Q18 | 429.9 | 343.3 | -20% |
| Q19 | 196.2 | 155.2 | -21% |
| Q20 | 183.8 | 130.1 | -29% |
| Q21 | 507.7 | 367.4 | -28% |
| Q22 | 55.8 | 44.5 | -20% |
| Total | 4661 | 3422 | -27% |

Remaining hot spots (after): per-row heap allocation of keys and values in block decoding
(~20% malloc/free), row decoding into Arrow builders (~20%), and CRC32 of each block (~12%,
which now also absorbs the page faults of the memory map). Stored-table scans remain slower
than Parquet, whose column layout avoids per-row decoding.
