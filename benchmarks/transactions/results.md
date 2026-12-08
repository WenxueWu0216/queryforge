# Transaction results

Measured with `cargo run --release --example txn_bench` on a 4 vCPU Intel Xeon @ 2.30 GHz VM
(ext4 on a virtio disk, fsync ~0.1 ms). WAL fsync on every commit.

Transfers: each transaction is `BEGIN; UPDATE acct ... WHERE id = a; UPDATE acct ... WHERE id = b;
COMMIT`, retried by the client on a write-write conflict. Tables have no indexes, so every
UPDATE scans the whole table; throughput is bounded by those scans, not by commits. An auditor
thread runs `SELECT sum(bal)` in its own snapshots during the whole run and checks that the
total never changes (no partial transfer is ever visible).

## transfers (BEGIN; 2 UPDATEs; COMMIT), 5 s each, fsync on

threads=1 accounts=1000 committed=2062 (412/s) aborted=0 (0.0%) audits=6299 all_consistent=true
threads=4 accounts=1000 committed=3483 (696/s) aborted=35 (1.0%) audits=4004 all_consistent=true
threads=4 accounts=10 committed=3105 (620/s) aborted=2654 (46.1%) audits=6421 all_consistent=true

## single-row commit latency, with and without a concurrent snapshot reader

reader=false commits=2000 p50=0.104ms p99=0.196ms max=1.673ms reader_full_scans_of_200k_rows=0
reader=true commits=2000 p50=0.104ms p99=0.223ms max=1.152ms reader_full_scans_of_200k_rows=10
