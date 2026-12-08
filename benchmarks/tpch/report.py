#!/usr/bin/env python3
"""Build the TPC-H results table from measured data.

usage: report.py <criterion_dir> <pandas_duckdb.json> [out.md]

<criterion_dir> is target/criterion/tpch (written by `cargo bench --bench tpch`); the JSON
comes from bench_pandas.py. All numbers are medians in milliseconds.
"""

import json
import pathlib
import sys


def criterion_medians(path):
    out = {}
    for d in sorted(pathlib.Path(path).glob("q*")):
        est = json.loads((d / "new" / "estimates.json").read_text())
        out[int(d.name[1:])] = est["median"]["point_estimate"] / 1e6
    return out


def main():
    qf = criterion_medians(sys.argv[1])
    other = json.loads(pathlib.Path(sys.argv[2]).read_text())
    pandas = {int(k): v for k, v in other["pandas"].items()}
    d1 = {int(k): v for k, v in other["duckdb_1t"].items()}
    d4 = {int(k): v for k, v in other["duckdb_4t"].items()}
    lines = [
        "| Query | QueryForge (1 thread) | pandas | QF speedup vs pandas | DuckDB (1 thread) | DuckDB (4 threads) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for q in range(1, 23):
        lines.append(
            f"| Q{q:02} | {qf[q]:.1f} | {pandas[q]:.1f} | {pandas[q] / qf[q]:.2f}x | {d1[q]:.1f} | {d4[q]:.1f} |"
        )
    tq, tp, t1, t4 = (sum(x.values()) for x in (qf, pandas, d1, d4))
    lines.append(f"| **Total** | **{tq:.0f}** | **{tp:.0f}** | **{tp / tq:.2f}x** | **{t1:.0f}** | **{t4:.0f}** |")
    faster = sum(1 for q in range(1, 23) if qf[q] < pandas[q])
    lines.append("")
    lines.append(
        f"QueryForge is faster than pandas on {faster} of 22 queries; "
        f"total {tq:.0f} ms vs {tp:.0f} ms ({tp / tq:.2f}x). "
        f"DuckDB is {tq / t1:.1f}x faster than QueryForge single-threaded and {tq / t4:.1f}x with 4 threads."
    )
    text = "\n".join(lines) + "\n"
    if len(sys.argv) > 3:
        pathlib.Path(sys.argv[3]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
