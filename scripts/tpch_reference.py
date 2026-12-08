#!/usr/bin/env python3
"""Reference answers for the TPC-H queries, computed with DuckDB.

usage:
  scripts/tpch_reference.py answers <data_dir> <out_dir>   run benchmarks/tpch/queries/*.sql on
                                                          <data_dir>/*.parquet, write qNN.csv
  scripts/tpch_reference.py generate <sf> <data_dir>      generate TPC-H data with DuckDB's
                                                          dbgen and write one Parquet file per table
"""

import csv
import datetime
import decimal
import pathlib
import sys

import duckdb

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUERIES = ROOT / "benchmarks" / "tpch" / "queries"
TABLES = ["customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier"]


def connect(data_dir):
    con = duckdb.connect()
    for t in TABLES:
        path = pathlib.Path(data_dir) / f"{t}.parquet"
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{path}')")
    return con


def fmt(v):
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (decimal.Decimal, int)):
        return str(v)
    if isinstance(v, datetime.date):
        return v.isoformat()
    return str(v)


def answers(data_dir, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = connect(data_dir)
    for q in sorted(QUERIES.glob("q*.sql")):
        cur = con.execute(q.read_text())
        names = [d[0] for d in cur.description]
        rows = cur.fetchall()
        with open(out / f"{q.stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(names)
            for r in rows:
                w.writerow([fmt(v) for v in r])
        print(f"{q.stem}: {len(rows)} rows")


def generate(sf, data_dir):
    out = pathlib.Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL tpch")
    con.execute("LOAD tpch")
    con.execute(f"CALL dbgen(sf={sf})")
    for t in TABLES:
        con.execute(f"COPY {t} TO '{out / (t + '.parquet')}' (FORMAT parquet)")
    print(f"wrote SF{sf} to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("answers", "generate"):
        print(__doc__)
        sys.exit(2)
    if sys.argv[1] == "answers":
        answers(sys.argv[2], sys.argv[3])
    else:
        generate(sys.argv[2], sys.argv[3])
