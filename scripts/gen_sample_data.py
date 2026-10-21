#!/usr/bin/env python3
"""Generate the small deterministic TPC-H-like CSV files in data/sample/.

Usage (from the repo root):  python3 scripts/gen_sample_data.py
"""

import csv
import datetime
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
rng = random.Random(42)

NATIONS = ["ALGERIA", "BRAZIL", "CANADA", "FRANCE", "JAPAN"]
SEGMENTS = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]


def write(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def date(start, days):
    return (start + datetime.timedelta(days=days)).isoformat()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write("nation", ["n_nationkey", "n_name", "n_regionkey"],
          [[i, n, i % 3] for i, n in enumerate(NATIONS)])

    customers = []
    for k in range(1, 21):
        customers.append([k, f"Customer#{k:03d}", rng.randrange(5),
                          round(rng.uniform(-500, 9000), 2), rng.choice(SEGMENTS)])
    write("customer", ["c_custkey", "c_name", "c_nationkey", "c_acctbal", "c_mktsegment"], customers)

    orders = []
    base = datetime.date(1995, 1, 1)
    for k in range(1, 61):
        orders.append([k, rng.randint(1, 16), rng.choice("FOP"),
                       round(rng.uniform(1000, 300000), 2), date(base, rng.randrange(1200)),
                       rng.choice(PRIORITIES)])
    write("orders", ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice",
                     "o_orderdate", "o_orderpriority"], orders)

    lines = []
    for _ in range(200):
        order = rng.randint(1, 55)
        lines.append([order, float(rng.randint(1, 50)), round(rng.uniform(900, 100000), 2),
                      rng.choice([0.0, 0.02, 0.04, 0.05, 0.06, 0.08, 0.1]),
                      rng.choice("ANR"), date(base, rng.randrange(1300))])
    lines.sort(key=lambda r: r[0])
    write("lineitem", ["l_orderkey", "l_quantity", "l_extendedprice", "l_discount",
                       "l_returnflag", "l_shipdate"], lines)


if __name__ == "__main__":
    main()
