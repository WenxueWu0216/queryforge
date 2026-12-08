#!/usr/bin/env python3
"""TPC-H in pandas, and the same queries in DuckDB, timed the same way.

usage: bench_pandas.py <data_dir> <answers_dir> [--runs N] [--duckdb-threads 1,4] [--json out.json]

Tables are loaded into memory before timing (DECIMAL columns become float64, the usual
choice for pandas). Each query runs once to warm up, then N times; the median is reported.
Every pandas result is checked against DuckDB's answer (row count and all numeric values
within 1e-6 relative) so the timings are for correct implementations.
"""

import argparse
import csv
import json
import pathlib
import statistics
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parent
TABLES = ["customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier"]
D = pd.Timestamp


def load(data_dir):
    out = {}
    for t in TABLES:
        table = pq.read_table(pathlib.Path(data_dir) / f"{t}.parquet")
        fields = []
        for f in table.schema:
            if pa.types.is_decimal(f.type):
                fields.append(pa.field(f.name, pa.float64()))
            elif pa.types.is_string_view(f.type) or pa.types.is_large_string(f.type):
                fields.append(pa.field(f.name, pa.string()))
            else:
                fields.append(f)
        out[t] = table.cast(pa.schema(fields)).to_pandas(date_as_object=False)
    return out


def q1(t):
    li = t["lineitem"]
    df = li[li.l_shipdate <= D("1998-09-02")]
    disc_price = df.l_extendedprice * (1 - df.l_discount)
    df = df.assign(disc_price=disc_price, charge=disc_price * (1 + df.l_tax))
    g = df.groupby(["l_returnflag", "l_linestatus"], as_index=False).agg(
        sum_qty=("l_quantity", "sum"),
        sum_base_price=("l_extendedprice", "sum"),
        sum_disc_price=("disc_price", "sum"),
        sum_charge=("charge", "sum"),
        avg_qty=("l_quantity", "mean"),
        avg_price=("l_extendedprice", "mean"),
        avg_disc=("l_discount", "mean"),
        count_order=("l_quantity", "size"),
    )
    return g.sort_values(["l_returnflag", "l_linestatus"])


def q2(t):
    r = t["region"][t["region"].r_name == "EUROPE"]
    n = t["nation"].merge(r, left_on="n_regionkey", right_on="r_regionkey")
    s = t["supplier"].merge(n, left_on="s_nationkey", right_on="n_nationkey")
    ps = t["partsupp"].merge(s, left_on="ps_suppkey", right_on="s_suppkey")
    p = t["part"]
    p = p[(p.p_size == 15) & p.p_type.str.endswith("BRASS")]
    j = p.merge(ps, left_on="p_partkey", right_on="ps_partkey")
    min_cost = j.groupby("p_partkey").ps_supplycost.transform("min")
    j = j[j.ps_supplycost == min_cost]
    j = j.sort_values(
        ["s_acctbal", "n_name", "s_name", "p_partkey"], ascending=[False, True, True, True]
    )
    cols = ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment"]
    return j.head(100)[cols]


def q3(t):
    c = t["customer"][t["customer"].c_mktsegment == "BUILDING"]
    o = t["orders"][t["orders"].o_orderdate < D("1995-03-15")]
    li = t["lineitem"][t["lineitem"].l_shipdate > D("1995-03-15")]
    j = c.merge(o, left_on="c_custkey", right_on="o_custkey").merge(
        li, left_on="o_orderkey", right_on="l_orderkey"
    )
    j = j.assign(revenue=j.l_extendedprice * (1 - j.l_discount))
    g = j.groupby(["l_orderkey", "o_orderdate", "o_shippriority"], as_index=False).revenue.sum()
    g = g.sort_values(["revenue", "o_orderdate"], ascending=[False, True]).head(10)
    return g[["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]]


def q4(t):
    o = t["orders"]
    o = o[(o.o_orderdate >= D("1993-07-01")) & (o.o_orderdate < D("1993-10-01"))]
    li = t["lineitem"]
    late = li[li.l_commitdate < li.l_receiptdate].l_orderkey.unique()
    o = o[o.o_orderkey.isin(late)]
    g = o.groupby("o_orderpriority", as_index=False).size()
    return g.rename(columns={"size": "order_count"}).sort_values("o_orderpriority")


def q5(t):
    r = t["region"][t["region"].r_name == "ASIA"]
    n = t["nation"].merge(r, left_on="n_regionkey", right_on="r_regionkey")
    c = t["customer"].merge(n, left_on="c_nationkey", right_on="n_nationkey")
    o = t["orders"]
    o = o[(o.o_orderdate >= D("1994-01-01")) & (o.o_orderdate < D("1995-01-01"))]
    j = c.merge(o, left_on="c_custkey", right_on="o_custkey").merge(
        t["lineitem"], left_on="o_orderkey", right_on="l_orderkey"
    )
    j = j.merge(
        t["supplier"], left_on=["l_suppkey", "c_nationkey"], right_on=["s_suppkey", "s_nationkey"]
    )
    j = j.assign(revenue=j.l_extendedprice * (1 - j.l_discount))
    g = j.groupby("n_name", as_index=False).revenue.sum()
    return g.sort_values("revenue", ascending=False)


def q6(t):
    li = t["lineitem"]
    f = li[
        (li.l_shipdate >= D("1994-01-01"))
        & (li.l_shipdate < D("1995-01-01"))
        & (li.l_discount >= 0.05)
        & (li.l_discount <= 0.07)
        & (li.l_quantity < 24)
    ]
    return pd.DataFrame({"revenue": [(f.l_extendedprice * f.l_discount).sum()]})


def q7(t):
    n = t["nation"][["n_nationkey", "n_name"]]
    pair = ["FRANCE", "GERMANY"]
    s = t["supplier"].merge(n, left_on="s_nationkey", right_on="n_nationkey")
    s = s[s.n_name.isin(pair)].rename(columns={"n_name": "supp_nation"})
    c = t["customer"].merge(n, left_on="c_nationkey", right_on="n_nationkey")
    c = c[c.n_name.isin(pair)].rename(columns={"n_name": "cust_nation"})
    li = t["lineitem"]
    li = li[(li.l_shipdate >= D("1995-01-01")) & (li.l_shipdate <= D("1996-12-31"))]
    j = (
        li.merge(s[["s_suppkey", "supp_nation"]], left_on="l_suppkey", right_on="s_suppkey")
        .merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(c[["c_custkey", "cust_nation"]], left_on="o_custkey", right_on="c_custkey")
    )
    j = j[j.supp_nation != j.cust_nation]
    j = j.assign(l_year=j.l_shipdate.dt.year, volume=j.l_extendedprice * (1 - j.l_discount))
    g = j.groupby(["supp_nation", "cust_nation", "l_year"], as_index=False).volume.sum()
    return g.rename(columns={"volume": "revenue"}).sort_values(["supp_nation", "cust_nation", "l_year"])


def q8(t):
    r = t["region"][t["region"].r_name == "AMERICA"]
    n1 = t["nation"].merge(r, left_on="n_regionkey", right_on="r_regionkey")[["n_nationkey"]]
    c = t["customer"].merge(n1, left_on="c_nationkey", right_on="n_nationkey")[["c_custkey"]]
    o = t["orders"]
    o = o[(o.o_orderdate >= D("1995-01-01")) & (o.o_orderdate <= D("1996-12-31"))]
    o = o.merge(c, left_on="o_custkey", right_on="c_custkey")
    p = t["part"][t["part"].p_type == "ECONOMY ANODIZED STEEL"][["p_partkey"]]
    j = (
        t["lineitem"]
        .merge(p, left_on="l_partkey", right_on="p_partkey")
        .merge(o, left_on="l_orderkey", right_on="o_orderkey")
        .merge(t["supplier"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(t["nation"][["n_nationkey", "n_name"]], left_on="s_nationkey", right_on="n_nationkey")
    )
    volume = j.l_extendedprice * (1 - j.l_discount)
    j = j.assign(o_year=j.o_orderdate.dt.year, volume=volume, brazil=volume.where(j.n_name == "BRAZIL", 0.0))
    g = j.groupby("o_year", as_index=False)[["brazil", "volume"]].sum()
    g["mkt_share"] = g.brazil / g.volume
    return g[["o_year", "mkt_share"]].sort_values("o_year")


def q9(t):
    p = t["part"][t["part"].p_name.str.contains("green", regex=False)][["p_partkey"]]
    j = (
        t["lineitem"]
        .merge(p, left_on="l_partkey", right_on="p_partkey")
        .merge(t["supplier"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(t["partsupp"], left_on=["l_suppkey", "l_partkey"], right_on=["ps_suppkey", "ps_partkey"])
        .merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(t["nation"], left_on="s_nationkey", right_on="n_nationkey")
    )
    j = j.assign(
        nation=j.n_name,
        o_year=j.o_orderdate.dt.year,
        amount=j.l_extendedprice * (1 - j.l_discount) - j.ps_supplycost * j.l_quantity,
    )
    g = j.groupby(["nation", "o_year"], as_index=False).amount.sum()
    return g.rename(columns={"amount": "sum_profit"}).sort_values(["nation", "o_year"], ascending=[True, False])


def q10(t):
    o = t["orders"]
    o = o[(o.o_orderdate >= D("1993-10-01")) & (o.o_orderdate < D("1994-01-01"))]
    li = t["lineitem"][t["lineitem"].l_returnflag == "R"]
    j = (
        t["customer"]
        .merge(o, left_on="c_custkey", right_on="o_custkey")
        .merge(li, left_on="o_orderkey", right_on="l_orderkey")
        .merge(t["nation"], left_on="c_nationkey", right_on="n_nationkey")
    )
    j = j.assign(revenue=j.l_extendedprice * (1 - j.l_discount))
    keys = ["c_custkey", "c_name", "c_acctbal", "c_phone", "n_name", "c_address", "c_comment"]
    g = j.groupby(keys, as_index=False).revenue.sum()
    g = g.sort_values("revenue", ascending=False).head(20)
    return g[["c_custkey", "c_name", "revenue", "c_acctbal", "n_name", "c_address", "c_phone", "c_comment"]]


def q11(t):
    n = t["nation"][t["nation"].n_name == "GERMANY"]
    s = t["supplier"].merge(n, left_on="s_nationkey", right_on="n_nationkey")
    j = t["partsupp"].merge(s, left_on="ps_suppkey", right_on="s_suppkey")
    j = j.assign(value=j.ps_supplycost * j.ps_availqty)
    threshold = j.value.sum() * 0.0001
    g = j.groupby("ps_partkey", as_index=False).value.sum()
    return g[g.value > threshold].sort_values("value", ascending=False)


def q12(t):
    li = t["lineitem"]
    li = li[
        li.l_shipmode.isin(["MAIL", "SHIP"])
        & (li.l_commitdate < li.l_receiptdate)
        & (li.l_shipdate < li.l_commitdate)
        & (li.l_receiptdate >= D("1994-01-01"))
        & (li.l_receiptdate < D("1995-01-01"))
    ]
    j = li.merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
    high = j.o_orderpriority.isin(["1-URGENT", "2-HIGH"])
    j = j.assign(high_line_count=high.astype(int), low_line_count=(~high).astype(int))
    g = j.groupby("l_shipmode", as_index=False)[["high_line_count", "low_line_count"]].sum()
    return g.sort_values("l_shipmode")


def q13(t):
    o = t["orders"]
    o = o[~o.o_comment.str.contains("special.*requests", regex=True)]
    j = t["customer"][["c_custkey"]].merge(
        o[["o_orderkey", "o_custkey"]], left_on="c_custkey", right_on="o_custkey", how="left"
    )
    counts = j.groupby("c_custkey").o_orderkey.count().reset_index(name="c_count")
    g = counts.groupby("c_count", as_index=False).size().rename(columns={"size": "custdist"})
    return g.sort_values(["custdist", "c_count"], ascending=False)


def q14(t):
    li = t["lineitem"]
    li = li[(li.l_shipdate >= D("1995-09-01")) & (li.l_shipdate < D("1995-10-01"))]
    j = li.merge(t["part"], left_on="l_partkey", right_on="p_partkey")
    revenue = j.l_extendedprice * (1 - j.l_discount)
    promo = revenue.where(j.p_type.str.startswith("PROMO"), 0.0)
    return pd.DataFrame({"promo_revenue": [100.0 * promo.sum() / revenue.sum()]})


def q15(t):
    li = t["lineitem"]
    li = li[(li.l_shipdate >= D("1996-01-01")) & (li.l_shipdate < D("1996-04-01"))]
    li = li.assign(rev=li.l_extendedprice * (1 - li.l_discount))
    rev = li.groupby("l_suppkey", as_index=False).rev.sum()
    rev.columns = ["supplier_no", "total_revenue"]
    best = rev[rev.total_revenue == rev.total_revenue.max()]
    j = t["supplier"].merge(best, left_on="s_suppkey", right_on="supplier_no")
    return j[["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]].sort_values("s_suppkey")


def q16(t):
    p = t["part"]
    p = p[
        (p.p_brand != "Brand#45")
        & ~p.p_type.str.startswith("MEDIUM POLISHED")
        & p.p_size.isin([49, 14, 23, 45, 19, 3, 36, 9])
    ]
    s = t["supplier"]
    bad = s[s.s_comment.str.contains("Customer.*Complaints", regex=True)].s_suppkey
    ps = t["partsupp"][~t["partsupp"].ps_suppkey.isin(bad)]
    j = ps.merge(p, left_on="ps_partkey", right_on="p_partkey")
    g = j.groupby(["p_brand", "p_type", "p_size"], as_index=False).ps_suppkey.nunique()
    g = g.rename(columns={"ps_suppkey": "supplier_cnt"})
    return g.sort_values(
        ["supplier_cnt", "p_brand", "p_type", "p_size"], ascending=[False, True, True, True]
    )


def q17(t):
    p = t["part"]
    p = p[(p.p_brand == "Brand#23") & (p.p_container == "MED BOX")][["p_partkey"]]
    j = t["lineitem"].merge(p, left_on="l_partkey", right_on="p_partkey")
    limit = 0.2 * j.groupby("l_partkey").l_quantity.transform("mean")
    small = j[j.l_quantity < limit]
    return pd.DataFrame({"avg_yearly": [small.l_extendedprice.sum() / 7.0]})


def q18(t):
    li = t["lineitem"]
    qty = li.groupby("l_orderkey").l_quantity.sum()
    big = qty[qty > 300].index
    o = t["orders"][t["orders"].o_orderkey.isin(big)]
    j = o.merge(t["customer"], left_on="o_custkey", right_on="c_custkey").merge(
        li, left_on="o_orderkey", right_on="l_orderkey"
    )
    keys = ["c_name", "c_custkey", "o_orderkey", "o_orderdate", "o_totalprice"]
    g = j.groupby(keys, as_index=False).l_quantity.sum()
    g = g.sort_values(["o_totalprice", "o_orderdate"], ascending=[False, True]).head(100)
    return g.rename(columns={"l_quantity": "sum(l_quantity)"})


def q19(t):
    li = t["lineitem"]
    li = li[li.l_shipmode.isin(["AIR", "AIR REG"]) & (li.l_shipinstruct == "DELIVER IN PERSON")]
    j = li.merge(t["part"], left_on="l_partkey", right_on="p_partkey")

    def branch(brand, containers, qty, size):
        return (
            (j.p_brand == brand)
            & j.p_container.isin(containers)
            & (j.l_quantity >= qty)
            & (j.l_quantity <= qty + 10)
            & (j.p_size >= 1)
            & (j.p_size <= size)
        )

    keep = (
        branch("Brand#12", ["SM CASE", "SM BOX", "SM PACK", "SM PKG"], 1, 5)
        | branch("Brand#23", ["MED BAG", "MED BOX", "MED PKG", "MED PACK"], 10, 10)
        | branch("Brand#34", ["LG CASE", "LG BOX", "LG PACK", "LG PKG"], 20, 15)
    )
    f = j[keep]
    return pd.DataFrame({"revenue": [(f.l_extendedprice * (1 - f.l_discount)).sum()]})


def q20(t):
    parts = t["part"][t["part"].p_name.str.startswith("forest")].p_partkey
    li = t["lineitem"]
    li = li[(li.l_shipdate >= D("1994-01-01")) & (li.l_shipdate < D("1995-01-01"))]
    qty = li.groupby(["l_partkey", "l_suppkey"], as_index=False).l_quantity.sum()
    ps = t["partsupp"][t["partsupp"].ps_partkey.isin(parts)]
    j = ps.merge(qty, left_on=["ps_partkey", "ps_suppkey"], right_on=["l_partkey", "l_suppkey"])
    j = j[j.ps_availqty > 0.5 * j.l_quantity]
    n = t["nation"][t["nation"].n_name == "CANADA"]
    s = t["supplier"][t["supplier"].s_suppkey.isin(j.ps_suppkey)]
    s = s.merge(n, left_on="s_nationkey", right_on="n_nationkey")
    return s[["s_name", "s_address"]].sort_values("s_name")


def q21(t):
    li = t["lineitem"]
    late = li[li.l_receiptdate > li.l_commitdate]
    suppliers_per_order = li.groupby("l_orderkey").l_suppkey.nunique()
    late_suppliers_per_order = late.groupby("l_orderkey").l_suppkey.nunique()
    n = t["nation"][t["nation"].n_name == "SAUDI ARABIA"]
    s = t["supplier"].merge(n, left_on="s_nationkey", right_on="n_nationkey")
    o = t["orders"][t["orders"].o_orderstatus == "F"]
    j = late.merge(s, left_on="l_suppkey", right_on="s_suppkey").merge(
        o, left_on="l_orderkey", right_on="o_orderkey"
    )
    keep = (j.l_orderkey.map(suppliers_per_order) > 1) & (
        j.l_orderkey.map(late_suppliers_per_order) == 1
    )
    g = j[keep].groupby("s_name", as_index=False).size().rename(columns={"size": "numwait"})
    return g.sort_values(["numwait", "s_name"], ascending=[False, True]).head(100)


def q22(t):
    c = t["customer"]
    c = c.assign(cntrycode=c.c_phone.str.slice(0, 2))
    c = c[c.cntrycode.isin(["13", "31", "23", "29", "30", "18", "17"])]
    avg = c[c.c_acctbal > 0.0].c_acctbal.mean()
    c = c[(c.c_acctbal > avg) & ~c.c_custkey.isin(t["orders"].o_custkey)]
    g = c.groupby("cntrycode", as_index=False).agg(
        numcust=("c_acctbal", "size"), totacctbal=("c_acctbal", "sum")
    )
    return g.sort_values("cntrycode")


QUERIES = [q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19, q20, q21, q22]


def read_answer(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[1:]


def check(df, answer, n):
    if len(df) != len(answer):
        raise AssertionError(f"q{n:02}: pandas returned {len(df)} rows, DuckDB {len(answer)}")
    for i, (row, expected) in enumerate(zip(df.itertuples(index=False), answer)):
        for value, exp in zip(row, expected):
            if isinstance(value, (float, np.floating, int, np.integer)):
                e = float(exp)
                if abs(float(value) - e) > 1e-6 * max(1.0, abs(e)):
                    raise AssertionError(f"q{n:02} row {i}: {value} != {exp}")


def median_ms(fn, runs):
    fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("answers_dir")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--duckdb-threads", default="1,4")
    ap.add_argument("--json")
    args = ap.parse_args()

    tables = load(args.data_dir)
    results = {"pandas": {}, "duckdb": {}}
    for n, fn in enumerate(QUERIES, 1):
        df = fn(tables)
        check(df, read_answer(pathlib.Path(args.answers_dir) / f"q{n:02}.csv"), n)
        results["pandas"][n] = median_ms(lambda: fn(tables), args.runs)
        print(f"pandas q{n:02}: {results['pandas'][n]:9.1f} ms (result verified)", flush=True)

    queries = sorted((ROOT / "queries").glob("q*.sql"))
    for threads in [int(x) for x in args.duckdb_threads.split(",")]:
        con = duckdb.connect()
        con.execute(f"SET threads={threads}")
        for t in TABLES:
            path = pathlib.Path(args.data_dir) / f"{t}.parquet"
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{path}')")
        key = f"duckdb_{threads}t"
        results[key] = {}
        for n, q in enumerate(queries, 1):
            sql = q.read_text()
            results[key][n] = median_ms(lambda: con.execute(sql).fetchall(), args.runs)
            print(f"{key} q{n:02}: {results[key][n]:9.1f} ms", flush=True)
    results.pop("duckdb")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
