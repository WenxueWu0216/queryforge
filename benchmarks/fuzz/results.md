# Differential fuzzing against SQLite

Harness: `crates/core/tests/fuzz_sqlite.rs`. It creates three small tables with NULLs in both
QueryForge (stored tables, so the LSM engine and the DML path are exercised) and an in-memory
SQLite database, then generates random, well-typed SQL and compares results:

- expressions: `+ - * / %`, unary minus, comparisons, AND/OR/NOT, IS [NOT] NULL, BETWEEN,
  IN lists (with NULLs), LIKE (with and without ESCAPE), CASE, COALESCE, NULLIF, ABS, ROUND,
  UPPER, LOWER, LENGTH, SUBSTRING, TRIM, `||`;
- queries: inner/left/cross joins, WHERE, GROUP BY with COUNT/COUNT(DISTINCT)/SUM/AVG/MIN/MAX,
  HAVING, DISTINCT, ORDER BY ... NULLS FIRST/LAST with LIMIT/OFFSET (row order compared),
  CTEs, and EXISTS / NOT EXISTS / IN / NOT IN / scalar subqueries, correlated or not;
- about 1 in 20 steps is a random INSERT, UPDATE or DELETE on both databases, after which the
  whole table is compared.

Results are compared as multisets (or in order, when the ORDER BY covers every output column),
numbers with a relative tolerance of 1e-9. A panic, an error SQLite does not raise, or a
different result is a mismatch; a `Not implemented` error is counted and skipped.

## Runs

Hardware: 4 vCPU Intel Xeon @ 2.30 GHz VM.

| Run | Queries | DML statements | Compared with SQLite | Skipped (not implemented) | Mismatches | Time |
|---|---:|---:|---:|---:|---:|---:|
| CI (`cargo test --test fuzz_sqlite`, seed 42) | 3,000 | 137 | 2,648 | 352 queries | 0 | 1.6 s |
| local, seed 20261208 | 500,000 | 22,356 | 437,451 | 62,549 queries | 0 | 241 s |

```
QF_FUZZ_SEED=20261208 QF_FUZZ_KEEP_GOING=1 QF_FUZZ_QUERIES=500000 \
  cargo test --release -p queryforge-core --test fuzz_sqlite -- --nocapture
```

Skipped forms (500k run): EXISTS/IN subquery under OR or NOT (18,246), non-equality
correlation in a scalar subquery (12,554), uncorrelated EXISTS (12,239), semi/anti join
without an equality condition (8,874), COUNT in a correlated scalar subquery (8,450),
correlated NOT IN over nullable columns (4,725).

## Bugs found and fixed

The first 3,000-query run reported 110 mismatches. Each distinct cause was fixed and has a
regression test in `crates/core/tests/fuzz_regressions.rs` (each of those tests fails on the
code before the fix):

| # | Bug | Fix |
|---|---|---|
| 1 | Integer `/` returned DOUBLE (`7 / 2` = 3.5); SQLite and PostgreSQL truncate (3) | integer division truncates toward zero |
| 2 | `s LIKE 'a%' = TRUE` failed with a type error: the parser binds `=` tighter than LIKE (also inside `ESCAPE`) | re-associate to `(s LIKE 'a%') = TRUE` |
| 3 | `LIKE ... ESCAPE 'c'` was not supported | ESCAPE rewritten to the kernel's escapes |
| 4 | -0.0 and 0.0 were different values: `-0.0 = 0.0` was false and `-0.0 < 0.0` true (Arrow compares floats by total order); DISTINCT, GROUP BY and COUNT(DISTINCT) kept both; ORDER BY split ties; hash joins missed matches | normalize -0.0 in comparisons and in sort, group and join keys |
| 5 | `ROUND(x, d)` on DOUBLE rounded `x * 10^d`, so `ROUND(3.65, 1)` = 3.7, but 3.65 is stored as 3.6499999...; SQLite gives 3.6 | near ties, round on the exact decimal expansion |
| 6 | UPDATE/DELETE printed the user's expressions back to SQL and parsed them again; `- -2` printed as `--2`, a comment, so the statement failed | build the internal SELECT from the parsed AST |
| 7 | `UPDATE t SET a = id % 50, b = id % 50` failed with "duplicate column" | alias each new value in the internal SELECT |

One harness bug was also fixed (its sort key ordered -0.0 and 0.0 differently).

## Differences kept on purpose

- LIKE uses backslash as the default escape character (as PostgreSQL does); SQLite has no
  default escape. The fuzzer always writes ESCAPE explicitly.
- Division by zero is an error (as in PostgreSQL); SQLite returns NULL. The fuzzer only
  divides by non-zero constants.
- The subquery forms listed above are reported as `Not implemented` rather than run.
