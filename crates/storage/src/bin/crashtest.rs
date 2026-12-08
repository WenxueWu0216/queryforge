//! Crash and fault-injection test harness for the storage engine.
//!
//! The harness repeatedly starts a worker process on the same database directory. The
//! worker recovers the database, then runs random multi-key transactions and prints a line
//! before each commit (`B`) and after it is acknowledged (`C`). It is killed either at an
//! injected crash point (`QF_CRASH_AT`, which may tear the write in progress) or with
//! SIGKILL after a random delay. After every crash the harness recovers the database
//! itself and checks it against a model built from the worker's output:
//!
//! - every acknowledged transaction is present;
//! - nothing else is visible, except possibly the one transaction whose commit was in
//!   flight, which must then be present in full (atomicity);
//! - every value is intact (each carries its own checksum and writer id).
//!
//! With `--corrupt N` it also flips random bytes in copies of table and manifest files and
//! checks that the damage is reported as corruption instead of returning wrong data.
//!
//! usage: crashtest [--iterations N] [--seed S] [--dir D] [--txns T] [--corrupt N] [--keep]
//!        crashtest worker <dir> <seed> <txns> <first_txn_id>   (internal)

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use queryforge_storage::{Db, Options, StorageError};

const KEYS: u32 = 400;

fn options(background: bool) -> Options {
    Options {
        sync: true,
        memtable_bytes: 16 << 10,
        block_bytes: 1024,
        l0_compaction_trigger: 2,
        level_base_bytes: 48 << 10,
        level_multiplier: 4,
        target_file_bytes: 16 << 10,
        background,
        ..Options::default()
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn key_bytes(k: u32) -> Vec<u8> {
    format!("key{k:05}").into_bytes()
}

/// `[txn id][key][payload][crc32]`; the payload is derived from (id, key), so a value
/// can be recomputed from the worker's log and checked byte for byte.
fn value_bytes(id: u64, key: u32, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(16 + len);
    v.extend_from_slice(&id.to_le_bytes());
    v.extend_from_slice(&key.to_le_bytes());
    let mut r = Rng::new(id ^ ((key as u64) << 32));
    v.extend((0..len).map(|_| r.next() as u8));
    let crc = crc32fast::hash(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

fn value_is_intact(key: u32, v: &[u8]) -> bool {
    if v.len() < 16 {
        return false;
    }
    let (body, crc) = v.split_at(v.len() - 4);
    crc32fast::hash(body) == u32::from_le_bytes(crc.try_into().unwrap())
        && u32::from_le_bytes(body[8..12].try_into().unwrap()) == key
}

/// One write of a transaction: key, and value length or `None` for a delete.
type Op = (u32, Option<usize>);

fn worker(dir: &Path, seed: u64, txns: u64, first_id: u64) -> Result<(), StorageError> {
    let db = Db::open(dir, options(true))?;
    println!("OPEN {}", db.last_ts());
    let mut rng = Rng::new(seed);
    for id in first_id..first_id + txns {
        let n = 1 + rng.below(6) as usize;
        let mut ops: Vec<Op> = Vec::new();
        while ops.len() < n {
            let k = rng.below(KEYS as u64) as u32;
            if ops.iter().any(|(x, _)| *x == k) {
                continue;
            }
            let op = if rng.below(8) == 0 {
                None
            } else {
                Some(rng.below(300) as usize)
            };
            ops.push((k, op));
        }
        let mut t = db.begin();
        for (k, op) in &ops {
            match op {
                Some(len) => t.put(key_bytes(*k), value_bytes(id, *k, *len)),
                None => t.delete(key_bytes(*k)),
            }
        }
        let encoded: Vec<String> = ops
            .iter()
            .map(|(k, op)| match op {
                Some(len) => format!("{k}:{len}"),
                None => format!("{k}:d"),
            })
            .collect();
        println!("B {id} {}", encoded.join(","));
        let ts = t.commit()?;
        println!("C {id} {ts}");
    }
    println!("HITS {}", queryforge_storage::failpoint::hits());
    Ok(())
}

/// Expected contents: key -> value bytes.
type Model = BTreeMap<u32, Vec<u8>>;

fn apply(model: &mut Model, id: u64, ops: &[Op]) {
    for (k, op) in ops {
        match op {
            Some(len) => {
                model.insert(*k, value_bytes(id, *k, *len));
            }
            None => {
                model.remove(k);
            }
        }
    }
}

fn parse_ops(s: &str) -> Vec<Op> {
    s.split(',')
        .map(|p| {
            let (k, v) = p.split_once(':').unwrap();
            (
                k.parse().unwrap(),
                if v == "d" {
                    None
                } else {
                    Some(v.parse().unwrap())
                },
            )
        })
        .collect()
}

fn read_all(dir: &Path) -> Result<(Model, Db), String> {
    let db = Db::open(dir, options(false)).map_err(|e| format!("recovery failed: {e}"))?;
    let mut actual = Model::new();
    for kv in db.snapshot().scan(b"", None) {
        let (k, v) = kv.map_err(|e| format!("scan failed: {e}"))?;
        let key: u32 = std::str::from_utf8(&k[3..])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("unexpected key {k:?}"))?;
        if !value_is_intact(key, &v) {
            return Err(format!("value of key {key} is corrupted"));
        }
        actual.insert(key, v);
    }
    Ok((actual, db))
}

fn describe_diff(expected: &Model, actual: &Model) -> String {
    let mut out = Vec::new();
    for (k, v) in expected {
        match actual.get(k) {
            None => out.push(format!("key {k}: missing")),
            Some(a) if a != v => out.push(format!("key {k}: wrong version")),
            _ => {}
        }
    }
    for k in actual.keys() {
        if !expected.contains_key(k) {
            out.push(format!("key {k}: should not exist"));
        }
    }
    out.truncate(5);
    out.join("; ")
}

/// Flip one byte in a copy of a table or manifest file; the engine must report corruption
/// (or, if the byte is outside anything read, return exactly the right data).
fn corruption_trial(
    dir: &Path,
    scratch: &Path,
    model: &Model,
    rng: &mut Rng,
) -> Result<&'static str, String> {
    let _ = std::fs::remove_dir_all(scratch);
    std::fs::create_dir_all(scratch).unwrap();
    let mut targets = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, scratch.join(p.file_name().unwrap())).unwrap();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if name.ends_with(".sst") || name == "MANIFEST" {
            targets.push(scratch.join(name));
        }
    }
    if targets.is_empty() {
        return Ok("skipped");
    }
    let target = &targets[rng.below(targets.len() as u64) as usize];
    let mut bytes = std::fs::read(target).unwrap();
    let pos = rng.below(bytes.len() as u64) as usize;
    bytes[pos] ^= 1 << rng.below(8);
    std::fs::write(target, &bytes).unwrap();
    match read_all(scratch) {
        Err(_) => Ok("detected"),
        // A flipped bit in a table no read touched (e.g. a fully shadowed old file) can
        // stay hidden, as long as the data returned is right.
        Ok((actual, _)) if &actual == model => Ok("harmless"),
        Ok((actual, _)) => Err(format!(
            "flipped byte {pos} of {} went unnoticed and changed data: {}",
            target.display(),
            describe_diff(model, &actual)
        )),
    }
}

struct Summary {
    iterations: u64,
    failpoint_crashes: u64,
    sigkills: u64,
    clean_exits: u64,
    committed: u64,
    in_doubt_present: u64,
    in_doubt_absent: u64,
    torn_wal_tails: u64,
    points: BTreeMap<String, u64>,
    corruption: HashMap<&'static str, u64>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("worker") {
        let dir = PathBuf::from(&args[1]);
        let r = worker(
            &dir,
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
        );
        if let Err(e) = r {
            eprintln!("worker error: {e}");
            std::process::exit(3);
        }
        return;
    }
    let mut iterations = 100u64;
    let mut seed = 1u64;
    let mut txns = 400u64;
    let mut corrupt = 0u64;
    let mut keep = false;
    let mut dir = std::env::temp_dir().join(format!("qf-crashtest-{}", std::process::id()));
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().expect("missing option value").clone();
        match a.as_str() {
            "--iterations" => iterations = val().parse().unwrap(),
            "--seed" => seed = val().parse().unwrap(),
            "--txns" => txns = val().parse().unwrap(),
            "--corrupt" => corrupt = val().parse().unwrap(),
            "--dir" => dir = PathBuf::from(val()),
            "--keep" => keep = true,
            other => panic!("unknown option {other}"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db_dir = dir.join("db");
    let exe = std::env::current_exe().unwrap();
    let mut rng = Rng::new(seed);
    let mut model = Model::new();
    let mut next_id = 1u64;
    // Crash points a full worker run reaches, per target; refined whenever a worker
    // finishes. Some runs aim at one phase so that rare points (compaction, manifest
    // switch, recovery) are covered, not just the WAL writes that dominate a run.
    let targets = ["", "", "compaction", "flush", "manifest", "recovery"];
    let mut hits_estimate: HashMap<&str, u64> = targets.iter().map(|t| (*t, 3000)).collect();
    let mut s = Summary {
        iterations,
        failpoint_crashes: 0,
        sigkills: 0,
        clean_exits: 0,
        committed: 0,
        in_doubt_present: 0,
        in_doubt_absent: 0,
        torn_wal_tails: 0,
        points: BTreeMap::new(),
        corruption: HashMap::new(),
    };
    let start = Instant::now();
    for iter in 0..iterations {
        let use_sigkill = rng.below(4) == 0;
        let mut cmd = Command::new(&exe);
        cmd.args([
            "worker",
            db_dir.to_str().unwrap(),
            &rng.next().to_string(),
            &txns.to_string(),
            &next_id.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        let target = targets[rng.below(targets.len() as u64) as usize];
        if !use_sigkill {
            let estimate = hits_estimate[target];
            cmd.env("QF_CRASH_AT", (1 + rng.below(estimate)).to_string())
                .env("QF_CRASH_SEED", rng.next().to_string())
                .env("QF_CRASH_FILTER", target);
        }
        let mut child = cmd.spawn().unwrap();
        if use_sigkill {
            std::thread::sleep(Duration::from_millis(5 + rng.below(150)));
            let _ = child.kill();
        }
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if let Some(line) = stderr.lines().find(|l| l.starts_with("worker error")) {
            panic!("iteration {iter}: {line}");
        }
        match stderr.lines().find_map(|l| l.strip_prefix("QF_CRASH ")) {
            Some(point) => {
                s.failpoint_crashes += 1;
                *s.points.entry(point.to_string()).or_default() += 1;
            }
            None if out.status.success() => s.clean_exits += 1,
            None => s.sigkills += 1,
        }

        let mut pending: Option<(u64, Vec<Op>)> = None;
        let mut acknowledged_ts = 0;
        for line in BufReader::new(&out.stdout[..]).lines() {
            let line = line.unwrap();
            let mut parts = line.split(' ');
            match parts.next() {
                Some("B") => {
                    let id: u64 = parts.next().unwrap().parse().unwrap();
                    pending = Some((id, parse_ops(parts.next().unwrap())));
                }
                Some("C") => {
                    let id: u64 = parts.next().unwrap().parse().unwrap();
                    acknowledged_ts = parts.next().unwrap().parse().unwrap();
                    let (pid, ops) = pending.take().expect("C without B");
                    assert_eq!(pid, id);
                    apply(&mut model, id, &ops);
                    s.committed += 1;
                    next_id = id + 1;
                }
                Some("HITS") if !use_sigkill => {
                    hits_estimate
                        .insert(target, parts.next().unwrap().parse::<u64>().unwrap().max(1));
                }
                _ => {}
            }
        }

        let (actual, db) = read_all(&db_dir).unwrap_or_else(|e| panic!("iteration {iter}: {e}"));
        if db.stats().recovered_wal_truncated_bytes > 0 {
            s.torn_wal_tails += 1;
        }
        assert!(
            db.last_ts() >= acknowledged_ts,
            "iteration {iter}: recovered timestamp {} is behind acknowledged commit {acknowledged_ts}",
            db.last_ts()
        );
        drop(db);
        if actual != model {
            // The transaction whose commit was cut short may have become durable, but then
            // completely.
            let Some((id, ops)) = pending.take() else {
                panic!(
                    "iteration {iter}: state differs from the acknowledged commits: {}",
                    describe_diff(&model, &actual)
                );
            };
            let mut with = model.clone();
            apply(&mut with, id, &ops);
            assert!(
                actual == with,
                "iteration {iter}: in-flight transaction {id} is partially visible or data is wrong: {}",
                describe_diff(&with, &actual)
            );
            model = with;
            next_id = id + 1;
            s.in_doubt_present += 1;
        } else if let Some((id, _)) = pending {
            s.in_doubt_absent += 1;
            next_id = id + 1;
        }
        if corrupt > 0 && iter % (iterations / corrupt.min(iterations)).max(1) == 0 {
            let r = corruption_trial(&db_dir, &dir.join("corrupt"), &model, &mut rng)
                .unwrap_or_else(|e| panic!("iteration {iter}: {e}"));
            *s.corruption.entry(r).or_default() += 1;
        }
    }
    println!(
        "crash test: {} iterations in {:.1}s, seed {seed}",
        s.iterations,
        start.elapsed().as_secs_f64()
    );
    println!(
        "  kills: {} at injected crash points, {} by SIGKILL at random times, {} runs finished",
        s.failpoint_crashes, s.sigkills, s.clean_exits
    );
    println!(
        "  verified after every restart: {} acknowledged transactions all present; in-flight commits found complete {} times, absent {} times, never partial",
        s.committed, s.in_doubt_present, s.in_doubt_absent
    );
    println!(
        "  torn WAL tails detected by checksum and truncated: {}",
        s.torn_wal_tails
    );
    println!("  distinct crash points hit: {}", s.points.len());
    for (p, n) in &s.points {
        println!("    {p:<40} {n}");
    }
    if corrupt > 0 {
        println!(
            "  byte flips in table/manifest files: {} detected as corruption, {} harmless (no wrong data returned), {} skipped",
            s.corruption.get("detected").unwrap_or(&0),
            s.corruption.get("harmless").unwrap_or(&0),
            s.corruption.get("skipped").unwrap_or(&0)
        );
    }
    if !keep {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
