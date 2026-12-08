//! Crash points for fault-injection testing.
//!
//! Storage code calls `crash_point("name")` at every place where a crash leaves interesting
//! on-disk state (between a write and its fsync, between writing a new SSTable and
//! switching the manifest, ...), and `write_all` for writes that can be torn.
//!
//! When the environment variable `QF_CRASH_AT=<n>` is set, the process aborts at the n-th
//! crash point it reaches (counting all names), as if the machine lost power. If that
//! point is a write, a random prefix of the bytes is written first (a torn write). The
//! name of the point, prefixed with the phase the thread is in (commit, flush, compaction,
//! recovery), is printed to stderr so a test harness can record it. Without the variable
//! every call is a cheap no-op.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

struct Config {
    crash_at: u64,
    seed: u64,
    /// Only points whose `phase:name` contains this are counted (`QF_CRASH_FILTER`).
    filter: Option<String>,
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let crash_at = std::env::var("QF_CRASH_AT").ok()?.parse().ok()?;
            let seed = std::env::var("QF_CRASH_SEED")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let filter = std::env::var("QF_CRASH_FILTER").ok();
            Some(Config {
                crash_at,
                seed,
                filter,
            })
        })
        .as_ref()
}

static HITS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PHASE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("other") };
}

/// Restores the previous phase when dropped.
pub struct PhaseGuard(&'static str);

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        PHASE.with(|p| p.set(self.0));
    }
}

/// Label the crash points this thread reaches until the guard is dropped.
pub fn phase(name: &'static str) -> PhaseGuard {
    PhaseGuard(PHASE.with(|p| p.replace(name)))
}

/// Number of crash points reached so far in this process.
pub fn hits() -> u64 {
    HITS.load(Ordering::Relaxed)
}

/// True if the process should crash at this point.
fn should_crash(name: &str) -> bool {
    let Some(c) = config() else {
        return false;
    };
    if let Some(f) = &c.filter {
        let full = format!("{}:{name}", PHASE.with(|p| p.get()));
        if !full.contains(f.as_str()) {
            return false;
        }
    }
    HITS.fetch_add(1, Ordering::Relaxed) + 1 == c.crash_at
}

fn die(name: &str) -> ! {
    eprintln!("QF_CRASH {}:{name}", PHASE.with(|p| p.get()));
    std::process::abort();
}

/// Abort here if this is the configured crash point.
pub fn crash_point(name: &str) {
    if should_crash(name) {
        die(name);
    }
}

/// `w.write_all(data)`, except at the configured crash point, where only a prefix of
/// `data` reaches the file before the process aborts (a torn write).
pub fn write_all(name: &str, w: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    if should_crash(name) {
        let seed = config().map_or(0, |c| c.seed);
        let keep = if data.is_empty() {
            0
        } else {
            (seed.wrapping_mul(0x9e3779b97f4a7c15) >> 7) as usize % data.len()
        };
        let _ = w.write_all(&data[..keep]);
        let _ = w.flush();
        die(name);
    }
    w.write_all(data)
}
