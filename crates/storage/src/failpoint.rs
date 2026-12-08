//! Crash points for fault-injection testing.
//!
//! Storage code calls `crash_point("name")` at every place where a crash leaves interesting
//! on-disk state (between a write and its fsync, between writing a new SSTable and
//! switching the manifest, ...), and `write_all` for writes that can be torn.
//!
//! When the environment variable `QF_CRASH_AT=<n>` is set, the process aborts at the n-th
//! crash point it reaches (counting all names), as if the machine lost power. If that
//! point is a write, a random prefix of the bytes is written first (a torn write). The
//! name of the point is printed to stderr so a test harness can record it. Without the
//! variable every call is a cheap no-op.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

struct Config {
    crash_at: u64,
    seed: u64,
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
            Some(Config { crash_at, seed })
        })
        .as_ref()
}

static HITS: AtomicU64 = AtomicU64::new(0);

/// Number of crash points reached so far in this process.
pub fn hits() -> u64 {
    HITS.load(Ordering::Relaxed)
}

/// True if the process should crash at this point.
fn should_crash() -> bool {
    match config() {
        None => false,
        Some(c) => HITS.fetch_add(1, Ordering::Relaxed) + 1 == c.crash_at,
    }
}

fn die(name: &str) -> ! {
    eprintln!("QF_CRASH {name}");
    std::process::abort();
}

/// Abort here if this is the configured crash point.
pub fn crash_point(name: &str) {
    if should_crash() {
        die(name);
    }
}

/// `w.write_all(data)`, except at the configured crash point, where only a prefix of
/// `data` reaches the file before the process aborts (a torn write).
pub fn write_all(name: &str, w: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    if should_crash() {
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
