//! The database: write path, read path, flushing, compaction and recovery.
//!
//! Write path: a batch gets the next commit timestamp, is appended to the WAL as one
//! checksummed record and fsynced, then inserted into the memtable; only then does the
//! visible timestamp advance, so readers never see a half-applied batch. A full memtable
//! becomes immutable and a background thread writes it to a level-0 table file.
//!
//! Levels: L0 holds flushed memtables (files may overlap, newest first). L1 and below each
//! hold non-overlapping files sorted by key; level i may hold `level_base_bytes *
//! level_multiplier^(i-1)` bytes. Compaction merges all of L0 into L1, or one file of an
//! over-full level into the overlapping files of the next level, dropping versions that
//! no snapshot can see.
//!
//! Recovery: load the manifest, open its table files, delete files a crash left behind
//! (tables never added to the manifest, logs already flushed), replay the remaining logs
//! (a torn final record is cut off) and write their contents to a new level-0 table.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::error::{corruption, Result, StorageError};
use crate::failpoint;
use crate::manifest::{FileMeta, Manifest};
use crate::memtable::{Memtable, MemtableIter};
use crate::merge::{EntryIter, GcIter, MergeIter, VisibleIter};
use crate::sstable::{Table, TableIter, TableWriter};
use crate::types::{Entry, Timestamp, Value};
use crate::wal::{sync_dir, Wal, WalRecord};

#[derive(Debug, Clone)]
pub struct Options {
    /// fsync the WAL before acknowledging each commit.
    pub sync: bool,
    /// Memtable size that triggers a flush.
    pub memtable_bytes: usize,
    pub block_bytes: usize,
    pub bloom_bits_per_key: usize,
    /// Number of L0 files that triggers an L0 -> L1 compaction.
    pub l0_compaction_trigger: usize,
    pub level_base_bytes: u64,
    pub level_multiplier: u64,
    /// Compaction output files are split at about this size.
    pub target_file_bytes: u64,
    pub max_levels: usize,
    /// Run flushes and compactions on a background thread. When false they run inline on
    /// the writing thread (deterministic, for tests).
    pub background: bool,
    /// Writers wait when this many memtables are waiting to be flushed.
    pub max_immutable: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            sync: true,
            memtable_bytes: 8 << 20,
            block_bytes: 4096,
            bloom_bits_per_key: 10,
            l0_compaction_trigger: 4,
            level_base_bytes: 32 << 20,
            level_multiplier: 10,
            target_file_bytes: 8 << 20,
            max_levels: 7,
            background: true,
            max_immutable: 2,
        }
    }
}

/// Counters and shape of the tree, for tests, benchmarks and EXPLAIN-style output.
#[derive(Debug, Default, Clone)]
pub struct DbStats {
    pub recovered_wal_records: u64,
    pub recovered_wal_truncated_bytes: u64,
    pub recovered_wal_files: u64,
    pub recovery_ms: f64,
    pub flushes: u64,
    pub compactions: u64,
    pub trivial_moves: u64,
    pub compaction_bytes_read: u64,
    pub compaction_bytes_written: u64,
    pub flush_bytes_written: u64,
    pub versions_dropped: u64,
    pub tombstones_dropped: u64,
    pub bloom_skips: u64,
    pub files_per_level: Vec<usize>,
    /// Versions (puts and tombstones) stored in table files.
    pub table_entries: u64,
    pub bytes_per_level: Vec<u64>,
    pub memtable_bytes: usize,
    pub immutable_memtables: usize,
    pub last_ts: Timestamp,
    pub active_snapshots: usize,
}

#[derive(Debug)]
struct LevelFile {
    meta: FileMeta,
    table: Arc<Table>,
}

impl LevelFile {
    fn overlaps(&self, start: &[u8], end: Option<&[u8]>) -> bool {
        self.meta.largest.as_slice() >= start
            && end.is_none_or(|e| self.meta.smallest.as_slice() < e)
    }
    fn overlaps_closed(&self, lo: &[u8], hi: &[u8]) -> bool {
        self.meta.largest.as_slice() >= lo && self.meta.smallest.as_slice() <= hi
    }
}

/// The set of table files, by level. Immutable; replaced as a whole on every change.
#[derive(Debug, Default)]
struct Version {
    levels: Vec<Vec<Arc<LevelFile>>>,
}

impl Version {
    fn from_files(files: Vec<Arc<LevelFile>>, max_levels: usize) -> Self {
        let mut levels: Vec<Vec<Arc<LevelFile>>> = vec![Vec::new(); max_levels];
        for f in files {
            levels[f.meta.level as usize].push(f);
        }
        levels[0].sort_by_key(|f| std::cmp::Reverse(f.meta.id));
        for level in levels.iter_mut().skip(1) {
            level.sort_by(|a, b| a.meta.smallest.cmp(&b.meta.smallest));
        }
        Self { levels }
    }

    fn all_files(&self) -> impl Iterator<Item = &Arc<LevelFile>> {
        self.levels.iter().flatten()
    }

    /// New version without `removed` and with `added`.
    fn edit(&self, removed: &HashSet<u64>, added: &[Arc<LevelFile>]) -> Self {
        let files: Vec<Arc<LevelFile>> = self
            .all_files()
            .filter(|f| !removed.contains(&f.meta.id))
            .cloned()
            .chain(added.iter().cloned())
            .collect();
        Self::from_files(files, self.levels.len())
    }
}

struct State {
    mem: Arc<Memtable>,
    /// Log file holding the writes of `mem`.
    mem_log: u64,
    /// Full memtables waiting to be flushed, oldest first, with their log files.
    imms: Vec<(Arc<Memtable>, u64)>,
    version: Arc<Version>,
}

pub(crate) struct Writer {
    wal: Wal,
    pub(crate) last_ts: Timestamp,
}

#[derive(Default)]
struct BgState {
    pending: bool,
    shutdown: bool,
    error: Option<String>,
}

struct Compaction {
    /// Files from the source level (all of L0, or one file of level >= 1).
    upper: Vec<Arc<LevelFile>>,
    /// Overlapping files of the output level.
    lower: Vec<Arc<LevelFile>>,
    output_level: usize,
}

pub(crate) struct Inner {
    dir: PathBuf,
    opts: Options,
    state: RwLock<State>,
    pub(crate) writer: Mutex<Writer>,
    visible_ts: AtomicU64,
    /// Read timestamps of open snapshots (with counts).
    snapshots: Mutex<BTreeMap<Timestamp, usize>>,
    manifest: Mutex<Manifest>,
    next_file_id: AtomicU64,
    /// Held while flushing or compacting, so only one thread does it at a time.
    work: Mutex<()>,
    bg: Mutex<BgState>,
    bg_cv: Condvar,
    done_cv: Condvar,
    stats: Mutex<DbStats>,
    bloom_skips: AtomicU64,
    /// Per level, the largest key of the last file compacted (round-robin file choice).
    compact_pointer: Mutex<Vec<Vec<u8>>>,
}

/// A versioned LSM-tree key-value store.
pub struct Db {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
}

/// A consistent read view at one timestamp. While it is open, compaction keeps every
/// version it can see.
pub struct Snapshot {
    inner: Arc<Inner>,
    ts: Timestamp,
}

fn table_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:06}.sst"))
}

fn log_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:06}.log"))
}

fn parse_file_name(name: &str) -> Option<(u64, &str)> {
    let (stem, ext) = name.split_once('.')?;
    Some((stem.parse().ok()?, ext))
}

fn remove_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

impl Db {
    /// Open (or create) the database in `dir`, recovering from the WAL if needed.
    pub fn open(dir: impl AsRef<Path>, opts: Options) -> Result<Db> {
        let start = Instant::now();
        let _phase = failpoint::phase("recovery");
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let mut manifest = Manifest::load(&dir)?.unwrap_or(Manifest {
            next_file_id: 1,
            ..Manifest::default()
        });

        // Clean up after a crash: temp manifest, tables never committed to the manifest,
        // logs whose data is already in table files.
        let live: HashSet<u64> = manifest.files.iter().map(|f| f.id).collect();
        let mut logs = Vec::new();
        let mut max_id = manifest.next_file_id;
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name == "MANIFEST.tmp" {
                fs::remove_file(entry.path())?;
                continue;
            }
            let Some((id, ext)) = parse_file_name(&name) else {
                continue;
            };
            max_id = max_id.max(id + 1);
            match ext {
                "sst" if !live.contains(&id) => fs::remove_file(entry.path())?,
                "log" if id < manifest.log_number => fs::remove_file(entry.path())?,
                "log" => logs.push(id),
                _ => {}
            }
        }
        logs.sort_unstable();

        let mut files = Vec::with_capacity(manifest.files.len());
        for meta in &manifest.files {
            let path = table_path(&dir, meta.id);
            if !path.exists() {
                return Err(corruption(format!(
                    "table file {} is missing",
                    path.display()
                )));
            }
            files.push(Arc::new(LevelFile {
                table: Arc::new(Table::open(&path, meta.id)?),
                meta: meta.clone(),
            }));
        }
        if files
            .iter()
            .any(|f| f.meta.level as usize >= opts.max_levels)
        {
            return Err(corruption("table file at a level beyond max_levels"));
        }
        let version = Version::from_files(files, opts.max_levels);

        // Replay the logs into one memtable.
        let replayed = Arc::new(Memtable::new());
        let mut stats = DbStats::default();
        let mut last_ts = manifest.last_ts;
        for id in &logs {
            let (records, report) = Wal::replay(&log_path(&dir, *id))?;
            stats.recovered_wal_files += 1;
            stats.recovered_wal_records += records.len() as u64;
            stats.recovered_wal_truncated_bytes += report.truncated_bytes;
            for rec in records {
                last_ts = last_ts.max(rec.ts);
                for (k, v) in rec.ops {
                    replayed.put(k, rec.ts, v);
                }
            }
        }

        let next_file_id = AtomicU64::new(max_id);
        let new_log = next_file_id.fetch_add(1, Ordering::SeqCst);
        let wal = Wal::create(&log_path(&dir, new_log), opts.sync)?;
        let inner = Arc::new(Inner {
            dir: dir.clone(),
            state: RwLock::new(State {
                mem: Arc::new(Memtable::new()),
                mem_log: new_log,
                imms: Vec::new(),
                version: Arc::new(version),
            }),
            writer: Mutex::new(Writer { wal, last_ts }),
            visible_ts: AtomicU64::new(last_ts),
            snapshots: Mutex::new(BTreeMap::new()),
            manifest: Mutex::new(Manifest::default()),
            next_file_id,
            work: Mutex::new(()),
            bg: Mutex::new(BgState::default()),
            bg_cv: Condvar::new(),
            done_cv: Condvar::new(),
            stats: Mutex::new(DbStats::default()),
            bloom_skips: AtomicU64::new(0),
            compact_pointer: Mutex::new(vec![Vec::new(); opts.max_levels]),
            opts,
        });

        // Persist the replayed writes as a level-0 table, then retire the old logs.
        let added = if replayed.is_empty() {
            Vec::new()
        } else {
            inner.write_tables(replayed.iter().map(Ok), 0, u64::MAX)?
        };
        manifest.log_number = new_log;
        manifest.last_ts = last_ts;
        manifest.files.extend(added.iter().map(|f| f.meta.clone()));
        manifest.next_file_id = inner.next_file_id.load(Ordering::SeqCst);
        manifest.save(&dir)?;
        {
            let mut st = inner.state.write().unwrap();
            st.version = Arc::new(st.version.edit(&HashSet::new(), &added));
        }
        *inner.manifest.lock().unwrap() = manifest;
        failpoint::crash_point("recovery.after_manifest");
        for id in logs {
            remove_if_exists(&log_path(&dir, id))?;
        }

        stats.recovery_ms = start.elapsed().as_secs_f64() * 1e3;
        *inner.stats.lock().unwrap() = stats;

        let thread = if inner.opts.background {
            let bg = inner.clone();
            Some(
                std::thread::Builder::new()
                    .name("qf-compaction".into())
                    .spawn(move || bg.background_loop())?,
            )
        } else {
            None
        };
        let db = Db { inner, thread };
        db.inner.schedule();
        Ok(db)
    }

    /// Atomically apply a batch of writes; returns its commit timestamp. The batch is
    /// durable when this returns (with `Options::sync`).
    pub fn write(&self, ops: Vec<(Vec<u8>, Value)>) -> Result<Timestamp> {
        let mut w = self.inner.writer.lock().unwrap();
        self.inner.write_locked(&mut w, ops)
    }

    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<Timestamp> {
        self.write(vec![(key.to_vec(), Value::Put(value.to_vec()))])
    }

    pub fn delete(&self, key: &[u8]) -> Result<Timestamp> {
        self.write(vec![(key.to_vec(), Value::Delete)])
    }

    /// Latest committed value of `key`.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        self.snapshot().get(key)
    }

    /// Start a transaction that reads a snapshot of everything committed so far.
    pub fn begin(&self) -> crate::txn::Transaction {
        crate::txn::Transaction::new(self.inner.clone())
    }

    /// A read view of everything committed so far.
    pub fn snapshot(&self) -> Snapshot {
        Inner::snapshot(&self.inner)
    }

    /// Timestamp of the last committed batch.
    pub fn last_ts(&self) -> Timestamp {
        self.inner.visible_ts.load(Ordering::Acquire)
    }

    /// Write the memtable to a table file and run any compaction that is due.
    pub fn flush(&self) -> Result<()> {
        {
            let mut w = self.inner.writer.lock().unwrap();
            if !self.inner.state.read().unwrap().mem.is_empty() {
                self.inner.rotate(&mut w)?;
            }
        }
        self.inner.do_work()
    }

    /// Flush, then merge every table file into one sorted run at the deepest level in use,
    /// dropping every version that no open snapshot can see (like a full VACUUM).
    pub fn compact_all(&self) -> Result<()> {
        self.flush()?;
        let _guard = self.inner.work.lock().unwrap();
        let version = self.inner.state.read().unwrap().version.clone();
        let deepest = version
            .levels
            .iter()
            .rposition(|l| !l.is_empty())
            .unwrap_or(0)
            .max(1);
        let (lower, upper): (Vec<_>, Vec<_>) = version
            .all_files()
            .cloned()
            .partition(|f| f.meta.level as usize == deepest);
        if upper.is_empty() && lower.is_empty() {
            return Ok(());
        }
        self.inner.compact(Compaction {
            upper,
            lower,
            output_level: deepest,
        })
    }

    pub fn stats(&self) -> DbStats {
        let mut s = self.inner.stats.lock().unwrap().clone();
        let st = self.inner.state.read().unwrap();
        s.files_per_level = st.version.levels.iter().map(Vec::len).collect();
        s.bytes_per_level = st
            .version
            .levels
            .iter()
            .map(|l| l.iter().map(|f| f.meta.size).sum())
            .collect();
        s.table_entries = st.version.all_files().map(|f| f.meta.entries).sum();
        s.memtable_bytes = st.mem.approx_bytes();
        s.immutable_memtables = st.imms.len();
        s.last_ts = self.last_ts();
        s.bloom_skips = self.inner.bloom_skips.load(Ordering::Relaxed);
        s.active_snapshots = self.inner.snapshots.lock().unwrap().values().sum();
        s
    }

    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        self.inner.bg.lock().unwrap().shutdown = true;
        self.inner.bg_cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Snapshot {
    pub fn ts(&self) -> Timestamp {
        self.ts
    }

    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(self.inner.get_at(key, self.ts)?.and_then(|(_, v)| match v {
            Value::Put(v) => Some(v),
            Value::Delete => None,
        }))
    }

    /// Visible `(key, value)` pairs with `start <= key < end`, in key order.
    pub fn scan(&self, start: &[u8], end: Option<&[u8]>) -> VisibleIter {
        self.inner.scan_at(start, end, self.ts)
    }
}

impl Clone for Snapshot {
    fn clone(&self) -> Self {
        *self
            .inner
            .snapshots
            .lock()
            .unwrap()
            .entry(self.ts)
            .or_default() += 1;
        Snapshot {
            inner: self.inner.clone(),
            ts: self.ts,
        }
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        let mut snaps = self.inner.snapshots.lock().unwrap();
        if let Some(n) = snaps.get_mut(&self.ts) {
            *n -= 1;
            if *n == 0 {
                snaps.remove(&self.ts);
            }
        }
    }
}

impl Inner {
    pub(crate) fn snapshot(this: &Arc<Inner>) -> Snapshot {
        let mut snaps = this.snapshots.lock().unwrap();
        // Read the timestamp under the lock so compaction cannot compute a GC watermark
        // past it before it is registered.
        let ts = this.visible_ts.load(Ordering::Acquire);
        *snaps.entry(ts).or_default() += 1;
        Snapshot {
            inner: this.clone(),
            ts,
        }
    }

    /// Versions at or below this timestamp that are shadowed by a newer version at or
    /// below it can be discarded.
    fn gc_watermark(&self) -> Timestamp {
        let snaps = self.snapshots.lock().unwrap();
        let visible = self.visible_ts.load(Ordering::Acquire);
        snaps.keys().next().copied().unwrap_or(visible).min(visible)
    }

    fn check_error(&self) -> Result<()> {
        match &self.bg.lock().unwrap().error {
            Some(e) => Err(StorageError::Io(std::io::Error::other(format!(
                "database is read-only after an earlier error: {e}"
            )))),
            None => Ok(()),
        }
    }

    fn set_error(&self, msg: String) {
        self.bg.lock().unwrap().error.get_or_insert(msg);
        self.done_cv.notify_all();
    }

    pub(crate) fn write_locked(
        &self,
        w: &mut Writer,
        ops: Vec<(Vec<u8>, Value)>,
    ) -> Result<Timestamp> {
        self.check_error()?;
        if ops.is_empty() {
            return Ok(w.last_ts);
        }
        let _phase = failpoint::phase("commit");
        self.wait_for_room()?;
        let record = WalRecord {
            ts: w.last_ts + 1,
            ops,
        };
        if let Err(e) = w.wal.append(&record) {
            // The log may now end in a partial record; refuse further writes.
            self.set_error(format!("WAL append failed: {e}"));
            return Err(e);
        }
        let mem = self.state.read().unwrap().mem.clone();
        for (k, v) in record.ops {
            mem.put(k, record.ts, v);
        }
        w.last_ts = record.ts;
        self.visible_ts.store(record.ts, Ordering::Release);
        if mem.approx_bytes() >= self.opts.memtable_bytes {
            self.rotate(w)?;
        }
        Ok(record.ts)
    }

    /// Block while too many memtables wait for the flusher.
    fn wait_for_room(&self) -> Result<()> {
        if !self.opts.background {
            return Ok(());
        }
        let mut bg = self.bg.lock().unwrap();
        while self.state.read().unwrap().imms.len() >= self.opts.max_immutable {
            if let Some(e) = &bg.error {
                return Err(StorageError::Io(std::io::Error::other(e.clone())));
            }
            bg.pending = true;
            self.bg_cv.notify_all();
            bg = self
                .done_cv
                .wait_timeout(bg, Duration::from_millis(50))
                .unwrap()
                .0;
        }
        Ok(())
    }

    /// Start a new log and memtable; the old memtable waits to be flushed.
    fn rotate(&self, w: &mut Writer) -> Result<()> {
        let id = self.next_file_id.fetch_add(1, Ordering::SeqCst);
        w.wal = Wal::create(&log_path(&self.dir, id), self.opts.sync)?;
        {
            let mut st = self.state.write().unwrap();
            let old = std::mem::replace(&mut st.mem, Arc::new(Memtable::new()));
            let old_log = std::mem::replace(&mut st.mem_log, id);
            st.imms.push((old, old_log));
        }
        if self.opts.background {
            self.schedule();
            Ok(())
        } else {
            self.do_work()
        }
    }

    fn schedule(&self) {
        self.bg.lock().unwrap().pending = true;
        self.bg_cv.notify_all();
    }

    fn background_loop(self: Arc<Self>) {
        loop {
            {
                let mut bg = self.bg.lock().unwrap();
                while !bg.pending && !bg.shutdown {
                    bg = self.bg_cv.wait(bg).unwrap();
                }
                if bg.shutdown {
                    return;
                }
                bg.pending = false;
            }
            if let Err(e) = self.do_work() {
                self.set_error(format!("background flush/compaction failed: {e}"));
                return;
            }
            self.done_cv.notify_all();
        }
    }

    fn shutting_down(&self) -> bool {
        self.bg.lock().unwrap().shutdown
    }

    /// Flush every immutable memtable, then compact until no level is over its limit.
    fn do_work(&self) -> Result<()> {
        let _guard = self.work.lock().unwrap();
        while self.flush_one()? {
            self.done_cv.notify_all();
        }
        while !self.shutting_down() {
            let Some(c) = self.pick_compaction() else {
                break;
            };
            self.compact(c)?;
        }
        Ok(())
    }

    /// Write entries to new table files at `level`, starting a new file once one reaches
    /// `split_bytes` (only between keys, so files of one level never share a key).
    fn write_tables(
        &self,
        entries: impl Iterator<Item = Result<Entry>>,
        level: usize,
        split_bytes: u64,
    ) -> Result<Vec<Arc<LevelFile>>> {
        let mut out = Vec::new();
        let mut current: Option<(u64, TableWriter)> = None;
        let mut last_key: Option<Vec<u8>> = None;
        let finish = |id: u64, w: TableWriter, out: &mut Vec<Arc<LevelFile>>| -> Result<()> {
            let info = w.finish()?;
            let table = Table::open(&table_path(&self.dir, id), id)?;
            out.push(Arc::new(LevelFile {
                meta: FileMeta {
                    id,
                    level: level as u32,
                    smallest: info.smallest,
                    largest: info.largest,
                    size: info.size,
                    entries: info.entries,
                    max_ts: info.max_ts,
                },
                table: Arc::new(table),
            }));
            Ok(())
        };
        for e in entries {
            let e = e?;
            let new_key = last_key.as_ref() != Some(&e.key);
            if new_key {
                if let Some((id, w)) = current.take_if(|(_, w)| w.size() >= split_bytes) {
                    finish(id, w, &mut out)?;
                }
                last_key = Some(e.key.clone());
            }
            if current.is_none() {
                let id = self.next_file_id.fetch_add(1, Ordering::SeqCst);
                current = Some((
                    id,
                    TableWriter::create(
                        &table_path(&self.dir, id),
                        self.opts.block_bytes,
                        self.opts.bloom_bits_per_key,
                    )?,
                ));
            }
            current.as_mut().unwrap().1.add(&e)?;
        }
        if let Some((id, w)) = current {
            finish(id, w, &mut out)?;
        }
        if !out.is_empty() {
            sync_dir(&table_path(&self.dir, 0))?;
        }
        Ok(out)
    }

    /// Flush the oldest immutable memtable. Returns false if there was none.
    fn flush_one(&self) -> Result<bool> {
        let _phase = failpoint::phase("flush");
        let (mem, log, next_log) = {
            let st = self.state.read().unwrap();
            let Some((mem, log)) = st.imms.first() else {
                return Ok(false);
            };
            let next = st.imms.get(1).map_or(st.mem_log, |x| x.1);
            (mem.clone(), *log, next)
        };
        let added = self.write_tables(mem.iter().map(Ok), 0, u64::MAX)?;
        {
            let mut man = self.manifest.lock().unwrap();
            let mut next = man.clone();
            next.files.extend(added.iter().map(|f| f.meta.clone()));
            next.log_number = next_log;
            next.last_ts = next.last_ts.max(mem.max_ts());
            next.next_file_id = self.next_file_id.load(Ordering::SeqCst);
            next.save(&self.dir)?;
            *man = next;
            let mut st = self.state.write().unwrap();
            st.version = Arc::new(st.version.edit(&HashSet::new(), &added));
            st.imms.remove(0);
        }
        failpoint::crash_point("flush.before_log_delete");
        remove_if_exists(&log_path(&self.dir, log))?;
        let mut stats = self.stats.lock().unwrap();
        stats.flushes += 1;
        stats.flush_bytes_written += added.iter().map(|f| f.meta.size).sum::<u64>();
        Ok(true)
    }

    fn max_bytes(&self, level: usize) -> u64 {
        self.opts.level_base_bytes * self.opts.level_multiplier.pow(level as u32 - 1)
    }

    fn pick_compaction(&self) -> Option<Compaction> {
        let version = self.state.read().unwrap().version.clone();
        let levels = &version.levels;
        let overlapping = |level: usize, lo: &[u8], hi: &[u8]| -> Vec<Arc<LevelFile>> {
            levels[level]
                .iter()
                .filter(|f| f.overlaps_closed(lo, hi))
                .cloned()
                .collect()
        };
        if levels[0].len() >= self.opts.l0_compaction_trigger {
            let upper = levels[0].clone();
            let lo = upper.iter().map(|f| f.meta.smallest.clone()).min().unwrap();
            let hi = upper.iter().map(|f| f.meta.largest.clone()).max().unwrap();
            return Some(Compaction {
                lower: overlapping(1, &lo, &hi),
                upper,
                output_level: 1,
            });
        }
        for level in 1..self.opts.max_levels - 1 {
            let size: u64 = levels[level].iter().map(|f| f.meta.size).sum();
            if size <= self.max_bytes(level) {
                continue;
            }
            let mut pointers = self.compact_pointer.lock().unwrap();
            let file = levels[level]
                .iter()
                .find(|f| f.meta.smallest > pointers[level])
                .unwrap_or(&levels[level][0])
                .clone();
            pointers[level] = file.meta.largest.clone();
            return Some(Compaction {
                lower: overlapping(level + 1, &file.meta.smallest, &file.meta.largest),
                upper: vec![file],
                output_level: level + 1,
            });
        }
        None
    }

    fn compact(&self, c: Compaction) -> Result<()> {
        let _phase = failpoint::phase("compaction");
        let version = self.state.read().unwrap().version.clone();
        let inputs: Vec<&Arc<LevelFile>> = c.upper.iter().chain(c.lower.iter()).collect();
        let removed: HashSet<u64> = inputs.iter().map(|f| f.meta.id).collect();
        let lo = inputs
            .iter()
            .map(|f| &f.meta.smallest)
            .min()
            .unwrap()
            .clone();
        let hi = inputs
            .iter()
            .map(|f| &f.meta.largest)
            .max()
            .unwrap()
            .clone();

        // A single file with nothing to merge into below moves down without rewriting.
        let trivial = c.output_level > 1 && c.lower.is_empty() && c.upper.len() == 1;
        let (added, gc) = if trivial {
            let f = &c.upper[0];
            let mut meta = f.meta.clone();
            meta.level = c.output_level as u32;
            let moved = Arc::new(LevelFile {
                meta,
                table: f.table.clone(),
            });
            (vec![moved], None)
        } else {
            // Deleted keys can be forgotten only if no older data lies below the output.
            let bottom = version.levels[c.output_level + 1..]
                .iter()
                .flatten()
                .all(|f| !f.overlaps_closed(&lo, &hi));
            // L0 files overlap, so each is its own source (newest first); the files of a
            // deeper level are disjoint and read as one concatenated source.
            let mut sources: Vec<EntryIter> = Vec::new();
            let mut by_level: BTreeMap<u32, Vec<Arc<LevelFile>>> = BTreeMap::new();
            for f in c.upper.iter().chain(c.lower.iter()) {
                by_level.entry(f.meta.level).or_default().push(f.clone());
            }
            for (level, mut files) in by_level {
                if level == 0 {
                    files.sort_by_key(|f| std::cmp::Reverse(f.meta.id));
                    for f in files {
                        sources.push(Box::new(TableIter::new(f.table.clone(), b"", None)));
                    }
                } else {
                    files.sort_by(|a, b| a.meta.smallest.cmp(&b.meta.smallest));
                    sources.push(level_iter(&files, b"", None));
                }
            }
            let gc = GcIter::new(
                Box::new(MergeIter::new(sources)),
                self.gc_watermark(),
                bottom,
            );
            let gc_stats = gc.stats.clone();
            let added = self.write_tables(gc, c.output_level, self.opts.target_file_bytes)?;
            let s = *gc_stats.lock().unwrap();
            (added, Some(s))
        };
        failpoint::crash_point("compaction.before_manifest");
        {
            let mut man = self.manifest.lock().unwrap();
            let mut next = man.clone();
            next.files.retain(|f| !removed.contains(&f.id));
            next.files.extend(added.iter().map(|f| f.meta.clone()));
            next.next_file_id = self.next_file_id.load(Ordering::SeqCst);
            next.save(&self.dir)?;
            *man = next;
            let mut st = self.state.write().unwrap();
            st.version = Arc::new(st.version.edit(&removed, &added));
        }
        failpoint::crash_point("compaction.after_manifest");
        if !trivial {
            for id in &removed {
                remove_if_exists(&table_path(&self.dir, *id))?;
            }
        }
        let mut stats = self.stats.lock().unwrap();
        match gc {
            None => stats.trivial_moves += 1,
            Some(gc) => {
                stats.compactions += 1;
                stats.compaction_bytes_read += inputs.iter().map(|f| f.meta.size).sum::<u64>();
                stats.compaction_bytes_written += added.iter().map(|f| f.meta.size).sum::<u64>();
                stats.versions_dropped += gc.versions_dropped;
                stats.tombstones_dropped += gc.tombstones_dropped;
            }
        }
        Ok(())
    }

    /// Newest version of `key` at or below `read_ts`, searching newest data first.
    pub(crate) fn get_at(
        &self,
        key: &[u8],
        read_ts: Timestamp,
    ) -> Result<Option<(Timestamp, Value)>> {
        let (mem, imms, version) = {
            let st = self.state.read().unwrap();
            (st.mem.clone(), st.imms.clone(), st.version.clone())
        };
        if let Some(found) = mem.get(key, read_ts) {
            return Ok(Some(found));
        }
        for (m, _) in imms.iter().rev() {
            if let Some(found) = m.get(key, read_ts) {
                return Ok(Some(found));
            }
        }
        for (level, files) in version.levels.iter().enumerate() {
            let candidates: Vec<&Arc<LevelFile>> = if level == 0 {
                files
                    .iter()
                    .filter(|f| f.overlaps_closed(key, key))
                    .collect()
            } else {
                let i = files.partition_point(|f| f.meta.largest.as_slice() < key);
                files
                    .get(i)
                    .filter(|f| f.meta.smallest.as_slice() <= key)
                    .into_iter()
                    .collect()
            };
            for f in candidates {
                if !f.table.may_contain(key) {
                    self.bloom_skips.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if let Some(found) = f.table.get(key, read_ts)? {
                    return Ok(Some(found));
                }
            }
        }
        Ok(None)
    }

    pub(crate) fn scan_at(
        &self,
        start: &[u8],
        end: Option<&[u8]>,
        read_ts: Timestamp,
    ) -> VisibleIter {
        VisibleIter::new(
            Box::new(MergeIter::new(self.scan_sources(start, end))),
            read_ts,
        )
    }

    /// One sorted source per memtable, per L0 file and per deeper level, newest first.
    pub(crate) fn scan_sources(&self, start: &[u8], end: Option<&[u8]>) -> Vec<EntryIter> {
        let (mem, imms, version) = {
            let st = self.state.read().unwrap();
            (st.mem.clone(), st.imms.clone(), st.version.clone())
        };
        let mut sources: Vec<EntryIter> = vec![Box::new(MemtableIter::new(mem, start, end))];
        for (m, _) in imms.into_iter().rev() {
            sources.push(Box::new(MemtableIter::new(m, start, end)));
        }
        for f in &version.levels[0] {
            if f.overlaps(start, end) {
                sources.push(Box::new(TableIter::new(f.table.clone(), start, end)));
            }
        }
        for files in &version.levels[1..] {
            let files: Vec<Arc<LevelFile>> = files
                .iter()
                .filter(|f| f.overlaps(start, end))
                .cloned()
                .collect();
            if !files.is_empty() {
                sources.push(level_iter(&files, start, end));
            }
        }
        sources
    }
}

/// Files of one level >= 1 are disjoint and sorted, so their iterators just concatenate.
fn level_iter(files: &[Arc<LevelFile>], start: &[u8], end: Option<&[u8]>) -> EntryIter {
    let tables: Vec<Arc<Table>> = files.iter().map(|f| f.table.clone()).collect();
    let (start, end) = (start.to_vec(), end.map(<[u8]>::to_vec));
    Box::new(
        tables
            .into_iter()
            .flat_map(move |t| TableIter::new(t, &start, end.as_deref())),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_opts() -> Options {
        Options {
            sync: false,
            memtable_bytes: 16 << 10,
            block_bytes: 512,
            l0_compaction_trigger: 3,
            level_base_bytes: 64 << 10,
            level_multiplier: 4,
            target_file_bytes: 16 << 10,
            background: false,
            ..Options::default()
        }
    }

    fn key(i: u32) -> Vec<u8> {
        format!("k{i:06}").into_bytes()
    }

    #[test]
    fn writes_survive_reopen_from_wal_only() {
        let dir = tempfile::tempdir().unwrap();
        {
            let db = Db::open(dir.path(), Options::default()).unwrap();
            db.put(b"a", b"1").unwrap();
            db.put(b"b", b"2").unwrap();
            db.delete(b"a").unwrap();
            assert_eq!(db.stats().files_per_level[0], 0);
        }
        let db = Db::open(dir.path(), Options::default()).unwrap();
        assert_eq!(db.stats().recovered_wal_records, 3);
        assert_eq!(db.get(b"a").unwrap(), None);
        assert_eq!(db.get(b"b").unwrap(), Some(b"2".to_vec()));
        assert_eq!(db.last_ts(), 3);
        // The replayed writes were written to a table; the next open replays nothing.
        drop(db);
        let db = Db::open(dir.path(), Options::default()).unwrap();
        assert_eq!(db.stats().recovered_wal_records, 0);
        assert_eq!(db.get(b"b").unwrap(), Some(b"2".to_vec()));
    }

    #[test]
    fn flush_compaction_and_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(dir.path(), small_opts()).unwrap();
        for i in 0..3000 {
            db.put(&key(i), format!("v1-{i}").as_bytes()).unwrap();
        }
        let old = db.snapshot();
        for i in (0..3000).step_by(2) {
            db.put(&key(i), format!("v2-{i}").as_bytes()).unwrap();
        }
        for i in (0..3000).step_by(3) {
            db.delete(&key(i)).unwrap();
        }
        db.flush().unwrap();
        let stats = db.stats();
        assert!(stats.flushes > 5, "{stats:?}");
        assert!(stats.compactions > 0, "{stats:?}");
        assert!(
            stats.files_per_level[1..].iter().sum::<usize>() > 0,
            "{stats:?}"
        );

        // The old snapshot still sees every original value.
        let seen: Vec<(Vec<u8>, Vec<u8>)> = old.scan(b"", None).collect::<Result<_>>().unwrap();
        assert_eq!(seen.len(), 3000);
        assert_eq!(seen[2].1, b"v1-2");
        assert_eq!(old.get(&key(3)).unwrap(), Some(b"v1-3".to_vec()));

        let now = db.snapshot();
        let check = |i: u32| -> Option<Vec<u8>> {
            if i.is_multiple_of(3) {
                None
            } else if i.is_multiple_of(2) {
                Some(format!("v2-{i}").into_bytes())
            } else {
                Some(format!("v1-{i}").into_bytes())
            }
        };
        for i in 0..3000 {
            assert_eq!(now.get(&key(i)).unwrap(), check(i), "key {i}");
        }
        let rows: Vec<(Vec<u8>, Vec<u8>)> = now
            .scan(&key(100), Some(&key(200)))
            .collect::<Result<_>>()
            .unwrap();
        let want: Vec<(Vec<u8>, Vec<u8>)> = (100..200)
            .filter_map(|i| check(i).map(|v| (key(i), v)))
            .collect();
        assert_eq!(rows, want);

        // Once the old snapshot is gone, compaction drops the versions only it could see.
        drop(old);
        drop(now);
        let before = db.stats().versions_dropped;
        for round in 0..6 {
            for i in 0..500 {
                db.put(&key(5000 + i), format!("r{round}").as_bytes())
                    .unwrap();
            }
            db.flush().unwrap();
        }
        assert!(db.stats().versions_dropped > before);
        drop(db);
        let db = Db::open(dir.path(), small_opts()).unwrap();
        for i in 0..3000 {
            assert_eq!(db.get(&key(i)).unwrap(), check(i), "after reopen, key {i}");
        }
        assert_eq!(db.get(&key(5000)).unwrap(), Some(b"r5".to_vec()));
    }

    #[test]
    fn background_thread_flushes_and_compacts() {
        let dir = tempfile::tempdir().unwrap();
        let opts = Options {
            background: true,
            ..small_opts()
        };
        let db = Db::open(dir.path(), opts.clone()).unwrap();
        for i in 0..20_000 {
            db.put(&key(i % 5000), &i.to_le_bytes()).unwrap();
        }
        db.flush().unwrap();
        let s = db.stats();
        assert!(s.flushes > 0 && s.compactions > 0, "{s:?}");
        let snap = db.snapshot();
        assert_eq!(snap.scan(b"", None).count(), 5000);
        for i in 15_000..20_000u32 {
            assert_eq!(
                db.get(&key(i % 5000)).unwrap(),
                Some(i.to_le_bytes().to_vec())
            );
        }
        drop(snap);
        drop(db);
        let db = Db::open(dir.path(), opts).unwrap();
        assert_eq!(db.snapshot().scan(b"", None).count(), 5000);
    }

    #[test]
    fn leftover_files_from_a_crash_are_removed() {
        let dir = tempfile::tempdir().unwrap();
        {
            let db = Db::open(dir.path(), small_opts()).unwrap();
            db.put(b"x", b"1").unwrap();
        }
        fs::write(dir.path().join("999999.sst"), b"half-written table").unwrap();
        fs::write(dir.path().join("MANIFEST.tmp"), b"junk").unwrap();
        let db = Db::open(dir.path(), small_opts()).unwrap();
        assert!(!dir.path().join("999999.sst").exists());
        assert!(!dir.path().join("MANIFEST.tmp").exists());
        assert_eq!(db.get(b"x").unwrap(), Some(b"1".to_vec()));
    }
}
