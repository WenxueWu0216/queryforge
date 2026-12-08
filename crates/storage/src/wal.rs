//! Write-ahead log.
//!
//! The log is a sequence of records `[len: u32][crc32(payload): u32][payload]`. One record
//! holds one atomic write batch (all writes of one statement or transaction) with its
//! commit timestamp, so a batch is either fully replayed or not at all.
//!
//! A crash can leave the last record partially written. Replay stops at a record that is
//! truncated or fails its checksum *at the end of the file* and truncates the file there
//! (nothing after it was acknowledged, since acknowledgement waits for fsync). A bad record
//! followed by more data is reported as corruption instead of being silently dropped.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::codec::{crc32, put_bytes, put_u32, put_u64, Reader};
use crate::error::{corruption, Result};
use crate::failpoint;
use crate::types::{Timestamp, Value};

const HEADER: usize = 8;
const KIND_PUT: u8 = 1;
const KIND_DELETE: u8 = 2;

/// One atomic batch of writes.
#[derive(Debug, Clone, PartialEq)]
pub struct WalRecord {
    pub ts: Timestamp,
    pub ops: Vec<(Vec<u8>, Value)>,
}

impl WalRecord {
    fn encode(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        put_u64(&mut payload, self.ts);
        put_u32(&mut payload, self.ops.len() as u32);
        for (key, value) in &self.ops {
            match value {
                Value::Put(v) => {
                    payload.push(KIND_PUT);
                    put_bytes(&mut payload, key);
                    put_bytes(&mut payload, v);
                }
                Value::Delete => {
                    payload.push(KIND_DELETE);
                    put_bytes(&mut payload, key);
                }
            }
        }
        let mut out = Vec::with_capacity(HEADER + payload.len());
        put_u32(&mut out, payload.len() as u32);
        put_u32(&mut out, crc32(&payload));
        out.extend_from_slice(&payload);
        out
    }

    fn decode(payload: &[u8]) -> Result<Self> {
        let mut r = Reader::new(payload);
        let ts = r.u64()?;
        let n = r.u32()? as usize;
        let mut ops = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let kind = r.u8()?;
            let key = r.bytes()?.to_vec();
            let value = match kind {
                KIND_PUT => Value::Put(r.bytes()?.to_vec()),
                KIND_DELETE => Value::Delete,
                other => return Err(corruption(format!("unknown WAL op kind {other}"))),
            };
            ops.push((key, value));
        }
        if !r.is_empty() {
            return Err(corruption("trailing bytes in WAL record"));
        }
        Ok(Self { ts, ops })
    }
}

/// What replaying one log file found.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ReplayReport {
    pub records: usize,
    /// Bytes of a torn final record that were cut off.
    pub truncated_bytes: u64,
}

/// Appends records to one log file.
pub struct Wal {
    path: PathBuf,
    file: BufWriter<File>,
    sync: bool,
    bytes: u64,
}

impl Wal {
    /// Create a new, empty log file (and make its directory entry durable).
    pub fn create(path: &Path, sync: bool) -> Result<Self> {
        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(path)?;
        if sync {
            file.sync_all()?;
            sync_dir(path)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: BufWriter::new(file),
            sync,
            bytes: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Bytes appended through this handle.
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Append a record. It is durable when this returns (if `sync` is on).
    pub fn append(&mut self, record: &WalRecord) -> Result<()> {
        let data = record.encode();
        failpoint::write_all("wal.append", &mut self.file, &data)?;
        self.file.flush()?;
        failpoint::crash_point("wal.before_fsync");
        if self.sync {
            self.file.get_ref().sync_data()?;
        }
        self.bytes += data.len() as u64;
        failpoint::crash_point("wal.after_fsync");
        Ok(())
    }

    /// Read every intact record of a log file, truncating a torn tail in place.
    pub fn replay(path: &Path) -> Result<(Vec<WalRecord>, ReplayReport)> {
        let mut data = Vec::new();
        File::open(path)?.read_to_end(&mut data)?;
        let mut records = Vec::new();
        let mut pos = 0usize;
        let mut report = ReplayReport::default();
        while pos < data.len() {
            let rest = &data[pos..];
            if rest.len() < HEADER {
                break; // torn header
            }
            let len = u32::from_le_bytes(rest[0..4].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(rest[4..8].try_into().unwrap());
            if rest.len() < HEADER + len {
                break; // record runs past the end of the file: torn write
            }
            let payload = &rest[HEADER..HEADER + len];
            if crc32(payload) != crc {
                if rest.len() > HEADER + len {
                    return Err(corruption(format!(
                        "{}: checksum mismatch in record at byte {pos} followed by more data",
                        path.display()
                    )));
                }
                break; // last record, torn
            }
            records.push(WalRecord::decode(payload)?);
            pos += HEADER + len;
        }
        if pos < data.len() {
            report.truncated_bytes = (data.len() - pos) as u64;
            let f = OpenOptions::new().write(true).open(path)?;
            f.set_len(pos as u64)?;
            f.sync_all()?;
        }
        report.records = records.len();
        Ok((records, report))
    }
}

/// fsync the directory containing `path`, so a newly created or renamed file survives a
/// crash.
pub fn sync_dir(path: &Path) -> Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(ts: u64, n: usize) -> WalRecord {
        WalRecord {
            ts,
            ops: (0..n)
                .map(|i| {
                    let v = if i % 3 == 2 {
                        Value::Delete
                    } else {
                        Value::Put(vec![i as u8; i])
                    };
                    (format!("key{i}").into_bytes(), v)
                })
                .collect(),
        }
    }

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.log");
        let mut wal = Wal::create(&path, true).unwrap();
        let recs: Vec<_> = (1..=5).map(|t| record(t, t as usize)).collect();
        for r in &recs {
            wal.append(r).unwrap();
        }
        let (got, report) = Wal::replay(&path).unwrap();
        assert_eq!(got, recs);
        assert_eq!(report.truncated_bytes, 0);
    }

    #[test]
    fn torn_tail_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.log");
        let mut wal = Wal::create(&path, false).unwrap();
        wal.append(&record(1, 3)).unwrap();
        wal.append(&record(2, 4)).unwrap();
        drop(wal);
        let full = std::fs::metadata(&path).unwrap().len();
        // Cut the last record in half.
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(full - 10).unwrap();
        let (got, report) = Wal::replay(&path).unwrap();
        assert_eq!(got, vec![record(1, 3)]);
        assert!(report.truncated_bytes > 0);
        // The file was repaired: replaying again finds no damage.
        let (again, report) = Wal::replay(&path).unwrap();
        assert_eq!(again, got);
        assert_eq!(report.truncated_bytes, 0);
    }

    #[test]
    fn checksum_catches_flipped_bit_in_last_record() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.log");
        let mut wal = Wal::create(&path, false).unwrap();
        wal.append(&record(1, 2)).unwrap();
        wal.append(&record(2, 2)).unwrap();
        drop(wal);
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x40;
        std::fs::write(&path, &bytes).unwrap();
        let (got, report) = Wal::replay(&path).unwrap();
        assert_eq!(got, vec![record(1, 2)]);
        assert!(report.truncated_bytes > 0);
    }

    #[test]
    fn corruption_in_the_middle_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.log");
        let mut wal = Wal::create(&path, false).unwrap();
        wal.append(&record(1, 2)).unwrap();
        wal.append(&record(2, 2)).unwrap();
        drop(wal);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER + 3] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Wal::replay(&path),
            Err(crate::StorageError::Corruption(_))
        ));
    }
}
