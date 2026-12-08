//! The manifest: which table files make up the database, at which level, and which WAL
//! files still have to be replayed.
//!
//! It is small and rewritten in full on every change: write `MANIFEST.tmp`, fsync it,
//! rename it over `MANIFEST`, fsync the directory. The rename is atomic, so after a crash
//! the manifest is either the old or the new one, never a mix.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::codec::{crc32, put_bytes, put_u32, put_u64, Reader};
use crate::error::{corruption, Result};
use crate::failpoint;
use crate::types::Timestamp;
use crate::wal::sync_dir;

const MAGIC: u64 = 0x5146_4d41_4e49_4631; // "QFMANIF1"
pub const MANIFEST: &str = "MANIFEST";
const MANIFEST_TMP: &str = "MANIFEST.tmp";

#[derive(Debug, Clone, PartialEq)]
pub struct FileMeta {
    pub id: u64,
    pub level: u32,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub size: u64,
    pub entries: u64,
    pub max_ts: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Manifest {
    /// Next id for a table or log file.
    pub next_file_id: u64,
    /// Log files with an id below this are fully contained in table files.
    pub log_number: u64,
    /// Largest commit timestamp stored in any table file.
    pub last_ts: Timestamp,
    pub files: Vec<FileMeta>,
}

impl Manifest {
    fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        put_u64(&mut buf, MAGIC);
        put_u64(&mut buf, self.next_file_id);
        put_u64(&mut buf, self.log_number);
        put_u64(&mut buf, self.last_ts);
        put_u32(&mut buf, self.files.len() as u32);
        for f in &self.files {
            put_u64(&mut buf, f.id);
            put_u32(&mut buf, f.level);
            put_bytes(&mut buf, &f.smallest);
            put_bytes(&mut buf, &f.largest);
            put_u64(&mut buf, f.size);
            put_u64(&mut buf, f.entries);
            put_u64(&mut buf, f.max_ts);
        }
        let crc = crc32(&buf);
        put_u32(&mut buf, crc);
        buf
    }

    fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < 12 {
            return Err(corruption("manifest too short"));
        }
        let (body, crc) = data.split_at(data.len() - 4);
        if crc32(body) != u32::from_le_bytes(crc.try_into().unwrap()) {
            return Err(corruption("manifest checksum mismatch"));
        }
        let mut r = Reader::new(body);
        if r.u64()? != MAGIC {
            return Err(corruption("bad manifest magic"));
        }
        let mut m = Manifest {
            next_file_id: r.u64()?,
            log_number: r.u64()?,
            last_ts: r.u64()?,
            files: Vec::new(),
        };
        let n = r.u32()?;
        for _ in 0..n {
            m.files.push(FileMeta {
                id: r.u64()?,
                level: r.u32()?,
                smallest: r.bytes()?.to_vec(),
                largest: r.bytes()?.to_vec(),
                size: r.u64()?,
                entries: r.u64()?,
                max_ts: r.u64()?,
            });
        }
        Ok(m)
    }

    /// Load `dir/MANIFEST`, or `None` for a new database.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        match fs::read(dir.join(MANIFEST)) {
            Ok(data) => Ok(Some(Self::decode(&data)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Atomically replace `dir/MANIFEST` with this manifest.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let tmp = dir.join(MANIFEST_TMP);
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        failpoint::write_all("manifest.write", &mut f, &self.encode())?;
        f.flush()?;
        f.sync_all()?;
        failpoint::crash_point("manifest.before_rename");
        fs::rename(&tmp, dir.join(MANIFEST))?;
        sync_dir(&tmp)?;
        failpoint::crash_point("manifest.after_rename");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Manifest::load(dir.path()).unwrap(), None);
        let m = Manifest {
            next_file_id: 7,
            log_number: 5,
            last_ts: 42,
            files: vec![FileMeta {
                id: 3,
                level: 1,
                smallest: b"a".to_vec(),
                largest: b"z".to_vec(),
                size: 100,
                entries: 10,
                max_ts: 40,
            }],
        };
        m.save(dir.path()).unwrap();
        assert_eq!(Manifest::load(dir.path()).unwrap(), Some(m.clone()));
        let path = dir.path().join(MANIFEST);
        let mut bytes = fs::read(&path).unwrap();
        bytes[20] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(Manifest::load(dir.path()).is_err());
    }
}
