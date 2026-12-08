//! Sorted string tables: immutable files of versioned entries.
//!
//! ```text
//! [data block 0] ... [data block n-1] [index block] [bloom block] [footer]
//! data block:  entries, then crc32 of the entries
//!   entry:     [key: u32 len + bytes][ts: u64][kind: u8][value: u32 len + bytes if put]
//! index block: [count: u32] then per block [last key][last ts: u64][offset: u64][len: u32],
//!              then crc32
//! bloom block: bloom filter over the user keys, then crc32
//! footer:      [index off: u64][index len: u32][bloom off: u64][bloom len: u32]
//!              [entries: u64][max ts: u64][crc32 of the previous fields][magic: u64]
//! ```
//!
//! Entries are in internal order (key ascending, newest version first). A point lookup
//! checks the bloom filter, binary-searches the index (kept in memory) and reads one block.
//! Every block carries a checksum, so a torn or corrupted file is detected on read.

use std::cmp::Ordering;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;

use crate::bloom::{hash_key, Bloom};
use crate::codec::{crc32, put_bytes, put_u32, put_u64, Reader};
use crate::error::{corruption, Result};
use crate::failpoint;
use crate::types::{compare_versions, Entry, Timestamp, Value};

const MAGIC: u64 = 0x5146_5353_5441_4231; // "QFSSTAB1"
const FOOTER_LEN: usize = 8 + 4 + 8 + 4 + 8 + 8 + 4 + 8;
const KIND_PUT: u8 = 1;
const KIND_DELETE: u8 = 2;

fn encode_entry(buf: &mut Vec<u8>, e: &Entry) {
    put_bytes(buf, &e.key);
    put_u64(buf, e.ts);
    match &e.value {
        Value::Put(v) => {
            buf.push(KIND_PUT);
            put_bytes(buf, v);
        }
        Value::Delete => buf.push(KIND_DELETE),
    }
}

fn decode_block(data: &[u8]) -> Result<Vec<Entry>> {
    let mut r = Reader::new(data);
    let mut out = Vec::new();
    while !r.is_empty() {
        let key = r.bytes()?.to_vec();
        let ts = r.u64()?;
        let value = match r.u8()? {
            KIND_PUT => Value::Put(r.bytes()?.to_vec()),
            KIND_DELETE => Value::Delete,
            k => return Err(corruption(format!("unknown entry kind {k}"))),
        };
        out.push(Entry { key, ts, value });
    }
    Ok(out)
}

/// Split `data` into payload and trailing crc32, and verify it. `what` names the data in
/// the error and is only built on failure.
fn verify(data: &[u8], what: impl Fn() -> String) -> Result<()> {
    if data.len() < 4 {
        return Err(corruption(format!("{}: too short", what())));
    }
    let (payload, crc) = data.split_at(data.len() - 4);
    if crc32(payload) != u32::from_le_bytes(crc.try_into().unwrap()) {
        return Err(corruption(format!("{}: checksum mismatch", what())));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct IndexEntry {
    last_key: Vec<u8>,
    last_ts: Timestamp,
    offset: u64,
    len: u32,
}

/// Summary of a finished table.
#[derive(Debug, Clone, PartialEq)]
pub struct TableInfo {
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub entries: u64,
    pub size: u64,
    pub max_ts: Timestamp,
}

/// Writes entries (which must arrive in internal order) to a new table file.
pub struct TableWriter {
    path: PathBuf,
    file: BufWriter<File>,
    block_bytes: usize,
    bloom_bits_per_key: usize,
    block: Vec<u8>,
    last: Option<(Vec<u8>, Timestamp)>,
    index: Vec<IndexEntry>,
    key_hashes: Vec<u64>,
    offset: u64,
    entries: u64,
    smallest: Option<Vec<u8>>,
    max_ts: Timestamp,
}

impl TableWriter {
    pub fn create(path: &Path, block_bytes: usize, bloom_bits_per_key: usize) -> Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            file: BufWriter::with_capacity(1 << 16, file),
            block_bytes,
            bloom_bits_per_key,
            block: Vec::with_capacity(block_bytes + 256),
            last: None,
            index: Vec::new(),
            key_hashes: Vec::new(),
            offset: 0,
            entries: 0,
            smallest: None,
            max_ts: 0,
        })
    }

    pub fn add(&mut self, e: &Entry) -> Result<()> {
        if let Some((k, t)) = &self.last {
            debug_assert_eq!(
                compare_versions(k, *t, &e.key, e.ts),
                Ordering::Less,
                "entries out of order"
            );
            if k != &e.key {
                self.key_hashes.push(hash_key(&e.key));
            }
        } else {
            self.key_hashes.push(hash_key(&e.key));
            self.smallest = Some(e.key.clone());
        }
        encode_entry(&mut self.block, e);
        self.last = Some((e.key.clone(), e.ts));
        self.entries += 1;
        self.max_ts = self.max_ts.max(e.ts);
        if self.block.len() >= self.block_bytes {
            self.finish_block()?;
        }
        Ok(())
    }

    /// Bytes written so far (approximate final size).
    pub fn size(&self) -> u64 {
        self.offset + self.block.len() as u64
    }

    pub fn entries(&self) -> u64 {
        self.entries
    }

    fn finish_block(&mut self) -> Result<()> {
        if self.block.is_empty() {
            return Ok(());
        }
        let crc = crc32(&self.block);
        put_u32(&mut self.block, crc);
        failpoint::write_all("sst.write_block", &mut self.file, &self.block)?;
        let (last_key, last_ts) = self.last.clone().expect("non-empty block has a last entry");
        self.index.push(IndexEntry {
            last_key,
            last_ts,
            offset: self.offset,
            len: self.block.len() as u32,
        });
        self.offset += self.block.len() as u64;
        self.block.clear();
        Ok(())
    }

    /// Write index, bloom filter and footer, and fsync the file.
    pub fn finish(mut self) -> Result<TableInfo> {
        self.finish_block()?;
        let mut index = Vec::new();
        put_u32(&mut index, self.index.len() as u32);
        for ie in &self.index {
            put_bytes(&mut index, &ie.last_key);
            put_u64(&mut index, ie.last_ts);
            put_u64(&mut index, ie.offset);
            put_u32(&mut index, ie.len);
        }
        let crc = crc32(&index);
        put_u32(&mut index, crc);
        let index_off = self.offset;

        let mut bloom = Vec::new();
        Bloom::build(&self.key_hashes, self.bloom_bits_per_key).encode(&mut bloom);
        let crc = crc32(&bloom);
        put_u32(&mut bloom, crc);
        let bloom_off = index_off + index.len() as u64;

        let mut footer = Vec::with_capacity(FOOTER_LEN);
        put_u64(&mut footer, index_off);
        put_u32(&mut footer, index.len() as u32);
        put_u64(&mut footer, bloom_off);
        put_u32(&mut footer, bloom.len() as u32);
        put_u64(&mut footer, self.entries);
        put_u64(&mut footer, self.max_ts);
        let crc = crc32(&footer);
        put_u32(&mut footer, crc);
        put_u64(&mut footer, MAGIC);

        let mut tail = index;
        tail.extend_from_slice(&bloom);
        tail.extend_from_slice(&footer);
        failpoint::write_all("sst.write_footer", &mut self.file, &tail)?;
        self.file.flush()?;
        failpoint::crash_point("sst.before_fsync");
        self.file.get_ref().sync_all()?;
        let size = bloom_off + bloom.len() as u64 + FOOTER_LEN as u64;
        Ok(TableInfo {
            smallest: self.smallest.unwrap_or_default(),
            largest: self.last.map(|(k, _)| k).unwrap_or_default(),
            entries: self.entries,
            size,
            max_ts: self.max_ts,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// An open table. The index and bloom filter live in memory; data blocks are read on demand
/// from a read-only memory map of the file (no read syscall or copy per block). Table files
/// are never modified or truncated after they are written, so the map stays valid; a
/// deleted file stays mapped until the last reader drops it.
#[derive(Debug)]
pub struct Table {
    pub id: u64,
    map: Mmap,
    index: Vec<IndexEntry>,
    bloom: Bloom,
    pub entries: u64,
    pub max_ts: Timestamp,
    pub size: u64,
}

impl Table {
    pub fn open(path: &Path, id: u64) -> Result<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let name = path.display();
        if size < FOOTER_LEN as u64 {
            return Err(corruption(format!("{name}: file too short")));
        }
        // SAFETY: table files are immutable once written (see the type's docs).
        let map = unsafe { Mmap::map(&file)? };
        let size = map.len() as u64;
        let footer = &map[map.len() - FOOTER_LEN..];
        let mut r = Reader::new(footer);
        let index_off = r.u64()?;
        let index_len = r.u32()?;
        let bloom_off = r.u64()?;
        let bloom_len = r.u32()?;
        let entries = r.u64()?;
        let max_ts = r.u64()?;
        let crc_pos = r.position();
        let crc = r.u32()?;
        let magic = r.u64()?;
        if magic != MAGIC || crc32(&footer[..crc_pos]) != crc {
            return Err(corruption(format!("{name}: bad footer")));
        }
        let region = |off: u64, len: u32| -> Result<&[u8]> {
            off.checked_add(len as u64)
                .filter(|end| *end <= size)
                .map(|end| &map[off as usize..end as usize])
                .ok_or_else(|| corruption(format!("{name}: footer offsets out of range")))
        };

        let index_data = region(index_off, index_len)?;
        verify(index_data, || format!("{name}: index block"))?;
        let mut r = Reader::new(&index_data[..index_data.len() - 4]);
        let n = r.u32()? as usize;
        let mut index = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            index.push(IndexEntry {
                last_key: r.bytes()?.to_vec(),
                last_ts: r.u64()?,
                offset: r.u64()?,
                len: r.u32()?,
            });
        }

        let bloom_data = region(bloom_off, bloom_len)?;
        verify(bloom_data, || format!("{name}: bloom block"))?;
        let bloom = Bloom::decode(&mut Reader::new(&bloom_data[..bloom_data.len() - 4]))?;

        Ok(Self {
            id,
            map,
            index,
            bloom,
            entries,
            max_ts,
            size,
        })
    }

    fn read_block(&self, i: usize) -> Result<Vec<Entry>> {
        let ie = &self.index[i];
        let what = || format!("table {} block {i}", self.id);
        let data = (ie.offset as usize)
            .checked_add(ie.len as usize)
            .and_then(|end| self.map.get(ie.offset as usize..end))
            .ok_or_else(|| corruption(format!("{}: out of range", what())))?;
        verify(data, what)?;
        decode_block(&data[..data.len() - 4])
    }

    /// Index of the first block that can contain `(key, ts)` or anything after it.
    fn seek_block(&self, key: &[u8], ts: Timestamp) -> usize {
        self.index.partition_point(|ie| {
            compare_versions(&ie.last_key, ie.last_ts, key, ts) == Ordering::Less
        })
    }

    /// False if the bloom filter rules the key out.
    pub fn may_contain(&self, key: &[u8]) -> bool {
        self.bloom.may_contain(hash_key(key))
    }

    /// Newest version of `key` with timestamp `<= read_ts`. `None` also when the bloom filter
    /// excludes the key (no block is read then).
    pub fn get(&self, key: &[u8], read_ts: Timestamp) -> Result<Option<(Timestamp, Value)>> {
        if !self.may_contain(key) {
            return Ok(None);
        }
        let i = self.seek_block(key, read_ts);
        if i >= self.index.len() {
            return Ok(None);
        }
        let block = self.read_block(i)?;
        let pos = block
            .partition_point(|e| compare_versions(&e.key, e.ts, key, read_ts) == Ordering::Less);
        Ok(block
            .into_iter()
            .nth(pos)
            .filter(|e| e.key == key)
            .map(|e| (e.ts, e.value)))
    }
}

/// Iterator over all versions of keys in `[start, end)` of one table.
pub struct TableIter {
    table: Arc<Table>,
    next_block: usize,
    block: std::vec::IntoIter<Entry>,
    start: Vec<u8>,
    end: Option<Vec<u8>>,
    done: bool,
}

impl TableIter {
    pub fn new(table: Arc<Table>, start: &[u8], end: Option<&[u8]>) -> Self {
        let next_block = table.seek_block(start, Timestamp::MAX);
        Self {
            table,
            next_block,
            block: Vec::new().into_iter(),
            start: start.to_vec(),
            end: end.map(<[u8]>::to_vec),
            done: false,
        }
    }
}

impl Iterator for TableIter {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.done {
                return None;
            }
            if let Some(e) = self.block.next() {
                if e.key < self.start {
                    continue;
                }
                if self.end.as_ref().is_some_and(|end| &e.key >= end) {
                    self.done = true;
                    return None;
                }
                return Some(Ok(e));
            }
            if self.next_block >= self.table.index.len() {
                self.done = true;
                return None;
            }
            match self.table.read_block(self.next_block) {
                Ok(b) => self.block = b.into_iter(),
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            }
            self.next_block += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries() -> Vec<Entry> {
        let mut out = Vec::new();
        for k in 0..500u32 {
            for ts in (1..=3u64).rev() {
                let value = if ts == 2 && k % 7 == 0 {
                    Value::Delete
                } else {
                    Value::Put(format!("v{k}-{ts}").into_bytes())
                };
                out.push(Entry {
                    key: format!("key{k:05}").into_bytes(),
                    ts: ts * 10,
                    value,
                });
            }
        }
        out
    }

    fn write(path: &Path) -> TableInfo {
        let mut w = TableWriter::create(path, 256, 10).unwrap();
        for e in entries() {
            w.add(&e).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn point_lookups_and_scans() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1.sst");
        let info = write(&path);
        assert_eq!(info.entries, 1500);
        assert_eq!(info.smallest, b"key00000");
        assert_eq!(info.largest, b"key00499");
        let t = Arc::new(Table::open(&path, 1).unwrap());
        assert!(t.index.len() > 10, "expected many blocks");
        assert_eq!(t.get(b"key00003", 5).unwrap(), None);
        assert_eq!(
            t.get(b"key00003", 25).unwrap(),
            Some((20, Value::Put(b"v3-2".to_vec())))
        );
        assert_eq!(t.get(b"key00007", 29).unwrap(), Some((20, Value::Delete)));
        assert_eq!(
            t.get(b"key00499", u64::MAX).unwrap(),
            Some((30, Value::Put(b"v499-3".to_vec())))
        );
        assert_eq!(t.get(b"key00500", u64::MAX).unwrap(), None);
        assert_eq!(t.get(b"a", u64::MAX).unwrap(), None);

        let all: Vec<Entry> = TableIter::new(t.clone(), b"", None)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(all, entries());
        let some: Vec<Entry> = TableIter::new(t, b"key00010", Some(b"key00020"))
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(some.len(), 30);
        assert_eq!(some[0].key, b"key00010");
    }

    #[test]
    fn checksums_detect_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1.sst");
        write(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[100] ^= 0x10;
        std::fs::write(&path, &bytes).unwrap();
        let t = Arc::new(Table::open(&path, 1).unwrap());
        let err = TableIter::new(t, b"", None).collect::<Result<Vec<_>>>();
        assert!(matches!(err, Err(crate::StorageError::Corruption(_))));

        // A torn file (missing its tail) is rejected on open.
        let len = bytes.len();
        std::fs::write(&path, &bytes[..len - 20]).unwrap();
        assert!(matches!(
            Table::open(&path, 1),
            Err(crate::StorageError::Corruption(_))
        ));
    }
}
