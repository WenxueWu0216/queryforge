//! Bloom filter over user keys: lets a point lookup skip SSTables that cannot hold the key.

use crate::codec::{put_u32, Reader};
use crate::error::Result;

/// 64-bit hash of a key (FNV-1a followed by a MurmurHash3 finalizer).
pub fn hash_key(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in key {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bloom {
    bits: Vec<u8>,
    k: u32,
}

impl Bloom {
    /// Filter for `hashes` with about `bits_per_key` bits each (10 bits: ~1% false positives).
    pub fn build(hashes: &[u64], bits_per_key: usize) -> Self {
        let nbits = (hashes.len() * bits_per_key).max(64);
        let k = ((bits_per_key as f64 * std::f64::consts::LN_2).round() as u32).clamp(1, 30);
        let mut bloom = Bloom {
            bits: vec![0; nbits.div_ceil(8)],
            k,
        };
        for h in hashes {
            let bits: Vec<usize> = bloom.positions(*h).collect();
            for bit in bits {
                bloom.bits[bit / 8] |= 1 << (bit % 8);
            }
        }
        bloom
    }

    /// Double hashing: probe i is `h1 + i * h2`.
    fn positions(&self, h: u64) -> impl Iterator<Item = usize> + '_ {
        let nbits = (self.bits.len() * 8) as u64;
        let delta = h.rotate_right(17) | 1;
        (0..self.k as u64).map(move |i| (h.wrapping_add(i.wrapping_mul(delta)) % nbits) as usize)
    }

    /// False means the key is definitely absent.
    pub fn may_contain(&self, h: u64) -> bool {
        self.positions(h)
            .all(|bit| self.bits[bit / 8] & (1 << (bit % 8)) != 0)
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        put_u32(out, self.k);
        put_u32(out, self.bits.len() as u32);
        out.extend_from_slice(&self.bits);
    }

    pub fn decode(r: &mut Reader<'_>) -> Result<Self> {
        let k = r.u32()?;
        let n = r.u32()? as usize;
        let mut bits = Vec::with_capacity(n);
        for _ in 0..n {
            bits.push(r.u8()?);
        }
        if bits.is_empty() {
            return Err(crate::error::corruption("empty bloom filter"));
        }
        Ok(Bloom {
            bits,
            k: k.clamp(1, 30),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_false_negatives_and_few_false_positives() {
        let keys: Vec<u64> = (0..10_000u32).map(|i| hash_key(&i.to_le_bytes())).collect();
        let bloom = Bloom::build(&keys, 10);
        assert!(keys.iter().all(|h| bloom.may_contain(*h)));
        let false_pos = (10_000..110_000u32)
            .filter(|i| bloom.may_contain(hash_key(&i.to_le_bytes())))
            .count();
        let rate = false_pos as f64 / 100_000.0;
        assert!(rate < 0.02, "false positive rate {rate}");
    }
}
