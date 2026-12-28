//! Hash containers for keys the kernel makes itself: vertex indices, vertex pairs, grid cells.
//!
//! The standard hasher is seeded per process and hardened against crafted keys, which costs
//! time that inner loops notice. This one is unseeded and cheap. It has no resistance to crafted
//! collisions, so never key it by text that comes from a script or a file. As with any hash map,
//! results must not depend on iteration order.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

/// Starts every hash from the same state, so that hashes are the same in every process.
#[derive(Clone, Copy, Default)]
pub(crate) struct Unseeded;

impl BuildHasher for Unseeded {
    type Hasher = WordHasher;

    #[inline]
    fn build_hasher(&self) -> WordHasher {
        WordHasher(0)
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, Unseeded>;
pub(crate) type FastSet<K> = HashSet<K, Unseeded>;

/// Empty map with room for `n` entries.
pub(crate) fn map_with_capacity<K, V>(n: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(n, Unseeded)
}

/// Empty set with room for `n` entries.
pub(crate) fn set_with_capacity<K>(n: usize) -> FastSet<K> {
    HashSet::with_capacity_and_hasher(n, Unseeded)
}

/// `bytes` as little-endian words, the last one filled up with zeros.
pub(crate) fn le_words(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes
        .chunks(8)
        .map(|chunk| chunk.iter().rev().fold(0, |word, &byte| (word << 8) | u64::from(byte)))
}

/// Multiplicative hasher taking one machine word per step.
#[derive(Clone, Copy, Default)]
pub(crate) struct WordHasher(u64);

impl WordHasher {
    /// Odd multiplier from the fractional part of the golden ratio.
    const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline(always)]
    fn absorb(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(26) ^ word).wrapping_mul(Self::MULTIPLIER);
    }
}

impl Hasher for WordHasher {
    /// A product's low bits depend only on low input bits, so fold the high half down for the
    /// bucket index and multiply once more for the control byte taken from the top.
    #[inline]
    fn finish(&self) -> u64 {
        let folded = (self.0 ^ (self.0 >> 32)).wrapping_mul(Self::MULTIPLIER);
        folded ^ (folded >> 29)
    }

    fn write(&mut self, bytes: &[u8]) {
        le_words(bytes).for_each(|word| self.absorb(word));
    }

    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.absorb(u64::from(x));
    }

    #[inline(always)]
    fn write_u16(&mut self, x: u16) {
        self.absorb(u64::from(x));
    }

    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.absorb(u64::from(x));
    }

    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        self.absorb(x);
    }

    #[inline(always)]
    fn write_u128(&mut self, x: u128) {
        self.absorb(x as u64);
        self.absorb((x >> 64) as u64);
    }

    // `usize` is widened so 32-bit and 64-bit targets agree. The signed methods forward here.
    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.absorb(x as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_cells_spread_over_buckets() {
        // A block of 64 x 64 x 16 cells, with negative coordinates in it.
        let cells = (0i64..65_536).map(|i| (i % 64, i / 64 % 64, i / 4096 - 8));
        let hashes: HashSet<u64> = cells.map(|cell| Unseeded.hash_one(cell)).collect();
        assert_eq!(hashes.len(), 65_536, "every cell has a hash of its own");
        let buckets = hashes.iter().map(|hash| hash & 0xFFFF).collect::<HashSet<_>>().len();
        assert!(buckets > 36_000, "only {buckets} of 65536 buckets used");
    }

    #[test]
    fn bytes_split_into_little_endian_words() {
        let words = |bytes: &[u8]| le_words(bytes).collect::<Vec<_>>();
        assert!(words(&[]).is_empty());
        assert_eq!(words(&[1, 2, 3]), [0x03_0201]);
        assert_eq!(words(&[1, 0, 0, 0, 0, 0, 0, 0x80, 9]), [0x8000_0000_0000_0001, 9]);
    }

    #[test]
    fn containers_behave_like_the_standard_ones() {
        let mut map = map_with_capacity::<(usize, usize), usize>(8);
        let mut set = set_with_capacity::<(usize, usize)>(8);
        for i in 0..100 {
            assert_eq!(map.insert((i, i + 1), i), None);
            assert!(set.insert((i, i + 1)));
        }
        assert_eq!(map.get(&(41, 42)), Some(&41));
        assert!(!set.insert((41, 42)));
        assert_eq!((map.len(), set.len()), (100, 100));
    }
}
