//! numpy's `default_rng(seed).integers(0, high, n, dtype=int64)`, which the authors' hash multipliers are drawn by: a `SeedSequence`
//! of the seed, `PCG64` seeded by it, and Lemire's bounded draw with its rejection.

use crate::TokenMapError;
use rheon_core::{Error, Result};

const POOL: usize = 4;
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_L: u32 = 0xca01_f9dd;
const MIX_R: u32 = 0x4973_f715;
const SHIFT: u32 = 16;
const PCG: u128 = (2_549_297_995_355_413_924 << 64) + 4_865_540_595_714_422_341;

/// `n` draws in `0..high` of numpy's generator seeded by `seed`, as `default_rng(seed).integers(0, high, n, dtype=np.int64)` gives
/// them: none drawn below a bound of 1; 32 bits at a time, each half of a 64-bit draw in turn, below a bound of `2^32` or less; else
/// 64 bits at a time. Each by Lemire's method, drawn again as numpy draws it again.
pub fn integers(seed: u64, high: u64, n: usize) -> Result<Vec<u64>> {
    if high == 0 || high > 1 << 63 {
        return Err(Error::request(TokenMapError::Draw { high }));
    }
    let mut bits = Pcg64::new(seed);
    let range = high - 1;
    let draw = |bits: &mut Pcg64| match range {
        0 => 0,
        0xffff_ffff => u64::from(bits.next_half()),
        r if r < 0xffff_ffff => {
            let excluded = r + 1;
            let mut product = u64::from(bits.next_half()) * excluded;
            if product & 0xffff_ffff < excluded {
                let threshold = (0xffff_ffff - r) % excluded;
                while product & 0xffff_ffff < threshold {
                    product = u64::from(bits.next_half()) * excluded;
                }
            }
            product >> 32
        }
        r => {
            let excluded = u128::from(r + 1);
            let mut product = u128::from(bits.next()) * excluded;
            let low = |product: u128| product & u128::from(u64::MAX);
            if low(product) < excluded {
                let threshold = (u128::from(u64::MAX) - u128::from(r)) % excluded;
                while low(product) < threshold {
                    product = u128::from(bits.next()) * excluded;
                }
            }
            u64::try_from(product >> 64).unwrap_or(u64::MAX)
        }
    };
    Ok((0..n).map(|_| draw(&mut bits)).collect())
}

/// numpy's `PCG64`: XSL-RR over 128-bit LCG steps, its 32-bit draws the halves of a 64-bit one, the low half first.
struct Pcg64 {
    state: u128,
    increment: u128,
    half: Option<u32>,
}

impl Pcg64 {
    /// Seeded as numpy seeds it from `SeedSequence(seed)`: four 64-bit words of its state, the first two the state, the last two
    /// the sequence.
    fn new(seed: u64) -> Self {
        let words = generate_state(&pool(seed), 8);
        let word = |at: usize| u128::from(words[2 * at]) | (u128::from(words[2 * at + 1]) << 32);
        let state = (word(0) << 64) | word(1);
        let sequence = (word(2) << 64) | word(3);
        let mut pcg = Self {
            state: 0,
            increment: (sequence << 1) | 1,
            half: None,
        };
        pcg.step();
        pcg.state = pcg.state.wrapping_add(state);
        pcg.step();
        pcg
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG).wrapping_add(self.increment);
    }

    fn next_half(&mut self) -> u32 {
        if let Some(half) = self.half.take() {
            return half;
        }
        let next = self.next();
        self.half = u32::try_from(next >> 32).ok();
        u32::try_from(next & 0xffff_ffff).unwrap_or(0)
    }

    fn next(&mut self) -> u64 {
        self.step();
        #[expect(clippy::cast_possible_truncation, reason = "the words of the state")]
        let (high, low) = ((self.state >> 64) as u64, self.state as u64);
        let rotation = u32::try_from(self.state >> 122).unwrap_or(0);
        (high ^ low).rotate_right(rotation)
    }
}

/// `SeedSequence(seed)`'s pool: the seed's 32-bit words hashed and mixed.
fn pool(seed: u64) -> [u32; POOL] {
    #[expect(clippy::cast_possible_truncation, reason = "the seed's words")]
    let words: Vec<u32> = if seed >> 32 == 0 {
        vec![seed as u32]
    } else {
        vec![seed as u32, (seed >> 32) as u32]
    };
    let mut constant = INIT_A;
    let mut hash = |value: u32| {
        let mut value = value ^ constant;
        constant = constant.wrapping_mul(MULT_A);
        value = value.wrapping_mul(constant);
        value ^ (value >> SHIFT)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> SHIFT)
    };
    let mut pool = [0; POOL];
    for (at, slot) in pool.iter_mut().enumerate() {
        *slot = hash(words.get(at).copied().unwrap_or(0));
    }
    for from in 0..POOL {
        for to in 0..POOL {
            if from != to {
                pool[to] = mix(pool[to], hash(pool[from]));
            }
        }
    }
    for &word in words.iter().skip(POOL) {
        for slot in &mut pool {
            *slot = mix(*slot, hash(word));
        }
    }
    pool
}

/// `SeedSequence.generate_state(n, uint32)` of `pool`.
fn generate_state(pool: &[u32; POOL], n: usize) -> Vec<u32> {
    let mut constant = INIT_B;
    (0..n)
        .map(|at| {
            let mut value = pool[at % POOL] ^ constant;
            constant = constant.wrapping_mul(MULT_B);
            value = value.wrapping_mul(constant);
            value ^ (value >> SHIFT)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use rheon_core::TensorSource as _;
    use rheon_weights_safetensors::Safetensors;

    use super::integers;

    /// numpy's own draws, written by `tests/fixtures/generate.py`.
    #[test]
    fn numpys_draws_are_reproduced_at_every_bound_also_where_it_draws_again() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/numpy.safetensors");
        let f = Safetensors::read(&path).unwrap();
        let ints = |name: &str| -> Vec<u64> {
            let view = f.require_any(name).unwrap();
            (view.bytes().as_chunks::<8>().0.iter())
                .map(|&b| u64::from_le_bytes(b))
                .collect()
        };
        let highs = ints("draws.highs");
        assert!(highs.iter().any(|&h| h <= 1 << 32) && highs.iter().any(|&h| h > 1 << 32));
        for high in highs {
            for seed in [0, 1, 2, 3, 10_007] {
                let want = ints(&format!("draws.{high}.{seed}"));
                assert_eq!(
                    integers(seed, high, want.len()).unwrap(),
                    want,
                    "{high} {seed}"
                );
            }
        }
    }
}
