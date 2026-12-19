//! Made-up values, as numbers and as bytes, and how close two sets of them are.

use half::{bf16, f16};
use rheon_core::{DType, TensorDesc, TensorView};

/// The types activations have.
pub const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// [`TYPES`], with the names that fixtures have for them.
pub const NAMED_TYPES: [(&str, DType); 2] = [("float32", DType::F32), ("bfloat16", DType::BF16)];

/// `values` as bytes of `dtype`: `f32`, `bf16` or `f16`.
pub fn bytes(dtype: DType, values: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect(),
        DType::F16 => values
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect(),
        _ => unreachable!("values are f32, bf16 or f16"),
    }
}

/// The values in `bytes` of `dtype`: `f32`, `f16` or `bf16`.
pub fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
    TensorView::new(desc, bytes).unwrap().to_f32s().unwrap()
}

/// The 32-bit words in `bytes`.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks().0.iter();
    words.map(|&w| u32::from_le_bytes(w)).collect()
}

/// The bits of each value.
pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `values`, rounded to `t`, so that a matrix holds what a model of that type would.
pub fn rounded(t: DType, values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| t.round(v)).collect()
}

/// `n` values without a pattern, that `t` can hold, from `seed`.
pub fn mixed(t: DType, n: usize, seed: u16) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + usize::from(seed) * 101 + i * i * 7) % 97;
            t.round(f32::from(u16::try_from(v).unwrap()) / 29.0 - 1.6)
        })
        .collect()
}

/// The sum of the products of `a`'s and `b`'s values, in order.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The logistic function of `v`.
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// The distance between `a` and `b` in steps of `bf16` at the larger's size.
pub fn bf16_steps(a: f32, b: f32) -> f32 {
    let size = a.abs().max(b.abs()).max(f32::MIN_POSITIVE);
    let step = bf16::from_f32(size).to_f32() * 2_f32.powi(-7);
    (a - b).abs() / step
}

/// Whether `got` is within `tolerance` of `want`, relative to the larger of its size and one; or `want` itself, if it isn't finite.
pub fn within(got: f32, want: f32, tolerance: f32) -> bool {
    if !want.is_finite() {
        return got.to_bits() == want.to_bits() || (want.is_nan() && got.is_nan());
    }
    got.is_finite() && (got - want).abs() <= tolerance * want.abs().max(1.0)
}

/// Checks that each value is [`within`] `tolerance` of `want`'s.
#[track_caller]
pub fn near(got: &[f32], want: &[f32], tolerance: f32, case: &str) {
    assert_eq!(got.len(), want.len(), "{case}");
    for (n, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            within(g, w, tolerance),
            "{case}: value {n} is {g} instead of {w}"
        );
    }
}

/// Checks that each value is within `tolerance` of `want`'s, relative to the larger of its size and one.
#[track_caller]
pub fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{got:?} instead of {want:?}"
        );
    }
}

/// `Σ dy · f(x)` in `f64`, and its derivative along each value of `x` by central differences of step `h`.
pub fn numerical(f: &dyn Fn(&[f32]) -> Vec<f32>, x: &[f32], dy: &[f32], h: f32) -> Vec<f32> {
    let loss = |x: &[f32]| -> f64 {
        f(x).iter()
            .zip(dy)
            .map(|(y, d)| f64::from(*y) * f64::from(*d))
            .sum()
    };
    (0..x.len())
        .map(|i| {
            let moved = |by: f32| {
                let mut x = x.to_vec();
                x[i] += by;
                loss(&x)
            };
            #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
            let slope = ((moved(h) - moved(-h)) / f64::from(2.0 * h)) as f32;
            slope
        })
        .collect()
}

/// `n` values of every sign and size, the same each time, from `seed`.
pub fn pattern(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            #[expect(clippy::cast_precision_loss, reason = "a pattern")]
            let unit = (state % 20_001) as f32 / 10_000.0 - 1.0;
            unit * [0.01, 1.0, 30.0][(state % 3) as usize]
        })
        .collect()
}

/// `count` values of `bf16` from a hash of `seed`, mostly within ±4, a few of them `-0`.
pub fn hashed(count: usize, seed: u64) -> Vec<f32> {
    (0..count as u64)
        .map(|i| {
            let h = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ i.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .wrapping_mul(0x94D0_49BB_1331_11EB);
            if h.is_multiple_of(23) {
                return -0.0;
            }
            #[expect(clippy::cast_precision_loss, reason = "a small value")]
            let v = ((h >> 40) % 4096) as f32 / 512.0 - 4.0;
            bf16::from_f32(v).to_f32()
        })
        .collect()
}

/// A maker of `count` made-up values, from a seed, of a size it is given.
pub type Made = fn(usize, usize, f32) -> Vec<f32>;

/// `count` values around zero, up to `most`, from `seed`.
pub fn around(count: usize, seed: usize, most: f32) -> Vec<f32> {
    let mixed = (0..count).map(|i| (seed * 13 + i * 37 + i * i * 7 + i / 11) % 197);
    mixed
        .map(|v| (f32::from(u8::try_from(v).unwrap()) - 98.0) / 98.0 * most)
        .collect()
}

/// `count` values in `[-98, 98] / scale`, from `seed`.
pub fn scaled(count: usize, seed: usize, scale: f32) -> Vec<f32> {
    let values = (0..count).map(|i| u8::try_from((i * seed + count) % 197).unwrap());
    values.map(|v| (f32::from(v) - 98.0) / scale).collect()
}

/// `rows × cols` values that repeat a table of 256, `size` bytes each.
pub fn repeated(table: &[u8], size: usize, rows: usize, cols: usize) -> Vec<u8> {
    let table: Vec<&[u8]> = table.chunks(size).collect();
    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (row * 7 + col * 13) % 256))
        .flat_map(|at| table[at].to_vec())
        .collect()
}

/// The descriptor of `rows` rows of `width` values of `dtype`.
pub fn rows_desc(dtype: DType, rows: usize, width: usize) -> TensorDesc {
    TensorDesc::new(dtype, [rows, width])
}

/// `bytes` as `rows` rows of values of `dtype`.
pub fn rows_view(dtype: DType, rows: usize, bytes: &[u8]) -> TensorView<'_> {
    let width = bytes.len() / dtype.size_bytes() / rows;
    TensorView::new(rows_desc(dtype, rows, width), bytes).unwrap()
}

/// Group `group` of each row of `all`, rows of `groups` groups of `width`.
pub fn group_of<T: Copy>(all: &[T], width: usize, groups: usize, group: usize) -> Vec<T> {
    (all.chunks_exact(width).skip(group).step_by(groups))
        .flatten()
        .copied()
        .collect()
}

/// Steps between two values of a type, counted in the order of their bits: 0 if equal, and -0 is a step from +0.
pub fn steps(dtype: DType, a: f32, b: f32) -> u64 {
    let ordered = |v: f32| -> i64 {
        let bits = if dtype == DType::F32 {
            i64::from(v.to_bits())
        } else {
            i64::from(bf16::from_f32(v).to_bits())
        };
        let sign = if dtype == DType::F32 {
            1 << 31
        } else {
            1 << 15
        };
        if bits & sign == 0 {
            bits
        } else {
            -(bits & (sign - 1)) - 1
        }
    };
    ordered(a).abs_diff(ordered(b))
}

/// How far a device's own `exp` and `tanh` may take a function: `f32` within 4 steps, `bf16` within 1.
pub const fn function_limit(dtype: DType) -> u64 {
    if matches!(dtype, DType::F32) { 4 } else { 1 }
}

/// Checks the arithmetic's promise, value by value: a NaN where `want` has one, whatever its payload; elsewhere at most `limit`
/// [`steps`] of the type apart, `0` being the same bytes, signed zeros included.
#[track_caller]
pub fn within_steps(dtype: DType, got: &[u8], want: &[u8], limit: u64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (g, w)) in floats(dtype, got)
        .into_iter()
        .zip(floats(dtype, want))
        .enumerate()
    {
        let ok = if w.is_nan() {
            g.is_nan()
        } else {
            !g.is_nan() && steps(dtype, g, w) <= limit
        };
        assert!(ok, "{what}: value {i}: {g} against {w}");
    }
}

/// Checks that `got` is `want`, value by value of `dtype`, and says where they differ.
#[track_caller]
pub fn same(name: &str, got: &[u8], want: &[u8], dtype: DType) {
    assert_eq!(got.len(), want.len(), "{name}");
    let size = dtype.size_bytes();
    let wrong: Vec<_> = got
        .chunks(size)
        .zip(want.chunks(size))
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len() / size,
        wrong[0]
    );
}

/// Checks that `got` is within `part` of the largest finite magnitude of `want`, NaN where it is NaN.
#[track_caller]
pub fn near_largest(name: &str, got: &[f32], want: &[f32], part: f32) {
    assert_eq!(got.len(), want.len(), "{name}");
    let finite = want.iter().filter(|v| v.is_finite());
    let most = part * finite.fold(0.0_f32, |largest, v| largest.max(v.abs()));
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
        assert!(
            same || (got - want).abs() <= most,
            "{name}, {at}: {got} instead of {want}"
        );
    }
}

/// Checks that `got` is within a 32nd of `want`'s largest value of it, value by value of `dtype`: what a layer of several
/// functions of a device's own keeps.
#[track_caller]
pub fn close_to_largest(what: &str, dtype: DType, got: &[u8], want: &[u8]) {
    let (got, want) = (floats(dtype, got), floats(dtype, want));
    assert_eq!(got.len(), want.len(), "{what}");
    let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= largest / 32.0,
            "{what}: value {i}: {g} instead of {w}"
        );
    }
}
