//! Values of activations, as bytes, how close two sets of them are, and the bytes a call writes.

#![allow(dead_code, reason = "each test uses some of these")]

use half::{bf16, f16};
use rheon_core::{
    Backend, Completion as _, DType, Queue as _, ReadBack, Result, TensorDesc, TensorView,
};

/// Values of every sign and size, the same each time.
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

/// `values` as bytes of `dtype`.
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

/// The values in `bytes` of `dtype`.
pub fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        DType::F32 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        _ => bytes
            .as_chunks()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b).to_f32())
            .collect(),
    }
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

/// The arithmetic's promise, value by value: a NaN where the CPU has one, whatever its payload; elsewhere at most `limit` steps
/// of the type apart, `0` being the same bytes, signed zeros included.
pub fn same(dtype: DType, got: &[u8], want: &[u8], limit: u64, what: &str) {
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

/// How far the device's own `exp` and `tanh` may take a function: `f32` within 4 steps, `bf16` within 1.
pub const fn function_limit(dtype: DType) -> u64 {
    if matches!(dtype, DType::F32) { 4 } else { 1 }
}

/// Checks that `got` is within `part` of the largest finite magnitude of `want`, NaN where it is NaN.
#[track_caller]
pub fn near(name: &str, got: &[f32], want: &[f32], part: f32) {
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

/// `values` of `dtype` in a new buffer.
pub fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// Records one call into a new buffer of `out`, and gives its bytes.
pub fn output<B: Backend + ReadBack>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut buffer = backend.alloc(out)?;
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    record(&mut batch, &mut buffer)?;
    queue.commit(batch).wait_host()?;
    backend.read_back(&buffer)
}

/// Group `group` of each row of `all`, rows of `groups` groups of `width`.
pub fn group_of<T: Copy>(all: &[T], width: usize, groups: usize, group: usize) -> Vec<T> {
    (all.chunks_exact(width).skip(group).step_by(groups))
        .flatten()
        .copied()
        .collect()
}
