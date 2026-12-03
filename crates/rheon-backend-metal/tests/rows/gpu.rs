//! Comparisons with MLX's stored answers that differ on other kinds of GPU. The kernels on these paths use `exp`; what differs
//! isn't isolated yet.
//!
//! Elsewhere, the limits are provisional. They are relative to the largest value, so they catch regressions and say little about
//! small values. Accuracy tests replace them.

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};
use rheon_core::{DType, TensorDesc, TensorView};

/// Whether this is the kind of GPU that the fixtures come from.
pub fn measured() -> bool {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    device.architecture().name().to_string() == "applegpu_g16s"
}

/// Checks that `got` is within `part` of the largest of `want`.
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

/// Checks that `got` is MLX's answer `want`: every byte on the kind of GPU that `want` comes from, and near it elsewhere.
#[track_caller]
pub fn like_mlx(name: &str, got: &[u8], want: &[u8], dtype: DType) {
    assert_eq!(got.len(), want.len(), "{name}");
    if measured() {
        let size = dtype.size_bytes();
        let pairs = got.chunks(size).zip(want.chunks(size));
        let wrong = pairs.filter(|(got, want)| got != want).count();
        assert_eq!(wrong, 0, "{name}: of {}", got.len() / size);
        return;
    }
    let floats = |bytes: &[u8]| {
        let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
        TensorView::new(desc, bytes).unwrap().to_f32s().unwrap()
    };
    let part = if dtype == DType::F32 {
        1e-4
    } else {
        1.0 / 64.0
    };
    near(name, &floats(got), &floats(want), part);
}
