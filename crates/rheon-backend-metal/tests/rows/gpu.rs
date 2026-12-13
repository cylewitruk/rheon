//! Comparisons with MLX's stored answers that differ on other kinds of GPU. The kernels on these paths use `exp`; what differs
//! isn't isolated yet.
//!
//! Elsewhere, the limits are provisional. They are relative to the largest value, so they catch regressions and say little about
//! small values. Accuracy tests replace them.

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};
use rheon_core::DType;
use rheon_testing::values::floats;
pub use rheon_testing::values::near_largest as near;

/// Whether this is the kind of GPU that the fixtures come from.
pub fn measured() -> bool {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    device.architecture().name().to_string() == "applegpu_g16s"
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
    let part = if dtype == DType::F32 {
        1e-4
    } else {
        1.0 / 64.0
    };
    near(name, &floats(dtype, got), &floats(dtype, want), part);
}
