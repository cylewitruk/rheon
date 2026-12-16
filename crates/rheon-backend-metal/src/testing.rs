//! What other crates' tests read of this one's.

use rheon_testing::fixtures::Fixtures;

/// Its fixtures: among them MLX's answers, `mlx_*.safetensors`, which `generate_*.py` make.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}
