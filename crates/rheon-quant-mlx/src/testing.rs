//! What other crates' tests read of this one's.

use rheon_testing::fixtures::Fixtures;

pub mod affine;
pub mod experts;
pub mod products;

/// Its fixtures: among them MLX's answers on a GPU, `mlx_affine_gpu*.safetensors`, which `generate_gpu*.py` make.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}
