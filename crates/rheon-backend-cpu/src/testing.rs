//! What other crates' tests read of this one's.

use rheon_testing::fixtures::Fixtures;

/// Its fixtures: among them DeepSeek-V4.1's pieces, `deepseek_pieces.safetensors`, which `generate_deepseek.py` makes.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}
