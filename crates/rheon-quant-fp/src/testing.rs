//! What other crates' tests read of this one's.

use rheon_testing::fixtures::Fixtures;

/// Its fixtures: among them `block_floats.safetensors`, a checkpoint of DeepSeek-V4.1's stored types, which `generate.py` makes.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}
