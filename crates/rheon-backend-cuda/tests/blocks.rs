//! Rows rounded, or packed, in blocks of small floats, against the CPU's bytes.

use common::pair;
use rheon_testing::{blocks_ops, other_blocks_ops};

mod common;

blocks_ops!(pair(), #[ignore = "needs a CUDA device"]);
other_blocks_ops!(pair(), #[ignore = "needs a CUDA device"]);
