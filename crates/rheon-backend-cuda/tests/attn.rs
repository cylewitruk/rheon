//! Rotation, gated pools, and reading keys and values, against the CPU's; and rows that don't depend on the others, on the device.

use common::pair;
use rheon_testing::{attn_close_ops, attn_ops};

mod common;

attn_ops!(pair(), #[ignore = "needs a CUDA device"]);
attn_close_ops!(pair(), #[ignore = "needs a CUDA device"]);
