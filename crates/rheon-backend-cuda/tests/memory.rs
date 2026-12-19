//! Buffers, and the host and several queues using the same one.

use common::device;
use rheon_testing::{held_memory_contract, memory_contract, overwrite_contract};

mod common;

memory_contract!(device(), #[ignore = "needs a CUDA device"]);
held_memory_contract!(device(), #[ignore = "needs a CUDA device"]);
overwrite_contract!(device(), #[ignore = "needs a CUDA device"]);
