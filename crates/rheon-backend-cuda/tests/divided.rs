//! Blocks of memory that their user divides.
//!
//! Here a fill runs in pinned host memory, and holds the device's bytes only while they are copied there. So fills that wait for each
//! other, or that work waits for, hold none meanwhile, and these tests don't show that a write that does keeps nobody from other
//! bytes: those beside `memory.rs` do.

use common::device;
use rheon_testing::blocks_contract;

mod common;

blocks_contract!(device(), #[ignore = "needs a CUDA device"]);
