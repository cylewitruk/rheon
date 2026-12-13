//! Buffers behind each other in one memory.

use common::device;
use rheon_testing::behind_contract;

mod common;

behind_contract!(device(), #[ignore = "needs a CUDA device"]);
