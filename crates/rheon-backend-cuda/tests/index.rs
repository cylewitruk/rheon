//! An index of weighted heads and its picks against the CPU's bytes.

use common::pair;
use rheon_testing::index_ops;

mod common;

index_ops!(pair(), #[ignore = "needs a CUDA device"]);
