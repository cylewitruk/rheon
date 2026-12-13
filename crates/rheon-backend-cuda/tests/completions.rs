//! Completion points: independence, ordering, failure propagation, no unresolved completions.

use common::device;
use rheon_testing::completions_contract;

mod common;

completions_contract!(device(), #[ignore = "needs a CUDA device"]);
