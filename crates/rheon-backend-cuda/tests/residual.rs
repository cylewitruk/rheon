//! Residual streams, plain and hyper-connections, against the CPU's; and rows that don't depend on the others, on the device.

use common::pair;
use rheon_testing::{residual_close_ops, residual_ops};

mod common;

residual_ops!(pair(), #[ignore = "needs a CUDA device"]);
residual_close_ops!(pair(), #[ignore = "needs a CUDA device"]);
