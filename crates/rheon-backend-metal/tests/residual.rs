//! Residual streams, plain and hyper-connections, against the CPU's; and rows that don't depend on the others, on the device.

#![cfg(target_os = "macos")]

use both::pair;
use rheon_testing::residual_ops;

mod both;

residual_ops!(pair());
