//! Reads by picks, as the contract says.

#![cfg(target_os = "macos")]

use rheon_backend_metal::Backend;
use rheon_testing::picked_contract;

picked_contract!(Backend::new().unwrap());
