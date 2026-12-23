//! Feed-forward layers, as the contract says: a row's bytes the same alone as among others.

#![cfg(target_os = "macos")]

use rheon_backend_metal::Backend;
use rheon_testing::feeds_contract;

feeds_contract!(Backend::new().unwrap());
