//! Norms of rows, as the contract says: a row's bytes the same alone as among others.

#![cfg(target_os = "macos")]

use rheon_backend_metal::Backend;
use rheon_testing::{grouped_norms_contract, norms_contract};

norms_contract!(Backend::new().unwrap());
grouped_norms_contract!(Backend::new().unwrap());
