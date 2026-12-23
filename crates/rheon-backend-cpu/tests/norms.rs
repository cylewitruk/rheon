//! Norms of rows, as the contract says: a row's bytes the same alone as among others.

use rheon_backend_cpu::Backend;
use rheon_testing::{grouped_norms_contract, norms_contract};

norms_contract!(Backend::new());
grouped_norms_contract!(Backend::new());
