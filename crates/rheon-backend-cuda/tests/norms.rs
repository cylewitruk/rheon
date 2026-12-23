//! Norms of rows, as the contract says: a row's bytes the same alone as among others.

use rheon_backend_cuda::Backend;
use rheon_testing::norms_contract;

norms_contract!(Backend::new().unwrap(), #[ignore = "needs a CUDA device"]);
