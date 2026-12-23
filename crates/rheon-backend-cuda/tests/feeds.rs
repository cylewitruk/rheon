//! Feed-forward layers, as the contract says: a row's bytes the same alone as among others.

use rheon_backend_cuda::Backend;
use rheon_testing::feeds_contract;

feeds_contract!(Backend::new().unwrap(), #[ignore = "needs a CUDA device"]);
