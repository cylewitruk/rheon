//! Starting the backend where there may be no device.

use rheon_backend_cuda::Backend;

/// Without a driver or device, starting fails with an error; it never panics. With one, it starts.
#[test]
fn starting_never_panics() {
    match Backend::new() {
        Ok(_) => {}
        Err(error) => assert!(error.to_string().contains("CUDA"), "{error}"),
    }
}
