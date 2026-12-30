//! Starting the backend where there may be no device.

use rheon_backend_cuda::Backend;
use rheon_core::Error;
use std::assert_matches;

/// Without a driver or device, starting fails with an error; it never panics. With one, it starts.
#[test]
fn starting_never_panics() {
    if let Err(error) = Backend::new() {
        assert_matches!(
            error.primary(),
            Error::Operation(_)
                | Error::Capability(_)
                | Error::DeviceLost(_)
                // The driver lists no device.
                | Error::Request(_)
        );
    }
}
