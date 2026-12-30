//! Choosing one of the GPUs that the driver lists.
#![cfg(target_os = "linux")]

use rheon_backend_vulkan::Backend;
use rheon_devices::{GpuChoice, GpuError};
use rheon_testing::cause;

#[test]
#[ignore = "needs a Vulkan device"]
fn a_real_gpu_is_opened_by_its_uuid_and_kind() {
    // A number that no GPU has returns the driver's list.
    let error = Backend::on(usize::MAX).unwrap_err();
    let GpuError::NotFound { found, .. } = cause(&error) else {
        panic!("{error}");
    };

    let first = Backend::new().unwrap().adapter().uuid;
    assert_eq!(found[0].uuid, Some(first));

    let kind = found[0].kind.expect("a kind");
    for choice in [GpuChoice::Uuid(first), GpuChoice::Kind(kind)] {
        // Two drivers may list one GPU, and a computer may have several of a kind.
        match choice.among(found.clone()) {
            Ok(_) => assert_eq!(Backend::on(choice).unwrap().adapter().uuid, first),
            Err(expected) => {
                let error = Backend::on(choice).unwrap_err();
                assert_eq!(cause::<GpuError>(&error), &expected);
            }
        }
    }
}
