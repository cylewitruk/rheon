//! Facade re-exports.
#![cfg(feature = "backend-cpu")]

use rheon::{Backend as _, DType, DeviceBuffer as _, TensorDesc, cpu};

#[test]
fn cpu_backend_through_facade() {
    let buf = cpu::Backend::new()
        .alloc(&TensorDesc::new(DType::F32, [3]))
        .unwrap();
    assert_eq!(buf.byte_len(), 12);
}
