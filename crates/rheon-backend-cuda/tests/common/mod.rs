//! Buffers of bytes.

#![allow(dead_code, reason = "each test uses some of these")]

use rheon_backend_cuda::{Backend, Buffer};
use rheon_core::{Backend as _, DType, TensorDesc, TensorView};

pub fn desc(len: usize) -> TensorDesc {
    TensorDesc::new(DType::U8, [len])
}

/// A buffer holding `bytes`.
pub fn upload(backend: &Backend, bytes: &[u8]) -> Buffer {
    let tensor = TensorView::new(desc(bytes.len()), bytes).unwrap();
    backend.upload(&tensor).unwrap()
}
