//! Tables that kernels read: values uploaded from the host for one call.

use rheon_core::{DType, Result, TensorDesc, TensorView, backend::Backend as _};

use crate::{Backend, Buffer};

/// A value of a table that kernels read.
pub trait Word: Copy {
    /// Adds its little-endian bytes to `out`.
    fn put(self, out: &mut Vec<u8>);
}

macro_rules! word {
    ($($t:ty),*) => {$(
        impl Word for $t {
            fn put(self, out: &mut Vec<u8>) {
                out.extend(self.to_le_bytes());
            }
        }
    )*};
}

word!(u32, u64, f32);

/// A buffer of `values`.
pub fn table<V: Word>(backend: &Backend, values: &[V]) -> Result<Buffer> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for v in values {
        v.put(&mut bytes);
    }
    backend.upload(&TensorView::new(
        TensorDesc::new(DType::U8, [bytes.len()]),
        &bytes,
    )?)
}
