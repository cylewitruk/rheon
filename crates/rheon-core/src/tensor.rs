//! Tensor descriptors.

use crate::DType;

/// Element type and shape of a tensor, without storage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorDesc {
    /// Element type.
    pub dtype: DType,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
}

impl TensorDesc {
    /// Creates a descriptor.
    pub fn new(dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            dtype,
            shape: shape.into(),
        }
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size of the tensor's storage in bytes.
    pub fn byte_len(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_len_is_numel_times_element_size() {
        let desc = TensorDesc::new(DType::BF16, [2, 3, 4]);
        assert_eq!(desc.numel(), 24);
        assert_eq!(desc.byte_len(), 48);
    }

    #[test]
    fn scalar_has_one_element() {
        assert_eq!(TensorDesc::new(DType::F32, []).byte_len(), 4);
    }
}
