//! Tensor descriptors and host views.

use std::{borrow::Cow, ops::Range, sync::Arc};

use half::{bf16, f16};

use crate::{DType, Error, Result};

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
        if self.shape.contains(&0) {
            return 0;
        }
        self.shape.iter().product()
    }

    /// Size of the tensor's storage in bytes.
    pub fn byte_len(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }

    /// Size of the tensor's storage in bytes, or `None` if it overflows. For shapes that come from outside,
    /// such as a file header.
    pub fn checked_byte_len(&self) -> Option<usize> {
        if self.shape.contains(&0) {
            return Some(0);
        }
        self.shape
            .iter()
            .try_fold(self.dtype.size_bytes(), |len, &dim| len.checked_mul(dim))
    }

    /// Rows of `width` values of type `dtype` in `len` bytes. Fails unless they fill them and there is at least one.
    pub fn count_rows(dtype: DType, width: usize, len: usize) -> Result<usize> {
        let row = width.checked_mul(dtype.size_bytes()).unwrap_or(0);
        match len.checked_div(row) {
            Some(rows) if rows > 0 && rows * row == len => Ok(rows),
            _ => Err(Error::Shape(format!(
                "{len} bytes don't hold rows of {width} {dtype:?}"
            ))),
        }
    }

    /// Checks that storage of `len` bytes fits the tensor exactly.
    pub fn check_bytes(&self, len: usize) -> Result<()> {
        if self.checked_byte_len() == Some(len) {
            Ok(())
        } else {
            Err(Error::Shape(format!("{len} bytes for {self:?}")))
        }
    }
}

/// A tensor's descriptor and its bytes in host memory, little-endian and row-major, borrowed from wherever
/// they live (a mapped checkpoint, a staging buffer). The bytes always match the descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorView<'a> {
    desc: TensorDesc,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// A view of `bytes` as `desc`. Fails unless there are exactly as many bytes as `desc` needs.
    pub fn new(desc: TensorDesc, bytes: &'a [u8]) -> Result<Self> {
        desc.check_bytes(bytes.len())?;
        Ok(Self { desc, bytes })
    }

    /// Element type and shape.
    pub const fn desc(&self) -> &TensorDesc {
        &self.desc
    }

    /// The tensor's bytes.
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The values of an `f32`, `f16` or `bf16` tensor, exactly.
    pub fn to_f32s(&self) -> Result<Vec<f32>> {
        Ok(match self.desc.dtype {
            DType::F32 => decode(self.bytes, f32::from_le_bytes),
            DType::F16 => decode(self.bytes, |b| f16::from_le_bytes(b).to_f32()),
            DType::BF16 => decode(self.bytes, |b| bf16::from_le_bytes(b).to_f32()),
            dtype => {
                return Err(Error::Shape(format!(
                    "expected f32, f16 or bf16, not {dtype:?}"
                )));
            }
        })
    }

    /// Entries `range` along the first dimension, without copying.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let Some((&n, rest)) = self.desc.shape.split_first() else {
            return Err(Error::Shape("can't slice a scalar".into()));
        };
        if range.start > range.end || range.end > n {
            return Err(Error::Shape(format!("entries {range:?} of {n}")));
        }
        let len = self.bytes.len().checked_div(n).unwrap_or(0);
        let shape = [&[range.len()], rest].concat();
        Self::new(
            TensorDesc::new(self.desc.dtype, shape),
            &self.bytes[range.start * len..range.end * len],
        )
    }

    /// Entry `i` along the first dimension, without copying: one expert of a stacked `[experts, …]` tensor.
    pub fn index(&self, i: usize) -> Result<Self> {
        let Some((&n, rest)) = self.desc.shape.split_first() else {
            return Err(Error::Shape("can't index a scalar".into()));
        };
        if i >= n {
            return Err(Error::Shape(format!("index {i} of {n} entries")));
        }
        let len = self.bytes.len() / n;
        Self::new(
            TensorDesc::new(self.desc.dtype, rest),
            &self.bytes[i * len..(i + 1) * len],
        )
    }
}

/// Host tensors by name: a checkpoint, or tensors made up in memory.
pub trait TensorSource {
    /// The tensor named `name`, if there is one.
    fn tensor(&self, name: &str) -> Option<TensorView<'_>>;

    /// The tensor named `name`. Fails if there is none.
    fn require(&self, name: &str) -> Result<TensorView<'_>> {
        self.tensor(name)
            .ok_or_else(|| Error::InvalidConfig(format!("no tensor named {name}")))
    }

    /// The name that `name`, of a tensor or a matrix, is stored under, as a checkpoint's settings name it. By default, itself.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        Cow::Borrowed(name)
    }
}

/// A shared source, e.g. one mapped checkpoint that both a model and an expert reader use.
impl<T: TensorSource + ?Sized> TensorSource for Arc<T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        (**self).tensor(name)
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        (**self).stored(name)
    }
}

/// Decodes each `N`-byte element.
fn decode<const N: usize>(bytes: &[u8], element: impl Fn([u8; N]) -> f32) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|&b| element(b)).collect()
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn byte_len_is_numel_times_element_size() {
        let desc = TensorDesc::new(DType::BF16, [2, 3, 4]);
        assert_eq!(desc.numel(), 24);
        assert_eq!(desc.byte_len(), 48);
        assert_eq!(desc.checked_byte_len(), Some(48));
    }

    #[test]
    fn rows_fill_their_bytes() {
        assert_eq!(TensorDesc::count_rows(DType::BF16, 3, 12).unwrap(), 2);
        for (width, len) in [(3, 0), (3, 11), (0, 12), (usize::MAX, 12)] {
            assert_matches!(
                TensorDesc::count_rows(DType::BF16, width, len),
                Err(Error::Shape(_))
            );
        }
    }

    #[test]
    fn scalar_has_one_element() {
        assert_eq!(TensorDesc::new(DType::F32, []).byte_len(), 4);
    }

    #[test]
    fn overflowing_shapes_have_no_byte_len() {
        assert_eq!(
            TensorDesc::new(DType::F32, [usize::MAX, 2]).checked_byte_len(),
            None
        );
    }

    #[test]
    fn a_zero_dimension_means_no_bytes() {
        let desc = TensorDesc::new(DType::F32, [usize::MAX, 2, 0]);
        assert_eq!(desc.numel(), 0);
        assert_eq!(desc.byte_len(), 0);
        assert_eq!(desc.checked_byte_len(), Some(0));
        let view = TensorView::new(desc, &[]).unwrap();
        assert_eq!(view.index(usize::MAX - 1).unwrap().desc().shape, [2, 0]);
    }

    #[test]
    fn view_needs_exactly_the_bytes_its_shape_takes() {
        let desc = TensorDesc::new(DType::U8, [2, 2]);
        assert_matches!(TensorView::new(desc.clone(), &[0; 3]), Err(Error::Shape(_)));
        assert_matches!(TensorView::new(desc.clone(), &[0; 5]), Err(Error::Shape(_)));
        assert_eq!(
            TensorView::new(desc, &[1, 2, 3, 4]).unwrap().bytes().len(),
            4
        );
    }

    #[test]
    fn slice_narrows_the_first_dimension() {
        let view =
            TensorView::new(TensorDesc::new(DType::U8, [3, 2]), &[1, 2, 3, 4, 5, 6]).unwrap();
        let last = view.slice(1..3).unwrap();
        assert_eq!(last.desc().shape, [2, 2]);
        assert_eq!(last.bytes(), [3, 4, 5, 6]);
        assert_eq!(view.slice(3..3).unwrap().desc().shape, [0, 2]);
        assert_matches!(view.slice(2..4), Err(Error::Shape(_)));
        assert_matches!(view.index(0).unwrap().slice(0..3), Err(Error::Shape(_)));
    }

    #[test]
    fn floats_decode_exactly() {
        let bytes = bf16::from_f32(1.5).to_le_bytes();
        let view = TensorView::new(TensorDesc::new(DType::BF16, [1]), &bytes).unwrap();
        assert_eq!(view.to_f32s().unwrap(), [1.5]);
        let bytes = [0; 4];
        let view = TensorView::new(TensorDesc::new(DType::U32, [1]), &bytes).unwrap();
        assert_matches!(view.to_f32s(), Err(Error::Shape(_)));
    }

    #[test]
    fn index_selects_along_the_first_dimension() {
        let view =
            TensorView::new(TensorDesc::new(DType::U8, [2, 3]), &[1, 2, 3, 4, 5, 6]).unwrap();
        let second = view.index(1).unwrap();
        assert_eq!(second.desc().shape, [3]);
        assert_eq!(second.bytes(), [4, 5, 6]);
        assert_matches!(view.index(2), Err(Error::Shape(_)));
        assert_matches!(second.index(0).unwrap().index(0), Err(Error::Shape(_)));
    }
}
