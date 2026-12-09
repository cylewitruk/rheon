//! Tensor descriptors and host views.

use std::{borrow::Cow, collections::BTreeMap, ops::Range, sync::Arc};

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

    /// A tensor of `shape` whose values, of a type without a [`DType`], take `size` bytes each, as bytes: [`DType::U8`], its last
    /// dimension times `size`. `None` if that overflows.
    pub fn of_bytes(shape: &[usize], size: usize) -> Option<Self> {
        let Some((&last, outer)) = shape.split_last() else {
            return Some(Self::new(DType::U8, [size]));
        };
        Some(Self::new(
            DType::U8,
            [outer, &[last.checked_mul(size)?]].concat(),
        ))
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

/// Tensors by name, with free-form metadata, as one file holds them, in host memory: what a file is written from and read into.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorFile {
    /// Each tensor's descriptor and bytes, by name.
    pub tensors: BTreeMap<String, (TensorDesc, Vec<u8>)>,
    /// The file's metadata.
    pub metadata: BTreeMap<String, String>,
}

impl TensorFile {
    /// Adds tensor `name` of `desc` and `bytes`. Fails unless `bytes` hold `desc`'s values, or if it has a tensor of that name.
    pub fn insert(&mut self, name: String, desc: TensorDesc, bytes: Vec<u8>) -> Result<()> {
        desc.check_bytes(bytes.len())?;
        if self.tensors.contains_key(&name) {
            return Err(Error::InvalidConfig(format!("two tensors named {name}")));
        }
        self.tensors.insert(name, (desc, bytes));
        Ok(())
    }
}

impl TensorSource for TensorFile {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.tensors.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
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

    /// The tensor named `name`, typed as [`tensor`](Self::tensor) gives it, or else one of a type without a [`DType`], as its bytes
    /// ([`TensorDesc::of_bytes`]); an empty one's values counted a byte each, as its bytes don't say.
    fn any(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensor(name).or_else(|| {
            let (_, shape, bytes) = self.raw(name)?;
            let values = shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d))?;
            let size = bytes.len().checked_div(values).unwrap_or(1);
            TensorView::new(TensorDesc::of_bytes(shape, size)?, bytes).ok()
        })
    }

    /// The tensor named `name` as [`any`](Self::any) gives it. Fails if there is none.
    fn require_any(&self, name: &str) -> Result<TensorView<'_>> {
        self.any(name)
            .ok_or_else(|| Error::InvalidConfig(format!("no tensor named {name}")))
    }

    /// The tensor named `name`, if there is one of a type that has no [`DType`]: its type as stored, its shape and its bytes. By
    /// default, there is none.
    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        let _ = name;
        None
    }
}

/// A source that another holds: shared, e.g. one mapped checkpoint that both a model and an expert reader use, or borrowed.
macro_rules! forward {
    ($holder:ty) => {
        impl<T: TensorSource + ?Sized> TensorSource for $holder {
            fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
                (**self).tensor(name)
            }

            fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
                (**self).stored(name)
            }

            fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
                (**self).raw(name)
            }
        }
    };
}

forward!(Arc<T>);
forward!(&T);

/// A source that may be absent, then without tensors.
impl<T: TensorSource> TensorSource for Option<T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.as_ref()?.tensor(name)
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.as_ref()
            .map_or(Cow::Borrowed(name), |source| source.stored(name))
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.as_ref()?.raw(name)
    }
}

/// The tensors of `0`, then of `1` for names `0` lacks: e.g. a checkpoint's quantized experts in a folder of their own, and the rest. A
/// name in `0` hides the same name in `1`, typed or raw.
#[derive(Clone, Debug)]
pub struct Layered<A, B>(pub A, pub B);

impl<A: TensorSource, B: TensorSource> Layered<A, B> {
    /// Whether `0` holds `name`, a tensor or a matrix whose `name.weight` is one.
    fn first_has(&self, name: &str) -> bool {
        let weight = format!("{name}.weight");
        self.0.tensor(name).is_some()
            || self.0.raw(name).is_some()
            || self.0.tensor(&weight).is_some()
            || self.0.raw(&weight).is_some()
    }
}

impl<A: TensorSource, B: TensorSource> TensorSource for Layered<A, B> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        match self.0.tensor(name) {
            Some(view) => Some(view),
            None if self.0.raw(name).is_some() => None,
            None => self.1.tensor(name),
        }
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        if self.first_has(name) {
            self.0.stored(name)
        } else {
            self.1.stored(name)
        }
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        match self.0.raw(name) {
            Some(raw) => Some(raw),
            None if self.0.tensor(name).is_some() => None,
            None => self.1.raw(name),
        }
    }
}

/// Tensors known by their descriptors alone, as another host's checkpoint has them, and the names their matrices are stored under: for
/// building catalogs, which read no values. Their bytes read as zeros.
#[derive(Debug, Default)]
pub struct Described {
    descs: BTreeMap<String, TensorDesc>,
    stored: BTreeMap<String, String>,
    /// As many zeros as the largest tensor has bytes.
    zeros: Vec<u8>,
}

impl Described {
    /// Tensors with these names and descriptors, of matrices stored under these names (each matrix's, by its own); a matrix not named
    /// is stored under its own.
    pub fn new(
        descs: impl IntoIterator<Item = (String, TensorDesc)>,
        stored: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        let descs: BTreeMap<_, _> = descs.into_iter().collect();
        let most = descs
            .values()
            .filter_map(TensorDesc::checked_byte_len)
            .max();
        Self {
            zeros: vec![0; most.unwrap_or(0)],
            stored: stored.into_iter().collect(),
            descs,
        }
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.descs.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.descs.is_empty()
    }
}

impl TensorSource for Described {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let desc = self.descs.get(name)?;
        let bytes = self.zeros.get(..desc.checked_byte_len()?)?;
        TensorView::new(desc.clone(), bytes).ok()
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.stored
            .get(name)
            .map_or(Cow::Borrowed(name), |stored| Cow::Owned(stored.clone()))
    }
}

/// Decodes each `N`-byte element.
fn decode<const N: usize>(bytes: &[u8], element: impl Fn([u8; N]) -> f32) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|&b| element(b)).collect()
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::HashMap};

    use super::*;

    /// Tensors of one byte, each its source's mark, whose stored names carry the mark; and raw ones of the mark, of type `X`.
    struct Marked(
        u8,
        HashMap<&'static str, [u8; 1]>,
        HashMap<&'static str, [u8; 1]>,
    );

    impl Marked {
        fn new(mark: u8, names: &[&'static str], raw: &[&'static str]) -> Self {
            let marked = |names: &[&'static str]| names.iter().map(|&n| (n, [mark])).collect();
            Self(mark, marked(names), marked(raw))
        }
    }

    impl TensorSource for Marked {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let bytes = self.1.get(name)?;
            TensorView::new(TensorDesc::new(DType::U8, [1]), bytes).ok()
        }

        fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
            Cow::Owned(format!("{}:{name}", self.0))
        }

        fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
            self.2
                .get(name)
                .map(|bytes| ("X", [1].as_slice(), bytes.as_slice()))
        }
    }

    #[test]
    fn layered_sources_read_the_first_then_the_second() {
        let layered = Layered(
            Marked::new(1, &["a", "m.weight", "t"], &["r", "w.weight"]),
            Marked::new(2, &["a", "b", "n.weight", "r"], &["s", "t"]),
        );
        let mark = |name| layered.tensor(name).map(|view| view.bytes()[0]);
        let raw = |name| layered.raw(name).map(|(_, _, bytes)| bytes[0]);
        assert_eq!((mark("a"), mark("b"), mark("c")), (Some(1), Some(2), None));
        // A name in the first hides the second's, typed or raw, either way round.
        assert_eq!((mark("r"), raw("r")), (None, Some(1)));
        assert_eq!((mark("t"), raw("t")), (Some(1), None));
        assert_eq!((mark("s"), raw("s")), (None, Some(2)));
        // A matrix is stored where its weight is.
        assert_eq!(layered.stored("m"), "1:m");
        assert_eq!(layered.stored("w"), "1:w");
        assert_eq!(layered.stored("n"), "2:n");
        assert_eq!(layered.stored("b"), "2:b");
    }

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

    #[test]
    fn described_tensors_have_their_descriptors_and_zeros() {
        let described = Described::new(
            [
                ("a".to_owned(), TensorDesc::new(DType::U32, [2, 3])),
                ("b".to_owned(), TensorDesc::new(DType::BF16, [5])),
            ],
            [("m".to_owned(), "stack.m".to_owned())],
        );
        assert_eq!(described.stored("m"), "stack.m");
        assert_eq!(described.stored("n"), "n");
        let a = described.tensor("a").unwrap();
        assert_eq!(a.desc(), &TensorDesc::new(DType::U32, [2, 3]));
        assert_eq!(a.bytes(), &[0; 24]);
        assert_eq!(described.tensor("b").unwrap().bytes().len(), 10);
        assert!(described.tensor("c").is_none());
        assert_eq!(described.len(), 2);
    }
}
