//! Tensor descriptors and host views.

use std::{borrow::Cow, collections::BTreeMap, iter, ops::Range, sync::Arc};

use half::{bf16, f16};

use crate::{DType, Error, Result};

/// Tensor storage, addressing and lookup failures.
#[derive(Debug, thiserror::Error)]
pub enum TensorError {
    /// The byte count overflows.
    #[error("{desc:?} is too large")]
    StorageOverflow {
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The buffer does not contain whole nonempty rows.
    #[error("{len} bytes don't hold rows of {width} {dtype:?}")]
    IncompleteRows {
        /// Requested length.
        len: usize,
        /// Row width.
        width: usize,
        /// Element type.
        dtype: DType,
    },
    /// The buffer size differs from the descriptor.
    #[error("{len} bytes for {desc:?}")]
    StorageLength {
        /// Requested length.
        len: usize,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The data cannot be read as floating point.
    #[error("expected f32, f16 or bf16, not {dtype:?}")]
    NotFloat {
        /// Element type.
        dtype: DType,
    },
    /// A scalar has no rows to slice.
    #[error("can't slice a scalar")]
    ScalarSlice,
    /// The requested rows are out of bounds.
    #[error("entries {range:?} of {entries}")]
    Slice {
        /// Requested range.
        range: Range<usize>,
        /// Available entries.
        entries: usize,
    },
    /// A scalar has no rows to index.
    #[error("can't index a scalar")]
    ScalarIndex,
    /// The index is out of bounds.
    #[error("index {index} of {entries} entries")]
    Index {
        /// Requested index.
        index: usize,
        /// Available entries.
        entries: usize,
    },
    /// The name is already present.
    #[error("two tensors named {name}")]
    Duplicate {
        /// Name in the input.
        name: String,
    },
    /// The requested tensor is absent.
    #[error("no tensor named {name}")]
    Missing {
        /// Name in the input.
        name: String,
    },
}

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

    /// The same, failing if it overflows: for memory to allocate.
    pub fn try_byte_len(&self) -> Result<usize> {
        let len = self.checked_byte_len();
        len.ok_or_else(|| Error::mismatch(TensorError::StorageOverflow { desc: self.clone() }))
    }

    /// Rows of `width` values of type `dtype` in `len` bytes. Fails unless they fill them and there is at least one.
    pub fn count_rows(dtype: DType, width: usize, len: usize) -> Result<usize> {
        let row = width.checked_mul(dtype.size_bytes()).unwrap_or(0);
        match len.checked_div(row) {
            Some(rows) if rows > 0 && rows * row == len => Ok(rows),
            _ => Err(Error::mismatch(TensorError::IncompleteRows {
                len,
                width,
                dtype,
            })),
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
            Err(Error::mismatch(TensorError::StorageLength {
                len,
                desc: self.clone(),
            }))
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
        let mut values = Vec::new();
        self.extend_f32s(&mut values)?;
        Ok(values)
    }

    /// Appends the values that [`to_f32s`](Self::to_f32s) returns to `values`.
    pub fn extend_f32s(&self, values: &mut Vec<f32>) -> Result<()> {
        match self.desc.dtype {
            DType::F32 => decode(self.bytes, f32::from_le_bytes, values),
            DType::F16 => decode(self.bytes, |b| f16::from_le_bytes(b).to_f32(), values),
            DType::BF16 => decode(self.bytes, |b| bf16::from_le_bytes(b).to_f32(), values),
            dtype => return Err(Error::mismatch(TensorError::NotFloat { dtype })),
        }
        Ok(())
    }

    /// Entries `range` along the first dimension, without copying.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let Some((&n, rest)) = self.desc.shape.split_first() else {
            return Err(Error::mismatch(TensorError::ScalarSlice));
        };
        if range.start > range.end || range.end > n {
            return Err(Error::mismatch(TensorError::Slice { range, entries: n }));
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
            return Err(Error::mismatch(TensorError::ScalarIndex));
        };
        if i >= n {
            return Err(Error::mismatch(TensorError::Index {
                index: i,
                entries: n,
            }));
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
            return Err(Error::request(TensorError::Duplicate { name }));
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

/// Numbers of a matrix's quantization, by the names that files' metadata gives them.
pub type Numbers = BTreeMap<String, String>;

/// Host tensors by name: a checkpoint, or tensors made up in memory.
pub trait TensorSource {
    /// The tensor named `name`, if there is one.
    fn tensor(&self, name: &str) -> Option<TensorView<'_>>;

    /// The tensor named `name`. Fails if there is none.
    fn require(&self, name: &str) -> Result<TensorView<'_>> {
        self.tensor(name)
            .ok_or_else(|| Error::request(TensorError::Missing { name: name.into() }))
    }

    /// The name that `name`, of a tensor or a matrix, is stored under, as a checkpoint's settings name it. By default, itself.
    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        Cow::Borrowed(name)
    }

    /// The names that a checkpoint's settings may call the matrix `name` by, the one that counts first: its own, then those it is
    /// [stored](Self::stored) under.
    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        vec![Cow::Borrowed(name), self.stored(name)]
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
            .ok_or_else(|| Error::request(TensorError::Missing { name: name.into() }))
    }

    /// The tensor named `name`, if there is one of a type that has no [`DType`]: its type as stored, its shape and its bytes. By
    /// default, there is none.
    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        let _ = name;
        None
    }

    /// The numbers of the quantization of matrix `name`, where the source knows them apart from its tensors, as a description of another
    /// rank's does. By default, it knows none.
    fn numbers(&self, name: &str) -> Option<&Numbers> {
        let _ = name;
        None
    }
}

/// A checkpoint's tensors, which it can list.
pub trait Listed: TensorSource {
    /// Every tensor's name, of any type, in no particular order.
    fn names(&self) -> impl Iterator<Item = &str>;

    /// Each of its files' metadata.
    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>>;
}

/// One file.
impl Listed for TensorFile {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
        iter::once(&self.metadata)
    }
}

/// A source that another holds: shared, e.g. one mapped checkpoint that both a model and an expert reader use, or borrowed; listed as
/// what it holds is.
macro_rules! forward {
    ($holder:ty) => {
        impl<T: TensorSource + ?Sized> TensorSource for $holder {
            fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
                (**self).tensor(name)
            }

            fn require(&self, name: &str) -> Result<TensorView<'_>> {
                (**self).require(name)
            }

            fn any(&self, name: &str) -> Option<TensorView<'_>> {
                (**self).any(name)
            }

            fn require_any(&self, name: &str) -> Result<TensorView<'_>> {
                (**self).require_any(name)
            }

            fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
                (**self).stored(name)
            }

            fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
                (**self).called(name)
            }

            fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
                (**self).raw(name)
            }

            fn numbers(&self, name: &str) -> Option<&Numbers> {
                (**self).numbers(name)
            }
        }

        impl<T: Listed + ?Sized> Listed for $holder {
            fn names(&self) -> impl Iterator<Item = &str> {
                (**self).names()
            }

            fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
                (**self).metadata()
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

    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        match self {
            Some(source) => source.called(name),
            None => vec![Cow::Borrowed(name), Cow::Borrowed(name)],
        }
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.as_ref()?.raw(name)
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        self.as_ref()?.numbers(name)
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

    /// As `0` may, then as `1`.
    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        let mut called = self.0.called(name);
        called.extend(self.1.called(name));
        called
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        match self.0.raw(name) {
            Some(raw) => Some(raw),
            None if self.0.tensor(name).is_some() => None,
            None => self.1.raw(name),
        }
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        if self.first_has(name) {
            self.0.numbers(name)
        } else {
            self.1.numbers(name)
        }
    }
}

/// Tensors known by their descriptors alone, as another host's checkpoint has them, and their quantization's numbers: for building
/// catalogs, which read no values. Their bytes read as zeros.
#[derive(Debug, Default)]
pub struct Described {
    descs: BTreeMap<String, TensorDesc>,
    /// Of those of a type without a [`DType`], its name.
    raw: BTreeMap<String, String>,
    /// By matrix.
    numbers: BTreeMap<String, Numbers>,
    /// As many zeros as the largest tensor has bytes.
    zeros: Vec<u8>,
}

impl Described {
    /// Tensors with these names and descriptors.
    pub fn new(descs: impl IntoIterator<Item = (String, TensorDesc)>) -> Self {
        let descs: BTreeMap<_, _> = descs.into_iter().collect();
        let most = descs
            .values()
            .filter_map(TensorDesc::checked_byte_len)
            .max();
        Self {
            zeros: vec![0; most.unwrap_or(0)],
            descs,
            ..Self::default()
        }
    }

    /// The same, where each tensor named is of the type named beside it, which has no [`DType`] and whose values take a byte each.
    #[must_use]
    pub fn with_raw(mut self, types: impl IntoIterator<Item = (String, String)>) -> Self {
        self.raw.extend(types);
        self
    }

    /// The same, where each matrix named has the numbers beside it ([`TensorSource::numbers`]).
    #[must_use]
    pub fn with_numbers(mut self, numbers: impl IntoIterator<Item = (String, Numbers)>) -> Self {
        self.numbers.extend(numbers);
        self
    }

    /// The zeros that a tensor of `desc` reads as.
    fn zeros(&self, desc: &TensorDesc) -> Option<&[u8]> {
        self.zeros.get(..desc.checked_byte_len()?)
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
        if self.raw.contains_key(name) {
            return None;
        }
        let desc = self.descs.get(name)?;
        TensorView::new(desc.clone(), self.zeros(desc)?).ok()
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        let (dtype, desc) = (self.raw.get(name)?, self.descs.get(name)?);
        Some((dtype, &desc.shape, self.zeros(desc)?))
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        self.numbers.get(name)
    }
}

/// Decodes each `N`-byte element.
fn decode<const N: usize>(bytes: &[u8], element: impl Fn([u8; N]) -> f32, to: &mut Vec<f32>) {
    to.extend(bytes.as_chunks().0.iter().map(|&b| element(b)));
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

    /// Three names for every matrix: its own, one stored and one more.
    struct Aliased;

    impl TensorSource for Aliased {
        fn tensor(&self, _: &str) -> Option<TensorView<'_>> {
            None
        }

        fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
            Cow::Owned(format!("stored.{name}"))
        }

        fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
            vec![
                Cow::Borrowed(name),
                self.stored(name),
                Cow::Owned(format!("also.{name}")),
            ]
        }
    }

    /// A source that finds its one tensor its own way in each method but [`tensor`](TensorSource::tensor).
    struct OwnWay;

    impl OwnWay {
        fn marked(mark: &'static [u8]) -> TensorView<'static> {
            TensorView::new(TensorDesc::new(DType::U8, [1]), mark).unwrap()
        }
    }

    impl TensorSource for OwnWay {
        fn tensor(&self, _: &str) -> Option<TensorView<'_>> {
            None
        }

        fn require(&self, _: &str) -> Result<TensorView<'_>> {
            Ok(Self::marked(&[1]))
        }

        fn any(&self, _: &str) -> Option<TensorView<'_>> {
            Some(Self::marked(&[2]))
        }

        fn require_any(&self, _: &str) -> Result<TensorView<'_>> {
            Ok(Self::marked(&[3]))
        }
    }

    #[test]
    fn a_source_that_another_holds_finds_tensors_as_it_does_alone() {
        fn marks(source: &impl TensorSource) -> [u8; 3] {
            [
                source.require("a").unwrap(),
                source.any("a").unwrap(),
                source.require_any("a").unwrap(),
            ]
            .map(|view| view.bytes()[0])
        }

        assert_eq!(marks(&OwnWay), [1, 2, 3]);
        assert_eq!(marks(&&OwnWay), [1, 2, 3]);
        assert_eq!(marks(&Arc::new(OwnWay)), [1, 2, 3]);
    }

    #[test]
    fn an_optional_source_is_called_as_the_one_it_holds() {
        let own = Aliased.called("m");
        assert_eq!(own, ["m", "stored.m", "also.m"]);
        assert_eq!(Some(Aliased).called("m"), own);

        // Absent, as a source of no names of its own; beside a second one, before it.
        assert_eq!(None::<Aliased>.called("m"), ["m", "m"]);
        let layered = Layered(Some(Aliased), Marked::new(2, &[], &[])).called("m");
        assert_eq!(layered, ["m", "stored.m", "also.m", "m", "2:m"]);
        let behind = Layered(None::<Aliased>, Some(Aliased)).called("m");
        assert_eq!(behind, ["m", "m", "m", "stored.m", "also.m"]);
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
                Err(Error::Mismatch(_))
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
        assert_matches!(
            TensorView::new(desc.clone(), &[0; 3]),
            Err(Error::Mismatch(_))
        );
        assert_matches!(
            TensorView::new(desc.clone(), &[0; 5]),
            Err(Error::Mismatch(_))
        );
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
        assert_matches!(view.slice(2..4), Err(Error::Mismatch(_)));
        assert_matches!(view.index(0).unwrap().slice(0..3), Err(Error::Mismatch(_)));
    }

    #[test]
    fn floats_decode_exactly() {
        let bytes = bf16::from_f32(1.5).to_le_bytes();
        let view = TensorView::new(TensorDesc::new(DType::BF16, [1]), &bytes).unwrap();
        assert_eq!(view.to_f32s().unwrap(), [1.5]);
        let bytes = [0; 4];
        let view = TensorView::new(TensorDesc::new(DType::U32, [1]), &bytes).unwrap();
        assert_matches!(view.to_f32s(), Err(Error::Mismatch(_)));
    }

    #[test]
    fn index_selects_along_the_first_dimension() {
        let view =
            TensorView::new(TensorDesc::new(DType::U8, [2, 3]), &[1, 2, 3, 4, 5, 6]).unwrap();
        let second = view.index(1).unwrap();
        assert_eq!(second.desc().shape, [3]);
        assert_eq!(second.bytes(), [4, 5, 6]);
        assert_matches!(view.index(2), Err(Error::Mismatch(_)));
        assert_matches!(second.index(0).unwrap().index(0), Err(Error::Mismatch(_)));
    }

    #[test]
    fn described_tensors_have_their_descriptors_and_zeros() {
        let described = Described::new([
            ("a".to_owned(), TensorDesc::new(DType::U32, [2, 3])),
            ("b".to_owned(), TensorDesc::new(DType::BF16, [5])),
        ]);
        let a = described.tensor("a").unwrap();
        assert_eq!(a.desc(), &TensorDesc::new(DType::U32, [2, 3]));
        assert_eq!(a.bytes(), &[0; 24]);
        assert_eq!(described.tensor("b").unwrap().bytes().len(), 10);
        assert!(described.tensor("c").is_none());
        assert_eq!(described.len(), 2);
        // One of a type without a `DType`, and a matrix's numbers.
        let numbers = Numbers::from([("bits".to_owned(), "4".to_owned())]);
        let described = Described::new([("r".to_owned(), TensorDesc::new(DType::U8, [2, 3]))])
            .with_raw([("r".to_owned(), "F8_E4M3".to_owned())])
            .with_numbers([("m".to_owned(), numbers.clone())]);
        assert!(described.tensor("r").is_none());
        assert_eq!(
            described.raw("r"),
            Some(("F8_E4M3", &[2, 3][..], &[0; 6][..]))
        );
        assert_eq!(described.numbers("m"), Some(&numbers));
        assert_eq!(described.numbers("r"), None);
    }
}
