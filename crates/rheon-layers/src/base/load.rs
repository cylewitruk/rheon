//! Reading a checkpoint's tensors onto a backend.

use std::{
    borrow::Cow,
    collections::{HashMap, TryReserveError},
    ops::Range,
};

use rheon_core::{
    Backend, DType, Error, HostMatrix as _, Layout as _, Numbers, QuantFormat, Result, TensorDesc,
    TensorSource, TensorView,
};

use crate::base::{Linear, Product};

/// Loading a product, joining shards or gathering their rows.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// Shard layout or width differs.
    #[error(
        "shard {shard} in {shards:?} of {held} × {width}, expected {cols} columns (same layout {same}, row-wise {row_wise})"
    )]
    Layout {
        /// Matrices requested in concatenation order.
        shards: Vec<String>,
        /// Shard name.
        shard: String,
        /// Rows in this shard.
        held: usize,
        /// Row width.
        width: usize,
        /// Number of columns.
        cols: usize,
        /// Whether the layouts agree.
        same: bool,
        /// Whether rows can be read independently.
        row_wise: bool,
    },
    /// The total row count overflows.
    #[error("rows of {shards:?}")]
    TotalRows {
        /// Matrix shards.
        shards: Vec<String>,
    },
    /// No shards were supplied.
    #[error("a matrix of no shards")]
    Empty,
    /// The layout does not support row gathering.
    #[error("rows of a matrix stored other than row by row")]
    Gather,
    /// Matrix dimensions differ.
    #[error("{name} is {got:?}, not {want:?}")]
    Matrix {
        /// Name in the input.
        name: String,
        /// Observed value.
        got: [usize; 2],
        /// Required value.
        want: [usize; 2],
    },
    /// Flattened tensor dimensions differ.
    #[error("{name} is {got:?}, not {want:?}")]
    Tensor {
        /// Name in the input.
        name: String,
        /// Observed value.
        got: Vec<usize>,
        /// Required value.
        want: Vec<usize>,
    },
    /// A shard lacks a required part.
    #[error("{shard:?} lacks part {part}")]
    MissingPart {
        /// Shard name.
        shard: Vec<String>,
        /// Tensor part.
        part: usize,
    },
    /// Shards disagree on the raw representation.
    #[error("format of {name} differs between {desc:?} and {first_desc:?}")]
    Format {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
        /// First shard descriptor.
        first_desc: TensorDesc,
    },
    /// Shards disagree on the stored dimensions.
    #[error("{name}: {desc:?} beside {first_desc:?}")]
    Dimensions {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
        /// First shard descriptor.
        first_desc: TensorDesc,
    },
    /// The row count overflows.
    #[error("rows of {name}")]
    Rows {
        /// Name in the input.
        name: String,
    },
    /// The storage size overflows.
    #[error("bytes of {name}")]
    Bytes {
        /// Name in the input.
        name: String,
    },
    /// Storage for the joined or gathered tensor cannot be reserved.
    #[error("cannot reserve {len} bytes for {name}")]
    Allocation {
        /// Requested length.
        len: usize,
        /// Name in the input.
        name: String,
        /// Original failure.
        source: TryReserveError,
    },
    /// A row range is invalid or their total overflows.
    #[error("rows {ranges:?} of {rows}")]
    Ranges {
        /// Requested row ranges.
        ranges: Vec<Range<usize>>,
        /// Number of rows.
        rows: usize,
    },
    /// The source has a different row count.
    #[error("{name} has {desc:?}, expected {rows} rows")]
    RowCount {
        /// Name in the input.
        name: String,
        /// Number of rows.
        rows: usize,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// Selected rows exceed addressable storage.
    #[error("{picked} rows of {name}")]
    Selected {
        /// Selected row count.
        picked: usize,
        /// Name in the input.
        name: String,
    },
}

/// Reads a checkpoint's tensors onto a backend.
#[derive(Debug)]
pub struct Loader<'a, B, Q, T> {
    /// Where they go.
    pub backend: &'a B,
    /// How matrices are stored.
    pub format: &'a Q,
    /// Where they are.
    pub source: &'a T,
}

/// Its references, whatever they are to.
impl<B, Q, T> Clone for Loader<'_, B, Q, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B, Q, T> Copy for Loader<'_, B, Q, T> {}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Loader<'_, B, Q, T> {
    /// Matrix `name`, which must be `[rows, cols]`.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<B::Matrix> {
        let tensors = self.format.matrix(self.source, name, Some(cols))?;
        check_matrix(name, tensors.shape(), [rows, cols])?;
        self.backend.matrix(&tensors)
    }

    /// Matrix `name`, which must be `[rows, cols]`, and its bias, if it is said to have one.
    pub fn product(
        &self,
        name: &str,
        [rows, cols]: [usize; 2],
        biased: bool,
    ) -> Result<Product<B::Matrix, B>> {
        let bias = || self.tensor(&format!("{name}.bias"), &[rows]);
        Ok(Product {
            matrix: self.matrix(name, rows, cols)?,
            bias: biased.then(bias).transpose()?,
        })
    }

    /// The rows of matrices `shards`, one after another, as one matrix, which must be `[rows, cols]`: a matrix stored in shards by rows.
    /// Each shard is stored as the others are, `cols` wide, row by row if there are several.
    pub fn joined(&self, shards: &[String], [rows, cols]: [usize; 2]) -> Result<B::Matrix> {
        if let [one] = shards {
            return self.matrix(one, rows, cols);
        }
        let mut layout = None;
        let mut parts = Vec::with_capacity(shards.len());
        let mut total: usize = 0;
        for shard in shards {
            let stored = self.format.matrix(self.source, shard, Some(cols))?;
            let [held, width] = stored.shape();
            let own = stored.layout();
            let same = layout.get_or_insert_with(|| own.clone()) == &own;
            if !same || width != cols || (shards.len() > 1 && !own.row_wise()) {
                return Err(Error::mismatch(LoadError::Layout {
                    shards: shards.to_vec(),
                    shard: shard.clone(),
                    held,
                    width,
                    cols,
                    same,
                    row_wise: own.row_wise(),
                }));
            }
            total = total.checked_add(held).ok_or_else(|| {
                Error::mismatch(LoadError::TotalRows {
                    shards: shards.to_vec(),
                })
            })?;
            parts.push(Q::part_names(&own, shard));
        }
        check_matrix("shards", [total, cols], [rows, cols])?;
        let joined = Joined::new(self.source, &parts)?;
        let first = shards
            .first()
            .ok_or_else(|| Error::mismatch(LoadError::Empty))?;
        let stored = self.format.matrix(&joined, first, Some(cols))?;
        check_matrix(first, stored.shape(), [rows, cols])?;
        self.backend.matrix(&stored)
    }

    /// The rows `ranges` of matrix `name`, which must be `[rows, cols]`, one after another, as one matrix stored as it is. Several ranges are
    /// copied, if the matrix is stored [row by row](rheon_core::Layout::row_wise).
    pub fn rows(
        &self,
        name: &str,
        [rows, cols]: [usize; 2],
        ranges: &[Range<usize>],
    ) -> Result<B::Matrix> {
        let stored = self.format.matrix(self.source, name, Some(cols))?;
        check_matrix(name, stored.shape(), [rows, cols])?;
        if let [range] = ranges {
            return self.backend.matrix(&stored.rows(range.clone())?);
        }
        let layout = stored.layout();
        if !layout.row_wise() {
            return Err(Error::capability(LoadError::Gather));
        }
        let parts = Q::part_names(&layout, name);
        let gathered = Gathered::new(self.source, &parts, rows, ranges)?;
        self.backend
            .matrix(&self.format.matrix(&gathered, name, Some(cols))?)
    }

    /// Rows of matrix `name`, of `cols` columns.
    pub fn rank(&self, name: &str, cols: usize) -> Result<usize> {
        let stored = self.format.matrix(self.source, name, Some(cols))?;
        Ok(stored.shape()[0])
    }

    /// How matrix `name`, of `cols` columns, is stored. Reads only its tensors' descriptors.
    pub fn layout(&self, name: &str, cols: usize) -> Result<Q::Layout> {
        let stored = self.format.matrix(self.source, name, Some(cols))?;
        Ok(stored.layout())
    }

    /// `values` as a buffer of `f32`.
    pub fn f32s(&self, values: &[f32]) -> Result<B::Buffer> {
        f32s(self.backend, values)
    }

    /// The values of float tensor `name`, which must be `shape`, apart from dimensions of one.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        values(self.source, name, shape)
    }

    /// Tensor `name`, which must be `shape`, as it is stored, and its type.
    pub fn stored(&self, name: &str, shape: &[usize]) -> Result<(B::Buffer, DType)> {
        let view = self.source.require(name)?;
        check_shape(name, &view.desc().shape, shape)?;
        Ok((self.backend.upload(&view)?, view.desc().dtype))
    }

    /// Float tensor `name`, which must be `shape`, as a buffer of `f32`.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<B::Buffer> {
        self.f32s(&self.values(name, shape)?)
    }
}

/// `values` as a buffer of little-endian `u32`s, as token ids are.
pub fn u32s<B: Backend>(backend: &B, values: &[u32]) -> Result<B::Buffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let desc = TensorDesc::new(DType::U32, [values.len()]);
    backend.upload(&TensorView::new(desc, &bytes)?)
}

/// `values` as a buffer of `f32`.
pub fn f32s<B: Backend>(backend: &B, values: &[f32]) -> Result<B::Buffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let desc = TensorDesc::new(DType::F32, [values.len()]);
    backend.upload(&TensorView::new(desc, &bytes)?)
}

/// The values of float tensor `name`, which must be `shape`, apart from dimensions of one.
pub fn values(source: &impl TensorSource, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = source.require(name)?;
    check_shape(name, &view.desc().shape, shape)?;
    view.to_f32s()
}

/// The type that rows of matrix `name`, of `cols` columns, are read in from `source` in `format`: that of a model's activations where
/// its settings don't say, if it is its embedding.
pub fn row_type<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    name: &str,
    cols: usize,
) -> Result<DType> {
    let stored = format.matrix(source, name, Some(cols))?;
    Ok(Q::row_type(&stored.layout()))
}

/// Checks a matrix's rows and columns.
pub fn check_matrix(name: &str, got: [usize; 2], want: [usize; 2]) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(Error::mismatch(LoadError::Matrix {
            name: name.into(),
            got,
            want,
        }))
    }
}

/// Checks the shape of a tensor that will be flattened, apart from dimensions of one.
fn check_shape(name: &str, got: &[usize], want: &[usize]) -> Result<()> {
    let squeeze =
        |shape: &[usize]| -> Vec<usize> { shape.iter().copied().filter(|&n| n != 1).collect() };
    if squeeze(got) == squeeze(want) {
        Ok(())
    } else {
        Err(Error::mismatch(LoadError::Tensor {
            name: name.into(),
            got: got.to_vec(),
            want: want.to_vec(),
        }))
    }
}

/// The tensors of matrices stored in shards by rows, each of a shard's parts joined, under the names of the first shard's.
struct Joined<'a, T> {
    source: &'a T,
    tensors: HashMap<String, Held>,
}

/// A tensor copied from a source: its descriptor, or its bytes' if its type has no [`DType`](rheon_core::DType), with that type's name
/// and the tensor's shape.
struct Held {
    desc: TensorDesc,
    raw: Option<RawType>,
    bytes: Vec<u8>,
}

/// The name of a tensor's type without a [`DType`](rheon_core::DType), and its shape.
type RawType = (String, Vec<usize>);

impl Held {
    /// Tensor `name` of `source`, as [`require_any`](TensorSource::require_any) gives it, and its type's name and its shape if raw.
    fn find<'s>(
        source: &'s impl TensorSource,
        name: &str,
    ) -> Result<(TensorView<'s>, Option<RawType>)> {
        let raw = (source.tensor(name).is_none())
            .then(|| source.raw(name))
            .flatten()
            .map(|(dtype, shape, _)| (dtype.to_owned(), shape.to_vec()));
        Ok((source.require_any(name)?, raw))
    }

    /// `bytes`, of `rows` rows of a tensor like `desc` and `raw`.
    fn with_rows(
        mut desc: TensorDesc,
        mut raw: Option<RawType>,
        rows: usize,
        bytes: Vec<u8>,
    ) -> Self {
        desc.shape[0] = rows;
        if let Some((_, shape)) = &mut raw {
            shape[0] = rows;
            let values = shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d));
            let size = values.and_then(|values| bytes.len().checked_div(values));
            if let Some(bytes) = size.and_then(|size| TensorDesc::of_bytes(shape, size)) {
                desc = bytes;
            }
        }
        Self { desc, raw, bytes }
    }

    fn tensor(&self) -> Option<TensorView<'_>> {
        self.raw
            .is_none()
            .then(|| TensorView::new(self.desc.clone(), &self.bytes).ok())
            .flatten()
    }

    fn raw(&self) -> Option<(&str, &[usize], &[u8])> {
        let (dtype, shape) = self.raw.as_ref()?;
        Some((dtype, shape, &self.bytes))
    }
}

impl<'a, T: TensorSource> Joined<'a, T> {
    /// Of `shards`, the names of each shard's tensors, in the same order for each, each of the shard's rows along its first dimension.
    fn new(source: &'a T, shards: &[Vec<String>]) -> Result<Self> {
        let first = shards
            .first()
            .ok_or_else(|| Error::mismatch(LoadError::Empty))?;
        let mut tensors = HashMap::with_capacity(first.len());
        for (part, name) in first.iter().enumerate() {
            let found = (shards.iter())
                .map(|shard| {
                    let name = shard.get(part);
                    let name = name.ok_or_else(|| {
                        Error::mismatch(LoadError::MissingPart {
                            shard: shard.clone(),
                            part,
                        })
                    })?;
                    Held::find(source, name)
                })
                .collect::<Result<Vec<_>>>()?;
            let raw = found[0].1.clone();
            if let Some((other, _)) = found.iter().find(|(_, other)| {
                other.as_ref().map(|(dtype, _)| dtype) != raw.as_ref().map(|(dtype, _)| dtype)
            }) {
                return Err(Error::mismatch(LoadError::Format {
                    name: name.clone(),
                    desc: other.desc().clone(),
                    first_desc: found[0].0.desc().clone(),
                }));
            }
            // A raw part's rows are those of its own shape, as an empty one's bytes don't give its rows' width.
            let shapes: Vec<(DType, Vec<usize>)> = (found.iter())
                .map(|(view, raw)| match raw {
                    Some((_, shape)) => (DType::U8, shape.clone()),
                    None => (view.desc().dtype, view.desc().shape.clone()),
                })
                .collect();
            let views: Vec<TensorView<'_>> = found.into_iter().map(|(view, _)| view).collect();
            let first_desc = views[0].desc().clone();
            let (first_dtype, first_shape) = shapes[0].clone();
            let mut rows: usize = 0;
            let mut len: usize = 0;
            for (view, (dtype, shape)) in views.iter().zip(&shapes) {
                let desc = view.desc();
                let fits = *dtype == first_dtype && shape.get(1..) == first_shape.get(1..);
                let some = shape.first().copied().filter(|_| fits);
                let some = some.ok_or_else(|| {
                    Error::mismatch(LoadError::Dimensions {
                        name: name.clone(),
                        desc: desc.clone(),
                        first_desc: first_desc.clone(),
                    })
                })?;
                rows = rows
                    .checked_add(some)
                    .ok_or_else(|| Error::mismatch(LoadError::Rows { name: name.clone() }))?;
                len = len
                    .checked_add(view.bytes().len())
                    .ok_or_else(|| Error::mismatch(LoadError::Bytes { name: name.clone() }))?;
            }
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|e| {
                Error::backend(LoadError::Allocation {
                    len,
                    name: name.clone(),
                    source: e,
                })
            })?;
            for view in &views {
                bytes.extend_from_slice(view.bytes());
            }
            tensors.insert(name.clone(), Held::with_rows(first_desc, raw, rows, bytes));
        }
        Ok(Self { source, tensors })
    }
}

impl<T: TensorSource> TensorSource for Joined<'_, T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensors.get(name)?.tensor()
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.tensors.get(name)?.raw()
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.source.stored(name)
    }

    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        self.source.called(name)
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        self.source.numbers(name)
    }
}

/// Rows of some of a source's tensors, each of the same rows, one after another.
struct Gathered<'a, T> {
    source: &'a T,
    tensors: HashMap<String, Held>,
}

impl<'a, T: TensorSource> Gathered<'a, T> {
    /// Rows `ranges` of tensors `names` of `source`, each of `rows` rows.
    fn new(source: &'a T, names: &[String], rows: usize, ranges: &[Range<usize>]) -> Result<Self> {
        let picked = ranges.iter().try_fold(0_usize, |all, range| {
            (range.start <= range.end && range.end <= rows)
                .then(|| all.checked_add(range.len()))
                .flatten()
        });
        let picked = picked.ok_or_else(|| {
            Error::mismatch(LoadError::Ranges {
                ranges: ranges.to_vec(),
                rows,
            })
        })?;
        let tensors = names.iter().map(|name| {
            let (view, raw) = Held::find(source, name)?;
            let desc = view.desc();
            let row = (desc.shape.first() == Some(&rows) && rows > 0)
                .then(|| view.bytes().len() / rows)
                .ok_or_else(|| {
                    Error::mismatch(LoadError::RowCount {
                        name: name.clone(),
                        rows,
                        desc: desc.clone(),
                    })
                })?;
            let len = picked.checked_mul(row);
            let len = len.ok_or_else(|| {
                Error::mismatch(LoadError::Selected {
                    picked,
                    name: name.clone(),
                })
            })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|e| {
                Error::backend(LoadError::Allocation {
                    len,
                    name: name.clone(),
                    source: e,
                })
            })?;
            for range in ranges {
                bytes.extend_from_slice(&view.bytes()[range.start * row..range.end * row]);
            }
            Ok((
                name.clone(),
                Held::with_rows(desc.clone(), raw, picked, bytes),
            ))
        });
        Ok(Self {
            source,
            tensors: tensors.collect::<Result<_>>()?,
        })
    }
}

impl<T: TensorSource> TensorSource for Gathered<'_, T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensors.get(name)?.tensor()
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.tensors.get(name)?.raw()
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.source.stored(name)
    }

    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        self.source.called(name)
    }

    fn numbers(&self, name: &str) -> Option<&Numbers> {
        self.source.numbers(name)
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, collections::HashMap};

    use rheon_core::{DType, TensorDesc, TensorSource, TensorView};

    use super::{Gathered, Joined};

    /// Tensors of a type without a `DType`, by name: their type, shape and bytes.
    struct Raw(HashMap<&'static str, (&'static str, Vec<usize>, Vec<u8>)>);

    impl TensorSource for Raw {
        fn tensor(&self, _: &str) -> Option<TensorView<'_>> {
            None
        }

        fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
            let (dtype, shape, bytes) = self.0.get(name)?;
            Some((dtype, shape, bytes))
        }

        fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
            vec![Cow::Borrowed(name), Cow::Owned(format!("also.{name}"))]
        }
    }

    #[test]
    fn joined_and_gathered_tensors_are_called_as_their_sources() {
        let source = Raw(HashMap::from([("b", ("I64", vec![1, 4], vec![3; 32]))]));
        let names = ["b".to_owned()];
        let joined = Joined::new(&source, &[names.to_vec()]).unwrap();
        let gathered = Gathered::new(&source, &names, 1, &[0..1, 0..1]).unwrap();
        assert_eq!(joined.called("b"), source.called("b"));
        assert_eq!(gathered.called("b"), source.called("b"));
    }

    #[test]
    fn raw_shards_join_by_their_type_and_shape_an_empty_one_first() {
        let source = Raw(HashMap::from([
            ("a", ("I64", vec![0, 4], vec![])),
            ("b", ("I64", vec![1, 4], vec![3; 32])),
            ("c", ("I32", vec![1, 4], vec![3; 16])),
        ]));
        let shards = |names: &[&str]| -> Vec<Vec<String>> {
            names.iter().map(|n| vec![(*n).to_owned()]).collect()
        };
        let joined = Joined::new(&source, &shards(&["a", "b"])).unwrap();
        let (dtype, shape, bytes) = joined.raw("a").unwrap();
        assert_eq!((dtype, shape, bytes.len()), ("I64", &[1, 4][..], 32));
        assert_eq!(
            joined.any("a").unwrap().desc(),
            &TensorDesc::new(DType::U8, [1, 32])
        );
        assert!(joined.tensor("a").is_none());
        assert!(Joined::new(&source, &shards(&["b", "c"])).is_err());
    }
}
