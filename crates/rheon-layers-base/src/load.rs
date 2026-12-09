//! Reading a checkpoint's tensors onto a backend.

use std::{borrow::Cow, collections::HashMap, ops::Range};

use rheon_core::{
    Backend, DType, Error, HostMatrix as _, Layout as _, QuantFormat, Result, TensorDesc,
    TensorSource, TensorView,
};

use crate::{Linear, Product};

/// Reads a checkpoint's tensors onto a backend.
#[derive(Clone, Copy, Debug)]
pub struct Loader<'a, B, Q, T> {
    /// Where they go.
    pub backend: &'a B,
    /// How matrices are stored.
    pub format: &'a Q,
    /// Where they are.
    pub source: &'a T,
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Loader<'_, B, Q, T> {
    /// Matrix `name`, which must be `[rows, cols]`.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<B::Matrix> {
        let tensors = self.format.matrix(self.source, name)?;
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
            let stored = self.format.matrix(self.source, shard)?;
            let [held, width] = stored.shape();
            let own = stored.layout();
            let same = layout.get_or_insert_with(|| own.clone()) == &own;
            if !same || width != cols || (shards.len() > 1 && !own.row_wise()) {
                return Err(Error::Shape(format!(
                    "{shard}, {held} × {width}, among {shards:?}"
                )));
            }
            total = total
                .checked_add(held)
                .ok_or_else(|| Error::Shape(format!("rows of {shards:?}")))?;
            parts.push(Q::part_names(&own, shard));
        }
        check_matrix("shards", [total, cols], [rows, cols])?;
        let joined = Joined::new(self.source, &parts)?;
        let first = shards
            .first()
            .ok_or_else(|| Error::Shape("a matrix of no shards".into()))?;
        let stored = self.format.matrix(&joined, first)?;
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
        let stored = self.format.matrix(self.source, name)?;
        check_matrix(name, stored.shape(), [rows, cols])?;
        if let [range] = ranges {
            return self.backend.matrix(&stored.rows(range.clone())?);
        }
        let layout = stored.layout();
        if !layout.row_wise() {
            return Err(Error::Unsupported(
                "rows of a matrix stored other than row by row",
            ));
        }
        let parts = Q::part_names(&layout, name);
        let gathered = Gathered::new(self.source, &parts, rows, ranges)?;
        self.backend.matrix(&self.format.matrix(&gathered, name)?)
    }

    /// Rows of matrix `name`.
    pub fn rank(&self, name: &str) -> Result<usize> {
        Ok(self.format.matrix(self.source, name)?.shape()[0])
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

/// Checks a matrix's rows and columns.
pub fn check_matrix(name: &str, got: [usize; 2], want: [usize; 2]) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(Error::Shape(format!("{name} is {got:?}, not {want:?}")))
    }
}

/// Checks the shape of a tensor that will be flattened, apart from dimensions of one.
fn check_shape(name: &str, got: &[usize], want: &[usize]) -> Result<()> {
    let squeeze =
        |shape: &[usize]| -> Vec<usize> { shape.iter().copied().filter(|&n| n != 1).collect() };
    if squeeze(got) == squeeze(want) {
        Ok(())
    } else {
        Err(Error::Shape(format!("{name} is {got:?}, not {want:?}")))
    }
}

/// The tensors of matrices stored in shards by rows, each of a shard's parts joined, under the names of the first shard's.
struct Joined<'a, T> {
    source: &'a T,
    tensors: HashMap<String, (TensorDesc, Vec<u8>)>,
}

impl<'a, T: TensorSource> Joined<'a, T> {
    /// Of `shards`, the names of each shard's tensors, in the same order for each, each of the shard's rows along its first dimension.
    fn new(source: &'a T, shards: &[Vec<String>]) -> Result<Self> {
        let first = shards
            .first()
            .ok_or_else(|| Error::Shape("a matrix of no shards".into()))?;
        let mut tensors = HashMap::with_capacity(first.len());
        for (part, name) in first.iter().enumerate() {
            let views = (shards.iter())
                .map(|shard| {
                    let name = shard.get(part);
                    let name =
                        name.ok_or_else(|| Error::Shape(format!("{shard:?} lacks part {part}")))?;
                    source.require(name)
                })
                .collect::<Result<Vec<_>>>()?;
            let first_desc = views[0].desc().clone();
            let mut rows: usize = 0;
            let mut len: usize = 0;
            for view in &views {
                let desc = view.desc();
                let fits = desc.dtype == first_desc.dtype
                    && desc.shape.get(1..) == first_desc.shape.get(1..);
                let some = desc.shape.first().copied().filter(|_| fits);
                let some = some.ok_or_else(|| {
                    Error::Shape(format!("{name}: {desc:?} beside {first_desc:?}"))
                })?;
                rows = rows
                    .checked_add(some)
                    .ok_or_else(|| Error::Shape(format!("rows of {name}")))?;
                len = len
                    .checked_add(view.bytes().len())
                    .ok_or_else(|| Error::Shape(format!("bytes of {name}")))?;
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(len)
                .map_err(|e| Error::Shape(format!("{len} bytes of {name}: {e}")))?;
            for view in &views {
                bytes.extend_from_slice(view.bytes());
            }
            let mut desc = first_desc;
            desc.shape[0] = rows;
            tensors.insert(name.clone(), (desc, bytes));
        }
        Ok(Self { source, tensors })
    }
}

impl<T: TensorSource> TensorSource for Joined<'_, T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.tensors.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.source.stored(name)
    }
}

/// Rows of some of a source's tensors, each of the same rows, one after another.
struct Gathered<'a, T> {
    source: &'a T,
    tensors: HashMap<String, (TensorDesc, Vec<u8>)>,
}

impl<'a, T: TensorSource> Gathered<'a, T> {
    /// Rows `ranges` of tensors `names` of `source`, each of `rows` rows.
    fn new(source: &'a T, names: &[String], rows: usize, ranges: &[Range<usize>]) -> Result<Self> {
        let picked = ranges.iter().try_fold(0_usize, |all, range| {
            (range.start <= range.end && range.end <= rows)
                .then(|| all.checked_add(range.len()))
                .flatten()
        });
        let picked = picked.ok_or_else(|| Error::Shape(format!("rows {ranges:?} of {rows}")))?;
        let tensors = names.iter().map(|name| {
            let view = source.require(name)?;
            let desc = view.desc();
            let row = (desc.shape.first() == Some(&rows) && rows > 0)
                .then(|| view.bytes().len() / rows)
                .ok_or_else(|| Error::Shape(format!("{name} isn't {rows} rows")))?;
            let len = picked.checked_mul(row);
            let len = len.ok_or_else(|| Error::Shape(format!("{picked} rows of {name}")))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(len)
                .map_err(|e| Error::Shape(format!("{picked} rows of {name}: {e}")))?;
            for range in ranges {
                bytes.extend_from_slice(&view.bytes()[range.start * row..range.end * row]);
            }
            let mut shape = desc.shape.clone();
            shape[0] = picked;
            Ok((name.clone(), (TensorDesc::new(desc.dtype, shape), bytes)))
        });
        Ok(Self {
            source,
            tensors: tensors.collect::<Result<_>>()?,
        })
    }
}

impl<T: TensorSource> TensorSource for Gathered<'_, T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.tensors.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.source.stored(name)
    }
}
