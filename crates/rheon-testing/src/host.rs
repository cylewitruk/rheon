//! A made-up table whose rows the host gathers, from memory: the contract without a disk.

use rheon_core::{DType, Error, GatherRows, Result, TableRows, TensorSource};

use rheon_core::TensorDesc;
/// A test table or row request is invalid.
#[derive(Debug, thiserror::Error)]
pub enum HostError {
    /// Expected a matrix.
    #[error("{name} is {desc:?}, not rows")]
    Rows {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// Table rows must share width and element type.
    #[error("{name} is unlike the tensors before")]
    Layout {
        /// Name in the input.
        name: String,
    },
    /// No tensors were provided.
    #[error("no tensors")]
    Empty,
    /// Row index is out of bounds.
    #[error("row {id} of {rows}")]
    Row {
        /// Requested row index.
        id: u64,
        /// Number of rows.
        rows: u64,
    },
    /// The destination length differs from the gathered bytes.
    #[error("{actual} bytes for {expected}")]
    Bytes {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// Rows `[rows, width]` of values of a type, one after another.
#[derive(Debug)]
pub struct HostRows {
    bytes: Vec<u8>,
    dtype: DType,
    width: usize,
}

/// Rows of a [`HostRows`], copied.
pub struct Copied(Vec<u8>);

impl HostRows {
    /// Rows of `width` values of `dtype`, in `bytes`.
    pub const fn new(dtype: DType, width: usize, bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            dtype,
            width,
        }
    }

    /// The rows of tensors `names` of `source`, 2-D and of one type and width, one after another.
    pub fn of(source: &impl TensorSource, names: &[String]) -> Result<Self> {
        let mut bytes = Vec::new();
        let mut kind = None;
        for name in names {
            let view = source.require(name)?;
            let desc = view.desc();
            let &[_, width] = desc.shape.as_slice() else {
                return Err(Error::mismatch(HostError::Rows {
                    name: name.clone(),
                    desc: desc.clone(),
                }));
            };
            if *kind.get_or_insert((desc.dtype, width)) != (desc.dtype, width) {
                return Err(Error::mismatch(HostError::Layout { name: name.clone() }));
            }
            bytes.extend_from_slice(view.bytes());
        }
        let (dtype, width) = kind.ok_or_else(|| Error::mismatch(HostError::Empty))?;
        Ok(Self::new(dtype, width, bytes))
    }

    fn row_bytes(&self) -> usize {
        self.width * self.dtype.size_bytes()
    }
}

impl TableRows for HostRows {
    type Gather = Copied;

    fn rows(&self) -> u64 {
        (self.bytes.len() / self.row_bytes()) as u64
    }

    fn values(&self) -> (DType, usize) {
        (self.dtype, self.width)
    }

    fn gather(&self, ids: &[u64]) -> Result<Copied> {
        let row = self.row_bytes();
        let mut out = Vec::with_capacity(ids.len() * row);
        for &id in ids {
            let at = usize::try_from(id)
                .ok()
                .filter(|_| id < self.rows())
                .ok_or_else(|| {
                    Error::mismatch(HostError::Row {
                        id,
                        rows: self.rows(),
                    })
                })?;
            out.extend_from_slice(&self.bytes[at * row..(at + 1) * row]);
        }
        Ok(Copied(out))
    }
}

impl GatherRows for Copied {
    fn finish(self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.0.len() {
            return Err(Error::mismatch(HostError::Bytes {
                actual: out.len(),
                expected: self.0.len(),
            }));
        }
        out.copy_from_slice(&self.0);
        Ok(())
    }
}
