//! A made-up table whose rows the host gathers, from memory: the contract without a disk. Also included by the Qwen4 and Metal tests.

#![allow(dead_code, reason = "each test uses some of it")]

use rheon_core::{DType, Error, GatherRows, Result, TableRows, TensorSource};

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
                return Err(Error::Shape(format!("{name} is {desc:?}, not rows")));
            };
            if *kind.get_or_insert((desc.dtype, width)) != (desc.dtype, width) {
                return Err(Error::Shape(format!("{name} is unlike the tensors before")));
            }
            bytes.extend_from_slice(view.bytes());
        }
        let (dtype, width) = kind.ok_or_else(|| Error::InvalidConfig("no tensors".into()))?;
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
                .ok_or_else(|| Error::Shape(format!("row {id} of {}", self.rows())))?;
            out.extend_from_slice(&self.bytes[at * row..(at + 1) * row]);
        }
        Ok(Copied(out))
    }
}

impl GatherRows for Copied {
    fn finish(self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.0.len() {
            return Err(Error::Shape(format!(
                "{} bytes for {}",
                out.len(),
                self.0.len()
            )));
        }
        out.copy_from_slice(&self.0);
        Ok(())
    }
}
