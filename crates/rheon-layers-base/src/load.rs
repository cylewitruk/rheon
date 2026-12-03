//! Reading a checkpoint's tensors onto a backend.

use rheon_core::{
    Backend, DType, Error, HostMatrix as _, QuantFormat, Result, TensorDesc, TensorSource,
    TensorView,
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

    /// Float tensor `name`, which must be `shape`, as a buffer of `f32`.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<B::Buffer> {
        self.f32s(&self.values(name, shape)?)
    }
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
