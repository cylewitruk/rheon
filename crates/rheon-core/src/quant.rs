//! Weight quantization formats.

use std::ops::Range;

use crate::{Error, Result, TensorSource, TensorView};

/// A weight quantization format. Op families are generic over it, so a backend opts into each format. A value of
/// the type states how one checkpoint uses the format, e.g. which tensors it leaves unquantized.
pub trait QuantFormat: Send + Sync + 'static {
    /// Short name, for diagnostics.
    const NAME: &'static str;
    /// The host tensors of one matrix in this format.
    type Tensors<'a>: HostMatrix;

    /// A matrix that isn't quantized, as this format holds it.
    fn unquantized(matrix: DenseMatrix<'_>) -> Self::Tensors<'_>;

    /// The matrix `source` stores as `name`, which is its tensors' name without a final `.weight` or the like.
    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<Self::Tensors<'a>>;
}

/// A matrix in host memory.
pub trait HostMatrix: Sized {
    /// Rows (outputs) and columns (inputs).
    fn shape(&self) -> [usize; 2];
    /// The matrix made of rows `range`, without copying.
    fn rows(&self, range: Range<usize>) -> Result<Self>;
}

/// Unquantized weights, stored in the tensor's own dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dense;

impl QuantFormat for Dense {
    const NAME: &'static str = "dense";
    type Tensors<'a> = DenseMatrix<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> DenseMatrix<'_> {
        matrix
    }

    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<DenseMatrix<'a>> {
        DenseMatrix::new(source.require(&format!("{name}.weight"))?)
    }
}

/// An unquantized matrix in host memory, row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseMatrix<'a> {
    view: TensorView<'a>,
    shape: [usize; 2],
}

impl<'a> DenseMatrix<'a> {
    /// Checks that `view` is a matrix.
    pub fn new(view: TensorView<'a>) -> Result<Self> {
        match *view.desc().shape {
            [rows, cols] => Ok(Self {
                view,
                shape: [rows, cols],
            }),
            _ => Err(Error::Shape(format!("{:?} is not a matrix", view.desc()))),
        }
    }

    /// The values.
    pub const fn view(&self) -> &TensorView<'a> {
        &self.view
    }
}

impl HostMatrix for DenseMatrix<'_> {
    fn shape(&self) -> [usize; 2] {
        self.shape
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        Self::new(self.view.slice(range)?)
    }
}
