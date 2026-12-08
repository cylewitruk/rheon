//! Weight quantization formats.

use std::{fmt, ops::Range};

use crate::{DType, Error, Result, TensorDesc, TensorSource, TensorView};

/// A weight quantization format. Op families are generic over it, so a backend opts into each format. A value of
/// the type states how one checkpoint uses the format, e.g. which tensors it leaves unquantized.
pub trait QuantFormat: Send + Sync + 'static {
    /// Short name, for diagnostics.
    const NAME: &'static str;
    /// How a matrix in this format is stored.
    type Layout: Layout;
    /// The host tensors of one matrix in this format.
    type Tensors<'a>: HostMatrix<Layout = Self::Layout>;

    /// A matrix that isn't quantized, as this format holds it.
    fn unquantized(matrix: DenseMatrix<'_>) -> Self::Tensors<'_>;

    /// Names of the tensors of a matrix called `name` in layout `layout`, in the order of its
    /// [parts](Layout::parts).
    fn part_names(layout: &Self::Layout, name: &str) -> Vec<String>;

    /// The matrix `source` stores as `name`, which is its tensors' name without a final `.weight` or the like. Checks
    /// the tensors' descriptors and reads no values.
    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<Self::Tensors<'a>>;

    /// The encodings it has names for, as copies and their manifests name them.
    type Encoding: Encoding<Self>;

    /// The encoding called `name`: [`PLAIN`] keeps every matrix as it is. Fails for a name it doesn't have.
    fn encoding(name: &str) -> Result<Self::Encoding>;
}

/// The name of the encoding that keeps every matrix as it is, which every format has.
pub const PLAIN: &str = "plain";

/// Refuses an encoding `name` that format `Q` doesn't have.
pub fn unknown_encoding<Q: QuantFormat>(name: &str) -> Error {
    Error::InvalidConfig(format!("{} has no encoding called {name:?}", Q::NAME))
}

/// How a matrix is stored, without its data.
pub trait Layout: Clone + fmt::Debug + PartialEq + Send + Sync + 'static {
    /// Descriptors of the tensors of a matrix of `rows × cols`, in order. Fails if the layout can't hold it.
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>>;
    /// Whether its matrices are quantized.
    fn quantized(&self) -> bool;
    /// Whether each of its tensors holds one entry for each row of the matrix, along its first dimension, and nothing that rows share:
    /// then some rows of each, one after another, are the matrix of those rows. By default not.
    fn row_wise(&self) -> bool {
        false
    }
    /// The name of the [encoding](Encoding) its matrices are stored in, if not the format's own: as a copy's manifest records it.
    fn encoding(&self) -> Option<&'static str> {
        None
    }
    /// The layout its matrices decode to, if products may read them otherwise than as they are stored: such as an affine matrix whose
    /// scales and biases are a palette, decoded to a value of each per group. By default, none.
    fn decoded(&self) -> Option<Self> {
        None
    }
}

/// A matrix stored anew: its layout, and its parts' bytes in the order of its [parts](Layout::parts).
pub type Encoded<L> = (L, Vec<Vec<u8>>);

/// A way of storing a format's matrices anew that loses nothing, as a copy of a checkpoint may: such as an affine matrix's scales
/// and biases as a palette. Layouts it makes name it ([`Layout::encoding`]).
pub trait Encoding<Q: QuantFormat + ?Sized>: Sync {
    /// Whether it keeps every matrix as it is.
    fn keeps(&self) -> bool {
        false
    }

    /// A matrix of `shape`, stored as `layout` in `parts`, stored this way; `None` keeps it as it is.
    fn encode(
        &self,
        layout: &Q::Layout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<Q::Layout>>>;
}

/// Every matrix as it is.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unchanged;

impl<Q: QuantFormat + ?Sized> Encoding<Q> for Unchanged {
    fn keeps(&self) -> bool {
        true
    }

    fn encode(
        &self,
        _: &Q::Layout,
        _: [usize; 2],
        _: &[TensorView<'_>],
    ) -> Result<Option<Encoded<Q::Layout>>> {
        Ok(None)
    }
}

/// A matrix in host memory.
pub trait HostMatrix: Sized {
    /// How it is stored.
    type Layout: Layout;

    /// How it is stored.
    fn layout(&self) -> Self::Layout;
    /// Rows (outputs) and columns (inputs).
    fn shape(&self) -> [usize; 2];
    /// The matrix made of rows `range`, without copying.
    fn rows(&self, range: Range<usize>) -> Result<Self>;
    /// Its values, row by row, as stored, in `f32`: as [`WeightArithmetic::Stored`](crate::WeightArithmetic::Stored) uses them.
    fn values(&self) -> Result<Vec<f32>>;
}

/// Unquantized weights, stored in the tensor's own dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dense;

impl QuantFormat for Dense {
    const NAME: &'static str = "dense";
    type Layout = DenseLayout;
    type Tensors<'a> = DenseMatrix<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> DenseMatrix<'_> {
        matrix
    }

    fn part_names(_: &DenseLayout, name: &str) -> Vec<String> {
        vec![format!("{name}.weight")]
    }

    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<DenseMatrix<'a>> {
        DenseMatrix::new(source.require(&format!("{name}.weight"))?)
    }

    type Encoding = Unchanged;

    /// [`PLAIN`] alone: unquantized matrices have nothing else to encode.
    fn encoding(name: &str) -> Result<Unchanged> {
        if name == PLAIN {
            Ok(Unchanged)
        } else {
            Err(unknown_encoding::<Self>(name))
        }
    }
}

/// An unquantized matrix, row-major, with elements of one type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseLayout(pub DType);

impl Layout for DenseLayout {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        Ok(vec![TensorDesc::new(self.0, [rows, cols])])
    }

    fn quantized(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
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
    type Layout = DenseLayout;

    fn layout(&self) -> DenseLayout {
        DenseLayout(self.view.desc().dtype)
    }

    fn shape(&self) -> [usize; 2] {
        self.shape
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        Self::new(self.view.slice(range)?)
    }

    fn values(&self) -> Result<Vec<f32>> {
        self.view.to_f32s()
    }
}
