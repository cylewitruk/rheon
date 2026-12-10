//! Weight quantization formats.

use std::{borrow::Cow, fmt, ops::Range};

use crate::{DType, Error, Result, TensorDesc, TensorSource, TensorView, escaped};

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

/// Unquantized weights, stored in the tensor's own dtype, or `bf16` ones [escaped](crate::escaped).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dense;

impl QuantFormat for Dense {
    const NAME: &'static str = "dense";
    type Layout = DenseLayout;
    type Tensors<'a> = DenseTensors<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> DenseTensors<'_> {
        DenseTensors::Plain(matrix)
    }

    fn part_names(layout: &DenseLayout, name: &str) -> Vec<String> {
        match layout {
            DenseLayout::Plain(_) => vec![format!("{name}.weight")],
            DenseLayout::Escaped { .. } => ESCAPED_PARTS
                .iter()
                .map(|part| format!("{name}.{part}"))
                .collect(),
        }
    }

    /// Plain where `source` has its weight, else escaped.
    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<DenseTensors<'a>> {
        if let Some(weight) = source.tensor(&format!("{name}.weight")) {
            return Ok(DenseTensors::Plain(DenseMatrix::new(weight)?));
        }
        if source
            .tensor(&format!("{name}.{}", ESCAPED_PARTS[0]))
            .is_none()
        {
            return Err(Error::InvalidConfig(format!(
                "no tensor named {name}.weight"
            )));
        }
        let parts = ESCAPED_PARTS
            .iter()
            .map(|part| source.require(&format!("{name}.{part}")));
        let parts: Vec<_> = parts.collect::<Result<_>>()?;
        let parts: [TensorView<'a>; 6] = parts
            .try_into()
            .map_err(|_| Error::Shape(format!("{name}: an escaped matrix is six tensors")))?;
        Ok(DenseTensors::Escaped(Box::new(EscapedMatrix::new(parts)?)))
    }

    type Encoding = DenseEncoding;

    /// [`PLAIN`], or [`escaped::ENCODING`].
    fn encoding(name: &str) -> Result<DenseEncoding> {
        match name {
            PLAIN => Ok(DenseEncoding::Plain),
            escaped::ENCODING => Ok(DenseEncoding::Escaped),
            _ => Err(unknown_encoding::<Self>(name)),
        }
    }
}

/// The tensors of an escaped matrix, after its name, in order.
const ESCAPED_PARTS: [&str; 6] = [
    "fractions",
    "codes",
    "blocks",
    "starts",
    "escapes",
    "exponents",
];

/// The encodings of unquantized matrices that copies name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseEncoding {
    /// Every matrix as it is: [`PLAIN`].
    Plain,
    /// `bf16` matrices [escaped](crate::escaped), where they can be.
    Escaped,
}

impl Encoding<Dense> for DenseEncoding {
    fn keeps(&self) -> bool {
        *self == Self::Plain
    }

    fn encode(
        &self,
        layout: &DenseLayout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<DenseLayout>>> {
        match self {
            Self::Plain => Ok(None),
            Self::Escaped => escape(layout, shape, parts),
        }
    }
}

/// A plain `bf16` matrix of `shape`, stored as `layout` in `parts`, escaped; `None` for any other, or one that can't be. Each is
/// decoded again and compared with its source.
pub fn escape(
    layout: &DenseLayout,
    shape: [usize; 2],
    parts: &[TensorView<'_>],
) -> Result<Option<Encoded<DenseLayout>>> {
    let (DenseLayout::Plain(DType::BF16), [values]) = (layout, parts) else {
        return Ok(None);
    };
    let Some(encoded) = escaped::encode(values.bytes(), shape)? else {
        return Ok(None);
    };
    let decoded = escaped::decode(encoded.parts.each_ref().map(Vec::as_slice), shape, true)?;
    if decoded != values.bytes() {
        return Err(Error::Backend(
            "an escaped matrix that doesn't decode to its source".into(),
        ));
    }
    let layout = DenseLayout::Escaped {
        escapes: encoded.escapes,
    };
    Ok(Some((layout, encoded.parts.into())))
}

/// The tensors of a matrix called `name` of `shape`, stored in `Q` as `layout` in `parts`: each one's name, descriptor and bytes,
/// in order, as a folder of tensors holds them. Fails unless `parts` are the layout's.
pub fn named<Q: QuantFormat>(
    name: &str,
    layout: &Q::Layout,
    [rows, cols]: [usize; 2],
    parts: Vec<Vec<u8>>,
) -> Result<Vec<(String, TensorDesc, Vec<u8>)>> {
    let descs = layout.parts(rows, cols)?;
    let names = Q::part_names(layout, name);
    if descs.len() != parts.len() || names.len() != parts.len() {
        return Err(Error::Shape(format!(
            "{} parts of {name} for {layout:?}",
            parts.len()
        )));
    }
    for (desc, bytes) in descs.iter().zip(&parts) {
        desc.check_bytes(bytes.len())?;
    }
    Ok((names.into_iter().zip(descs).zip(parts))
        .map(|((name, desc), bytes)| (name, desc, bytes))
        .collect())
}

/// An unquantized matrix: row-major, with elements of one type; or `bf16` [escaped](crate::escaped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseLayout {
    /// Row-major, with elements of the type.
    Plain(DType),
    /// `bf16`, escaped, with this many escapes.
    Escaped {
        /// Escaped exponents.
        escapes: usize,
    },
}

impl DenseLayout {
    /// The type of its values, as products take them: `bf16` for an escaped matrix.
    pub const fn dtype(&self) -> DType {
        match self {
            Self::Plain(dtype) => *dtype,
            Self::Escaped { .. } => DType::BF16,
        }
    }
}

impl Layout for DenseLayout {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        match self {
            Self::Plain(dtype) => Ok(vec![TensorDesc::new(*dtype, [rows, cols])]),
            Self::Escaped { escapes } => escaped::parts(rows, cols, *escapes),
        }
    }

    fn quantized(&self) -> bool {
        false
    }

    /// Plain: escapes and exponents are the whole matrix's.
    fn row_wise(&self) -> bool {
        matches!(self, Self::Plain(_))
    }

    fn encoding(&self) -> Option<&'static str> {
        matches!(self, Self::Escaped { .. }).then_some(escaped::ENCODING)
    }

    /// An escaped matrix decodes to a plain `bf16` one.
    fn decoded(&self) -> Option<Self> {
        matches!(self, Self::Escaped { .. }).then_some(Self::Plain(DType::BF16))
    }
}

/// An unquantized matrix in host memory, plain or escaped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseTensors<'a> {
    /// Row-major values.
    Plain(DenseMatrix<'a>),
    /// [Escaped](crate::escaped).
    Escaped(Box<EscapedMatrix<'a>>),
}

impl<'a> From<DenseMatrix<'a>> for DenseTensors<'a> {
    fn from(matrix: DenseMatrix<'a>) -> Self {
        Self::Plain(matrix)
    }
}

impl<'a> DenseTensors<'a> {
    /// The matrix, if it's plain.
    pub const fn plain(&self) -> Option<&DenseMatrix<'a>> {
        match self {
            Self::Plain(matrix) => Some(matrix),
            Self::Escaped(_) => None,
        }
    }

    /// Its values as plain bytes of its type: an escaped matrix's decoded.
    pub fn plain_bytes(&self) -> Result<Cow<'a, [u8]>> {
        match self {
            Self::Plain(matrix) => Ok(Cow::Borrowed(matrix.view().bytes())),
            Self::Escaped(matrix) => Ok(Cow::Owned(matrix.decode()?)),
        }
    }
}

impl HostMatrix for DenseTensors<'_> {
    type Layout = DenseLayout;

    fn layout(&self) -> DenseLayout {
        match self {
            Self::Plain(matrix) => matrix.layout(),
            Self::Escaped(matrix) => matrix.layout(),
        }
    }

    fn shape(&self) -> [usize; 2] {
        match self {
            Self::Plain(matrix) => matrix.shape(),
            Self::Escaped(matrix) => matrix.shape(),
        }
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        match self {
            Self::Plain(matrix) => matrix.rows(range).map(Self::Plain),
            Self::Escaped(matrix) => matrix.rows(range).map(|rows| Self::Escaped(Box::new(rows))),
        }
    }

    fn values(&self) -> Result<Vec<f32>> {
        match self {
            Self::Plain(matrix) => matrix.values(),
            Self::Escaped(matrix) => TensorView::new(
                TensorDesc::new(DType::BF16, matrix.shape),
                &matrix.decode()?,
            )?
            .to_f32s(),
        }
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
        DenseLayout::Plain(self.view.desc().dtype)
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

/// A `bf16` matrix in host memory, [escaped](crate::escaped): its six tensors, which hold all its rows if it's `whole`, else some of a
/// larger one's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EscapedMatrix<'a> {
    parts: [TensorView<'a>; 6],
    shape: [usize; 2],
    whole: bool,
}

impl<'a> EscapedMatrix<'a> {
    /// Checks that `parts` are an escaped matrix's, by their descriptors.
    pub fn new(parts: [TensorView<'a>; 6]) -> Result<Self> {
        let [rows, cols] = *parts[0].desc().shape else {
            return Err(Error::Shape(format!(
                "{:?} is not a matrix's fractions",
                parts[0].desc()
            )));
        };
        let escapes = parts[4].desc().numel();
        let wanted = escaped::parts(rows, cols, escapes)?;
        if parts
            .iter()
            .zip(&wanted)
            .any(|(part, want)| part.desc() != want)
        {
            return Err(Error::Shape(format!(
                "tensors that aren't an escaped {rows}×{cols} matrix of {escapes} escapes"
            )));
        }
        Ok(Self {
            parts,
            shape: [rows, cols],
            whole: true,
        })
    }

    /// Its six tensors, in order.
    pub const fn parts(&self) -> &[TensorView<'a>; 6] {
        &self.parts
    }

    /// Rows (outputs) and columns (inputs).
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Its values, as `bf16` bytes. Fails unless its counts agree with its codes.
    pub fn decode(&self) -> Result<Vec<u8>> {
        escaped::decode(
            self.parts.each_ref().map(TensorView::bytes),
            self.shape,
            self.whole,
        )
    }

    fn layout(&self) -> DenseLayout {
        DenseLayout::Escaped {
            escapes: self.parts[4].desc().numel(),
        }
    }

    /// Rows `range`: its fractions, codes, blocks and starts sliced, its escapes and exponents whole.
    fn rows(&self, range: Range<usize>) -> Result<Self> {
        let whole = self.whole && range == (0..self.shape[0]);
        let [fractions, codes, blocks, starts, escapes, exponents] = &self.parts;
        let sliced = [fractions, codes, blocks, starts].map(|part| part.slice(range.clone()));
        let [fractions, codes, blocks, starts] = sliced;
        Ok(Self {
            parts: [
                fractions?,
                codes?,
                blocks?,
                starts?,
                escapes.clone(),
                exponents.clone(),
            ],
            shape: [range.len(), self.shape[1]],
            whole,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_parts_are_the_layouts_and_hold_their_bytes() {
        let plain = DenseLayout::Plain(DType::BF16);
        let got = named::<Dense>("m", &plain, [2, 3], vec![vec![0; 12]]).unwrap();
        assert_eq!(
            got,
            [(
                "m.weight".into(),
                TensorDesc::new(DType::BF16, [2, 3]),
                vec![0; 12]
            )]
        );
        // Too few bytes, too many parts, and a shape whose size overflows: refused, nothing allocated.
        assert!(named::<Dense>("m", &plain, [2, 3], vec![vec![0; 11]]).is_err());
        assert!(named::<Dense>("m", &plain, [2, 3], vec![vec![0; 12], Vec::new()]).is_err());
        assert!(named::<Dense>("m", &plain, [usize::MAX, 2], vec![Vec::new()]).is_err());
    }
}
