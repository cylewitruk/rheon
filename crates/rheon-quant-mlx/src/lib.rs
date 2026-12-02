//! MLX affine quantization.
//!
//! A weight matrix of `rows × cols` is stored as three tensors:
//!
//! - `weight`: `u32` words, `rows × cols × bits / 32`, each word packing `32 / bits` values, low bits first;
//! - `scales` and `biases`: one value per group of `group_size` consecutive elements of a row, `rows × cols /
//!   group_size`, both in the same float type.
//!
//! An element dequantizes to `scale × q + bias`. A stack of matrices (one per expert) adds a leading dimension
//! to all three tensors; [`AffineWeight::expert`] selects one. This crate validates that layout and gives the
//! CPU reference its arithmetic; the Metal backend runs MLX's own kernels on the same bytes.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, ops::Range};

use rheon_core::{
    DType, Dense, DenseMatrix, Error, HostMatrix, QuantFormat, Result, TensorSource, TensorView,
};

/// The MLX affine format, as an op-family parameter: how one checkpoint quantizes its matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Affine {
    /// Parameters of the matrices without an entry of their own. `None` leaves them unquantized.
    pub default: Option<AffineParams>,
    /// Parameters of individual matrices, by name.
    pub overrides: BTreeMap<String, Option<AffineParams>>,
}

impl QuantFormat for Affine {
    const NAME: &'static str = "mlx-affine";
    type Tensors<'a> = AffineTensors<'a>;

    fn unquantized(matrix: DenseMatrix<'_>) -> AffineTensors<'_> {
        AffineTensors::Dense(matrix)
    }

    fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<AffineTensors<'a>> {
        match self.overrides.get(name).copied().unwrap_or(self.default) {
            None => Ok(AffineTensors::Dense(Dense.matrix(source, name)?)),
            Some(params) => {
                let part = |part| source.require(&format!("{name}.{part}"));
                let (weight, scales, biases) = (part("weight")?, part("scales")?, part("biases")?);
                let matrix = AffineWeight::new(&weight, &scales, &biases, params)?;
                Ok(AffineTensors::Quantized {
                    shape: [matrix.rows(), matrix.cols()],
                    weight,
                    scales,
                    biases,
                    params,
                })
            }
        }
    }
}

/// The host tensors of one matrix in a checkpoint with [`Affine`] weights.
#[derive(Clone, Debug)]
pub enum AffineTensors<'a> {
    /// Quantized: the three tensors fit each other and `params`.
    Quantized {
        /// Rows and columns of the matrix.
        shape: [usize; 2],
        /// Packed values.
        weight: TensorView<'a>,
        /// Scale of each group.
        scales: TensorView<'a>,
        /// Bias of each group.
        biases: TensorView<'a>,
        /// The layout's parameters.
        params: AffineParams,
    },
    /// Left unquantized.
    Dense(DenseMatrix<'a>),
}

impl HostMatrix for AffineTensors<'_> {
    fn shape(&self) -> [usize; 2] {
        match self {
            Self::Quantized { shape, .. } => *shape,
            Self::Dense(matrix) => matrix.shape(),
        }
    }

    fn rows(&self, range: Range<usize>) -> Result<Self> {
        Ok(match self {
            Self::Quantized {
                shape,
                weight,
                scales,
                biases,
                params,
            } => Self::Quantized {
                shape: [range.len(), shape[1]],
                weight: weight.slice(range.clone())?,
                scales: scales.slice(range.clone())?,
                biases: biases.slice(range)?,
                params: *params,
            },
            Self::Dense(matrix) => Self::Dense(matrix.rows(range)?),
        })
    }
}

/// Bits per element and elements per group, restricted to layouts this crate reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AffineParams {
    bits: u8,
    group_size: usize,
}

impl AffineParams {
    /// `bits` must be 1, 2, 4 or 8, and `group_size` 32, 64 or 128. MLX also has 3, 5 and 6 bits, whose values
    /// straddle words; they aren't supported yet.
    pub fn new(bits: u8, group_size: usize) -> Result<Self> {
        if !matches!(bits, 1 | 2 | 4 | 8) {
            return Err(Error::Unsupported(
                "MLX affine quantization with other than 1, 2, 4 or 8 bits",
            ));
        }
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(Error::Unsupported(
                "MLX affine quantization with group size other than 32, 64 or 128",
            ));
        }
        Ok(Self { bits, group_size })
    }

    /// Bits per quantized element.
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Consecutive elements of a row that share a scale and a bias.
    pub const fn group_size(self) -> usize {
        self.group_size
    }

    /// Elements packed in one `u32` word.
    const fn per_word(self) -> usize {
        32 / self.bits as usize
    }

    const fn mask(self) -> u32 {
        (1 << self.bits) - 1
    }
}

/// A quantized weight matrix borrowed from its tensors, with scales and biases decoded to `f32`.
#[derive(Clone, Debug)]
pub struct AffineWeight<'a> {
    packed: &'a [u8],
    scales: Vec<f32>,
    biases: Vec<f32>,
    rows: usize,
    cols: usize,
    params: AffineParams,
}

impl<'a> AffineWeight<'a> {
    /// Checks the three tensors of one matrix against each other and `params`.
    pub fn new(
        weight: &TensorView<'a>,
        scales: &TensorView<'_>,
        biases: &TensorView<'_>,
        params: AffineParams,
    ) -> Result<Self> {
        let (DType::U32, &[rows, words]) = (weight.desc().dtype, weight.desc().shape.as_slice())
        else {
            return Err(Error::Shape(format!(
                "quantized weight must be U32 [rows, words], not {:?}",
                weight.desc()
            )));
        };
        let cols = words
            .checked_mul(params.per_word())
            .filter(|cols| cols.is_multiple_of(params.group_size))
            .ok_or_else(|| {
                Error::Shape(format!(
                    "{words} words per row aren't whole groups of {}",
                    params.group_size
                ))
            })?;
        if rows == 0 || cols == 0 {
            return Err(Error::Shape(format!(
                "quantized weight {:?} is empty",
                weight.desc().shape
            )));
        }
        let groups = [rows, cols / params.group_size];
        for (what, view) in [("scales", scales), ("biases", biases)] {
            if view.desc().shape != groups {
                return Err(Error::Shape(format!(
                    "{what} must be {groups:?}, not {:?}",
                    view.desc().shape
                )));
            }
        }
        if scales.desc().dtype != biases.desc().dtype {
            return Err(Error::Shape(format!(
                "scales are {:?} but biases are {:?}",
                scales.desc().dtype,
                biases.desc().dtype
            )));
        }
        Ok(Self {
            packed: weight.bytes(),
            scales: scales.to_f32s()?,
            biases: biases.to_f32s()?,
            rows,
            cols,
            params,
        })
    }

    /// Matrix `expert` of a stack: all three tensors carry a leading `[experts]` dimension. Only that expert's
    /// scales and biases are decoded.
    pub fn expert(
        weight: &TensorView<'a>,
        scales: &TensorView<'_>,
        biases: &TensorView<'_>,
        params: AffineParams,
        expert: usize,
    ) -> Result<Self> {
        let experts = |view: &TensorView<'_>| view.desc().shape.first().copied();
        if experts(scales) != experts(weight) || experts(biases) != experts(weight) {
            return Err(Error::Shape(format!(
                "stacks of different sizes: weight {:?}, scales {:?}, biases {:?}",
                weight.desc().shape,
                scales.desc().shape,
                biases.desc().shape
            )));
        }
        Self::new(
            &weight.index(expert)?,
            &scales.index(expert)?,
            &biases.index(expert)?,
            params,
        )
    }

    /// Output rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input columns.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The layout's parameters.
    pub const fn params(&self) -> AffineParams {
        self.params
    }

    /// The quantized values of row `row`, in order.
    fn quantized_row(&self, row: usize) -> impl Iterator<Item = f32> {
        let params = self.params;
        let row_bytes = self.cols / params.per_word() * 4;
        self.packed[row * row_bytes..(row + 1) * row_bytes]
            .as_chunks()
            .0
            .iter()
            .flat_map(move |&b| {
                let word = u32::from_le_bytes(b);
                (0..params.per_word()).map(move |i| {
                    let q = (word >> (i * usize::from(params.bits))) & params.mask();
                    // At most 8 bits, so the conversion is exact.
                    #[expect(clippy::cast_precision_loss, reason = "at most 8 bits")]
                    let q = q as f32;
                    q
                })
            })
    }

    /// The scale and bias of each group of row `row`, in order.
    fn groups(&self, row: usize) -> impl Iterator<Item = (f32, f32)> {
        let n = self.cols / self.params.group_size;
        let range = row * n..(row + 1) * n;
        self.scales[range.clone()]
            .iter()
            .copied()
            .zip(self.biases[range].iter().copied())
    }

    /// The whole matrix, dequantized, row-major.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for row in 0..self.rows {
            let mut q = self.quantized_row(row);
            for (scale, bias) in self.groups(row) {
                out.extend(
                    q.by_ref()
                        .take(self.params.group_size)
                        .map(|q| scale * q + bias),
                );
            }
        }
        out
    }

    /// `W · x`, factored per group as MLX's quantized matrix-vector kernel does: `scale × Σ q·x + bias × Σ x`.
    /// Summation order within a group isn't MLX's, so results match the GPU within tolerance, not bitwise.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.cols {
            return Err(Error::Shape(format!(
                "{} inputs for {} columns",
                x.len(),
                self.cols
            )));
        }
        Ok((0..self.rows)
            .map(|row| {
                let mut q = self.quantized_row(row);
                x.chunks_exact(self.params.group_size)
                    .zip(self.groups(row))
                    .map(|(xs, (scale, bias))| {
                        let qx: f32 = xs.iter().zip(q.by_ref()).map(|(x, q)| q * x).sum();
                        scale * qx + bias * xs.iter().sum::<f32>()
                    })
                    .sum()
            })
            .collect())
    }
}
