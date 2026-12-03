//! Matrices, embeddings and norms.

use std::{ops::Range, sync::Arc};

use rheon_core::{
    CacheRows, DType, Dense, DenseLayout, DenseMatrix, Error, HostMatrix as _, Layout, QuantFormat,
    Result, TensorDesc, TensorView, WeightArithmetic, backend::DeviceBuffer as _,
};
use rheon_layers_base::{
    Add, BiasedLinear, CopyRows, Embedding, ExactLinear, Linear, NormParams, RmsNorm, RmsNormOnce,
};

#[cfg(feature = "quant-mlx")]
use half::bf16;
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::{Affine, AffineLayout, AffineTensors, AffineWeight};

use crate::{
    Backend, Batch, Buffer, Command,
    element::{Element, decode},
    math::{dot, inverse_rms, rms_norm},
};

/// A matrix in host memory, in any format this backend reads.
#[derive(Clone, Debug)]
pub struct Matrix {
    values: Values,
    rows: usize,
    cols: usize,
}

#[derive(Clone, Debug)]
enum Values {
    /// `f32`, row-major.
    Dense(Arc<[f32]>),
    #[cfg(feature = "quant-mlx")]
    Affine(Arc<AffineWeight<'static>>),
}

impl Matrix {
    /// A matrix of `rows × cols` values, row-major.
    fn dense(values: Vec<f32>, [rows, cols]: [usize; 2]) -> Result<Self> {
        if rows == 0 || cols == 0 || Some(values.len()) != rows.checked_mul(cols) {
            return Err(Error::Shape(format!(
                "{} values for a [{rows}, {cols}] matrix",
                values.len()
            )));
        }
        Ok(Self {
            values: Values::Dense(values.into()),
            rows,
            cols,
        })
    }

    #[cfg(feature = "quant-mlx")]
    fn affine(weight: AffineWeight<'_>) -> Self {
        Self {
            rows: weight.rows(),
            cols: weight.cols(),
            values: Values::Affine(Arc::new(weight.into_owned())),
        }
    }

    /// Whether products with the matrix can use the weights that `arithmetic` names, with activations of type `t`.
    pub fn check_arithmetic(&self, t: Element, arithmetic: WeightArithmetic) -> Result<()> {
        let rounds = match &self.values {
            Values::Dense(_) => None,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => Some(weight.rounds()),
        };
        check_rounded(t, arithmetic, rounds)
    }

    /// `T(x · matrixᵀ)` for one row.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix, or the matrix can't use those weights.
    pub fn product(&self, t: Element, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        let out = self.sums(arithmetic, x);
        out.into_iter().map(|v| t.round(v)).collect()
    }

    /// The same, not rounded.
    fn sums(&self, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "checked when encoded");
        match (&self.values, arithmetic) {
            (Values::Dense(values), _) => values
                .chunks_exact(self.cols)
                .map(|row| dot(row, x))
                .collect(),
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Stored) => {
                weight.matvec(x).expect("checked when encoded")
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Rounded) => weight
                .matvec_rounded(&narrow(x))
                .expect("checked when encoded"),
        }
    }

    /// `T(x · matrix)` for one row.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix is tall, or the matrix can't use those weights.
    pub fn transposed_product(
        &self,
        t: Element,
        arithmetic: WeightArithmetic,
        x: &[f32],
    ) -> Vec<f32> {
        assert_eq!(x.len(), self.rows, "checked when encoded");
        let out = match (&self.values, arithmetic) {
            (Values::Dense(values), _) => {
                let mut out = vec![0.0_f32; self.cols];
                for (x, row) in x.iter().zip(values.chunks_exact(self.cols)) {
                    for (o, w) in out.iter_mut().zip(row) {
                        *o += x * w;
                    }
                }
                out
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Stored) => {
                weight.vecmat(x).expect("checked when encoded")
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Rounded) => weight
                .vecmat_rounded(&narrow(x))
                .expect("checked when encoded"),
        };
        out.into_iter().map(|v| t.round(v)).collect()
    }

    /// Row `row`, as an embedding. Fails if there is none.
    fn embedding(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.rows {
            return Err(Error::Shape(format!("token {row} of {}", self.rows)));
        }
        Ok(match &self.values {
            Values::Dense(values) => values[row * self.cols..][..self.cols].to_vec(),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => weight.embedding(row),
        })
    }

    /// Outputs.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Checks that the matrix is `[rows, cols]`.
    pub fn check(&self, rows: usize, cols: usize) -> Result<()> {
        if [self.rows, self.cols] == [rows, cols] {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "a [{}, {}] matrix where [{rows}, {cols}] is needed",
                self.rows, self.cols
            )))
        }
    }
}

/// `x`, whose values are `bf16` ones.
#[cfg(feature = "quant-mlx")]
fn narrow(x: &[f32]) -> Vec<bf16> {
    x.iter().map(|&v| bf16::from_f32(v)).collect()
}

/// Whether a matrix with these [`rounds`](Stored::rounds) can use the weights that `arithmetic` names.
pub fn check_rounded(t: Element, arithmetic: WeightArithmetic, rounds: Option<bool>) -> Result<()> {
    let rounded = rounds.filter(|_| arithmetic == WeightArithmetic::Rounded);
    if rounded.is_none_or(|rounds| rounds && t == Element::Bf16) {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "rounded weights unless scales and activations are bf16",
        ))
    }
}

pub enum Op {
    Product {
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
        matrix: Matrix,
        x: Buffer,
        out: Buffer,
    },
    Biased {
        t: Element,
        arithmetic: WeightArithmetic,
        matrix: Matrix,
        bias: Buffer,
        x: Buffer,
        out: Buffer,
    },
    Embed {
        t: Element,
        matrix: Matrix,
        tokens: Buffer,
        out: Buffer,
    },
    /// Parts of buffers, in bytes.
    Copy {
        from: Vec<(Buffer, Range<usize>)>,
        out: Buffer,
    },
    Add {
        t: Element,
        a: Buffer,
        b: Buffer,
        out: Buffer,
    },
    RmsNorm {
        t: Element,
        params: NormParams,
        weight: Buffer,
        x: Buffer,
        out: Buffer,
    },
    RmsNormOnce {
        t: Element,
        params: NormParams,
        weight: Option<Buffer>,
        x: Buffer,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Product {
                t,
                arithmetic,
                transposed,
                matrix,
                x,
                out,
            } => {
                let width = if transposed { matrix.rows } else { matrix.cols };
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(width)
                    .flat_map(|x| {
                        if transposed {
                            matrix.transposed_product(t, arithmetic, x)
                        } else {
                            matrix.product(t, arithmetic, x)
                        }
                    })
                    .collect();
                t.write(&out, &values)
            }
            Self::Biased {
                t,
                arithmetic,
                matrix,
                bias,
                x,
                out,
            } => {
                let bias = bias.to_f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(matrix.cols)
                    .flat_map(|x| {
                        let sums = matrix.sums(arithmetic, x);
                        sums.into_iter().zip(&bias).map(|(v, b)| v + b)
                    })
                    .collect();
                t.write(&out, &values)
            }
            Self::Embed {
                t,
                matrix,
                tokens,
                out,
            } => {
                let mut values = Vec::new();
                for token in decode(&tokens.lock(), u32::from_le_bytes) {
                    values.extend(matrix.embedding(token as usize)?);
                }
                t.write(&out, &values)
            }
            Self::Copy { from, out } => copied(from, &out),
            Self::Add { t, a, b, out } => {
                let values: Vec<f32> = t
                    .read(&a)
                    .iter()
                    .zip(t.read(&b))
                    .map(|(a, b)| a + b)
                    .collect();
                t.write(&out, &values)
            }
            Self::RmsNorm {
                t,
                params,
                weight,
                x,
                out,
            } => {
                let weight = weight.to_f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .flat_map(|x| rms_norm(t, x, &weight, params.eps))
                    .collect();
                t.write(&out, &values)
            }
            Self::RmsNormOnce {
                t,
                params,
                weight,
                x,
                out,
            } => {
                let ones = vec![1.0; params.width];
                let weight = weight.map_or(ones, |weight| weight.to_f32s());
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .flat_map(|x| {
                        let inverse = inverse_rms(x, params.eps);
                        x.iter().zip(&weight).map(move |(x, w)| x * inverse * w)
                    })
                    .collect();
                t.write(&out, &values)
            }
        }
    }
}

/// Overwrites `out` with the parts `from`, one after another.
fn copied(from: Vec<(Buffer, Range<usize>)>, out: &Buffer) -> Result<()> {
    let mut bytes = Vec::with_capacity(out.byte_len());
    for (buffer, part) in from {
        bytes.extend(&buffer.lock()[part]);
    }
    out.overwrite(&bytes)
}

/// A layout of matrices this backend reads.
pub trait Stored: Layout {
    /// The matrix of `rows × cols` whose tensors, in the order of the layout's parts, are `parts`.
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix>;
    /// A function that does this, for a queued command, which can't name the layout.
    fn loader(&self) -> Loader;
    /// Whether its matrices have rounded products with `bf16` activations; `None` if they aren't quantized.
    fn rounds(&self) -> Option<bool>;
}

/// A layout of matrices, held by a queued command.
#[derive(Clone, Copy, Debug)]
pub enum Loader {
    /// Unquantized.
    Dense(DenseLayout),
    /// In MLX's affine format.
    #[cfg(feature = "quant-mlx")]
    Affine(AffineLayout),
}

impl Loader {
    /// The matrix of `rows × cols` whose tensors are `parts`.
    pub fn matrix(self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        match self {
            Self::Dense(layout) => layout.matrix(shape, parts),
            #[cfg(feature = "quant-mlx")]
            Self::Affine(layout) => layout.matrix(shape, parts),
        }
    }
}

impl Stored for DenseLayout {
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        let [weight] = parts else {
            return Err(Error::Shape("an unquantized matrix is one tensor".into()));
        };
        Matrix::dense(weight.to_f32s()?, shape)
    }

    fn loader(&self) -> Loader {
        Loader::Dense(*self)
    }

    fn rounds(&self) -> Option<bool> {
        None
    }
}

#[cfg(feature = "quant-mlx")]
impl Stored for AffineLayout {
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        match (self, parts) {
            (Self::Dense(layout), _) => layout.matrix(shape, parts),
            (Self::Quantized { params, .. }, [weight, scales, biases]) => {
                let matrix = Matrix::affine(AffineWeight::new(weight, scales, biases, *params)?);
                matrix.check(shape[0], shape[1])?;
                Ok(matrix)
            }
            _ => Err(Error::Shape("a quantized matrix is three tensors".into())),
        }
    }

    fn loader(&self) -> Loader {
        Loader::Affine(*self)
    }

    fn rounds(&self) -> Option<bool> {
        match self {
            Self::Dense(layout) => layout.rounds(),
            Self::Quantized { scales, .. } => Some(*scales == DType::BF16),
        }
    }
}

/// Implements the matrix families for a format whose matrices are [`Matrix`].
macro_rules! matrix_families {
    ($(#[$cfg:meta])* $format:ty, |$tensors:ident| $matrix:expr) => {
        $(#[$cfg])*
        impl Linear<$format> for Backend {
            type Matrix = Matrix;

            fn matrix(&self, $tensors: &<$format as QuantFormat>::Tensors<'_>) -> Result<Matrix> {
                $matrix
            }

            fn matmul(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                product(batch, dtype, arithmetic, false, matrix, x, out)
            }

            fn matmul_transposed(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                product(batch, dtype, arithmetic, true, matrix, x, out)
            }
        }

        $(#[$cfg])*
        impl BiasedLinear<$format> for Backend {
            fn matmul_biased(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                bias: &Buffer,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                biased(batch, dtype, arithmetic, matrix, bias, [x, out])
            }
        }

        /// Every row is computed on its own, in a fixed order.
        $(#[$cfg])*
        impl ExactLinear<$format> for Backend {}

        $(#[$cfg])*
        impl Embedding<$format> for Backend {
            fn embed(
                &self,
                batch: &mut Batch,
                dtype: DType,
                matrix: &Matrix,
                tokens: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                embed(batch, dtype, matrix, tokens, out)
            }
        }
    };
}

matrix_families!(Dense, |tensors| dense(tensors));
matrix_families!(
    #[cfg(feature = "quant-mlx")]
    Affine,
    |tensors| match tensors {
        AffineTensors::Dense(matrix) => dense(matrix),
        AffineTensors::Quantized {
            weight,
            scales,
            biases,
            params,
            ..
        } => Ok(Matrix::affine(AffineWeight::new(
            weight, scales, biases, *params
        )?)),
    }
);

fn dense(tensors: &DenseMatrix<'_>) -> Result<Matrix> {
    Matrix::dense(tensors.view().to_f32s()?, tensors.shape())
}

fn product(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let t = Element::new(dtype)?;
    let (from, to) = if transposed {
        (matrix.rows, matrix.cols)
    } else {
        (matrix.cols, matrix.rows)
    };
    let rows = t.rows(x, from)?;
    TensorDesc::new(dtype, [rows, to]).check_bytes(out.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(Command::Base(Op::Product {
        t,
        arithmetic,
        transposed,
        matrix: matrix.clone(),
        x: x.alias(),
        out: out.alias(),
    }));
    Ok(())
}

fn biased(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    bias: &Buffer,
    [x, out]: [&Buffer; 2],
) -> Result<()> {
    let t = Element::new(dtype)?;
    let rows = t.rows(x, matrix.cols)?;
    TensorDesc::new(dtype, [rows, matrix.rows]).check_bytes(out.byte_len())?;
    TensorDesc::new(DType::F32, [matrix.rows]).check_bytes(bias.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(Command::Base(Op::Biased {
        t,
        arithmetic,
        matrix: matrix.clone(),
        bias: bias.alias(),
        x: x.alias(),
        out: out.alias(),
    }));
    Ok(())
}

fn embed(
    batch: &mut Batch,
    dtype: DType,
    matrix: &Matrix,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let t = Element::new(dtype)?;
    let rows = Element::F32.rows(tokens, 1)?;
    TensorDesc::new(dtype, [rows, matrix.cols]).check_bytes(out.byte_len())?;
    batch.run(Command::Base(Op::Embed {
        t,
        matrix: matrix.clone(),
        tokens: tokens.alias(),
        out: out.alias(),
    }));
    Ok(())
}

impl CopyRows for Backend {
    fn copy_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut total = 0_usize;
        let from = from
            .iter()
            .map(|r| {
                let end = r.start.checked_add(r.rows);
                let part =
                    end.and_then(|end| Some(r.start.checked_mul(width)?..end.checked_mul(width)?));
                let part = part.filter(|part| part.end <= r.buffer.byte_len());
                let part = part.ok_or_else(|| {
                    Error::Shape(format!("rows {} + {} of a buffer", r.start, r.rows))
                })?;
                total = total.saturating_add(part.len());
                Ok((r.buffer.alias(), part))
            })
            .collect::<Result<_>>()?;
        if total != out.byte_len() {
            return Err(Error::Shape(format!(
                "{total} bytes into {}",
                out.byte_len()
            )));
        }
        batch.run(Command::Base(Op::Copy {
            from,
            out: out.alias(),
        }));
        Ok(())
    }
}

impl Add for Backend {
    fn add(
        &self,
        batch: &mut Batch,
        dtype: DType,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let len = TensorDesc::new(dtype, [t.rows(a, 1)?]);
        len.check_bytes(b.byte_len())?;
        len.check_bytes(out.byte_len())?;
        batch.run(Command::Base(Op::Add {
            t,
            a: a.alias(),
            b: b.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl RmsNorm for Backend {
    fn rms_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.width)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        batch.run(Command::Base(Op::RmsNorm {
            t,
            params: *params,
            weight: weight.alias(),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl RmsNormOnce for Backend {
    fn rms_norm_once(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.width)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        if let Some(weight) = weight {
            TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        }
        batch.run(Command::Base(Op::RmsNormOnce {
            t,
            params: *params,
            weight: weight.map(Buffer::alias),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}
