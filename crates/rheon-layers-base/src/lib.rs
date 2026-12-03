//! Matrices, embeddings and norms.
//!
//! `T` is the activation type (`bf16` or `f32`). Every family says where it rounds to `T`; everything else is
//! computed in `f32`.

#![forbid(unsafe_code)]

pub mod load;

pub use load::Loader;

use rheon_core::{Backend, CacheRows, DType, QuantFormat, Result, TensorDesc, WeightArithmetic};

/// Products with matrices in format `Q`. Each call says which weights it uses; one the backend can't compute fails.
pub trait Linear<Q: QuantFormat>: Backend {
    /// A matrix in this backend's layout. One type covers every matrix of a checkpoint in this format, including
    /// those it leaves unquantized.
    type Matrix: Send + Sync + 'static;

    /// Copies a host matrix of `[outputs, inputs]` to the device.
    fn matrix(&self, tensors: &Q::Tensors<'_>) -> Result<Self::Matrix>;

    /// Encodes `out = T(x · matrixᵀ)`: each row of inputs to a row of outputs, accumulated in `f32`.
    fn matmul(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(x · matrix)`: each row of outputs to a row of inputs, accumulated in `f32`.
    fn matmul_transposed(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Products that a bias is added to.
pub trait BiasedLinear<Q: QuantFormat>: Linear<Q> {
    /// Encodes `out = T(x · matrixᵀ + bias)`, rounded once. `bias` is `f32`, one value per output.
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    fn matmul_biased(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        bias: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// A matrix, and what is added to its products, if anything.
#[derive(Debug)]
pub struct Product<M, B: Backend> {
    /// The matrix, `[outputs, inputs]`.
    pub matrix: M,
    /// One `f32` per output.
    pub bias: Option<B::Buffer>,
}

impl<M, B: Backend> Product<M, B> {
    /// Encodes `out = T(x · matrixᵀ + bias)`.
    pub fn encode<Q: QuantFormat>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: BiasedLinear<Q, Matrix = M>,
    {
        match &self.bias {
            None => backend.matmul(batch, dtype, arithmetic, &self.matrix, x, out),
            Some(bias) => {
                backend.matmul_biased(batch, dtype, arithmetic, &self.matrix, bias, x, out)
            }
        }
    }
}

/// Products whose rows don't depend on the other rows of the call, as exact mode requires.
pub trait ExactLinear<Q: QuantFormat>: Linear<Q> {}

/// Token embeddings: rows of a matrix.
pub trait Embedding<Q: QuantFormat>: Linear<Q> {
    /// Encodes row `tokens[i]` of `matrix`, rounded to `T`, as row `i` of `out`. `tokens` are `u32`.
    fn embed(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        matrix: &Self::Matrix,
        tokens: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Copies of rows.
pub trait CopyRows: Backend {
    /// Encodes the rows of `from`, each `width` bytes wide, one after another into `out`, which they fill.
    fn copy_rows(
        &self,
        batch: &mut Self::Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Sums of activations.
pub trait Add: Backend {
    /// Encodes `out = T(a + b)`, elementwise.
    fn add(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        a: &Self::Buffer,
        b: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Settings of an [`RmsNorm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormParams {
    /// Activation type.
    pub dtype: DType,
    /// Width of a row.
    pub width: usize,
    /// Added to the mean square.
    pub eps: f32,
}

impl NormParams {
    /// Descriptor of `n` rows.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.width])
    }
}

/// Root-mean-square normalization.
pub trait RmsNorm: Backend {
    /// Encodes `T(weight · T(x / sqrt(mean(x²) + eps)))` for each row of `x`. `weight` is `f32`.
    fn rms_norm(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Root-mean-square normalization that rounds once, and may have no weight.
pub trait RmsNormOnce: Backend {
    /// Encodes `T(x / sqrt(mean(x²) + eps) · weight)` for each row of `x`. `weight` is `f32`.
    fn rms_norm_once(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: Option<&Self::Buffer>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Softmax in `f32`, scaled by the largest value.
pub fn softmax(values: &mut [f32]) {
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut *values {
        *v = (*v - top).exp();
    }
    let total: f32 = values.iter().sum();
    for v in values {
        *v /= total;
    }
}

/// A function of each value, computed in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    /// The value.
    Copy,
    /// `v · sigmoid(v)`.
    Silu,
    /// `1 / (1 + exp(-v))`.
    Sigmoid,
    /// `max(v, 0)`.
    Relu,
    /// `v · v`.
    Square,
    /// `tanh(v)`.
    Tanh,
    /// The value times a setting.
    Scale(f32),
    /// The value plus a setting.
    Offset(f32),
    /// The value, no less than `T(low)` and no more than `T(high)`, if they are given. NaN stays.
    Clamp {
        /// The least value.
        low: Option<f32>,
        /// The greatest value.
        high: Option<f32>,
    },
}
