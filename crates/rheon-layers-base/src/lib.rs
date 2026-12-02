//! Matrices, embeddings and norms.
//!
//! `T` is the activation type (`bf16` or `f32`). Every family says where it rounds to `T`; everything else is
//! computed in `f32`.

#![forbid(unsafe_code)]

use rheon_core::{Backend, DType, QuantFormat, Result, TensorDesc, WeightArithmetic};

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
