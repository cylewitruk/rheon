use std::{fmt, sync::Arc};

use rheon_core::{Backend, DType, QuantFormat, Result, TensorDesc, WeightArithmetic};
use rheon_layers_base::Embedding;

/// From tokens to rows, and from rows to scores, with weights in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Ends<{B}, {Q}>`"
)]
pub trait Ends<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a model keeps.
    type Weights: Send + Sync;

    /// Encodes the rows of `tokens`, which are `u32`.
    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Descriptor of the scores of `rows` rows.
    fn scores(params: &Self::Params, rows: usize) -> TensorDesc;

    /// Encodes scores of rows, which are normed.
    fn score(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// A matrix with a row for each token at either end. They may be one.
#[derive(Clone, Copy, Debug)]
pub struct Table;

/// Sizes of a [`Table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableParams {
    /// Activation type.
    pub dtype: DType,
    /// Tokens in the vocabulary.
    pub vocab: usize,
}

/// The matrices of a [`Table`], `[vocab, hidden]`. Tied ones are the same.
#[derive(Debug)]
pub struct TableWeights<M> {
    /// Rows of tokens.
    pub embedding: Arc<M>,
    /// What scores rows.
    pub head: Arc<M>,
}

impl<B: Embedding<Q>, Q: QuantFormat> Ends<B, Q> for Table {
    type Params = TableParams;
    type Weights = TableWeights<B::Matrix>;

    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.embed(batch, params.dtype, &weights.embedding, tokens, out)
    }

    fn scores(params: &TableParams, rows: usize) -> TensorDesc {
        TensorDesc::new(params.dtype, [rows, params.vocab])
    }

    fn score(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &Self::Weights,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let stored = WeightArithmetic::Stored;
        backend.matmul(batch, params.dtype, stored, &weights.head, x, out)
    }
}
