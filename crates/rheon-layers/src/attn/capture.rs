//! What latent attention computes on its way to its output, for tests that compare its parts one at a time.

use rheon_core::{QuantFormat, Result};

use super::{LatentArithmetic, LatentAttention, LatentParams, LatentState, LatentWeights};

/// What a [`LatentAttention`] call computes on its way, its rows in the call's order. Values of `T` are widened to `f32` exactly.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LatentCapture {
    /// Each head's query in latent space, after its key matrix: `[rows, heads, latent]`.
    pub queries: Vec<f32>,
    /// Index queries, `[rows, index heads, dim]`.
    pub index_queries: Vec<f32>,
    /// Index head weights before they are scaled, `[rows, index heads]`.
    pub weights: Vec<f32>,
    /// Each row's score of each of its complete blocks; none for a row that reads all its keys.
    pub scores: Vec<Vec<f32>>,
    /// Each row's picked blocks, in the order it reads them; none for a row that reads all its keys.
    pub blocks: Vec<Vec<u32>>,
    /// What each head reads, before its value matrix: `[rows, heads, latent]`.
    pub read: Vec<f32>,
}

/// [`LatentAttention`] that also keeps what it computes on its way, for tests.
pub trait CaptureLatent<Q: QuantFormat>: LatentAttention<Q> {
    /// What a call keeps until its batch has run.
    type Capturing;

    /// Encodes [`latent_attention`](LatentAttention::latent_attention), keeping what it computes on its way.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn capture_latent_attention(
        &self,
        batch: &mut Self::Batch,
        params: &LatentParams,
        weights: &LatentWeights<Self::Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Self::Buffer,
        sequences: &mut [LatentState<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<Self::Capturing>;

    /// What a call computed, once its batch has run.
    fn captured(&self, capturing: Self::Capturing) -> Result<LatentCapture>;
}
