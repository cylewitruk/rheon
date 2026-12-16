//! What latent attention computes on its way, kept for tests.

use std::cell::RefCell;

use rheon_core::{DType, Result, TensorDesc, TensorView, backend::Backend as _};
use rheon_layers::{
    attn::{
        CaptureLatent, LatentArithmetic, LatentCapture, LatentParams, LatentState, LatentWeights,
    },
    base::Linear,
};

use super::{Choice, Lane, Layer, Rows, Scratch};
use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Matrix, Scalar, view},
    dispatch::Arguments,
    kernels::{Family, Kernel},
    memory::View,
};

/// What a call keeps for a test until its batch has run.
pub struct Captured(Capturing);

/// What a call keeps: its rows' buffers, and a copy of each ranked row's scores and picks, as later rows reuse the scratch that holds
/// them.
#[derive(Default)]
pub struct Capturing {
    /// The type of activations.
    dtype: Option<DType>,
    /// Whether each row of the call ranks its blocks.
    ranks: Vec<bool>,
    /// Latent queries and what the heads read, each `[rows, heads, latent]`.
    queries: Option<View>,
    read: Option<View>,
    /// Index queries, and head weights before they are scaled.
    index: Option<[View; 2]>,
    /// Each ranked row's scores in `f32`, and its picks.
    ranked: Vec<[View; 2]>,
}

impl Capturing {
    /// Records copies of the scores of `rows`, a lane each, widened to `f32`, and of their picks, `ids`.
    ///
    /// # Safety
    ///
    /// A row's lane must hold a score per block, and its ids as many as it keeps.
    pub unsafe fn ranked(
        &mut self,
        layer: &Layer<'_>,
        batch: &mut Batch,
        rows: &[([usize; 2], &Lane)],
        ids: &[View],
    ) -> Result<()> {
        let backend = layer.backend;
        let copy = Kernel::new(
            Family::Elementwise,
            "convert",
            &["uint".into(), "uint".into()],
        );
        for (([blocks, keep], lane), ids) in rows.iter().zip(ids) {
            let scores = view(&backend.alloc(&TensorDesc::new(DType::F32, [*blocks]))?);
            let picks = view(&backend.alloc(&TensorDesc::new(DType::U32, [*keep]))?);
            let kinds = [layer.scores().1, Scalar::F32];
            let views = [lane.scores.clone(), scores.clone()];
            let arguments =
                Arguments::in_order([(ids.clone(), Use::Read), (picks.clone(), Use::Write)], []);
            // SAFETY: as for this function, and the copies hold as many.
            unsafe {
                base::convert(backend, batch, kinds, *blocks, views)?;
                base::values(backend, batch, copy.clone(), [*keep, 1], arguments)?;
            }
            self.ranked.push([scores, picks]);
        }
        Ok(())
    }

    /// Keeps the buffers of the call's `rows`, and the head weights of the index before they are scaled, `projected`.
    pub fn keep(
        &mut self,
        params: &LatentParams,
        sequences: &[LatentState<'_, Backend>],
        rows: &Rows,
        projected: Option<&Buffer>,
    ) {
        self.dtype = Some(params.dtype);
        for state in sequences {
            let start: usize = state.latents.iter().map(|part| part.rows).sum();
            let count: usize = state.chunks.iter().map(|chunk| chunk.rows).sum();
            let ranks =
                (1..=count).map(|n| Choice::new(params.index.as_ref(), start + n).blocks > 0);
            self.ranks.extend(ranks);
        }
        self.queries = Some(view(&rows.queries));
        self.read = Some(view(&rows.attended));
        let index = rows.index.as_ref().zip(projected);
        self.index = index.map(|((queries, _), projected)| [view(queries), view(projected)]);
    }

    /// What the call computed, once it has run.
    fn read(self) -> Result<LatentCapture> {
        let Some(dtype) = self.dtype else {
            return Ok(LatentCapture::default());
        };
        let values = |of: Option<&View>, dtype: DType| -> Result<Vec<f32>> {
            let Some(of) = of else {
                return Ok(Vec::new());
            };
            let bytes = of.allocation().read();
            let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
            TensorView::new(desc, &bytes)?.to_f32s()
        };
        let [index_queries, weights] = match &self.index {
            Some([queries, projected]) => [
                values(Some(queries), dtype)?,
                values(Some(projected), dtype)?,
            ],
            None => [Vec::new(), Vec::new()],
        };
        let mut ranked = self.ranked.iter();
        let (mut scores, mut blocks) = (Vec::new(), Vec::new());
        for &ranks in &self.ranks {
            let (row_scores, picks) = match ranks.then(|| ranked.next()).flatten() {
                Some([of, picks]) => {
                    let picks = picks.allocation().read();
                    let picks = picks
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|id| u32::from_le_bytes(*id));
                    (values(Some(of), DType::F32)?, picks.collect())
                }
                None => (Vec::new(), Vec::new()),
            };
            scores.push(row_scores);
            blocks.push(picks);
        }
        Ok(LatentCapture {
            queries: values(self.queries.as_ref(), dtype)?,
            index_queries,
            weights,
            scores,
            blocks,
            read: values(self.read.as_ref(), dtype)?,
        })
    }
}

impl<Q: Format> CaptureLatent<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    type Capturing = Captured;

    fn capture_latent_attention(
        &self,
        batch: &mut Batch,
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &mut [LatentState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<Captured> {
        let tap = |scratch: &mut Scratch| scratch.capture = Some(RefCell::default());
        let scratch =
            self.latent::<Q>(batch, params, weights, arithmetic, x, sequences, out, tap)?;
        Ok(Captured(
            scratch.capture.map_or_default(RefCell::into_inner),
        ))
    }

    fn captured(&self, Captured(capturing): Captured) -> Result<LatentCapture> {
        capturing.read()
    }
}
