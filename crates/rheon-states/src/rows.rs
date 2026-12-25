use std::{num::NonZeroUsize, ops::Range};

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, Result, TensorDesc, TensorView,
};
use rheon_layers::base::{AddGradient, CopyRows};

use crate::{Access, Freeze, Grown, GrownStep, Held, Place, State, StateBack, StepBuffer};

/// Failures accessing the row tensors of a state.
#[derive(Debug, thiserror::Error)]
pub enum RowError {
    /// The number of rows would overflow.
    #[error("{kept} and {rows} rows")]
    Growth {
        /// Kept.
        kept: usize,
        /// Number of rows.
        rows: usize,
    },
    /// A write requires write access.
    #[error("a stage that only reads")]
    ReadOnly,
    /// The tensor index is out of range.
    #[error("no tensor {tensor} of {count}")]
    Tensor {
        /// Tensor index.
        tensor: usize,
        /// Number of entries.
        count: usize,
    },
    /// The single-tensor operation received several tensors.
    #[error("a state of {raw} raw and {pooled} pooled tensors, written each")]
    Multiple {
        /// Raw.
        raw: usize,
        /// Pooled.
        pooled: usize,
    },
    /// There is no raw tensor to write.
    #[error("no raw tensor")]
    Raw,
    /// The raw tensor index is out of bounds.
    #[error("no raw tensor {tensor} of {count}")]
    RawIndex {
        /// Tensor index.
        tensor: usize,
        /// Number of entries.
        count: usize,
    },
    /// The last block has missing rows.
    #[error("{unfinished} rows of a block that aren't kept")]
    Unfinished {
        /// Unfinished.
        unfinished: usize,
    },
    /// A sequence's chunks must be in order and apart.
    #[error("chunks out of order or overlapping at {chunk:?}")]
    Chunks {
        /// The chunk that begins before the last ended.
        chunk: Place,
    },
    /// Each tensor of kept rows takes a gradient.
    #[error("gradients of {actual} tensors for {expected}")]
    Gradients {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// A gradient of kept rows is shorter than the rows it is of.
    #[error("{rows} rows from {first}, at row {offset}")]
    Gradient {
        /// Number of rows.
        rows: usize,
        /// Place of the first.
        first: usize,
        /// Its row in the gradient.
        offset: usize,
    },
    /// No chunk wrote some of the rows.
    #[error("a gradient of rows {rows:?}, which no chunk wrote")]
    Unwritten {
        /// Places of the rows.
        rows: Range<usize>,
    },
}

/// Keeps every row, or the last ones that any reader needs, of each of its tensors as [`Grown`] rows: in one memory where the backend
/// puts buffers behind each other, moved only when it's full.
pub struct Rows;

/// A tensor that has a row for each row of the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTensor {
    /// Type of its values.
    pub dtype: DType,
    /// Values in a row.
    pub width: usize,
}

/// What [`Rows`] keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowsParams {
    /// The tensors, such as keys and values.
    pub tensors: Vec<RowTensor>,
    /// How many rows through itself the reader that needs most reads at most; `None` if one reads all.
    pub window: Option<NonZeroUsize>,
}

/// Rows that are kept, of each tensor.
pub struct KeptRows<B: Backend> {
    first: usize,
    rows: usize,
    tensors: Vec<Grown<B>>,
}

impl<B: Backend> Clone for KeptRows<B> {
    fn clone(&self) -> Self {
        Self {
            first: self.first,
            rows: self.rows,
            tensors: self.tensors.clone(),
        }
    }
}

impl<B: Backend> KeptRows<B> {
    fn none(params: &RowsParams) -> Self {
        Self {
            first: 0,
            rows: 0,
            tensors: params.tensors.iter().map(|t| Grown::new(*t)).collect(),
        }
    }

    /// Place of the first row.
    pub const fn first(&self) -> usize {
        self.first
    }

    /// Number of rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Rows that the memory of the first tensor's rows has room for; 0 where each step's rows are in a buffer of their own.
    pub fn room(&self) -> usize {
        self.tensors.first().map_or(0, Grown::room)
    }

    /// The rows of tensor `tensor`, oldest first.
    ///
    /// # Panics
    ///
    /// If there is no such tensor.
    pub fn tensor(&self, tensor: usize) -> impl Iterator<Item = CacheRows<'_, B>> {
        self.tensors[tensor].cached().into_iter()
    }

    /// Drops the rows before place `first`.
    fn drop_before(&mut self, first: usize) {
        let Some(drop) = first.checked_sub(self.first).filter(|&n| n > 0) else {
            return;
        };
        let left = self.rows.saturating_sub(drop);
        (self.first, self.rows) = (self.first + drop, left);
        for tensor in &mut self.tensors {
            tensor.keep_last(left);
        }
    }
}

/// What a step makes of [`Rows`]: of each tensor, room for its rows.
pub struct RowsStep<B: Backend> {
    tensors: Vec<GrownStep<B>>,
}

/// A tensor's kept rows, where they are once their move is recorded, and where the step's rows go.
pub type Written<'a, B> = (Vec<CacheRows<'a, B>>, &'a mut <B as Backend>::Buffer);

impl<B: Backend> RowsStep<B> {
    /// Records the move of `kept`, which the step was staged from, if that is due; returns where the step's rows of each tensor go.
    pub fn record<'s>(
        &'s mut self,
        kept: &'s KeptRows<B>,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<Vec<&'s mut B::Buffer>> {
        let written = self.record_beside(kept, backend, batch)?;
        Ok(written.into_iter().map(|(_, next)| next).collect())
    }

    /// The same, each beside the tensor's kept rows.
    pub fn record_beside<'s>(
        &'s mut self,
        kept: &'s KeptRows<B>,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<Vec<Written<'s, B>>> {
        let tensors = self.tensors.iter_mut().zip(&kept.tensors);
        tensors
            .map(|(step, kept)| step.record(kept, backend, batch))
            .collect()
    }
}

/// For each of its tensors, in order, the gradient of the step's rows, `[rows, width]`; and of the rows kept, by chunk.
impl<B: Backend> StateBack<B> for Rows {
    type Written = Vec<B::Buffer>;
    type KeptGrad = KeptGradRows<B>;

    fn kept_grad(backend: &B, params: &RowsParams, chunks: &[Place]) -> Result<KeptGradRows<B>> {
        let mut end = 0;
        for chunk in chunks {
            let after = chunk.start.checked_add(chunk.rows);
            end = match after {
                Some(after) if chunk.start >= end => after,
                _ => {
                    return Err(Error::contract(RowError::Chunks { chunk: *chunk }));
                }
            };
        }
        let most = chunks.iter().map(|c| c.rows).max().unwrap_or(0);
        let zeros = |width: usize, rows: usize| {
            // `-0.0`, to which adding a value that arithmetic made gives its bits: so the first contribution is as if written.
            let bytes: Vec<u8> = (0..rows * width)
                .flat_map(|_| (-0.0_f32).to_le_bytes())
                .collect();
            backend.upload(&TensorView::new(
                TensorDesc::new(DType::F32, [rows, width]),
                &bytes,
            )?)
        };
        let widths: Vec<usize> = params.tensors.iter().map(|t| t.width).collect();
        let mut all = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            let tensors = widths.iter().map(|&w| zeros(w, chunk.rows));
            all.push(ChunkGrad {
                place: chunk,
                tensors: tensors.collect::<Result<_>>()?,
                given: false,
            });
        }
        let zeros = widths.iter().map(|&w| zeros(w, most));
        Ok(KeptGradRows {
            chunks: all,
            zeros: zeros.collect::<Result<_>>()?,
            widths,
        })
    }

    fn take_kept(grad: &mut KeptGradRows<B>, chunk: Place) -> Option<Vec<B::Buffer>> {
        let at = grad
            .chunks
            .iter()
            .position(|c| c.place == chunk && c.given)?;
        Some(grad.chunks.remove(at).tensors)
    }
}

/// A sequence's gradient of the rows [`Rows`] keeps: each tensor's, `f32`, by the chunk that wrote them.
pub struct KeptGradRows<B: Backend> {
    chunks: Vec<ChunkGrad<B>>,
    /// Each tensor's `-0.0`, as many rows as the longest chunk.
    zeros: Vec<B::Buffer>,
    widths: Vec<usize>,
}

/// One chunk's part of [`KeptGradRows`].
struct ChunkGrad<B: Backend> {
    place: Place,
    tensors: Vec<B::Buffer>,
    /// Whether a reader's addition to it [succeeded](KeptGradRows::given).
    given: bool,
}

impl<B: Backend> KeptGradRows<B> {
    /// Adds `grads`, each tensor's gradient, `f32`, of `rows` rows of the sequence from place `first` on, the first of them at row
    /// `offset` of its buffer, to the chunks that wrote those rows, each element once; gives the places of those chunks, which
    /// [`given`](Self::given) marks once what encoded the addition has succeeded. Fails for rows of no chunk.
    pub fn add(
        &mut self,
        backend: &B,
        batch: &mut B::Batch,
        (first, rows): (usize, usize),
        (grads, offset): (&[&B::Buffer], usize),
    ) -> Result<Vec<Place>>
    where
        B: CopyRows + AddGradient,
    {
        if grads.len() != self.widths.len() {
            return Err(Error::mismatch(RowError::Gradients {
                actual: grads.len(),
                expected: self.widths.len(),
            }));
        }
        let too_many = || {
            Error::mismatch(RowError::Gradient {
                rows,
                first,
                offset,
            })
        };
        for (grad, &width) in grads.iter().zip(&self.widths) {
            let held = TensorDesc::count_rows(DType::F32, width, grad.byte_len())?;
            if offset.checked_add(rows).is_none_or(|end| end > held) {
                return Err(too_many());
            }
        }
        let end = first.checked_add(rows).ok_or_else(too_many)?;
        let covered: usize = self
            .chunks
            .iter()
            .map(|c| overlap(c.place, first, end))
            .sum();
        if covered != rows {
            return Err(Error::contract(RowError::Unwritten { rows: first..end }));
        }
        let mut added = Vec::new();
        for chunk in &mut self.chunks {
            let (s, r) = (chunk.place.start, chunk.place.rows);
            let (a, b) = (first.max(s), end.min(s + r));
            if a >= b {
                continue;
            }
            for ((grad, own), (zeros, &width)) in grads
                .iter()
                .zip(&mut chunk.tensors)
                .zip(self.zeros.iter().zip(&self.widths))
            {
                // The chunk's rows, `-0.0` where `grad` has none.
                let from = [
                    CacheRows {
                        buffer: zeros,
                        start: 0,
                        rows: a - s,
                    },
                    CacheRows {
                        buffer: *grad,
                        start: offset + (a - first),
                        rows: b - a,
                    },
                    CacheRows {
                        buffer: zeros,
                        start: 0,
                        rows: s + r - b,
                    },
                ];
                let from: Vec<_> = from.into_iter().filter(|f| f.rows > 0).collect();
                let mut part = backend.alloc_unset(&TensorDesc::new(DType::F32, [r, width]))?;
                backend.copy_rows(batch, width * 4, &from, &mut part)?;
                backend.add_gradient(batch, &part, own)?;
            }
            added.push(chunk.place);
        }
        Ok(added)
    }

    /// Marks the chunks at `places` as given to, once what added to them has succeeded.
    pub fn given(&mut self, places: &[Place]) {
        for chunk in &mut self.chunks {
            chunk.given |= places.contains(&chunk.place);
        }
    }
}

/// Rows of the chunk at `place` among `first` to `end`.
fn overlap(place: Place, first: usize, end: usize) -> usize {
    end.min(place.start + place.rows)
        .saturating_sub(first.max(place.start))
}

impl<B: CopyRows> Freeze<B> for Rows {
    fn freeze(
        backend: &B,
        batch: &mut B::Batch,
        _: &RowsParams,
        _: &KeptRows<B>,
        step: &RowsStep<B>,
    ) -> Result<RowsStep<B>> {
        let tensors = step.tensors.iter().map(|t| t.freeze(backend, batch));
        Ok(RowsStep {
            tensors: tensors.collect::<Result<_>>()?,
        })
    }
}

impl<B: Backend> State<B> for Rows {
    type Params = RowsParams;
    type Kept = KeptRows<B>;
    type Step = RowsStep<B>;

    fn empty(_: &B, params: &RowsParams) -> Result<KeptRows<B>> {
        Ok(KeptRows::none(params))
    }

    fn stage(backend: &B, _: &RowsParams, kept: &KeptRows<B>, at: Place) -> Result<RowsStep<B>> {
        if kept.rows.checked_add(at.rows).is_none() {
            return Err(Error::mismatch(RowError::Growth {
                kept: kept.rows,
                rows: at.rows,
            }));
        }
        let tensors = kept.tensors.iter().map(|t| t.stage(backend, at.rows));
        Ok(RowsStep {
            tensors: tensors.collect::<Result<_>>()?,
        })
    }

    fn buffers(step: &RowsStep<B>) -> Vec<StepBuffer> {
        step.tensors
            .iter()
            .flat_map(GrownStep::buffers)
            .flatten()
            .map(StepBuffer::of)
            .collect()
    }

    fn recorded(_: &RowsParams, step: &RowsStep<B>, _: Place, accepted: usize) -> bool {
        accepted == 0 || step.tensors.iter().all(GrownStep::is_recorded)
    }

    fn can_keep(_: &RowsParams, _: &RowsStep<B>, _: Place, _: usize) -> bool {
        true
    }

    fn kept(
        backend: &B,
        params: &RowsParams,
        mut kept: KeptRows<B>,
        step: RowsStep<B>,
        at: Place,
        accepted: usize,
    ) -> KeptRows<B> {
        for (tensor, step) in kept.tensors.iter_mut().zip(step.tensors) {
            tensor.publish(backend, step, accepted);
        }
        kept.rows += accepted;
        if let Some(window) = params.window {
            // The next row reads the first that is left at the earliest.
            kept.drop_before((at.start + accepted).saturating_sub(window.get() - 1));
        }
        kept
    }
}

impl<'a, B: Backend> Held<'a, B, Rows> {
    /// The step's rows of each tensor, to be written by this stage. Also records the move of what is kept, if that is due, so a stage
    /// that writes has to call it.
    pub fn write(&mut self, backend: &B, batch: &mut B::Batch) -> Result<Vec<&mut B::Buffer>>
    where
        B: CopyRows,
    {
        let written = self.reborrow().into_written(backend, batch)?;
        Ok(written.into_iter().map(|(_, next)| next).collect())
    }

    /// As [`write`](Self::write), for as long as the state is held, each tensor's step rows beside its kept rows, where they are
    /// once their move is recorded.
    pub fn into_written(self, backend: &B, batch: &mut B::Batch) -> Result<Vec<Written<'a, B>>>
    where
        B: CopyRows,
    {
        let Access::Write(step) = self.step else {
            return Err(Error::contract(RowError::ReadOnly));
        };
        step.record_beside(self.kept, backend, batch)
    }

    /// The rows of tensor `tensor` that this stage may read, oldest first: those that are kept, and then the step's, unless the stage
    /// doesn't use that. The first is at [`first`](Self::first).
    pub fn rows(&self, tensor: usize) -> Result<Vec<CacheRows<'_, B>>> {
        rows(
            self.params,
            self.kept,
            self.step.get(),
            self.at.rows,
            tensor,
        )
    }

    /// Place of the first row that this stage may read.
    pub const fn first(&self) -> usize {
        self.kept.first
    }
}

/// The kept rows of tensor `tensor`, then the step's `rows`, if there is one: where they moved, once the step recorded that.
pub fn rows<'a, B: Backend>(
    params: &RowsParams,
    kept: &'a KeptRows<B>,
    step: Option<&'a RowsStep<B>>,
    rows: usize,
    tensor: usize,
) -> Result<Vec<CacheRows<'a, B>>> {
    if tensor >= params.tensors.len() {
        return Err(Error::contract(RowError::Tensor {
            tensor,
            count: params.tensors.len(),
        }));
    }
    let Some(step) = step else {
        return Ok(kept.tensor(tensor).collect());
    };
    // Where the kept rows moved, if the step's writer recorded that, so that they're next to the step's.
    let own = &step.tensors[tensor];
    let mut all = own.kept(&kept.tensors[tensor]);
    all.push(CacheRows {
        buffer: own.next(),
        start: 0,
        rows,
    });
    Ok(all)
}
