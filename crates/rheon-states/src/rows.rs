use std::num::NonZeroUsize;

use rheon_core::{Backend, CacheRows, DType, Error, Result};
use rheon_layers::base::CopyRows;

use crate::{Access, Grown, GrownStep, Held, Place, State, StateBack, StepBuffer};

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

/// For each of its tensors, in order, the gradient of the step's rows, `[rows, width]`.
impl<B: Backend> StateBack<B> for Rows {
    type Written = Vec<B::Buffer>;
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
