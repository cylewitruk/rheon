use std::{num::NonZeroUsize, sync::Arc};

use rheon_core::{Backend, CacheRows, DType, Error, Result, TensorDesc};
use rheon_layers_base::CopyRows;

use crate::{Access, Held, Place, State};

/// Keeps every row, or the last ones that any reader needs.
///
/// A step's rows are buffers of their own. When they publish, only ranges are picked. If buffers then hold more than twice the rows
/// that are needed, the next step also copies those into buffers of their own, and keeps them instead.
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

/// Rows in buffers, one for each tensor.
struct Segment<B: Backend> {
    buffers: Arc<[B::Buffer]>,
    /// Rows that the buffers have room for.
    room: usize,
    /// The first one kept.
    start: usize,
    rows: usize,
}

impl<B: Backend> Clone for Segment<B> {
    fn clone(&self) -> Self {
        Self {
            buffers: Arc::clone(&self.buffers),
            room: self.room,
            start: self.start,
            rows: self.rows,
        }
    }
}

/// Rows that are kept, next to each other.
pub struct KeptRows<B: Backend> {
    first: usize,
    rows: usize,
    room: usize,
    /// Shared with checkpoints.
    segments: Arc<Vec<Segment<B>>>,
}

impl<B: Backend> Clone for KeptRows<B> {
    fn clone(&self) -> Self {
        Self {
            first: self.first,
            rows: self.rows,
            room: self.room,
            segments: Arc::clone(&self.segments),
        }
    }
}

impl<B: Backend> KeptRows<B> {
    fn none(first: usize) -> Self {
        Self {
            first,
            rows: 0,
            room: 0,
            segments: Arc::default(),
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

    /// Rows that their buffers have room for. Buffers may be shared with checkpoints.
    pub const fn room(&self) -> usize {
        self.room
    }

    /// The rows of tensor `tensor`, oldest first.
    ///
    /// # Panics
    ///
    /// If there is no such tensor.
    pub fn tensor(&self, tensor: usize) -> impl Iterator<Item = CacheRows<'_, B>> {
        self.segments.iter().map(move |s| CacheRows {
            buffer: &s.buffers[tensor],
            start: s.start,
            rows: s.rows,
        })
    }

    /// Adds `rows` rows at the start of `buffers`, which have room for `room`.
    fn push(&mut self, buffers: Vec<B::Buffer>, room: usize, rows: usize) {
        Arc::make_mut(&mut self.segments).push(Segment {
            buffers: buffers.into(),
            room,
            start: 0,
            rows,
        });
        self.room += room;
        self.rows += rows;
    }

    /// Drops the rows before place `first`.
    fn drop_before(&mut self, first: usize) {
        let Some(mut drop) = first.checked_sub(self.first).filter(|&n| n > 0) else {
            return;
        };
        self.first += drop;
        self.rows -= drop;
        let segments = Arc::make_mut(&mut self.segments);
        let whole = segments
            .iter()
            .take_while(|s| {
                let all = s.rows <= drop;
                if all {
                    drop -= s.rows;
                }
                all
            })
            .count();
        for dropped in segments.drain(..whole) {
            self.room -= dropped.room;
        }
        if let Some(cut) = segments.first_mut() {
            cut.start += drop;
            cut.rows -= drop;
        }
    }
}

/// What a step makes of [`Rows`].
pub struct RowsStep<B: Backend> {
    /// The step's rows of each tensor.
    next: Vec<B::Buffer>,
    /// Where the kept rows are copied to, if they are.
    moved: Option<Vec<B::Buffer>>,
}

fn alloc<B: Backend>(backend: &B, params: &RowsParams, rows: usize) -> Result<Vec<B::Buffer>> {
    let descs = params.tensors.iter();
    descs
        .map(|t| backend.alloc(&TensorDesc::new(t.dtype, [rows, t.width])))
        .collect()
}

impl<B: Backend> State<B> for Rows {
    type Params = RowsParams;
    type Kept = KeptRows<B>;
    type Step = RowsStep<B>;

    fn empty(_: &B, _: &RowsParams) -> Result<KeptRows<B>> {
        Ok(KeptRows::none(0))
    }

    fn stage(
        backend: &B,
        params: &RowsParams,
        kept: &KeptRows<B>,
        at: Place,
    ) -> Result<RowsStep<B>> {
        let rows = kept.rows();
        let wasteful = kept.room() > rows.saturating_mul(2);
        let room = if wasteful { rows } else { kept.room() };
        if room.checked_add(at.rows).is_none() {
            return Err(Error::Shape(format!("{room} and {} rows", at.rows)));
        }
        Ok(RowsStep {
            next: alloc(backend, params, at.rows)?,
            moved: wasteful.then(|| alloc(backend, params, rows)).transpose()?,
        })
    }

    fn buffers(step: &RowsStep<B>) -> Vec<&B::Buffer> {
        step.next
            .iter()
            .chain(step.moved.iter().flatten())
            .collect()
    }

    fn can_keep(_: &RowsParams, _: &RowsStep<B>, _: Place, _: usize) -> bool {
        true
    }

    fn kept(
        params: &RowsParams,
        mut kept: KeptRows<B>,
        step: RowsStep<B>,
        at: Place,
        accepted: usize,
    ) -> KeptRows<B> {
        if let Some(moved) = step.moved {
            let KeptRows { first, rows, .. } = kept;
            kept = KeptRows::none(first);
            kept.push(moved, rows, rows);
        }
        kept.push(step.next, at.rows, accepted);
        if let Some(window) = params.window {
            // The next row reads the first that is left at the earliest.
            kept.drop_before((at.start + accepted).saturating_sub(window.get() - 1));
        }
        kept
    }
}

impl<B: Backend> Held<'_, B, Rows> {
    /// The step's rows of each tensor, to be written by this stage. Also copies what is kept, if that is due, so a stage that writes
    /// has to call it.
    pub fn write(&mut self, backend: &B, batch: &mut B::Batch) -> Result<&mut [B::Buffer]>
    where
        B: CopyRows,
    {
        let Access::Write(step) = &mut self.step else {
            return Err(Error::InvalidConfig("a stage that only reads".into()));
        };
        for (at, (moved, t)) in step
            .moved
            .iter_mut()
            .flatten()
            .zip(&self.params.tensors)
            .enumerate()
        {
            let width = t.width * t.dtype.size_bytes();
            let from: Vec<_> = self.kept.tensor(at).collect();
            backend.copy_rows(batch, width, &from, moved)?;
        }
        Ok(&mut step.next)
    }

    /// The rows of tensor `tensor` that this stage may read, oldest first: those that are kept, and then the step's, unless the stage
    /// doesn't use that. The first is at [`first`](Self::first).
    pub fn rows(&self, tensor: usize) -> Result<Vec<CacheRows<'_, B>>> {
        if tensor >= self.params.tensors.len() {
            return Err(Error::InvalidConfig(format!("no tensor {tensor}")));
        }
        let mut rows: Vec<_> = self.kept.tensor(tensor).collect();
        rows.extend(self.step.get().map(|step| CacheRows {
            buffer: &step.next[tensor],
            start: 0,
            rows: self.at.rows,
        }));
        Ok(rows)
    }

    /// Place of the first row that this stage may read.
    pub const fn first(&self) -> usize {
        self.kept.first
    }
}
