use std::num::NonZeroUsize;

use rheon_core::{Backend, CacheRows, Error, Result};
use rheon_layers::base::CopyRows;

use crate::{
    Access, Held, Place, RowError, State, StepBuffer,
    rows::{self, KeptRows, RowTensor, Rows, RowsParams, RowsStep, Written},
};

/// Rows that stand for blocks of a sequence's rows: a row for each complete block, and the rows of the unfinished block that it is
/// made of, each of one or more tensors. Both are [`Rows`]: those of blocks count blocks.
pub struct Pooled;

/// What [`Pooled`] keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PooledParams {
    raw: RowsParams,
    pooled: RowsParams,
    block: NonZeroUsize,
}

impl PooledParams {
    /// Rows `raw` of each row of the sequence, and `pooled` of each block of `block` rows.
    pub fn new(raw: RowTensor, pooled: RowTensor, block: NonZeroUsize) -> Self {
        Self::of(vec![raw], vec![pooled], block)
    }

    /// The same, of rows of each of the tensors `raw` and `pooled`.
    pub const fn of(raw: Vec<RowTensor>, pooled: Vec<RowTensor>, block: NonZeroUsize) -> Self {
        Self {
            raw: RowsParams {
                tensors: raw,
                window: Some(block),
            },
            pooled: RowsParams {
                tensors: pooled,
                window: None,
            },
            block,
        }
    }

    /// The tensors of each row.
    pub fn raw(&self) -> &[RowTensor] {
        &self.raw.tensors
    }

    /// The tensors of each block.
    pub fn pooled(&self) -> &[RowTensor] {
        &self.pooled.tensors
    }

    /// Rows of a block.
    pub const fn block(&self) -> usize {
        self.block.get()
    }

    /// The blocks that `at`'s rows complete, as a place among blocks.
    const fn blocks(&self, at: Place) -> Place {
        let b = self.block.get();
        Place {
            start: at.start / b,
            rows: (at.start + at.rows) / b - at.start / b,
        }
    }
}

/// What [`Pooled`] keeps of a sequence.
pub struct KeptPooled<B: Backend> {
    raw: KeptRows<B>,
    pooled: KeptRows<B>,
}

impl<B: Backend> KeptPooled<B> {
    /// The rows of the complete blocks kept, of the first pooled tensor, oldest first.
    pub fn pooled(&self) -> impl Iterator<Item = CacheRows<'_, B>> {
        self.pooled_of(0)
    }

    /// The same, of pooled tensor `tensor`.
    ///
    /// # Panics
    ///
    /// If there is no such tensor.
    pub fn pooled_of(&self, tensor: usize) -> impl Iterator<Item = CacheRows<'_, B>> {
        self.pooled.tensor(tensor)
    }

    /// The raw rows kept, of raw tensor `tensor`, oldest first: at least those of the unfinished block.
    ///
    /// # Panics
    ///
    /// If there is no such tensor.
    pub fn raw_of(&self, tensor: usize) -> impl Iterator<Item = CacheRows<'_, B>> {
        self.raw.tensor(tensor)
    }
}

impl<B: Backend> Clone for KeptPooled<B> {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw.clone(),
            pooled: self.pooled.clone(),
        }
    }
}

/// What a step makes of [`Pooled`]: its rows, and the rows of the blocks they complete, if they complete any.
pub struct PooledStep<B: Backend> {
    raw: RowsStep<B>,
    pooled: Option<RowsStep<B>>,
}

impl<B: Backend> State<B> for Pooled {
    type Params = PooledParams;
    type Kept = KeptPooled<B>;
    type Step = PooledStep<B>;

    fn empty(backend: &B, params: &PooledParams) -> Result<KeptPooled<B>> {
        Ok(KeptPooled {
            raw: Rows::empty(backend, &params.raw)?,
            pooled: Rows::empty(backend, &params.pooled)?,
        })
    }

    fn stage(
        backend: &B,
        params: &PooledParams,
        kept: &KeptPooled<B>,
        at: Place,
    ) -> Result<PooledStep<B>> {
        let blocks = params.blocks(at);
        let pooled =
            (blocks.rows > 0).then(|| Rows::stage(backend, &params.pooled, &kept.pooled, blocks));
        Ok(PooledStep {
            raw: Rows::stage(backend, &params.raw, &kept.raw, at)?,
            pooled: pooled.transpose()?,
        })
    }

    fn buffers(step: &PooledStep<B>) -> Vec<StepBuffer> {
        let mut all = Rows::buffers(&step.raw);
        all.extend(step.pooled.iter().flat_map(Rows::buffers));
        all
    }

    fn recorded(params: &PooledParams, step: &PooledStep<B>, at: Place, accepted: usize) -> bool {
        let done = params.blocks(Place {
            start: at.start,
            rows: accepted,
        });
        let pooled = step.pooled.as_ref().is_none_or(|pooled| {
            Rows::recorded(&params.pooled, pooled, params.blocks(at), done.rows)
        });
        Rows::recorded(&params.raw, &step.raw, at, accepted) && pooled
    }

    fn can_keep(_: &PooledParams, _: &PooledStep<B>, _: Place, _: usize) -> bool {
        true
    }

    fn kept(
        backend: &B,
        params: &PooledParams,
        kept: KeptPooled<B>,
        step: PooledStep<B>,
        at: Place,
        accepted: usize,
    ) -> KeptPooled<B> {
        let done = params.blocks(Place {
            start: at.start,
            rows: accepted,
        });
        let pooled = match step.pooled {
            // What a prefix that completes no block staged is left.
            Some(pooled) if done.rows > 0 => Rows::kept(
                backend,
                &params.pooled,
                kept.pooled,
                pooled,
                params.blocks(at),
                done.rows,
            ),
            _ => kept.pooled,
        };
        KeptPooled {
            raw: Rows::kept(backend, &params.raw, kept.raw, step.raw, at, accepted),
            pooled,
        }
    }
}

impl<'a, B: Backend> Held<'a, B, Pooled> {
    /// The step's rows, and those of the blocks they complete, if any, to be written by this stage, of a state of one tensor of each.
    /// Also copies what is kept, if that is due, so a stage that writes has to call it.
    pub fn write(
        &mut self,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<(&mut B::Buffer, Option<&mut B::Buffer>)>
    where
        B: CopyRows,
    {
        let p = self.params;
        if p.raw.tensors.len() != 1 || p.pooled.tensors.len() != 1 {
            return Err(Error::contract(RowError::Multiple {
                raw: p.raw.tensors.len(),
                pooled: p.pooled.tensors.len(),
            }));
        }
        let (raw, pooled) = self.write_each(backend, batch)?;
        let raw = (raw.into_iter().next()).ok_or_else(|| Error::contract(RowError::Raw))?;
        Ok((raw, pooled.and_then(|pooled| pooled.into_iter().next())))
    }

    /// The same, of each tensor, in order.
    #[expect(clippy::type_complexity, reason = "the tensors of each")]
    pub fn write_each(
        &mut self,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<(Vec<&mut B::Buffer>, Option<Vec<&mut B::Buffer>>)>
    where
        B: CopyRows,
    {
        let (raw, pooled) = self.reborrow().into_written_each(backend, batch)?;
        let pooled = pooled.map(|pooled| pooled.into_iter().map(|(_, next)| next).collect());
        Ok((raw, pooled))
    }

    /// As [`write_each`](Self::write_each), for as long as the state is held, each pooled tensor's step rows beside its kept rows,
    /// where they are once their move is recorded.
    #[expect(clippy::type_complexity, reason = "the tensors of each")]
    pub fn into_written_each(
        self,
        backend: &B,
        batch: &mut B::Batch,
    ) -> Result<(Vec<&'a mut B::Buffer>, Option<Vec<Written<'a, B>>>)>
    where
        B: CopyRows,
    {
        let Access::Write(step) = self.step else {
            return Err(Error::contract(RowError::ReadOnly));
        };
        let kept = self.kept;
        let raw = step.raw.record(&kept.raw, backend, batch)?;
        let pooled = match &mut step.pooled {
            Some(pooled) => Some(pooled.record_beside(&kept.pooled, backend, batch)?),
            None => None,
        };
        Ok((raw, pooled))
    }

    /// The kept rows of the unfinished block, its last `start % block`, of the first raw tensor, oldest first. With the step's, they
    /// make the blocks it completes.
    pub fn unfinished(&self) -> Result<Vec<CacheRows<'a, B>>> {
        self.unfinished_of(0)
    }

    /// The same, of raw tensor `tensor`.
    pub fn unfinished_of(&self, tensor: usize) -> Result<Vec<CacheRows<'a, B>>> {
        if tensor >= self.params.raw.tensors.len() {
            return Err(Error::contract(RowError::RawIndex {
                tensor,
                count: self.params.raw.tensors.len(),
            }));
        }
        let unfinished = self.at.start % self.params.block();
        let extra = self.kept.raw.rows().checked_sub(unfinished);
        let mut extra =
            extra.ok_or_else(|| Error::mismatch(RowError::Unfinished { unfinished }))?;
        let mut all: Vec<_> = self.kept.raw.tensor(tensor).collect();
        all.retain_mut(|r| {
            let some = extra.min(r.rows);
            extra -= some;
            r.start += some;
            r.rows -= some;
            r.rows > 0
        });
        Ok(all)
    }

    /// The rows of complete blocks that this stage may read, of the first pooled tensor, oldest first: those kept, then the step's,
    /// unless the stage doesn't use that.
    pub fn pooled(&self) -> Result<Vec<CacheRows<'_, B>>> {
        self.pooled_of(0)
    }

    /// The same, of pooled tensor `tensor`.
    pub fn pooled_of(&self, tensor: usize) -> Result<Vec<CacheRows<'_, B>>> {
        let step = self.step.get().and_then(|step| step.pooled.as_ref());
        let blocks = self.params.blocks(self.at).rows;
        rows::rows(&self.params.pooled, &self.kept.pooled, step, blocks, tensor)
    }

    /// The first place, a block's, of the blocks that this step completes.
    pub const fn first_completed(&self) -> usize {
        self.params.blocks(self.at).start * self.params.block()
    }

    /// How many blocks this step completes.
    pub const fn completed(&self) -> usize {
        self.params.blocks(self.at).rows
    }
}
