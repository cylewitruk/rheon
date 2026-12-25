use std::sync::Arc;

use rheon_core::{Backend, Result, TensorDesc};

use crate::{Place, State, StepBuffer};

/// Tensors of a fixed size that a step writes whole, such as a convolution's window and a recurrence's state. A step writes them after
/// its last row; a [checked](State::stage_checked) one after each of its rows, in as many slots, so that any first part of it can be kept.
#[derive(Clone, Copy, Debug)]
pub struct Recurrent;

/// Settings of a [`Recurrent`] state: its tensors. Each starts at zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentParams {
    /// The tensors, in order.
    pub tensors: Vec<TensorDesc>,
}

/// What a [`Recurrent`] state keeps: its tensors after the last row kept, in slot `slot` of each buffer.
#[derive(Debug)]
pub struct KeptRecurrent<B: Backend> {
    /// One buffer for each tensor, of one or more slots.
    pub tensors: Arc<[B::Buffer]>,
    /// Which slot is kept.
    pub slot: usize,
}

impl<B: Backend> Clone for KeptRecurrent<B> {
    fn clone(&self) -> Self {
        Self {
            tensors: Arc::clone(&self.tensors),
            slot: self.slot,
        }
    }
}

/// What a step makes of a [`Recurrent`] state.
#[derive(Debug)]
pub struct RecurrentStep<B: Backend> {
    /// One buffer for each tensor: in slot `r`, the tensor after row `r`, if `every_row`; else in slot 0, after the last.
    pub tensors: Vec<B::Buffer>,
    /// Whether the step writes the tensors after every row.
    pub every_row: bool,
}

impl RecurrentParams {
    /// Room for a step that writes `slots` slots of each tensor.
    fn step<B: Backend>(
        &self,
        backend: &B,
        slots: usize,
        every_row: bool,
    ) -> Result<RecurrentStep<B>> {
        let tensors = (self.tensors.iter())
            .map(|desc| match slots {
                1 => backend.alloc_unset(desc),
                _ => backend.alloc_unset(&slotted(desc, slots)),
            })
            .collect::<Result<_>>()?;
        Ok(RecurrentStep { tensors, every_row })
    }
}

/// Descriptor of `slots` slots of `desc`.
fn slotted(desc: &TensorDesc, slots: usize) -> TensorDesc {
    TensorDesc::new(desc.dtype, [&[slots][..], &desc.shape].concat())
}

impl<B: Backend> State<B> for Recurrent {
    type Params = RecurrentParams;
    type Kept = KeptRecurrent<B>;
    type Step = RecurrentStep<B>;

    fn empty(backend: &B, params: &RecurrentParams) -> Result<KeptRecurrent<B>> {
        let tensors = (params.tensors.iter())
            .map(|desc| backend.alloc(desc))
            .collect::<Result<Vec<_>>>()?;
        Ok(KeptRecurrent {
            tensors: tensors.into(),
            slot: 0,
        })
    }

    fn stage(
        backend: &B,
        params: &RecurrentParams,
        _: &KeptRecurrent<B>,
        _: Place,
    ) -> Result<RecurrentStep<B>> {
        params.step(backend, 1, false)
    }

    fn stage_checked(
        backend: &B,
        params: &RecurrentParams,
        _: &KeptRecurrent<B>,
        at: Place,
    ) -> Result<RecurrentStep<B>> {
        params.step(backend, at.rows, true)
    }

    fn buffers(step: &RecurrentStep<B>) -> Vec<StepBuffer> {
        step.tensors.iter().map(StepBuffer::of).collect()
    }

    fn can_keep(_: &RecurrentParams, step: &RecurrentStep<B>, at: Place, accepted: usize) -> bool {
        step.every_row || accepted == at.rows
    }

    fn kept(
        _: &B,
        _: &RecurrentParams,
        _: KeptRecurrent<B>,
        step: RecurrentStep<B>,
        _: Place,
        accepted: usize,
    ) -> KeptRecurrent<B> {
        KeptRecurrent {
            tensors: step.tensors.into(),
            slot: if step.every_row { accepted - 1 } else { 0 },
        }
    }
}
