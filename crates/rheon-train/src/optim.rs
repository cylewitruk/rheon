//! How an update steps a record.

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Result, TensorDesc};
use rheon_layers_base::{AdamParams, AdamStep};

/// How an update steps each trained record, from its gradient, into new memory: the record's parameters as they are, until the
/// update publishes them.
pub trait Optimizer<B: Backend> {
    /// What it keeps of a record between updates.
    type State: Send;

    /// A record's state before its first step, for its parameters `params`.
    fn state(&self, backend: &B, params: &[&B::Buffer]) -> Result<Self::State>;

    /// Encodes the `step`th step, from one, of a record of `params` with `gradients` and `state`, and gives its next parameters
    /// and state, in new memory.
    fn step(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        numbered: (u32, &Self::State),
        params: &[&B::Buffer],
        gradients: &[&B::Buffer],
    ) -> Result<(Vec<B::Buffer>, Self::State)>;
}

/// Adam, as `torch.optim.Adam` steps (its single-tensor path), without weight decay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adam {
    /// The learning rate.
    pub rate: f64,
    /// The decays of the first and second moments.
    pub betas: [f64; 2],
    /// What is added to the second moment's root.
    pub eps: f64,
}

impl Default for Adam {
    /// The reference's defaults.
    fn default() -> Self {
        Self {
            rate: 1e-3,
            betas: [0.9, 0.999],
            eps: 1e-8,
        }
    }
}

impl<B: AdamStep> Optimizer<B> for Adam {
    /// Each tensor's first and second moments, `f32`.
    type State = Vec<[B::Buffer; 2]>;

    fn state(&self, backend: &B, params: &[&B::Buffer]) -> Result<Self::State> {
        params
            .iter()
            .map(|p| {
                let desc = TensorDesc::new(DType::U8, [p.byte_len()]);
                Ok([backend.alloc(&desc)?, backend.alloc(&desc)?])
            })
            .collect()
    }

    fn step(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        (step, state): (u32, &Self::State),
        params: &[&B::Buffer],
        gradients: &[&B::Buffer],
    ) -> Result<(Vec<B::Buffer>, Self::State)> {
        if params.len() != gradients.len() || params.len() != state.len() {
            return Err(Error::Shape(format!(
                "a step of {} tensors with {} gradients and {} moments",
                params.len(),
                gradients.len(),
                state.len()
            )));
        }
        let adam = AdamParams {
            rate: self.rate,
            betas: self.betas,
            eps: self.eps,
            step,
        };
        let (mut next, mut moments) = (
            Vec::with_capacity(params.len()),
            Vec::with_capacity(params.len()),
        );
        for ((param, grad), [m, v]) in params.iter().zip(gradients).zip(state) {
            let desc = TensorDesc::new(DType::U8, [param.byte_len()]);
            let alloc = || backend.alloc_unset(&desc);
            let (mut next_m, mut next_v, mut next_p) = (alloc()?, alloc()?, alloc()?);
            let inputs = [*param, *grad, m, v];
            backend.adam_step(
                batch,
                &adam,
                inputs,
                [&mut next_m, &mut next_v, &mut next_p],
            )?;
            next.push(next_p);
            moments.push([next_m, next_v]);
        }
        Ok((next, moments))
    }
}
