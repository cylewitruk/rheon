//! How an update steps a record.

use std::collections::BTreeMap;

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, ReadBack, Result, TensorDesc, TensorView,
};
use rheon_layers::base::{AdamParams, AdamStep};

/// Invalid inputs or saved moments for Adam.
#[derive(Debug, thiserror::Error)]
pub enum AdamError {
    /// The parameter, gradient and moment counts differ.
    #[error("a step of {params} tensors with {gradients} gradients and {moments} moments")]
    Step {
        /// Parameter tensor count.
        params: usize,
        /// Gradient tensor count.
        gradients: usize,
        /// Moment pair count.
        moments: usize,
    },
    /// The state must hold two fields per parameter.
    #[error("{actual} fields of Adam's state, not {expected}")]
    Fields {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// An expected moment is absent.
    #[error("Adam's state without {name}")]
    Missing {
        /// Name in the input.
        name: String,
    },
    /// A moment has the wrong type or shape.
    #[error("Adam's {name} of {actual:?}, not {want:?}")]
    Moment {
        /// Name in the input.
        name: String,
        /// Observed value.
        actual: TensorDesc,
        /// Required value.
        want: TensorDesc,
    },
}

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

/// An optimizer whose state is written to a file and read from one, so that a run stops and goes on.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't write or read its state on backend `{B}`",
    label = "saving and going on need `SavesState` for this optimizer and backend"
)]
pub trait SavesState<B: Backend>: Optimizer<B> {
    /// Its name in a file.
    const KIND: &'static str;

    /// Its settings, by name, each as its file keeps it: a state goes on only under the same.
    fn settings(&self) -> BTreeMap<String, String>;

    /// The fields of `state`, by name, none with a `.`, each with its descriptor and bytes, read back.
    fn write(backend: &B, state: &Self::State) -> Result<Vec<(String, TensorDesc, Vec<u8>)>>
    where
        B: ReadBack;

    /// The state of a record of `params` from its `fields`, by name, uploaded. Fails unless they are exactly its fields, each of
    /// the descriptor its tensor asks.
    fn read(
        backend: &B,
        params: &[&B::Buffer],
        fields: &BTreeMap<&str, TensorView<'_>>,
    ) -> Result<Self::State>;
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
            return Err(Error::mismatch(AdamError::Step {
                params: params.len(),
                gradients: gradients.len(),
                moments: state.len(),
            }));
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

impl<B: AdamStep> SavesState<B> for Adam {
    const KIND: &'static str = "adam";

    /// Its rate, betas and `eps`, each by its bits.
    fn settings(&self) -> BTreeMap<String, String> {
        let bits = |v: f64| format!("{:016x}", v.to_bits());
        BTreeMap::from([
            ("rate".into(), bits(self.rate)),
            ("beta1".into(), bits(self.betas[0])),
            ("beta2".into(), bits(self.betas[1])),
            ("eps".into(), bits(self.eps)),
        ])
    }

    /// Each tensor's moments, `m{i}` and `v{i}`, `f32`.
    fn write(backend: &B, state: &Self::State) -> Result<Vec<(String, TensorDesc, Vec<u8>)>>
    where
        B: ReadBack,
    {
        let mut fields = Vec::with_capacity(2 * state.len());
        for (i, moments) in state.iter().enumerate() {
            for (name, moment) in ["m", "v"].into_iter().zip(moments) {
                let desc = TensorDesc::new(DType::F32, [moment.byte_len() / 4]);
                fields.push((format!("{name}{i}"), desc, backend.read_back(moment)?));
            }
        }
        Ok(fields)
    }

    fn read(
        backend: &B,
        params: &[&B::Buffer],
        fields: &BTreeMap<&str, TensorView<'_>>,
    ) -> Result<Self::State> {
        if fields.len() != 2 * params.len() {
            return Err(Error::request(AdamError::Fields {
                actual: fields.len(),
                expected: 2 * params.len(),
            }));
        }
        let mut state = Vec::with_capacity(params.len());
        for (i, param) in params.iter().enumerate() {
            let want = TensorDesc::new(DType::F32, [param.byte_len() / 4]);
            let moment = |name: &str| {
                let name = format!("{name}{i}");
                let view = fields
                    .get(name.as_str())
                    .ok_or_else(|| Error::request(AdamError::Missing { name: name.clone() }))?;
                if *view.desc() != want {
                    return Err(Error::mismatch(AdamError::Moment {
                        name,
                        actual: view.desc().clone(),
                        want: want.clone(),
                    }));
                }
                // Held as bytes, as `state` makes them.
                let bytes = TensorDesc::new(DType::U8, [param.byte_len()]);
                backend.upload(&TensorView::new(bytes, view.bytes())?)
            };
            state.push([moment("m")?, moment("v")?]);
        }
        Ok(state)
    }
}
