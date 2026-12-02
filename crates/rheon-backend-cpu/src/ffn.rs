//! Dense feed-forward layers.

use rheon_core::{QuantFormat, Result, backend::DeviceBuffer as _};
use rheon_layers_base::Linear;
use rheon_layers_ffn::{ExactFeedForward, FeedForward, SwigluActivation, SwigluParams};

use crate::{Backend, Batch, Buffer, Command, base::Matrix, element::Element, math::swiglu};

/// The activation, elementwise.
pub struct Op {
    t: Element,
    clamp: Option<f32>,
    gate: Buffer,
    up: Buffer,
    out: Buffer,
}

impl Op {
    pub fn run(self) -> Result<()> {
        let (gate, up) = (self.t.read(&self.gate), self.t.read(&self.up));
        let values: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&gate, &up)| swiglu(self.t, gate, up, self.clamp))
            .collect();
        self.t.write(&self.out, &values)
    }
}

impl SwigluActivation for Backend {
    fn swiglu(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        gate: &Buffer,
        up: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let inner = params.inner(t.rows(gate, params.intermediate)?);
        inner.check_bytes(up.byte_len())?;
        inner.check_bytes(out.byte_len())?;
        batch.run(Command::Ffn(Op {
            t,
            clamp: params.clamp,
            gate: gate.alias(),
            up: up.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

/// Uses the default composition.
impl<Q: QuantFormat> FeedForward<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat> ExactFeedForward<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
