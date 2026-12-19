//! Dense feed-forward layers.

use rheon_core::{
    DType, QuantFormat, Result, TensorDesc, WeightArithmetic, backend::DeviceBuffer as _,
};
use rheon_layers::{
    base::{Contribution, Keep, Linear, LinearBack, Term},
    ffn::{
        ExactFeedForward, FeedForward, FeedForwardBack, SwigluActivation, SwigluBack, SwigluParams,
        SwigluRounding, SwigluTerms, SwigluWeights, swiglu_with,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    back::{Out, silu_slope},
    base::Matrix,
    element::Element,
    math::{maximum, minimum, silu, swiglu},
};

/// The activation, elementwise.
pub struct Op {
    t: Element,
    clamp: Option<f32>,
    rounding: SwigluRounding,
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
            .map(|(&gate, &up)| swiglu(self.t, gate, up, self.clamp, self.rounding, 1.0))
            .collect();
        self.t.write(&self.out, &values)
    }
}

/// The activation's gradients, elementwise.
pub struct Back {
    t: Element,
    clamp: Option<f32>,
    rounding: SwigluRounding,
    gate: Buffer,
    up: Buffer,
    dy: Buffer,
    dgate: Out,
    dup: Out,
}

impl Back {
    pub fn run(self) -> Result<()> {
        let (gate, up) = (self.t.read(&self.gate), self.t.read(&self.up));
        let dy = Element::F32.read(&self.dy);
        let limit = self.clamp.map(|limit| self.t.round(limit));
        let mut dgate = Vec::with_capacity(dy.len());
        let mut dup = Vec::with_capacity(dy.len());
        for ((&g, &u), &dy) in gate.iter().zip(&up).zip(&dy) {
            // What lies at or past a limit has no gradient.
            let (g, u, gate_kept, up_kept) = match limit {
                Some(limit) => (
                    minimum(g, limit),
                    minimum(maximum(u, -limit), limit),
                    g < limit,
                    u > -limit && u < limit,
                ),
                None => (g, u, true, true),
            };
            dgate.push(if gate_kept {
                dy * u * silu_slope(g)
            } else {
                0.0
            });
            // The forward multiplies `up` by `T(silu(gate))`, or `silu(gate)` rounding once.
            let factor = match self.rounding {
                SwigluRounding::Twice => self.t.round(silu(g)),
                SwigluRounding::Once => silu(g),
            };
            dup.push(if up_kept { dy * factor } else { 0.0 });
        }
        self.dgate.put(dgate)?;
        self.dup.put(dup)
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let inner = params.inner(t.rows(gate, params.intermediate)?);
        inner.check_bytes(up.byte_len())?;
        inner.check_bytes(out.byte_len())?;
        batch.run(
            Command::Ffn(Op {
                t,
                clamp: params.clamp,
                rounding: params.arithmetic.rounding,
                gate: gate.read_by(&mut uses),
                up: up.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Uses the default composition, keeping what its terms keep where asked.
impl<Q: QuantFormat> FeedForward<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    fn feed_forward_kept<T: Term<Self>>(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        terms: &SwigluTerms<'_, T::Record>,
        x: &Buffer,
        (out, keep): (&mut Buffer, &mut Keep<Self>),
    ) -> Result<()> {
        let layer = (params, weights, arithmetic, terms);
        swiglu_with::<Self, Q, T>(self, batch, layer, x, out, Some(keep))
    }
}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat> ExactFeedForward<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

impl SwigluBack for Backend {
    fn swiglu_back(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        [gate, up]: [&Buffer; 2],
        dy: &Buffer,
        [mut dgate, mut dup]: [Contribution<'_, Self>; 2],
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = t.rows(gate, params.intermediate)?;
        params.inner(rows).check_bytes(up.byte_len())?;
        let gradients = TensorDesc::new(DType::F32, [rows, params.intermediate]);
        for buffer in [dy, &*dgate.out, &*dup.out] {
            gradients.check_bytes(buffer.byte_len())?;
        }
        batch.run(
            Command::FfnBack(Back {
                t,
                clamp: params.clamp,
                rounding: params.arithmetic.rounding,
                gate: gate.read_by(&mut uses),
                up: up.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                dgate: Out::new(&mut dgate, &mut uses),
                dup: Out::new(&mut dup, &mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Uses the default composition.
impl<Q: QuantFormat> FeedForwardBack<Q> for Backend where
    Self: Linear<Q, Matrix = Matrix> + LinearBack<Q>
{
}
