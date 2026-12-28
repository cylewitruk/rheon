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
    weights: Option<Vec<f32>>,
    width: usize,
    out: Buffer,
}

impl Op {
    pub fn run(self) -> Result<()> {
        let (gate, up) = (self.t.read(&self.gate), self.t.read(&self.up));
        let values: Vec<f32> = gate
            .iter()
            .zip(&up)
            .enumerate()
            .map(|(i, (&gate, &up))| {
                let weight = self.weights.as_ref().map_or(1.0, |w| w[i / self.width]);
                swiglu(self.t, gate, up, self.clamp, self.rounding, weight)
            })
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
        let mut dgate = Vec::with_capacity(dy.len());
        let mut dup = Vec::with_capacity(dy.len());
        for ((&g, &u), &dy) in gate.iter().zip(&up).zip(&dy) {
            let [g, u] = activation_back(self.t, self.clamp, self.rounding, g, u, dy);
            dgate.push(g);
            dup.push(u);
        }
        self.dgate.put(dgate)?;
        self.dup.put(dup)
    }
}

/// The two cotangents at one SwiGLU cell.
pub fn activation_back(
    t: Element,
    clamp: Option<f32>,
    rounding: SwigluRounding,
    gate: f32,
    up: f32,
    dy: f32,
) -> [f32; 2] {
    let (gate, up, gate_kept, up_kept) = match clamp.map(|limit| t.round(limit)) {
        Some(limit) => (
            minimum(gate, limit),
            minimum(maximum(up, -limit), limit),
            gate < limit,
            up > -limit && up < limit,
        ),
        None => (gate, up, true, true),
    };
    let dgate = if gate_kept {
        dy * up * silu_slope(gate)
    } else {
        0.0
    };
    let factor = match rounding {
        SwigluRounding::Twice => t.round(silu(gate)),
        SwigluRounding::Once => silu(gate),
    };
    let dup = if up_kept { dy * factor } else { 0.0 };
    [dgate, dup]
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
        activation(batch, params, [gate, up], None, out)
    }
}

/// Records an activation with an optional multiplier before its final rounding.
pub fn activation(
    batch: &mut Batch,
    params: &SwigluParams,
    [gate, up]: [&Buffer; 2],
    weights: Option<&[f32]>,
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(params.dtype)?;
    let rows = t.rows(gate, params.intermediate)?;
    let inner = params.inner(rows);
    inner.check_bytes(up.byte_len())?;
    inner.check_bytes(out.byte_len())?;
    if let Some(weights) = weights {
        rheon_core::check_weights(rows, weights.len())?;
        TensorDesc::new(DType::F32, [rows]).check_bytes(std::mem::size_of_val(weights))?;
    }
    batch.run(
        Command::Ffn(Op {
            t,
            clamp: params.clamp,
            rounding: params.arithmetic.rounding,
            gate: gate.read_by(&mut uses),
            up: up.read_by(&mut uses),
            weights: weights.map(<[f32]>::to_vec),
            width: params.intermediate,
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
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
