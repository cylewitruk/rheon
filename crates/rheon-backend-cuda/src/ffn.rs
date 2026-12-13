//! Dense feed-forward layers: SwiGLU's activation, and the default composition around it.

use std::sync::Arc;

use rheon_core::{
    QuantFormat, Result, WeightArithmetic,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
};
use rheon_layers::{
    base::Linear,
    ffn::{
        ExactFeedForward, FeedForward, SwigluActivation, SwigluParams, SwigluRounding,
        SwigluWeights,
    },
};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, kernel, record, u64_of},
    kernels::{Arg, Launch},
    matrix::Matrix,
};

const SWIGLU: Family = Family::new("swiglu_f32", "swiglu_bf16");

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
        let rows = t.rows(gate, params.intermediate)?;
        let inner = params.inner(rows);
        inner.check_bytes(up.byte_len())?;
        inner.check_bytes(out.byte_len())?;
        let args = [
            Arg::In(Arc::clone(&gate.0)),
            Arg::In(Arc::clone(&up.0)),
            Arg::Out(Arc::clone(&out.0)),
        ];
        let launch = swiglu_launch(self, params, args, rows * params.intermediate, Arg::Null)?;
        record(batch, launch);
        Ok(())
    }
}

/// The default composition, after checking that each matrix is the shape the layer needs.
impl<Q: QuantFormat> FeedForward<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    fn feed_forward(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let (hidden, inner) = (params.hidden, params.intermediate);
        weights.gate.check(inner, hidden)?;
        weights.up.check(inner, hidden)?;
        weights.down.check(hidden, inner)?;
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, hidden)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let mut gate = self.alloc_unset(&params.inner(rows))?;
        let mut up = self.alloc_unset(&params.inner(rows))?;
        let mut act = self.alloc_unset(&params.inner(rows))?;
        batch.atomically(|batch| {
            self.matmul(
                batch,
                params.dtype,
                arithmetic.gate,
                &weights.gate,
                x,
                &mut gate,
            )?;
            self.matmul(batch, params.dtype, arithmetic.up, &weights.up, x, &mut up)?;
            self.swiglu(batch, params, &gate, &up, &mut act)?;
            self.matmul(
                batch,
                params.dtype,
                arithmetic.down,
                &weights.down,
                &act,
                out,
            )
        })
    }
}

/// Every output is computed by one thread, in a fixed order.
impl<Q: QuantFormat> ExactFeedForward<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

/// A launch of SwiGLU's activation on `n` values of `gate` and `up` into `out`, which may be places in buffers, rounded as `params`
/// say; `weights`, unless null, an `f32` table of a weight for each row of `params.intermediate` values, which multiplies it before
/// its last rounding.
pub fn swiglu_launch(
    backend: &Backend,
    params: &SwigluParams,
    [gate, up, out]: [Arg; 3],
    n: usize,
    weights: Arg,
) -> Result<Launch> {
    let t = Element::new(params.dtype)?;
    let limit = params.clamp.map_or(0.0, |limit| t.round(limit));
    Launch::over(
        &backend.device,
        kernel(backend, t.kernel(SWIGLU))?,
        u64_of(n),
        vec![
            gate,
            up,
            out,
            Arg::U64(u64_of(n)),
            Arg::F32(limit),
            Arg::U32(u32::from(params.clamp.is_some())),
            Arg::U32(u32::from(
                params.arithmetic.rounding == SwigluRounding::Once,
            )),
            weights,
            Arg::U64(u64_of(params.intermediate)),
        ],
    )
}
