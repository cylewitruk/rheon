//! Reference mixture-of-experts kernels: dense SwiGLU experts in `f32`.
//!
//! Each expert buffer is `gate [I×H]`, `up [I×H]`, `down [H×I]`, row-major, where `H` and `I` are the
//! [`ExpertParams`] widths.

use rheon_core::{
    DType, Dense, Error, PickId, Result, Routing, TensorDesc,
    backend::{Batch as _, DeviceBuffer as _},
};
use rheon_layers_moe::{
    ExactMoe, ExpertParams, ExpertRows, MoeBlock, MoeCombine, MoeExperts, PickRows,
};

use crate::{Backend, Batch, Buffer, Command, f32_len, write_f32s};

/// Runs experts on the rows their picks name.
pub struct Experts {
    params: ExpertParams,
    x: Buffer,
    /// Each expert's weights and the picks it serves. The batch holds the leases.
    served: Vec<(Buffer, Vec<PickId>)>,
    out: Buffer,
}

impl Experts {
    pub fn run(self) -> Result<()> {
        let rows = self.x.to_f32s();
        let rows: Vec<_> = rows.chunks_exact(self.params.hidden).collect();
        let mut out = Vec::new();
        for (weights, picks) in &self.served {
            let weights = weights.to_f32s();
            for pick in picks {
                out.extend(swiglu(&self.params, rows[pick.row], &weights));
            }
        }
        write_f32s(&self.out.0, &out)
    }
}

/// Weighted sum of per-pick rows, in combine order.
pub struct Combine {
    hidden: usize,
    route: Routing,
    /// For each row of the route, which output of `parts`, counted through them in order, is each pick's.
    sources: Vec<Vec<usize>>,
    parts: Vec<Buffer>,
    out: Buffer,
}

impl Combine {
    pub fn run(self) -> Result<()> {
        let hidden = self.hidden;
        let outputs: Vec<_> = self.parts.iter().flat_map(Buffer::to_f32s).collect();
        let mut out = Vec::with_capacity(self.route.rows.len() * hidden);
        for (row, (route, sources)) in self.route.rows.iter().zip(&self.sources).enumerate() {
            let mut acc = vec![0.0_f32; hidden];
            for position in self.route.combine_order(row) {
                let values = &outputs[sources[position] * hidden..][..hidden];
                for (a, v) in acc.iter_mut().zip(values) {
                    *a += route.weights[position] * v;
                }
            }
            out.extend(acc);
        }
        write_f32s(&self.out.0, &out)
    }
}

impl MoeExperts<Dense> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &ExpertParams,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let (hidden, intermediate) = (params.hidden, params.intermediate);
        check_dtype(params)?;
        let x_len = f32_len(x, "x")?;
        if hidden == 0 || intermediate == 0 || !x_len.is_multiple_of(hidden) {
            return Err(Error::Shape(format!("x of {x_len} f32 for {params:?}")));
        }
        let rows = x_len / hidden;
        let weights = TensorDesc::new(DType::F32, [3, intermediate, hidden]);
        let mut picks = 0;
        for expert in &experts {
            weights.check_bytes(expert.lease.buffer().byte_len())?;
            if let Some(pick) = expert.picks.iter().find(|p| p.row >= rows) {
                return Err(Error::Shape(format!("{pick:?} of {rows} rows")));
            }
            picks += expert.picks.len();
        }
        params.rows(picks).check_bytes(out.byte_len())?;
        let served = experts
            .into_iter()
            .map(|ExpertRows { lease, picks }| {
                let weights = lease.buffer().alias();
                batch.wait(lease.loaded());
                batch.retain(lease);
                (weights, picks)
            })
            .collect();
        batch.run(Command::Experts(Experts {
            params: *params,
            x: x.alias(),
            served,
            out: out.alias(),
        }));
        Ok(())
    }
}

impl MoeCombine for Backend {
    fn moe_combine(
        &self,
        batch: &mut Batch,
        params: &ExpertParams,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        route.validate()?;
        check_dtype(params)?;
        f32_len(out, "out")?;
        params.rows(route.rows.len()).check_bytes(out.byte_len())?;
        for part in parts {
            params
                .rows(part.picks.len())
                .check_bytes(part.rows.byte_len())?;
        }
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        batch.run(Command::Combine(Combine {
            hidden: params.hidden,
            route: route.clone(),
            sources,
            parts: parts.iter().map(|p| p.rows.alias()).collect(),
            out: out.alias(),
        }));
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl MoeBlock<Dense> for Backend {}

/// Every row is computed on its own, in a fixed order.
impl ExactMoe<Dense> for Backend {}

fn check_dtype(params: &ExpertParams) -> Result<()> {
    match params.dtype {
        DType::F32 => Ok(()),
        _ => Err(Error::Unsupported("activations other than f32")),
    }
}

/// One row through one expert, whose sizes were checked when it was encoded.
fn swiglu(params: &ExpertParams, x: &[f32], weights: &[f32]) -> Vec<f32> {
    let size = params.intermediate * params.hidden;
    let (gate, rest) = weights.split_at(size);
    let (up, down) = rest.split_at(size);
    let act: Vec<f32> = gate
        .chunks_exact(params.hidden)
        .zip(up.chunks_exact(params.hidden))
        .map(|(gate, up)| {
            let (gate, up) = (dot(gate, x), dot(up, x));
            match params.clamp {
                Some(limit) => silu(gate.min(limit)) * up.min(limit).max(-limit),
                None => silu(gate) * up,
            }
        })
        .collect();
    down.chunks_exact(params.intermediate)
        .map(|row| dot(row, &act))
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}
