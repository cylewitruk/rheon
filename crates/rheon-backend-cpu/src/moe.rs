//! Mixture-of-experts kernels.
//!
//! Each expert buffer is `gate [I×H]`, `up [I×H]`, `down [H×I]`, `f32` and row-major, where `H` and `I` are the
//! [`SwigluParams`] widths.

use rheon_core::{
    DType, Dense, Error, PickId, Result, RouteRow, Routing, TensorDesc,
    backend::{Batch as _, DeviceBuffer as _},
};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::{
    ExactMoe, ExpertRows, MoeBlock, MoeCombine, MoeExperts, MoeRouter, PickRows, RouterParams,
    RouterWeights,
};

use crate::{
    Backend, Batch, Buffer, Command,
    element::{Element, decode},
    math::{dot, sigmoid, swiglu},
};

pub enum Op {
    Route(Route),
    Experts(Experts),
    Combine(Combine),
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Route(route) => route.run(),
            Self::Experts(experts) => experts.run(),
            Self::Combine(combine) => combine.run(),
        }
    }
}

/// Routes rows to experts.
pub struct Route {
    t: Element,
    params: RouterParams,
    matrix: Buffer,
    bias: Buffer,
    x: Buffer,
    out: Buffer,
}

impl Route {
    fn run(self) -> Result<()> {
        let p = &self.params;
        let (matrix, bias) = (self.matrix.to_f32s(), self.bias.to_f32s());
        let mut out = Vec::new();
        for x in self.t.read(&self.x).chunks_exact(p.hidden) {
            let scores: Vec<f32> = matrix
                .chunks_exact(p.hidden)
                .map(|row| sigmoid(dot(row, x)))
                .collect();
            let mut ids: Vec<(f32, u32)> = scores
                .iter()
                .zip(&bias)
                .map(|(s, b)| s + b)
                .zip(0..)
                .collect();
            ids.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            ids.truncate(p.top);
            let mut weights: Vec<f32> = ids.iter().map(|&(_, id)| scores[id as usize]).collect();
            if p.normalize && p.top > 1 {
                let sum = weights.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0) + 1e-20;
                for w in &mut weights {
                    *w /= sum;
                }
            }
            out.extend(ids.iter().flat_map(|(_, id)| id.to_le_bytes()));
            out.extend(weights.iter().flat_map(|w| (w * p.scale).to_le_bytes()));
        }
        self.out.overwrite(&out)
    }
}

/// Runs experts on the rows their picks name.
pub struct Experts {
    t: Element,
    params: SwigluParams,
    x: Buffer,
    /// Each expert's weights and the picks it serves. The batch holds the leases.
    served: Vec<(Buffer, Vec<PickId>)>,
    out: Buffer,
}

impl Experts {
    fn run(self) -> Result<()> {
        let rows = self.t.read(&self.x);
        let rows: Vec<_> = rows.chunks_exact(self.params.hidden).collect();
        let mut out = Vec::new();
        for (weights, picks) in &self.served {
            let weights = weights.to_f32s();
            for pick in picks {
                out.extend(expert(self.t, &self.params, rows[pick.row], &weights));
            }
        }
        self.t.write(&self.out, &out)
    }
}

/// Weighted sum of per-pick rows, in combine order: each product and each sum rounded.
pub struct Combine {
    t: Element,
    hidden: usize,
    route: Routing,
    /// For each row of the route, which output of `parts`, counted through them in order, is each pick's.
    sources: Vec<Vec<usize>>,
    parts: Vec<Buffer>,
    out: Buffer,
}

impl Combine {
    fn run(self) -> Result<()> {
        let (t, hidden) = (self.t, self.hidden);
        let outputs: Vec<_> = self.parts.iter().flat_map(|p| t.read(p)).collect();
        let mut out = Vec::with_capacity(self.route.rows.len() * hidden);
        for (row, (route, sources)) in self.route.rows.iter().zip(&self.sources).enumerate() {
            let mut acc = vec![0.0_f32; hidden];
            for position in self.route.combine_order(row) {
                let values = &outputs[sources[position] * hidden..][..hidden];
                for (a, v) in acc.iter_mut().zip(values) {
                    *a = t.round(*a + t.round(route.weights[position] * v));
                }
            }
            out.extend(acc);
        }
        t.write(&self.out, &out)
    }
}

impl MoeRouter for Backend {
    fn route(
        &self,
        batch: &mut Batch,
        params: &RouterParams,
        weights: &RouterWeights<Self>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.hidden)?;
        if params.top == 0 || params.top > params.experts || params.experts > 1 << 16 {
            return Err(Error::Shape(format!("a router of {params:?}")));
        }
        TensorDesc::new(DType::F32, [params.experts, params.hidden])
            .check_bytes(weights.matrix.byte_len())?;
        TensorDesc::new(DType::F32, [params.experts]).check_bytes(weights.bias.byte_len())?;
        params.route(rows).check_bytes(out.byte_len())?;
        batch.run(Command::Moe(Op::Route(Route {
            t,
            params: *params,
            matrix: weights.matrix.alias(),
            bias: weights.bias.alias(),
            x: x.alias(),
            out: out.alias(),
        })));
        Ok(())
    }

    fn read_route(&self, params: &RouterParams, route: &Buffer) -> Result<Routing> {
        let rows = Element::F32.rows(route, 2 * params.top)?;
        let words = decode(&route.lock(), u32::from_le_bytes);
        let rows = words
            .chunks_exact(2 * params.top)
            .take(rows)
            .map(|row| {
                let (ids, weights) = row.split_at(params.top);
                let ids = ids.iter().map(|&id| {
                    u16::try_from(id)
                        .ok()
                        .filter(|id| usize::from(*id) < params.experts)
                        .ok_or_else(|| Error::Backend(format!("a route to expert {id}")))
                });
                Ok(RouteRow {
                    ids: ids.collect::<Result<_>>()?,
                    weights: weights.iter().map(|&w| f32::from_bits(w)).collect(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Routing {
            rows,
            order: params.order,
        })
    }
}

impl MoeExperts<Dense> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let (hidden, intermediate) = (params.hidden, params.intermediate);
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, hidden)?;
        if intermediate == 0 {
            return Err(Error::Shape(format!("experts of {params:?}")));
        }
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
        batch.run(Command::Moe(Op::Experts(Experts {
            t,
            params: *params,
            x: x.alias(),
            served,
            out: out.alias(),
        })));
        Ok(())
    }
}

impl MoeCombine for Backend {
    fn moe_combine(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        route.validate()?;
        let t = Element::new(params.dtype)?;
        t.rows(out, params.hidden)?;
        params.rows(route.rows.len()).check_bytes(out.byte_len())?;
        for part in parts {
            params
                .rows(part.picks.len())
                .check_bytes(part.rows.byte_len())?;
        }
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        batch.run(Command::Moe(Op::Combine(Combine {
            t,
            hidden: params.hidden,
            route: route.clone(),
            sources,
            parts: parts.iter().map(|p| p.rows.alias()).collect(),
            out: out.alias(),
        })));
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl MoeBlock<Dense> for Backend {}

/// Every row is computed on its own, in a fixed order.
impl ExactMoe<Dense> for Backend {}

/// One row through one expert, whose sizes were checked when it was encoded.
fn expert(t: Element, params: &SwigluParams, x: &[f32], weights: &[f32]) -> Vec<f32> {
    let size = params.intermediate * params.hidden;
    let (gate, rest) = weights.split_at(size);
    let (up, down) = rest.split_at(size);
    let act: Vec<f32> = gate
        .chunks_exact(params.hidden)
        .zip(up.chunks_exact(params.hidden))
        .map(|(gate, up)| {
            let (gate, up) = (t.round(dot(gate, x)), t.round(dot(up, x)));
            swiglu(t, gate, up, params.clamp)
        })
        .collect();
    down.chunks_exact(params.intermediate)
        .map(|row| t.round(dot(row, &act)))
        .collect()
}
