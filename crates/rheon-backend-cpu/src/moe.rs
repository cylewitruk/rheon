//! Mixture-of-experts kernels. An expert's buffer holds its record: its gate, up and down matrices.

use rheon_core::{
    DType, Error, PickId, QuantFormat, RecordArithmetic, RecordLayout, RecordMatrix, RecordPart,
    Result, RouteRow, Routing, TensorDesc, TensorView, WeightArithmetic,
    backend::{Batch as _, DeviceBuffer as _},
};
use rheon_layers_ffn::{SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    ExactMoe, ExpertRows, MoeBlock, MoeCombine, MoeExperts, MoeRouter, PickRows, RouterParams,
    RouterWeights, swiglu_record,
};

use crate::{
    Backend, Batch, Buffer, Command,
    base::{self, Loader, Matrix},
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
    /// Gate, up and down, in an expert's record.
    record: [Stored; 3],
    arithmetic: SwigluWeights<WeightArithmetic>,
    x: Buffer,
    /// Each expert's record and the picks it serves. The batch holds the leases.
    served: Vec<(Buffer, Vec<PickId>)>,
    out: Buffer,
}

/// One matrix of a record.
struct Stored {
    loader: Loader,
    shape: [usize; 2],
    parts: Vec<RecordPart>,
}

impl Stored {
    fn new<L: base::Stored>(matrix: &RecordMatrix<L>) -> Self {
        Self {
            loader: matrix.layout.loader(),
            shape: [matrix.rows, matrix.cols],
            parts: matrix.parts.clone(),
        }
    }

    fn load(&self, record: &[u8]) -> Result<Matrix> {
        let parts = self
            .parts
            .iter()
            .map(|p| {
                let bytes = record.get(p.range.clone());
                let bytes =
                    bytes.ok_or_else(|| Error::Shape(format!("{p:?} outside its record")))?;
                TensorView::new(p.desc.clone(), bytes)
            })
            .collect::<Result<Vec<_>>>()?;
        self.loader.matrix(self.shape, &parts)
    }
}

impl Experts {
    fn run(self) -> Result<()> {
        let (t, a) = (self.t, &self.arithmetic);
        let rows = t.read(&self.x);
        let rows: Vec<_> = rows.chunks_exact(self.params.hidden).collect();
        let mut out = Vec::new();
        for (record, picks) in &self.served {
            let [gate, up, down] = {
                let record = record.lock();
                let [gate, up, down] = self.record.each_ref().map(|m| m.load(&record));
                [gate?, up?, down?]
            };
            for pick in picks {
                let x = rows[pick.row];
                let act: Vec<f32> = gate
                    .product(t, a.gate, x)
                    .into_iter()
                    .zip(up.product(t, a.up, x))
                    .map(|(gate, up)| swiglu(t, gate, up, self.params.clamp))
                    .collect();
                out.extend(down.product(t, a.down, &act));
            }
        }
        t.write(&self.out, &out)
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
        batch.run(Command::Moe(Box::new(Op::Route(Route {
            t,
            params: *params,
            matrix: weights.matrix.alias(),
            bias: weights.bias.alias(),
            x: x.alias(),
            out: out.alias(),
        }))));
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

impl<Q: QuantFormat<Layout: base::Stored>> MoeExperts<Q> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        record: &RecordLayout<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.hidden)?;
        if params.intermediate == 0 {
            return Err(Error::Shape(format!("experts of {params:?}")));
        }
        let matrices = swiglu_record(params, record)?;
        for (at, matrix) in matrices.iter().enumerate() {
            let rounds = base::Stored::rounds(&matrix.layout);
            base::check_rounded(t, arithmetic.at(at), rounds)?;
        }
        let mut picks = 0;
        for expert in &experts {
            let held = expert.lease.buffer().byte_len();
            if held < record.size() {
                return Err(Error::Shape(format!(
                    "a {}-byte record in {held} bytes",
                    record.size()
                )));
            }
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
        batch.run(Command::Moe(Box::new(Op::Experts(Experts {
            t,
            params: *params,
            record: matrices.each_ref().map(Stored::new),
            arithmetic: SwigluWeights::from(arithmetic),
            x: x.alias(),
            served,
            out: out.alias(),
        }))));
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
        batch.run(Command::Moe(Box::new(Op::Combine(Combine {
            t,
            hidden: params.hidden,
            route: route.clone(),
            sources,
            parts: parts.iter().map(|p| p.rows.alias()).collect(),
            out: out.alias(),
        }))));
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl<Q: QuantFormat<Layout: base::Stored>> MoeBlock<Q> for Backend {}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat<Layout: base::Stored>> ExactMoe<Q> for Backend {}
