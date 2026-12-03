//! Mixture-of-experts kernels. An expert's buffer holds its record: its gate, up and down matrices.

use std::sync::Arc;

use rheon_core::{
    Activations, Error, Lease, PickId, QuantFormat, RecordArithmetic, RecordMatrix, RecordPart,
    Records, Result, Routing, TensorView, WeightArithmetic,
    backend::{Batch as _, DeviceBuffer as _},
};
use rheon_layers_ffn::{SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    ExactMoe, ExactMoeRouted, ExactRouter, ExpertRows, MoeBlock, MoeCombine, MoeExperts, MoeRouted,
    MoeRouter, PickRows, RouterParams, RouterWeights, Swiglu, check_experts, check_list,
    check_routed, check_router, swiglu_record,
};

use crate::{
    Backend, Batch, Buffer, Command,
    base::{self, Loader, Matrix},
    element::Element,
    math::{self, dot, sigmoid, swiglu},
};

pub enum Op {
    Route(Route),
    Experts(Experts),
    Combine(Combine),
    Routed(Routed),
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Route(route) => route.run(),
            Self::Experts(experts) => experts.run(),
            Self::Combine(combine) => combine.run(),
            Self::Routed(routed) => routed.run(),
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
            ids.sort_by(math::order);
            ids.truncate(p.top);
            let mut weights: Vec<f32> = ids.iter().map(|&(_, id)| scores[id as usize]).collect();
            if p.normalizes() {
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
    arithmetic: SwigluWeights<WeightArithmetic>,
    x: Buffer,
    /// Each expert's record, its gate, up and down in it, and the picks it serves. The batch holds the leases.
    served: Vec<(Buffer, [Stored; 3], Vec<PickId>)>,
    out: Buffer,
}

/// One matrix of a record.
pub struct Stored {
    loader: Loader,
    shape: [usize; 2],
    parts: Vec<RecordPart>,
}

impl Stored {
    pub fn new<L: base::Stored>(matrix: &RecordMatrix<L>) -> Self {
        Self {
            loader: matrix.layout.loader(),
            shape: [matrix.rows, matrix.cols],
            parts: matrix.parts.clone(),
        }
    }

    /// Its outputs and inputs.
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// The matrix in the bytes of a record.
    pub fn load(&self, record: &[u8]) -> Result<Matrix> {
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
        let (t, a) = (self.t, self.arithmetic);
        let rows = t.read(&self.x);
        let rows: Vec<_> = rows.chunks_exact(self.params.hidden).collect();
        let mut out = Vec::new();
        for (record, matrices, picks) in &self.served {
            let [gate, up, down] = {
                let record = record.lock();
                let [gate, up, down] = matrices.each_ref().map(|m| m.load(&record));
                [gate?, up?, down?]
            };
            for pick in picks {
                let matrices = [&gate, &up, &down];
                out.extend(output(t, &self.params, a, matrices, rows[pick.row]));
            }
        }
        t.write(&self.out, &out)
    }
}

/// An expert's output for a row: of its gate, up and down matrices.
fn output(
    t: Element,
    params: &SwigluParams,
    arithmetic: SwigluWeights<WeightArithmetic>,
    [gate, up, down]: [&Matrix; 3],
    x: &[f32],
) -> Vec<f32> {
    let gate = gate.product(t, arithmetic.gate, x).into_iter();
    let both = gate.zip(up.product(t, arithmetic.up, x));
    let act: Vec<f32> = both
        .map(|(gate, up)| swiglu(t, gate, up, params.clamp))
        .collect();
    down.product(t, arithmetic.down, &act)
}

/// Adds the outputs of a row's picks, `hidden` wide, in order: each product and each sum rounded.
fn add_up<'a>(
    t: Element,
    hidden: usize,
    picks: impl Iterator<Item = (f32, &'a [f32])>,
) -> Vec<f32> {
    let mut acc = vec![0.0_f32; hidden];
    for (weight, values) in picks {
        for (a, v) in acc.iter_mut().zip(values) {
            *a = t.round(*a + t.round(weight * v));
        }
    }
    acc
}

/// Where a layer's experts are: each one's lease, and its gate, up and down in its record. It holds the leases.
pub struct List {
    params: SwigluParams,
    experts: Vec<Option<(Lease<Backend>, [Stored; 3])>>,
    /// Whether each of their matrices rounds its weights, if that is asked for.
    rounds: Vec<[Option<bool>; 3]>,
}

/// Experts of a route that is read when they run.
pub struct Routed {
    t: Element,
    arithmetic: SwigluWeights<WeightArithmetic>,
    list: Arc<List>,
    router: RouterParams,
    picks: Buffer,
    x: Buffer,
    out: Buffer,
}

impl Routed {
    fn run(self) -> Result<()> {
        let (t, params) = (self.t, &self.list.params);
        let route = self.router.decode(&self.picks.lock())?;
        let rows = t.read(&self.x);
        let mut out = Vec::with_capacity(rows.len());
        for (at, x) in rows.chunks_exact(params.hidden).enumerate() {
            let picked = &route.rows[at];
            let outputs = picked.ids.iter().map(|&id| {
                let expert = self.list.experts.get(usize::from(id));
                let (lease, matrices) = expert
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Error::Backend(format!("a pick of expert {id}, not listed")))?;
                let record = lease.buffer().lock();
                let [gate, up, down] = matrices.each_ref().map(|m| m.load(&record));
                let matrices = [&gate?, &up?, &down?];
                Ok(output(t, params, self.arithmetic, matrices, x))
            });
            let outputs = outputs.collect::<Result<Vec<_>>>()?;
            let order = route.combine_order(at).into_iter();
            let picks = order.map(|place| (picked.weights[place], &outputs[place][..]));
            out.extend(add_up(t, params.hidden, picks));
        }
        t.write(&self.out, &out)
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> ExactMoeRouted<Swiglu, Q> for Backend where
    Self: ExactMoe<Swiglu, Q>
{
}

impl<Q: QuantFormat<Layout: base::Stored>> MoeRouted<Swiglu, Q> for Backend {
    type List = List;

    fn list(
        &self,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
    ) -> Result<List> {
        Element::new(params.dtype)?;
        let mut rounds = Vec::new();
        let experts = check_list(records, count, experts)?.into_iter();
        let experts = experts.map(|lease| {
            let Some(lease) = lease else { return Ok(None) };
            let record = swiglu_record(params, records.of(lease.key())?)?;
            let each = record.each_ref();
            rounds.push(each.map(|matrix| base::Stored::rounds(&matrix.layout)));
            Ok(Some((lease, record.each_ref().map(Stored::new))))
        });
        Ok(List {
            params: *params,
            experts: experts.collect::<Result<_>>()?,
            rounds,
        })
    }

    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        let Ok(t) = Element::new(list.params.dtype) else {
            return false;
        };
        list.rounds.iter().all(|matrices| {
            let mut matrices = matrices.iter().enumerate();
            matrices.all(|(at, rounds)| base::check_rounded(t, arithmetic.at(at), *rounds).is_ok())
        })
    }

    fn moe_routed(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        check_routed::<Self>(router, list.experts.len(), picks, x, out)?;
        let own = (router.dtype, router.hidden) == (params.dtype, params.hidden);
        if list.params != *params || !own {
            return Err(Error::InvalidConfig("a list of other experts".into()));
        }
        if !MoeRouted::<Swiglu, Q>::takes(self, list, arithmetic) {
            return Err(Error::Unsupported("rounded weights of these experts"));
        }
        batch.run(Command::Moe(Box::new(Op::Routed(Routed {
            t,
            arithmetic: SwigluWeights::from(arithmetic),
            list: Arc::clone(list),
            router: *router,
            picks: picks.alias(),
            x: x.alias(),
            out: out.alias(),
        }))));
        Ok(())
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
            let order = self.route.combine_order(row).into_iter();
            let picks = order.map(|position| {
                let values = &outputs[sources[position] * hidden..][..hidden];
                (route.weights[position], values)
            });
            out.extend(add_up(t, hidden, picks));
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
        check_router(params, weights, x, out)?;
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
        params.decode(&route.lock())
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> MoeExperts<Swiglu, Q> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.hidden)?;
        for layout in records.layouts() {
            swiglu_record(params, layout)?;
        }
        let picks = check_experts(records, rows, &experts)?;
        params.rows(picks).check_bytes(out.byte_len())?;
        let served = experts
            .into_iter()
            .map(|ExpertRows { lease, picks }| {
                let record = swiglu_record(params, records.of(lease.key())?)?;
                // Without picks, nothing is read.
                for (at, matrix) in record.iter().enumerate().filter(|_| !picks.is_empty()) {
                    let rounds = base::Stored::rounds(&matrix.layout);
                    base::check_rounded(t, arithmetic.at(at), rounds)?;
                }
                Ok((lease, record.each_ref().map(Stored::new), picks))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .filter_map(|(lease, matrices, picks)| {
                let weights = lease.buffer().alias();
                batch.wait(lease.loaded());
                batch.retain(lease);
                (!picks.is_empty()).then_some((weights, matrices, picks))
            })
            .collect();
        batch.run(Command::Moe(Box::new(Op::Experts(Experts {
            t,
            params: *params,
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
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        route.validate()?;
        let t = Element::new(activations.dtype)?;
        t.rows(out, activations.width)?;
        activations
            .rows(route.rows.len())
            .check_bytes(out.byte_len())?;
        for part in parts {
            activations
                .rows(part.picks.len())
                .check_bytes(part.rows.byte_len())?;
        }
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        batch.run(Command::Moe(Box::new(Op::Combine(Combine {
            t,
            hidden: activations.width,
            route: route.clone(),
            sources,
            parts: parts.iter().map(|p| p.rows.alias()).collect(),
            out: out.alias(),
        }))));
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl<Q: QuantFormat<Layout: base::Stored>> MoeBlock<Swiglu, Q> for Backend {}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat<Layout: base::Stored>> ExactMoe<Swiglu, Q> for Backend {}

impl ExactRouter for Backend {}
