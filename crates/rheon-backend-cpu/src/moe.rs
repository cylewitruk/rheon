//! Mixture-of-experts kernels. An expert's buffer holds its record: its gate, up and down matrices.

use std::{iter, num::TryFromIntError, sync::Arc};

mod back;

use rheon_core::{
    Activations, BufferId, Error, Landed, Lease, PickId, QuantFormat, RecordArithmetic,
    RecordMatrix, RecordPart, Records, Result, Routing, TensorView, WeightArithmetic,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
    rank,
};
use rheon_layers::{
    ffn::{PickWeight, SwigluParams, SwigluWeights},
    moe::{
        self, ExactMoe, ExactMoeRouted, ExactRouter, ExpertRows, MoeBlock, MoeCombine,
        MoeCombinePlaced, MoeEarly, MoeExperts, MoeRouted, MoeRouter, PickRows, RouterParams,
        RouterWeights, Sum, Swiglu, check_combine, check_early, check_experts, check_landed,
        check_list, check_rest, check_routed, check_router, swiglu_record,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, Pinning, Uses,
    base::{self, Loader, Matrix, Stored as _, Weights},
    cores,
    element::Element,
    math::{dots, sigmoid, swiglu},
};

/// CPU execution of an expert record or a routed group failed.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// The record does not hold the matrix part.
    #[error("{part:?} outside a {held}-byte record")]
    Record {
        /// Requested part.
        part: RecordPart,
        /// Available bytes.
        held: usize,
    },
    /// The route selected an expert not on the supplied list.
    #[error("row {row} picks expert {id}, absent from the list")]
    Unlisted {
        /// Selected expert.
        id: u16,
        /// Row index.
        row: usize,
    },
    /// A device route cannot weight its own picks.
    #[error("experts routed on the device that weigh their own picks")]
    WeightedRoute,
    /// The list or router has different settings.
    #[error("list settings {listed:?} do not fit experts {params:?} and router {router:?}")]
    Settings {
        /// Requested expert settings.
        params: SwigluParams,
        /// Settings of the supplied list.
        listed: SwigluParams,
        /// Router settings.
        router: RouterParams,
    },
    /// The experts cannot run with rounded weights.
    #[error("rounded weights of these experts")]
    Rounding,
    /// The remaining experts cannot weight their own picks.
    #[error("the rest of experts that weigh their own picks")]
    WeightedRest,
    /// The buffer has no complete word.
    #[error("a place needs a word, got {bytes} bytes")]
    Place {
        /// Byte count.
        bytes: usize,
    },
    /// The arena offset is not representable.
    #[error("invalid arena position {value}: {source}")]
    Offset {
        /// Supplied value.
        value: u32,
        /// Original failure.
        source: TryFromIntError,
    },
}

pub enum Op {
    Back(back::Op),
    Route(Route),
    Experts(Experts),
    Combine(Combine),
    Routed(Routed),
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Back(back) => back.run(),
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
        let (matrix, bias) = (self.matrix.f32s(), self.bias.f32s());
        let mut out = Vec::new();
        for x in self.t.read(&self.x).chunks_exact(p.hidden) {
            let scores: Vec<f32> = sigmoid_scores(&matrix, p.hidden, x).collect();
            let mut ids: Vec<(f32, u32)> = scores
                .iter()
                .zip(&bias)
                .map(|(s, b)| s + b)
                .zip(0..)
                .collect();
            ids.sort_by(rank);
            ids.truncate(p.top);
            let mut weights: Vec<f32> = ids.iter().map(|&(_, id)| scores[id as usize]).collect();
            if p.normalizes() {
                let sum = weights.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0)
                    + moe::ROUTER_EPSILON;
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

/// The fused router's unbiased scores for one row.
fn sigmoid_scores(matrix: &[f32], hidden: usize, x: &[f32]) -> impl Iterator<Item = f32> {
    dots(matrix.chunks_exact(hidden), x)
        .into_iter()
        .map(sigmoid)
}

/// An expert's record, its gate, up and down in it, the picks it serves and their weights.
type Served = (Buffer, [Stored; 3], Vec<PickId>, Vec<f32>);

/// Uses of the experts' records, keeping their leases through the batch.
fn serve<Q: QuantFormat<Layout: base::Stored>>(
    batch: &mut Batch,
    uses: &mut Uses,
    t: Element,
    params: &SwigluParams,
    records: &impl Records<Q::Layout>,
    arithmetic: &RecordArithmetic,
    experts: Vec<ExpertRows<Backend>>,
) -> Result<Vec<Served>> {
    let served = experts
        .into_iter()
        .map(
            |ExpertRows {
                 lease,
                 picks,
                 weights,
             }| {
                let record = swiglu_record(params, records.of(lease.key())?)?;
                // Without picks, nothing is read.
                for (at, matrix) in record.iter().enumerate().filter(|_| !picks.is_empty()) {
                    let rounds = base::Stored::rounds(&matrix.layout);
                    base::check_rounded(t, arithmetic.at(at), rounds)?;
                }
                Ok((lease, record.each_ref().map(Stored::new), picks, weights))
            },
        )
        .collect::<Result<Vec<_>>>()?;
    Ok(served
        .into_iter()
        .filter_map(|(lease, matrices, picks, weights)| {
            let record = lease.buffer().read_by(uses);
            batch.wait(lease.loaded());
            batch.retain(lease);
            (!picks.is_empty()).then_some((record, matrices, picks, weights))
        })
        .collect())
}

/// Runs experts on the rows their picks name.
pub struct Experts {
    t: Element,
    params: SwigluParams,
    arithmetic: SwigluWeights<WeightArithmetic>,
    x: Buffer,
    /// Each expert's record, its gate, up and down in it, the picks it serves and their weights. The batch holds the leases.
    served: Vec<Served>,
    out: Buffer,
}

/// One matrix of a record.
#[derive(Debug)]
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

    /// The matrix in the bytes of a record, read there.
    pub fn load<'a>(&self, record: &'a [u8]) -> Result<Weights<'a>> {
        let parts = self
            .parts
            .iter()
            .map(|p| {
                let bytes = record.get(p.range.clone());
                let bytes = bytes.ok_or_else(|| {
                    Error::mismatch(ExpertError::Record {
                        part: p.clone(),
                        held: record.len(),
                    })
                })?;
                TensorView::new(p.desc.clone(), bytes)
            })
            .collect::<Result<Vec<_>>>()?;
        self.loader.matrix(self.shape, &parts)
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> rheon_layers::moe::terms::LeasedMatrices<Q> for Backend
where
    Self: rheon_layers::base::LinearBack<Q, Matrix = Matrix>,
{
    fn leased_matrix(
        &self,
        matrix: &RecordMatrix<Q::Layout>,
        lease: &rheon_core::Lease<Self>,
    ) -> Result<Matrix> {
        matrix.layout.values()?;
        Ok(Matrix::leased(
            Stored::new(matrix),
            matrix.layout.rounds(),
            lease.clone(),
        ))
    }
}

impl Experts {
    fn run(self) -> Result<()> {
        let (t, a) = (self.t, self.arithmetic);
        let rows = t.read(&self.x);
        let rows: Vec<_> = rows.chunks_exact(self.params.hidden).collect();
        let mut out = Vec::new();
        for (record, matrices, picks, weights) in &self.served {
            // The matrices read the record, so its lock lasts as long as they do.
            let record = record.lock();
            let [gate, up, down] = matrices.each_ref().map(|m| m.load(&record));
            let matrices = [&gate?, &up?, &down?];
            let weights = weights.iter().copied().chain(iter::repeat(1.0));
            let picks: Vec<_> = (picks.iter().zip(weights))
                .map(|(pick, weight)| (rows[pick.row], weight))
                .collect();
            out.extend(outputs(t, &self.params, a, matrices, &picks));
        }
        t.write(&self.out, &out)
    }
}

/// An expert's outputs for `picks`, each a row and its weight, which applies to the activation if `params` say so. `matrices` are its
/// gate, up and down.
fn outputs(
    t: Element,
    params: &SwigluParams,
    arithmetic: SwigluWeights<WeightArithmetic>,
    [gate, up, down]: [&Weights<'_>; 3],
    picks: &[(&[f32], f32)],
) -> Vec<f32> {
    let rows = || picks.iter().map(|&(x, _)| x);
    let gates = rows().map(|x| (gate, arithmetic.gate, x));
    let ups = rows().map(|x| (up, arithmetic.up, x));
    let projected = base::products(&gates.chain(ups).collect::<Vec<_>>());

    let width = gate.rows();
    let (gates, ups) = projected.split_at(picks.len() * width);
    let projected: Vec<_> = (gates.chunks_exact(width))
        .zip(ups.chunks_exact(width))
        .zip(picks)
        .collect();
    let acts = cores::flat_map(
        &projected,
        width * ACTIVATION,
        |((gate, up), &(_, weight))| {
            let weight = match params.arithmetic.weight {
                PickWeight::Output => 1.0,
                PickWeight::Activation => weight,
            };
            gate.iter().zip(up).map(move |(&gate, &up)| {
                let (gate, up) = (t.round(gate), t.round(up));
                swiglu(
                    t,
                    gate,
                    up,
                    params.clamp,
                    params.arithmetic.rounding,
                    weight,
                )
            })
        },
    );

    down.rows_products(arithmetic.down, &acts)
}

/// The cost of a SwiGLU activation value in multiplications, for sharing work between cores.
const ACTIVATION: usize = 32;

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

/// Where a layer's experts are: each one's buffer, and its gate, up and down in its record.
pub struct Table {
    params: SwigluParams,
    experts: Vec<Option<(BufferId, [Stored; 3])>>,
    /// Whether each of their matrices rounds its weights, if that is asked for.
    rounds: Vec<[Option<bool>; 3]>,
}

/// A table with its experts' leases.
pub struct List {
    table: Arc<Table>,
    leases: Vec<Option<Lease<Backend>>>,
}

/// Experts of a route that is read when they run.
pub struct Routed {
    t: Element,
    arithmetic: SwigluWeights<WeightArithmetic>,
    list: Arc<List>,
    router: RouterParams,
    picks: Buffer,
    x: Buffer,
    /// Whether the picks are added up. Otherwise there's an output for each.
    sums: bool,
    out: Buffer,
}

impl Routed {
    /// A pick's output, if its expert is listed.
    fn pick(&self, id: u16, x: &[f32], weight: f32) -> Result<Option<Vec<f32>>> {
        let (id, table) = (usize::from(id), &self.list.table);
        let places = [table.experts.get(id).and_then(Option::as_ref)];
        let ([Some((_, matrices))], Some(Some(lease))) = (places, self.list.leases.get(id)) else {
            return Ok(None);
        };
        // The matrices read the record, so its lock lasts as long as they do.
        let record = lease.buffer().lock();
        let [gate, up, down] = matrices.each_ref().map(|m| m.load(&record));
        let matrices = [&gate?, &up?, &down?];
        let outputs = outputs(
            self.t,
            &table.params,
            self.arithmetic,
            matrices,
            &[(x, weight)],
        );
        Ok(Some(outputs.into_iter().map(|v| self.t.round(v)).collect()))
    }

    fn run(self) -> Result<()> {
        let (t, hidden) = (self.t, self.list.table.params.hidden);
        let route = self.router.decode(&self.picks.lock())?;
        let rows = t.read(&self.x);
        let mut out = Vec::with_capacity(rows.len());
        for (at, x) in rows.chunks_exact(hidden).enumerate() {
            let picked = &route.rows[at];
            let picks = picked.ids.iter().zip(&picked.weights);
            let outputs = picks.map(|(&id, &weight)| match self.pick(id, x, weight)? {
                Some(output) => Ok(output),
                None if self.sums => Err(Error::contract(ExpertError::Unlisted { id, row: at })),
                None => Ok(vec![0.0; hidden]),
            });
            let outputs = outputs.collect::<Result<Vec<_>>>()?;
            if self.sums {
                let order = route.combine_order(at).into_iter();
                let picks = order.map(|place| (picked.weights[place], &outputs[place][..]));
                out.extend(add_up(t, hidden, picks));
            } else {
                out.extend(outputs.into_iter().flatten());
            }
        }
        t.write(&self.out, &out)
    }
}

impl Backend {
    /// Encodes the picks of a route on the device, added up or not.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn routed<Q: QuantFormat<Layout: base::Stored>>(
        self,
        batch: &mut Batch,
        params: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        ([picks, x], out): ([&Buffer; 2], &mut Buffer),
        sums: bool,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        if params.arithmetic.weight == PickWeight::Activation {
            return Err(Error::capability(ExpertError::WeightedRoute));
        }
        let own = (router.dtype, router.hidden) == (params.dtype, params.hidden);
        if list.table.params != *params || !own {
            return Err(Error::mismatch(ExpertError::Settings {
                params: *params,
                listed: list.table.params,
                router: *router,
            }));
        }
        if !MoeRouted::<Swiglu, Q>::takes(&self, list, arithmetic) {
            return Err(Error::capability(ExpertError::Rounding));
        }
        // Which experts it reads, it learns from the route as it runs.
        for lease in list.leases.iter().flatten() {
            uses.reads(lease.buffer());
        }
        batch.run(
            Command::Moe(Box::new(Op::Routed(Routed {
                t,
                arithmetic: SwigluWeights::from(arithmetic),
                list: Arc::clone(list),
                router: *router,
                picks: picks.read_by(&mut uses),
                x: x.read_by(&mut uses),
                sums,
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        Ok(())
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> ExactMoeRouted<Swiglu, Q> for Backend where
    Self: ExactMoe<Swiglu, Q>
{
}

impl<Q: QuantFormat<Layout: base::Stored>> MoeRouted<Swiglu, Q> for Backend {
    type List = List;
    type Table = Table;

    fn list(
        &self,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
        known: Option<&Arc<Table>>,
    ) -> Result<List> {
        Element::new(params.dtype)?;
        let leases = check_list(records, count, experts)?;
        let places = leases
            .iter()
            .map(|lease| lease.as_ref().map(|l| l.buffer().id()));
        let fits = |table: &&Arc<Table>| {
            let known = table.experts.iter().map(|e| e.as_ref().map(|(id, _)| *id));
            table.params == *params && known.eq(places.clone())
        };
        if let Some(table) = known.filter(fits) {
            let table = Arc::clone(table);
            return Ok(List { table, leases });
        }
        let mut rounds = Vec::new();
        let experts = leases.iter().map(|lease| {
            let Some(lease) = lease else { return Ok(None) };
            let record = swiglu_record(params, records.of(lease.key())?)?;
            let each = record.each_ref();
            rounds.push(each.map(|matrix| base::Stored::rounds(&matrix.layout)));
            Ok(Some((lease.buffer().id(), each.map(Stored::new))))
        });
        let experts = experts.collect::<Result<_>>()?;
        let table = Arc::new(Table {
            params: *params,
            experts,
            rounds,
        });
        Ok(List { table, leases })
    }

    fn table(list: &List) -> &Arc<Table> {
        &list.table
    }

    /// Not experts that weigh their own picks, which the device's route leaves to the host.
    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        let Ok(t) = Element::new(list.table.params.dtype) else {
            return false;
        };
        if list.table.params.arithmetic.weight == PickWeight::Activation {
            return false;
        }
        list.table.rounds.iter().all(|matrices| {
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
        check_routed::<Self>(router, list.leases.len(), picks, x, out)?;
        let buffers = ([picks, x], out);
        self.routed::<Q>(batch, params, list, arithmetic, router, buffers, true)
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> MoeEarly<Swiglu, Q> for Backend {
    fn listed(&self, list: &List) -> Vec<bool> {
        list.leases.iter().map(Option::is_some).collect()
    }

    fn moe_early(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        outputs: &mut Buffer,
    ) -> Result<()> {
        check_early::<Self>(router, list.leases.len(), picks, x, outputs)?;
        let buffers = ([picks, x], outputs);
        self.routed::<Q>(batch, params, list, arithmetic, router, buffers, false)
    }

    fn moe_rest(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        route: &Routing,
        outputs: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        // The rest's outputs are weighed as they are combined.
        if params.arithmetic.weight == PickWeight::Activation {
            return Err(Error::capability(ExpertError::WeightedRest));
        }
        let activations = params.activations();
        let sources = check_rest(&activations, x, route, outputs, &experts, out)?;
        let left = experts.iter().map(|expert| expert.picks.len()).sum();
        let mut rest = self.alloc(&activations.rows(left))?;
        batch.atomically(|batch| {
            MoeExperts::<Swiglu, Q>::moe_experts(
                self, batch, params, records, arithmetic, x, experts, &mut rest,
            )?;
            batch.run(
                Command::Moe(Box::new(Op::Combine(Combine {
                    t: Element::new(params.dtype)?,
                    hidden: params.hidden,
                    route: route.clone(),
                    sources,
                    parts: vec![outputs.read_by(&mut uses), rest.read_by(&mut uses)],
                    placed: None,
                    adding: Adding::Weighted,
                    out: out.written_by(&mut uses),
                }))),
                uses,
            );
            Ok(())
        })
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
    /// Outputs after the parts', in pinned memory where a word says when the step runs.
    placed: Option<InArena>,
    /// How the outputs are added.
    adding: Adding,
    out: Buffer,
}

/// `values` values in `arena`, from the one whose index the first word of `place` holds when the step runs; zero past its end.
struct InArena {
    arena: Pinning,
    place: Buffer,
    values: usize,
}

impl InArena {
    fn read(&self, t: Element) -> Result<Vec<f32>> {
        let size = t.dtype().size_bytes();
        let word = self.place.bytes();
        let word = word
            .first_chunk::<4>()
            .ok_or_else(|| Error::mismatch(ExpertError::Place { bytes: word.len() }))?;
        let at = usize::try_from(u32::from_ne_bytes(*word)).map_err(|e| {
            Error::mismatch(ExpertError::Offset {
                value: u32::from_ne_bytes(*word),
                source: e,
            })
        })? * size;
        let bytes = self.arena.read(at..at + self.values * size);
        Ok(t.read(&Buffer::from_bytes(bytes)))
    }
}

impl Combine {
    fn run(self) -> Result<()> {
        let (t, hidden) = (self.t, self.hidden);
        let mut outputs: Vec<_> = self.parts.iter().flat_map(|p| t.read(p)).collect();
        if let Some(placed) = &self.placed {
            outputs.extend(placed.read(t)?);
        }
        let shared = match &self.adding {
            Adding::Weighted => None,
            Adding::Added(shared) => Some(shared.as_ref().map(|s| t.read(s))),
        };
        let mut out = Vec::with_capacity(self.route.rows.len() * hidden);
        for (row, (route, sources)) in self.route.rows.iter().zip(&self.sources).enumerate() {
            let order = self.route.combine_order(row).into_iter();
            let picks = order.map(|position| {
                let values = &outputs[sources[position] * hidden..][..hidden];
                (route.weights[position], values)
            });
            match &shared {
                None => out.extend(add_up(t, hidden, picks)),
                Some(shared) => {
                    let mut sum = vec![0.0_f32; hidden];
                    let shared = shared.as_ref().map(|s| &s[row * hidden..][..hidden]);
                    for values in picks.map(|(_, values)| values).chain(shared) {
                        for (s, v) in sum.iter_mut().zip(values) {
                            *s += v;
                        }
                    }
                    out.extend(sum.into_iter().map(|v| t.round(v)));
                }
            }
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_router(params, weights, x, out)?;
        batch.run(
            Command::Moe(Box::new(Op::Route(Route {
                t,
                params: *params,
                matrix: weights.matrix.read_by(&mut uses),
                bias: weights.bias.read_by(&mut uses),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        Ok(())
    }

    fn read_route(&self, params: &RouterParams, route: &Buffer) -> Result<Routing> {
        params.decode(&route.0.seen())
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.hidden)?;
        for layout in records.layouts() {
            swiglu_record(params, layout)?;
        }
        let picks = check_experts(records, rows, &experts)?;
        params.rows(picks).check_bytes(out.byte_len())?;
        let served = serve::<Q>(batch, &mut uses, t, params, records, arithmetic, experts)?;
        batch.run(
            Command::Moe(Box::new(Op::Experts(Experts {
                t,
                params: *params,
                arithmetic: SwigluWeights::from(arithmetic),
                x: x.read_by(&mut uses),
                served,
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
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
        sum: Sum<'_, Self>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        route.validate()?;
        sum.check(activations, route.rows.len())?;
        let t = Element::new(activations.dtype)?;
        check_combine(activations, route, parts, out)?;
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        batch.run(
            Command::Moe(Box::new(Op::Combine(Combine {
                t,
                hidden: activations.width,
                route: route.clone(),
                sources,
                parts: parts.iter().map(|p| p.rows.read_by(&mut uses)).collect(),
                placed: None,
                adding: Adding::of(&sum, &mut uses),
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        Ok(())
    }
}

/// How a combine adds its outputs: weighted, or as they are with a shared expert's rows after them, if any.
enum Adding {
    Weighted,
    Added(Option<Buffer>),
}

impl Adding {
    /// How `sum` adds, for a command that reads its shared expert's rows: recorded in `uses`.
    fn of(sum: &Sum<'_, Backend>, uses: &mut Uses) -> Self {
        match sum {
            Sum::Weighted => Self::Weighted,
            Sum::Added { shared } => Self::Added(shared.map(|rows| rows.read_by(uses))),
        }
    }
}

impl MoeCombinePlaced for Backend {
    fn moe_combine_placed<H: Clone + Send + 'static>(
        &self,
        batch: &mut Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        picks: &[PickId],
        landed: &Landed<Self, H>,
        sum: Sum<'_, Self>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        route.validate()?;
        sum.check(activations, route.rows.len())?;
        check_landed(activations, picks, landed)?;
        let t = Element::new(activations.dtype)?;
        check_combine(activations, route, parts, out)?;
        if landed.place().byte_len() < 4 {
            return Err(Error::mismatch(ExpertError::Place {
                bytes: landed.place().byte_len(),
            }));
        }
        let all = parts.iter().flat_map(|p| p.picks.iter()).chain(picks);
        let sources = route.locate(all.copied())?;
        // Every check passed: nothing after this fails, so no wait is left behind. Only once the values are there, which says where
        // they are.
        batch.wait(landed.done());
        batch.run(
            Command::Moe(Box::new(Op::Combine(Combine {
                t,
                hidden: activations.width,
                route: route.clone(),
                sources,
                parts: parts.iter().map(|p| p.rows.read_by(&mut uses)).collect(),
                placed: Some(InArena {
                    arena: landed.arena().clone(),
                    place: landed.place().read_by(&mut uses),
                    values: picks.len() * activations.width,
                }),
                adding: Adding::of(&sum, &mut uses),
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        batch.keep(landed.hold().clone());
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl<Q: QuantFormat<Layout: base::Stored>> MoeBlock<Swiglu, Q> for Backend {}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat<Layout: base::Stored>> ExactMoe<Swiglu, Q> for Backend {}

impl ExactRouter for Backend {}
