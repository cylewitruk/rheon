//! Latent experts: the router reads the trunk's rows; a down-projection per layer takes them to a narrower width, where the routed
//! experts (ungated relu²) run and are combined; an up-projection takes the sum back, and the shared expert, on the trunk's rows, is
//! added after it. The projections, the router and the shared expert are plan stages of a made-up model; the routed experts go through
//! the expert-parallel pass, which gives one rank's bytes over several. A guesser is shown the rows the router read, not the experts':
//! the trunk's, at the trunk's width and of the router's type.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::Instant,
};

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Activations, Architecture, Backend as _, CombineOrder, DType, Dense, DenseMatrix,
    DeviceBuffer as _, Error, Expert, ExpertCatalog, Guesses, Picks, Priority, QuantFormat,
    RecordArithmetic, Records, Result, RouteRow, Routing, Sequence, Set, Step, TensorDesc,
    TensorSource, TensorView, WeightArithmetic,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
    pass::{self, Pass as _},
    sequence::Cut,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::{
    base::{Add as _, Elementwise as _, Linear},
    moe::{ByParts, ExpertSteps, Formula, RunsExperts, Steps, Unary, Values, request},
};
use rheon_parallel_expert::{ExpertParallel, Linked, Placement, unpack};
use rheon_transport::{
    Requests,
    inproc::{self, Requester},
};

const TRUNK: usize = 32;
const LATENT: usize = TRUNK / 4;
const INNER: usize = 16;
const SHARED: usize = 24;
const EXPERTS: u16 = 6;
const TOP: usize = 2;
const LAYERS: u16 = 2;
const SCALE: f32 = 2.5;
const DECODE: StepShape = StepShape::Decode { sequences: 2 };
const ROWS: usize = 2;

// --- An ungated relu² expert: `down · relu(up · x)²`.

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The requested rows are unavailable.
    #[error("rows of that type")]
    Rows,
    /// The request belongs to another model.
    #[error("not the model's")]
    Model,
}

#[derive(Clone, Debug, PartialEq)]
struct Relu2Params {
    dtype: DType,
    hidden: usize,
    intermediate: usize,
}

struct Relu2;

impl Expert for Relu2 {
    type Params = Relu2Params;

    fn shapes(p: &Relu2Params) -> Vec<[usize; 2]> {
        vec![[p.intermediate, p.hidden], [p.hidden, p.intermediate]]
    }

    fn activations(p: &Relu2Params) -> Activations {
        Activations {
            dtype: p.dtype,
            width: p.hidden,
        }
    }
}

impl Formula for Relu2 {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        _: &Relu2Params,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let up = steps.product(0, x)?;
        let act = steps.unary(Unary::Relu, &up)?;
        let act = steps.unary(Unary::Square, &act)?;
        steps.product(1, &act)
    }
}

type Latent = Set<Relu2, Dense, ByParts>;

// --- Made-up weights.

fn values(seed: usize, n: usize, inputs: usize) -> Vec<f32> {
    let small = |v: usize| f32::from(u16::try_from(v).unwrap());
    let scale = 2.0 / small(inputs).sqrt();
    (0..n)
        .map(|i| {
            let h = (seed.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(40_503)) % 1009;
            (small(h) / 1009.0 - 0.5) * scale
        })
        .collect()
}

#[derive(Clone)]
struct Tensors(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Tensors {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Tensors {
    fn of(&self, held: impl Fn(u16) -> bool) -> Self {
        let expert = |name: &str| name.split('.').nth(1)?.parse().ok();
        let mut kept = self.0.clone();
        kept.retain(|name, _| expert(name).is_some_and(&held));
        Self(kept)
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// Everything of a model of `LAYERS` layers whose routed experts run at `width`.
struct Weights {
    width: usize,
    /// By layer and expert: up `[INNER, width]`, down `[width, INNER]`.
    experts: Vec<Vec<[Vec<f32>; 2]>>,
    /// By layer: down `[width, TRUNK]`, up `[TRUNK, width]`.
    projections: Vec<[Vec<f32>; 2]>,
    /// By layer: up `[SHARED, TRUNK]`, down `[TRUNK, SHARED]`.
    shared: Vec<[Vec<f32>; 2]>,
    /// By layer: `[EXPERTS, TRUNK]` and a correction bias for each expert.
    routers: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Weights {
    fn new(width: usize) -> Self {
        let layers = 0..usize::from(LAYERS);
        let experts = layers
            .clone()
            .map(|l| {
                (0..usize::from(EXPERTS))
                    .map(|e| {
                        let seed = 100 * l + 10 * e;
                        [
                            values(seed + 1, INNER * width, width),
                            values(seed + 2, width * INNER, INNER),
                        ]
                    })
                    .collect()
            })
            .collect();
        let projections = layers
            .clone()
            .map(|l| {
                [
                    values(1000 + l, width * TRUNK, TRUNK),
                    values(2000 + l, TRUNK * width, width),
                ]
            })
            .collect();
        let shared = layers
            .clone()
            .map(|l| {
                [
                    values(3000 + l, SHARED * TRUNK, TRUNK),
                    values(4000 + l, TRUNK * SHARED, SHARED),
                ]
            })
            .collect();
        let routers = layers
            .map(|l| {
                let bias = values(6000 + l, usize::from(EXPERTS), 4);
                (values(5000 + l, usize::from(EXPERTS) * TRUNK, TRUNK), bias)
            })
            .collect();
        Self {
            width,
            experts,
            projections,
            shared,
            routers,
        }
    }

    fn tensors(&self) -> Tensors {
        let mut tensors = HashMap::new();
        for (l, layer) in self.experts.iter().enumerate() {
            for (e, [up, down]) in layer.iter().enumerate() {
                for (part, shape, values) in [
                    ("up", [INNER, self.width], up),
                    ("down", [self.width, INNER], down),
                ] {
                    let desc = TensorDesc::new(DType::F32, shape);
                    tensors.insert(format!("{l}.{e}.{part}.weight"), (desc, bytes(values)));
                }
            }
        }
        Tensors(tensors)
    }

    fn catalog(&self) -> Arc<ExpertCatalog<Latent>> {
        let mut catalog = ExpertCatalog::default();
        let params = Relu2Params {
            dtype: DType::F32,
            hidden: self.width,
            intermediate: INNER,
        };
        for layer in 0..LAYERS {
            let names: Vec<Vec<String>> = (0..EXPERTS)
                .map(|e| vec![format!("{layer}.{e}.up"), format!("{layer}.{e}.down")])
                .collect();
            catalog
                .add(&Dense, &self.tensors(), layer, params.clone(), &names)
                .unwrap();
        }
        Arc::new(catalog)
    }
}

// --- The reference, on the host.

fn product(m: &[f32], x: &[f32]) -> Vec<f32> {
    m.chunks(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn relu2(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|v| v.max(0.0) * v.max(0.0)).collect()
}

/// Sigmoid scores, picked by score plus correction bias, weighed by the scores normalized and scaled.
fn route_row(router: &(Vec<f32>, Vec<f32>), x: &[f32]) -> RouteRow {
    let scores: Vec<f32> = product(&router.0, x)
        .into_iter()
        .map(|v| 1.0 / (1.0 + (-v).exp()))
        .collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| (scores[b] + router.1[b]).total_cmp(&(scores[a] + router.1[a])));
    let picked = &order[..TOP];
    let sum: f32 = picked.iter().map(|&e| scores[e]).sum();
    RouteRow {
        ids: picked.iter().map(|&e| u16::try_from(e).unwrap()).collect(),
        weights: picked.iter().map(|&e| scores[e] / sum * SCALE).collect(),
    }
}

/// Each layer's input rows (trunk), its route, and the last layer's output.
fn reference(w: &Weights, x: &[f32]) -> (Vec<Vec<f32>>, Vec<Routing>, Vec<f32>) {
    let (mut inputs, mut routes, mut x) = (Vec::new(), Vec::new(), x.to_vec());
    for l in 0..usize::from(LAYERS) {
        inputs.push(x.clone());
        let mut rows = Vec::new();
        let mut y = Vec::new();
        for row in x.chunks(TRUNK) {
            let route = route_row(&w.routers[l], row);
            let z = product(&w.projections[l][0], row);
            let mut sum = vec![0.0; w.width];
            let mut picks: Vec<_> = route.ids.iter().zip(&route.weights).collect();
            picks.sort_by_key(|(id, _)| **id);
            for (&e, &weight) in picks {
                let [up, down] = &w.experts[l][usize::from(e)];
                let made = product(down, &relu2(product(up, &z)));
                sum.iter_mut().zip(made).for_each(|(s, m)| *s += weight * m);
            }
            let up = product(&w.projections[l][1], &sum);
            let shared = product(&w.shared[l][1], &relu2(product(&w.shared[l][0], row)));
            y.extend(up.iter().zip(&shared).map(|(a, b)| a + b));
            rows.push(route);
        }
        routes.push(Routing {
            rows,
            order: CombineOrder::ExpertId,
        });
        x = y;
    }
    (inputs, routes, x)
}

// --- The made-up model: projections and the shared expert as feed-forward stages, the routed experts a `Moe` block.

/// Where the shared expert's stage goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SharedAt {
    /// After the up-projection, as its last stage before the sum.
    AfterUp,
    /// Right after the block of experts, where the pass looks for one to run beside the exchanges.
    AfterExperts,
}

/// How each layer's route comes to its experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Routes {
    /// As an input of the step: no router that a guesser could be shown the rows of.
    Given,
    /// From a router of the trunk's rows.
    Read,
    /// The same, but the first layer's router reads a copy of the step's rows in `bf16`: rows of another type than the experts'.
    FirstInBf16,
}

/// The trunk's rows, as a router reads them.
const ROUTED: Activations = Activations {
    dtype: DType::F32,
    width: TRUNK,
};

/// Sublayer of layer `l`'s down-projection (0), up-projection (1) and shared expert (2).
fn sublayer(l: u16, which: u16) -> u16 {
    3 * l + which
}

fn plan(shared_at: SharedAt, routes: Routes) -> StepPlan<Backend> {
    let mut plan = StepPlan::new(DECODE);
    let mut x = plan.input(ValueKind::Activation);
    let in_bf16 = (routes == Routes::FirstInBf16).then(|| plan.input(ValueKind::Activation));
    let feed = |sublayer| Block::FeedForward {
        sublayer,
        arithmetic: RecordArithmetic::default(),
    };
    for l in 0..LAYERS {
        let route = if routes == Routes::Given {
            plan.input(ValueKind::Route)
        } else {
            let route = plan.value(ValueKind::Route);
            let (read, rows) = match in_bf16 {
                Some(copy) if l == 0 => (
                    copy,
                    Activations {
                        dtype: DType::BF16,
                        ..ROUTED
                    },
                ),
                _ => (x, ROUTED),
            };
            let block = Block::Router {
                layer: l,
                tokens: false,
                rows: Some(rows),
            };
            plan.push(block, Lane::Gpu, [read], [route]);
            route
        };
        let [down, mixed, up, shared, out] = [(); 5].map(|()| plan.value(ValueKind::Activation));
        plan.push(feed(sublayer(l, 0)), Lane::Gpu, [x], [down]);
        let moe = Block::Moe {
            layer: l,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        };
        plan.push(moe, Lane::Gpu, [down, route], [mixed]);
        if shared_at == SharedAt::AfterExperts {
            plan.push(feed(sublayer(l, 2)), Lane::Gpu, [x], [shared]);
        }
        plan.push(feed(sublayer(l, 1)), Lane::Gpu, [mixed], [up]);
        if shared_at == SharedAt::AfterUp {
            plan.push(feed(sublayer(l, 2)), Lane::Gpu, [x], [shared]);
        }
        plan.push(Block::Add, Lane::Gpu, [up, shared], [out]);
        x = out;
    }
    plan
}

type Store = OnDemand<Backend, SourceReader<Latent, Tensors>>;

fn stored(catalog: &Arc<ExpertCatalog<Latent>>, tensors: Tensors) -> Store {
    let reader = SourceReader::new(Arc::clone(catalog), tensors);
    let slots = u32::from(LAYERS * EXPERTS);
    OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
}

fn matrix(values: &[f32], shape: [usize; 2]) -> Matrix {
    let bytes = bytes(values);
    let view = TensorView::new(TensorDesc::new(DType::F32, shape), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

struct Model {
    catalog: Arc<ExpertCatalog<Latent>>,
    experts: Store,
    /// By sublayer: its matrices, each with its input width.
    feeds: BTreeMap<u16, Vec<(Matrix, usize)>>,
    /// By layer: its router, run on the host.
    routers: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Model {
    fn new(w: &Weights, catalog: &Arc<ExpertCatalog<Latent>>, experts: Store) -> Self {
        let mut feeds = BTreeMap::new();
        for l in 0..LAYERS {
            let at = usize::from(l);
            let [down, up] = &w.projections[at];
            let [s_up, s_down] = &w.shared[at];
            feeds.insert(
                sublayer(l, 0),
                vec![(matrix(down, [w.width, TRUNK]), TRUNK)],
            );
            feeds.insert(
                sublayer(l, 1),
                vec![(matrix(up, [TRUNK, w.width]), w.width)],
            );
            feeds.insert(
                sublayer(l, 2),
                vec![
                    (matrix(s_up, [SHARED, TRUNK]), TRUNK),
                    (matrix(s_down, [TRUNK, SHARED]), SHARED),
                ],
            );
        }
        Self {
            catalog: Arc::clone(catalog),
            experts,
            feeds,
            routers: w.routers.clone(),
        }
    }
}

impl Architecture<Backend> for Model {
    type Config = ();
    type State = ();
    type Experts = Latent;

    fn experts(&self) -> Option<&ExpertCatalog<Latent>> {
        Some(&self.catalog)
    }

    fn plan(&(): &(), _: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        Ok(plan(SharedAt::AfterUp, Routes::Read))
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Router { .. } | Block::Moe { .. } | Block::FeedForward { .. } | Block::Add
        )
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        let b = Backend::new();
        match &stage.block {
            // On the host, of rows that are done: the step is cut before it.
            Block::Router {
                layer,
                rows: Some(rows),
                ..
            } => {
                let x = cx.values.buffer(stage.inputs[0])?.to_bytes();
                let values = match rows.dtype {
                    DType::F32 => floats(&x),
                    DType::BF16 => (x.as_chunks().0.iter())
                        .map(|&b| bf16::from_le_bytes(b).to_f32())
                        .collect(),
                    _ => return Err(Error::capability(FixtureError::Rows)),
                };
                let router = &self.routers[usize::from(*layer)];
                let route = Routing {
                    rows: values
                        .chunks(rows.width)
                        .map(|row| route_row(router, row))
                        .collect(),
                    order: CombineOrder::ExpertId,
                };
                cx.values.bind(stage.outputs[0], Bound::Route(route))
            }
            Block::Moe {
                layer, arithmetic, ..
            } => {
                let route = cx.values.route(stage.inputs[1])?;
                let experts = request(&self.experts, *layer, &Picks::all(route), Priority::Demand)?;
                let x = cx.values.buffer(stage.inputs[0])?;
                let records = self.catalog.layer(*layer)?;
                let params = records.params();
                let rows = Relu2::activations(params).rows(route.rows.len());
                let mut out = b.alloc(&rows)?;
                <ByParts as RunsExperts<Backend, Latent>>::block(
                    &b, cx.batch, params, records, arithmetic, x, route, experts, &mut out,
                )?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            Block::FeedForward { sublayer, .. } => {
                let feed = &self.feeds[sublayer];
                let x = cx.values.buffer(stage.inputs[0])?;
                let rows = x.byte_len() / (feed[0].1 * 4);
                let mut at = None::<Buffer>;
                for (n, (m, _)) in feed.iter().enumerate() {
                    let [outputs, _] = Linear::<Dense>::shape(&b, m);
                    let mut out = b.alloc(&TensorDesc::new(DType::F32, [rows, outputs]))?;
                    let input = at.as_ref().unwrap_or(x);
                    let stored = WeightArithmetic::Stored;
                    Linear::<Dense>::matmul(&b, cx.batch, DType::F32, stored, m, input, &mut out)?;
                    // The shared expert's activation, between its two products.
                    if n + 1 < feed.len() {
                        let mut act = b.alloc(&TensorDesc::new(DType::F32, [rows, outputs]))?;
                        b.unary(cx.batch, DType::F32, Unary::Relu, &out, &mut act)?;
                        b.unary(cx.batch, DType::F32, Unary::Square, &act, &mut out)?;
                    }
                    at = Some(out);
                }
                cx.values.bind(stage.outputs[0], Bound::Buffer(at.unwrap()))
            }
            Block::Add => {
                let (x, y) = (
                    cx.values.buffer(stage.inputs[0])?,
                    cx.values.buffer(stage.inputs[1])?,
                );
                let mut out = b.alloc(&TensorDesc::new(DType::F32, [x.byte_len() / 4]))?;
                b.add(cx.batch, DType::F32, x, y, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            _ => Err(Error::capability(FixtureError::Model)),
        }
    }
}

/// The rows `x`, in `bf16`, as bytes.
fn in_bf16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Runs `plan` on trunk rows `x`, its routes given as `routes` if they are inputs, cut before each router and dispatch; returns the
/// last output.
fn run_on(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    x: &[f32],
    (given, routes): (Routes, &[Routing]),
) -> Result<Vec<u8>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [rows, inputs @ ..] = plan.inputs() else {
        unreachable!("rows, then routes or a copy of the rows");
    };
    values.bind(*rows, Bound::Buffer(Buffer::from_f32s(x)))?;
    match given {
        Routes::Given => {
            for (&input, route) in inputs.iter().zip(routes) {
                values.bind(input, Bound::Route(route.clone()))?;
            }
        }
        Routes::FirstInBf16 => {
            let copy = in_bf16(x);
            let desc = TensorDesc::new(DType::BF16, [x.len()]);
            values.bind(
                inputs[0],
                Bound::Buffer(backend.upload(&TensorView::new(desc, &copy)?)?),
            )?;
        }
        Routes::Read => {}
    }
    let cut = |stage: &Stage| matches!(stage.block, Block::Dispatch { .. } | Block::Router { .. });
    let cuts: Vec<Cut> = (plan.stages().iter().enumerate())
        .filter(|(at, stage)| *at > 0 && cut(stage))
        .map(|(at, _)| Cut::Land(at))
        .collect();
    let [mut a, mut b] = [(); 2].map(|()| Sequence::<(), Backend>::new(()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1)?;
    step.stage(&mut b, 1)?;
    let members = [&a, &b];
    step.encode_segmented(
        &queue,
        plan,
        lowerers,
        &mut values,
        &members,
        &cuts,
        |at, _| at.wait(),
    )?;
    step.submit(&queue)?
        .finish(&mut [&mut a, &mut b], &[1, 1])?;
    let y = plan.stages().last().unwrap().outputs[0];
    Ok(values.buffer(y)?.to_bytes())
}

/// What each request carried: its rows, picks, bytes of rows, and the bytes of the request and its reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sent {
    rows: usize,
    picks: usize,
    x: usize,
    request: usize,
    reply: usize,
}

/// A link that writes down what it sends.
struct Counting {
    link: Requester,
    sent: Arc<Mutex<Vec<Sent>>>,
}

impl Requests for Counting {
    type Ticket = <Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        let asked = unpack(request).expect("a request");
        let sent = Sent {
            rows: asked.picks.rows,
            picks: asked.picks.picks.len(),
            x: asked.x.len(),
            request: request.len(),
            reply,
        };
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(sent);
        self.link.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.link.wait(ticket, into, until)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// What the plain model makes of `x` on one rank, and what the pass makes of it over `ranks` ranks (expert `e` on rank `e % ranks`),
/// telling `guesses`; then what was sent, and how many requests each serving rank answered. Or why the pass refused the plan.
#[expect(clippy::type_complexity, reason = "what a run comes to")]
fn on_ranks<G: Guesses>(
    w: &Weights,
    (ranks, shared_at, given): (u16, SharedAt, Routes),
    guesses: impl FnOnce(Arc<Store>) -> G,
    (x, routes): (&[f32], &[Routing]),
) -> Result<([Vec<u8>; 2], StepPlan<Backend>, Vec<Sent>, Vec<usize>)> {
    let (catalog, tensors) = (w.catalog(), w.tensors());
    let mut plan = plan(shared_at, given);
    let whole = Model::new(w, &catalog, stored(&catalog, tensors.clone()));
    let single = run_on(&plan, &(Arch(&whole),), x, (given, routes))?;

    let of = |rank: u16| stored(&catalog, tensors.of(|e| e % ranks == rank));
    let sent = Arc::new(Mutex::new(Vec::new()));
    let (links, servers): (BTreeMap<_, _>, Vec<_>) = (1..ranks)
        .map(|rank| {
            let (requester, link) = inproc::link();
            let (catalog, store) = (Arc::clone(&catalog), of(rank));
            let server = thread::spawn(move || {
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store).unwrap()
            });
            let counting = Counting {
                link: requester,
                sent: Arc::clone(&sent),
            };
            ((rank, counting), server)
        })
        .unzip();
    let placement = Placement::by_rule(0, (0..LAYERS).map(|l| (l, usize::from(EXPERTS))), |key| {
        key.expert % ranks
    });
    let own = Arc::new(of(0));
    let model = Model::new(w, &catalog, of(0));
    let pass = ExpertParallel::<Backend, Latent, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        Arc::new(Linked::new(links)),
        Arc::clone(&own),
    )
    .guessing(guesses(own));
    let passes = ((), pass);
    let run = passes.run(&mut plan);
    let split = run.and_then(|()| {
        let lowerers = pass::lowerer::<Backend, Model, _>(&passes, &model);
        run_on(&plan, &(Arch(&model), lowerers), x, (given, routes))
    });
    // Its links go, so that the ranks that serve end, whatever came of it.
    drop(passes);
    let answered = servers.into_iter().map(|s| s.join().unwrap()).collect();
    let sent = sent.lock().unwrap_or_else(PoisonError::into_inner).clone();
    Ok(([single, split?], plan, sent, answered))
}

fn trunk_rows() -> Vec<f32> {
    values(77, ROWS * TRUNK, 1)
        .iter()
        .map(|v| v * 2.0)
        .collect()
}

fn close(got: &[u8], want: &[f32]) {
    let got = floats(got);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{g} instead of {w}"
        );
    }
}

// --- The exchange and serving at the experts' width.

#[test]
fn latent_experts_split_over_ranks_give_one_ranks_bytes() {
    let x = trunk_rows();
    for width in [LATENT, TRUNK] {
        let w = Weights::new(width);
        let (_, routes, want) = reference(&w, &x);
        for ranks in [2, 3] {
            for shared_at in [SharedAt::AfterUp, SharedAt::AfterExperts] {
                let ([single, split], plan, sent, answered) =
                    on_ranks(&w, (ranks, shared_at, Routes::Given), |_| (), (&x, &routes)).unwrap();
                let case = format!("width {width}, {ranks} ranks, shared {shared_at:?}");
                close(&single, &want);
                assert_eq!(single, split, "{case}");
                // Each serving rank answers one request per layer with a pick of its own.
                let asked = (1..ranks).map(|rank| {
                    let picked = |route: &&Routing| {
                        route
                            .rows
                            .iter()
                            .flat_map(|r| &r.ids)
                            .any(|e| e % ranks == rank)
                    };
                    routes.iter().filter(picked).count()
                });
                assert_eq!(answered, asked.collect::<Vec<_>>(), "{case}");
                assert_eq!(sent.len(), answered.iter().sum::<usize>(), "{case}");
                // Each request carries every row of the step at the experts' width; each reply a row per pick at it.
                for s in &sent {
                    assert_eq!(s.x, s.rows * width * 4, "{case}");
                    assert_eq!(s.reply, s.picks * width * 4, "{case}");
                }
                // The shared expert is never moved beside the exchanges: it doesn't read the experts' rows.
                let names: Vec<_> = plan.stages().iter().map(|s| s.block.name()).collect();
                let local = names.iter().position(|&n| n == "moe-local").unwrap();
                assert_ne!(names[local - 1], "feed-forward", "{case}: {names:?}");
            }
        }
    }
}

// --- The guesser, shown the rows the router read.

#[cfg(feature = "testing")]
mod guessing {
    use rheon_core::{Need, Observing};
    use rheon_layers::moe::{Best, Sigmoid};
    use rheon_parallel_expert::ObservationError;
    use rheon_predict::{Far, Gate, Lookahead, MEASURED, PredictionError};
    use rheon_testing::cause;

    use super::*;

    /// A guesser of layer 1 from layer 0's rows, with gates of `width`: of the model's router where `width` is the trunk's.
    fn lookahead(
        w: &Weights,
        width: usize,
        store: Arc<Store>,
        ranks: u16,
    ) -> Lookahead<Backend, Store> {
        let (weight, bias) = &w.routers[1];
        let weight = if width == TRUNK {
            weight.clone()
        } else {
            values(9000, usize::from(EXPERTS) * width, width)
        };
        let gate =
            Gate::<Sigmoid, Best>::new(weight, usize::from(EXPERTS), DType::F32, bias.clone())
                .unwrap();
        let far = Far {
            counts: vec![TOP],
            per_row: true,
            every_row: true,
            many: 1000,
            keep_late: true,
            measure: Some(TOP),
        };
        Lookahead::new(store, [(1, gate)].into(), far, |key| {
            key.expert % ranks == 0
        })
        .unwrap()
    }

    /// Layer 1's measured guesses at distance 1, of each row: hits and picks; and how many experts were guessed.
    fn measured(g: &Lookahead<Backend, Store>) -> ([u64; 2], u64) {
        let accuracy = g.accuracy();
        let [hits, picks, ..] = accuracy
            .get(&1)
            .map_or([0; 4], |a: &[[u64; 4]; MEASURED]| a[0]);
        ([hits, picks], g.counts()[0])
    }

    /// A guesser that writes down what each layer's router read, as it is shown it: its type and its bytes.
    #[derive(Default)]
    struct Recording(Mutex<BTreeMap<u16, (DType, Vec<u8>)>>);

    impl Guesses for Recording {
        fn observing(&self) -> Observing {
            Observing {
                router_input: true,
                picks: Need::No,
            }
        }

        fn saw(&self, layer: u16, x: &[u8], dtype: DType, _: usize) {
            let mut seen = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            seen.insert(layer, (dtype, x.to_vec()));
        }
    }

    #[test]
    fn a_guesser_of_the_trunks_routers_is_shown_the_trunks_rows_and_guesses() {
        let x = trunk_rows();
        let w = Weights::new(LATENT);
        let (_, routes, want) = reference(&w, &x);
        for ranks in [1, 2, 3] {
            let mut made = None;
            let ([single, split], ..) = on_ranks(
                &w,
                (ranks, SharedAt::AfterUp, Routes::Read),
                |store| {
                    let g = Arc::new(lookahead(&w, TRUNK, store, ranks));
                    made = Some(Arc::clone(&g));
                    g
                },
                (&x, &routes),
            )
            .unwrap();
            close(&split, &want);
            assert_eq!(single, split, "{ranks} ranks");
            // Shown the experts' rows, it guessed none of the 4 picks: shown the router's, 2, on any count of ranks. Of the experts
            // it guesses, those its rank runs: 2 of its own alone, 1 beside others.
            let (scored, guessed) = measured(&made.unwrap());
            assert_eq!(scored, [2, 4], "{ranks} ranks");
            assert_eq!(guessed, if ranks == 1 { 2 } else { 1 }, "{ranks} ranks");
        }
    }

    #[test]
    fn a_guesser_whose_gates_dont_fit_the_routers_rows_or_that_has_none_to_be_shown_is_refused() {
        let x = trunk_rows();
        let w = Weights::new(LATENT);
        let (_, routes, _) = reference(&w, &x);
        // Gates of the experts' width: the router reads the trunk's.
        let narrow = on_ranks(
            &w,
            (1, SharedAt::AfterUp, Routes::Read),
            |store| lookahead(&w, LATENT, store, 1),
            (&x, &routes),
        );
        let why = narrow.map(drop).unwrap_err();
        std::assert_matches!(
            cause(&why),
            PredictionError::Width {
                width: 8,
                actual: 32,
                ..
            }
        );
        // Routes given as inputs: no router whose rows it could be shown.
        let given = on_ranks(
            &w,
            (2, SharedAt::AfterUp, Routes::Given),
            |store| lookahead(&w, TRUNK, store, 2),
            (&x, &routes),
        );
        let why = given.map(drop).unwrap_err();
        std::assert_matches!(cause(&why), ObservationError::Undescribed { layer: 0 });
    }

    #[test]
    fn a_guesser_is_shown_the_router_rows_by_what_they_are_not_by_their_width() {
        let x = trunk_rows();
        // The experts at the trunk's width: rows as wide as the router's, which are other rows.
        let w = Weights::new(TRUNK);
        let (inputs, routes, want) = reference(&w, &x);
        let recording = Arc::new(Recording::default());
        let ([single, split], ..) = on_ranks(
            &w,
            (2, SharedAt::AfterUp, Routes::Read),
            |_| Arc::clone(&recording),
            (&x, &routes),
        )
        .unwrap();
        close(&split, &want);
        assert_eq!(single, split);
        let seen = recording.0.lock().unwrap();
        for (layer, rows) in (0..LAYERS).zip(&inputs) {
            let (dtype, shown) = &seen[&layer];
            assert_eq!(*dtype, DType::F32);
            close(shown, rows);
            // Not the projection's rows the experts read.
            let z: Vec<f32> = (rows.chunks(TRUNK))
                .flat_map(|row| product(&w.projections[usize::from(layer)][0], row))
                .collect();
            assert_ne!(floats(shown), z, "layer {layer}");
        }
    }

    #[test]
    fn rows_of_another_type_than_the_experts_are_shown_as_the_router_read_them() {
        let x = trunk_rows();
        let w = Weights::new(LATENT);
        let (_, routes, _) = reference(&w, &x);
        let recording = Arc::new(Recording::default());
        let ([single, split], ..) = on_ranks(
            &w,
            (2, SharedAt::AfterUp, Routes::FirstInBf16),
            |_| Arc::clone(&recording),
            (&x, &routes),
        )
        .unwrap();
        assert_eq!(single, split);
        // The first layer's router read the rows in `bf16`, its experts in `f32`; the second's read the trunk's, in `f32`.
        let seen = recording.0.lock().unwrap();
        assert_eq!(seen[&0], (DType::BF16, in_bf16(&x)));
        assert_eq!(seen[&1].0, DType::F32);
    }
}
