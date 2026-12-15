//! Experiment: latent experts. The router reads the trunk's rows; a down-projection per layer takes them to a narrower width, where
//! the routed experts (ungated relu²) run and are combined; an up-projection takes the sum back, and the shared expert, on the trunk's
//! rows, is added after it. The projections and the shared expert are plan stages of a made-up model; the routed experts go through
//! the expert-parallel pass unchanged.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::Instant,
};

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
    base::{Add, Elementwise, Linear},
    moe::{ByParts, ExpertSteps, Formula, RunsExperts, Steps, Unary, Values, request},
};
use rheon_parallel_expert::{ExpertParallel, Placement, unpack};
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
    let scale = 2.0 / (inputs as f32).sqrt();
    (0..n)
        .map(|i| {
            let h = (seed.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(40_503)) % 1009;
            (h as f32 / 1009.0 - 0.5) * scale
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

/// Sublayer of layer `l`'s down-projection (0), up-projection (1) and shared expert (2).
fn sublayer(l: u16, which: u16) -> u16 {
    3 * l + which
}

fn plan(shared_at: SharedAt) -> StepPlan<Backend> {
    let mut plan = StepPlan::new(DECODE);
    let mut x = plan.input(ValueKind::Activation);
    let feed = |sublayer| Block::FeedForward {
        sublayer,
        arithmetic: RecordArithmetic::default(),
    };
    for l in 0..LAYERS {
        let route = plan.input(ValueKind::Route);
        let [z, m, u, s, y] = [(); 5].map(|()| plan.value(ValueKind::Activation));
        plan.push(feed(sublayer(l, 0)), Lane::Gpu, [x], [z]);
        let moe = Block::Moe {
            layer: l,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        };
        plan.push(moe, Lane::Gpu, [z, route], [m]);
        if shared_at == SharedAt::AfterExperts {
            plan.push(feed(sublayer(l, 2)), Lane::Gpu, [x], [s]);
        }
        plan.push(feed(sublayer(l, 1)), Lane::Gpu, [m], [u]);
        if shared_at == SharedAt::AfterUp {
            plan.push(feed(sublayer(l, 2)), Lane::Gpu, [x], [s]);
        }
        plan.push(Block::Add, Lane::Gpu, [u, s], [y]);
        x = y;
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
        Ok(plan(SharedAt::AfterUp))
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Moe { .. } | Block::FeedForward { .. } | Block::Add
        )
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        let b = Backend::new();
        match &stage.block {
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
            _ => Err(Error::Unsupported("not the model's")),
        }
    }
}

/// Runs `plan` on trunk rows `x`, routed as `routes` say, cut before each dispatch; returns the last output.
fn run_on(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    x: &[f32],
    routes: &[Routing],
) -> Result<Vec<u8>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [rows, inputs @ ..] = plan.inputs() else {
        unreachable!("rows, then routes");
    };
    values.bind(*rows, Bound::Buffer(Buffer::from_f32s(x)))?;
    for (&input, route) in inputs.iter().zip(routes) {
        values.bind(input, Bound::Route(route.clone()))?;
    }
    let cuts: Vec<Cut> = (plan.stages().iter().enumerate())
        .filter(|(at, stage)| *at > 0 && matches!(stage.block, Block::Dispatch { .. }))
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

    fn stop(&self) -> Result<()> {
        self.link.stop()
    }
}

/// What the plain model makes of `x` on one rank, and what the pass makes of it over `ranks` ranks (expert `e` on rank `e % ranks`),
/// telling `guesses`; then what was sent, and how many requests each serving rank answered.
fn on_ranks<G: Guesses>(
    w: &Weights,
    (ranks, shared_at): (u16, SharedAt),
    guesses: impl FnOnce(Arc<Store>) -> G,
    (x, routes): (&[f32], &[Routing]),
) -> ([Vec<u8>; 2], StepPlan<Backend>, Vec<Sent>, Vec<usize>) {
    let (catalog, tensors) = (w.catalog(), w.tensors());
    let mut plan = plan(shared_at);
    let whole = Model::new(w, &catalog, stored(&catalog, tensors.clone()));
    let single = run_on(&plan, &(Arch(&whole),), x, routes).unwrap();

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
        links,
        Arc::clone(&own),
    )
    .guessing(guesses(own));
    let passes = ((), pass);
    passes.run(&mut plan).unwrap();
    let lowerers = pass::lowerer::<Backend, Model, _>(&passes, &model);
    let split = run_on(&plan, &(Arch(&model), lowerers), x, routes).unwrap();
    drop(passes);
    let answered = servers.into_iter().map(|s| s.join().unwrap()).collect();
    let sent = sent.lock().unwrap_or_else(PoisonError::into_inner).clone();
    ([single, split], plan, sent, answered)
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

// --- Experiment 2: the exchange and serving at the experts' width.

#[test]
fn latent_experts_split_over_ranks_give_one_ranks_bytes() {
    let x = trunk_rows();
    for width in [LATENT, TRUNK] {
        let w = Weights::new(width);
        let (_, routes, want) = reference(&w, &x);
        for ranks in [2, 3] {
            for shared_at in [SharedAt::AfterUp, SharedAt::AfterExperts] {
                let ([single, split], plan, sent, answered) =
                    on_ranks(&w, (ranks, shared_at), |_| (), (&x, &routes));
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
                if width == LATENT && shared_at == SharedAt::AfterUp {
                    eprintln!("{case}: stages {names:?}");
                    eprintln!("{case}: sent {sent:?}");
                }
                let per_row = sent.iter().map(|s| s.x / s.rows).collect::<Vec<_>>();
                eprintln!(
                    "{case}: row bytes per request {per_row:?}, request bytes {:?}, reply bytes per pick {:?}",
                    sent.iter().map(|s| s.request).collect::<Vec<_>>(),
                    sent.iter().map(|s| s.reply / s.picks).collect::<Vec<_>>()
                );
            }
        }
    }
}

// --- Experiment 3: the guesser, shown the experts' rows.

#[cfg(feature = "testing")]
mod guessing {
    use rheon_layers::moe::{Best, Sigmoid};
    use rheon_predict::{Far, Gate, Lookahead, MEASURED};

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

    /// A guesser shown each layer's trunk rows instead of the rows the pass shows it: what it would need to see.
    struct Trunk<G> {
        inner: G,
        rows: Vec<Vec<f32>>,
    }

    impl<G: Guesses> Guesses for Trunk<G> {
        fn let_go(&self) {
            self.inner.let_go();
        }

        fn asked(&self, layer: u16) {
            self.inner.asked(layer);
        }

        fn saw(&self, layer: u16, _: &[u8], dtype: DType, rows: usize) {
            self.inner
                .saw(layer, &bytes(&self.rows[usize::from(layer)]), dtype, rows);
        }

        fn holds(&self, key: rheon_core::ExpertKey) -> bool {
            self.inner.holds(key)
        }

        fn picked(&self, layer: u16, route: &Routing) {
            self.inner.picked(layer, route);
        }
    }

    /// Layer 1's measured guesses at distance 1, of each row: hits and picks; and how many experts were guessed.
    fn measured(g: &Lookahead<Backend, Store>) -> ([u64; 2], u64) {
        let accuracy = g.accuracy();
        let [hits, picks, ..] = accuracy
            .get(&1)
            .map_or([0; 4], |a: &[[u64; 4]; MEASURED]| a[0]);
        ([hits, picks], g.counts()[0])
    }

    #[test]
    fn a_guesser_of_trunk_routers_shown_latent_rows_guesses_nothing() {
        let x = trunk_rows();
        let w = Weights::new(LATENT);
        let (inputs, routes, want) = reference(&w, &x);
        for ranks in [1, 2] {
            let mut seen = Vec::new();
            for (case, width, trunk) in [
                ("trunk gates, latent rows", TRUNK, false),
                ("latent gates, latent rows", LATENT, false),
                ("trunk gates, trunk rows", TRUNK, true),
            ] {
                let mut guesser = None;
                let ([single, split], ..) = if trunk {
                    on_ranks(
                        &w,
                        (ranks, SharedAt::AfterUp),
                        |store| {
                            let g = Arc::new(lookahead(&w, width, store, ranks));
                            guesser = Some(Arc::clone(&g));
                            Trunk {
                                inner: g,
                                rows: inputs.clone(),
                            }
                        },
                        (&x, &routes),
                    )
                } else {
                    on_ranks(
                        &w,
                        (ranks, SharedAt::AfterUp),
                        |store| {
                            let g = Arc::new(lookahead(&w, width, store, ranks));
                            guesser = Some(Arc::clone(&g));
                            g
                        },
                        (&x, &routes),
                    )
                };
                close(&split, &want);
                assert_eq!(single, split, "{ranks} ranks, {case}");
                let got = measured(&guesser.unwrap());
                eprintln!(
                    "{ranks} ranks, {case}: [hits, picks] {:?}, experts guessed {}",
                    got.0, got.1
                );
                seen.push(got);
            }
            // Trunk gates shown latent rows: every pick measured, none guessed.
            assert_eq!(seen[0].0[0], 0);
            assert_eq!(seen[0].0[1], (ROWS * TOP) as u64);
            assert_eq!(seen[0].1, 0);
            // Gates of the rows' width guess; trunk gates shown the trunk rows do too.
            assert!(seen[1].1 > 0 && seen[2].1 > 0, "{seen:?}");
            assert!(seen[2].0[0] > 0, "{seen:?}");
        }
    }
}
