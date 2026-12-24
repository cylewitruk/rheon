//! Experts that weigh their own picks' activations, asked of an owning peer: each pick's weight goes with its request, so the peer's
//! outputs are those the routing rank's own experts would give. And what the pass makes of a plan of layers of experts, and of
//! steps through them over ranks, whatever the experts' kind, and however they are stored and run.

use std::{
    assert_matches,
    collections::{BTreeMap, HashMap},
    error::Error as _,
    slice,
    sync::Arc,
    thread,
};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture, Backend as _, CombineOrder, Completion as _, Cut, DType, Dense, DenseLayout,
    Described, DeviceBuffer as _, Error, Expert, ExpertCatalog, ExpertKey, Experts, Guesses,
    Layered, Observing, Picks, Priority, Queue as _, RecordArithmetic, RecordLayout, Result,
    RouteRow, Routing, Sequence, Set, Step, TensorDesc, TensorSource, TensorView, WeightArithmetic,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx, LowerError},
    pass::{self, Pass as _},
    quant,
};
use rheon_experts::{MemoryReader, OnDemand, SourceReader};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{ExactExperts, MoeExperts, Own, RunsExperts, Swiglu, pick_order, request, swiglu_shapes},
};
use rheon_parallel_expert::{ExchangeError, ExpertParallel, Linked, Placement, pack, unpack};
use rheon_testing::cause;
use rheon_transport::{
    Serves as _,
    inproc::{self, Requester},
};

const PARAMS: SwigluParams = SwigluParams {
    dtype: DType::F32,
    hidden: 4,
    intermediate: 3,
    clamp: None,
    stacked: false,
    arithmetic: SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Activation,
    },
};

fn layout() -> RecordLayout<DenseLayout> {
    RecordLayout::new(
        swiglu_shapes(&PARAMS).map(|[rows, cols]| (rows, cols, DenseLayout::Plain(DType::F32))),
    )
    .unwrap()
}

/// Four experts of made-up weights.
fn store() -> OnDemand<Backend, MemoryReader> {
    let records = (0..4_u16).map(|e| {
        let values: Vec<u8> = (0..3 * 12)
            .map(|i| {
                (f32::from(u16::try_from(i * 7 + usize::from(e) * 5).unwrap() % 11) - 5.0) / 4.0
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        (e, layout().pack(values.chunks(48)).unwrap())
    });
    let mut reader = MemoryReader::new();
    reader.add(0, &layout(), records).unwrap();
    OnDemand::new(Arc::new(Backend::new()), 4, reader).unwrap()
}

/// Each pick's output, by pick, of the experts `picks` names, on rows `x`.
fn outputs(
    store: &OnDemand<Backend, MemoryReader>,
    picks: &Picks,
    x: &[f32],
) -> Vec<(rheon_core::PickId, Vec<u32>)> {
    let backend = Backend::new();
    let experts = request(store, 0, picks, Priority::Demand).unwrap();
    let order = pick_order(&experts);
    let mut out = backend
        .alloc(&TensorDesc::new(DType::F32, [order.len(), 4]))
        .unwrap();
    let x = Buffer::from_f32s(x);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let arithmetic = RecordArithmetic::default();
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        &PARAMS,
        &layout(),
        &arithmetic,
        &x,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let rows = out.to_f32s();
    let mut by_pick: Vec<_> = (order.into_iter().zip(rows.as_chunks::<4>().0))
        .map(|(pick, row)| (pick, row.iter().map(|v| v.to_bits()).collect()))
        .collect();
    by_pick.sort_by_key(|(pick, _)| (pick.row, pick.position));
    by_pick
}

#[test]
fn a_peers_experts_weigh_each_pick_as_the_routing_ranks_own() {
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![2, 0],
                weights: vec![0.75, 0.25],
            },
            RouteRow {
                ids: vec![1, 2],
                weights: vec![1.5, -0.5],
            },
        ],
        order: CombineOrder::ExpertId,
    };
    let x = [1.0, -2.0, 0.5, 3.0, 0.25, 1.0, -1.5, 2.0];
    let store = store();
    let picks = Picks::all(&route);
    let own = outputs(&store, &picks, &x);
    // The request a routing rank sends, as the owning peer reads it.
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut sent = picks.clone();
    sent.picks.sort_by_key(|&(_, expert)| expert);
    let mut order: Vec<usize> = (0..picks.picks.len()).collect();
    order.sort_by_key(|&at| picks.picks[at].1);
    sent.weights = order.iter().map(|&at| picks.weights[at]).collect();
    let bytes = pack(0, &RecordArithmetic::default(), &sent, &x_bytes).unwrap();
    let asked = unpack(&bytes).unwrap();
    // The peer numbers picks its own way; match them by row and expert.
    let theirs = outputs(&store, &asked.picks, &x);
    let by_expert = |outputs: &[(rheon_core::PickId, Vec<u32>)],
                     picks: &Picks|
     -> Vec<(usize, u16, Vec<u32>)> {
        let mut found: Vec<_> = (outputs.iter())
            .map(|(pick, row)| {
                let expert = picks.picks.iter().find(|(p, _)| p == pick).unwrap().1;
                (pick.row, expert, row.clone())
            })
            .collect();
        found.sort();
        found
    };
    assert_eq!(by_expert(&own, &picks), by_expert(&theirs, &asked.picks));
    // Without its weights, the peer's outputs aren't the routing rank's.
    let unweighted = Picks {
        weights: Vec::new(),
        ..asked.picks.clone()
    };
    assert_ne!(
        by_expert(&own, &picks),
        by_expert(&outputs(&store, &unweighted, &x), &unweighted)
    );
}

/// Unquantized experts, run by the backend's kernels.
type Plain = Set<Swiglu, Dense, Own>;

/// Tensors by name: an expert's begin with its layer, then its id.
#[derive(Clone)]
struct Tensors(HashMap<String, (TensorDesc, Vec<u8>)>);

impl Tensors {
    /// The four experts of [`store`], as named tensors of layer 0.
    fn new() -> Self {
        let mut tensors = HashMap::new();
        for e in 0..4_u16 {
            let values: Vec<f32> = (0..3 * 12)
                .map(|i| {
                    (f32::from(u16::try_from(i * 7 + usize::from(e) * 5).unwrap() % 11) - 5.0) / 4.0
                })
                .collect();
            for ((part, shape), values) in [("gate", [3, 4]), ("up", [3, 4]), ("down", [4, 3])]
                .into_iter()
                .zip(values.chunks(12))
            {
                let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let desc = TensorDesc::new(DType::F32, shape);
                tensors.insert(format!("0.{e}.{part}.weight"), (desc, bytes));
            }
        }
        Self(tensors)
    }

    /// Those of the experts whose ids `held` picks.
    fn of(&self, held: impl Fn(u16) -> bool) -> Self {
        let expert = |name: &str| name.split('.').nth(1)?.parse().ok();
        let mut kept = self.0.clone();
        kept.retain(|name, _| expert(name).is_some_and(&held));
        Self(kept)
    }
}

impl TensorSource for Tensors {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

fn catalog(params: SwigluParams) -> Arc<ExpertCatalog<Plain>> {
    let names: Vec<Vec<String>> = (0..4)
        .map(|e| ["gate", "up", "down"].map(|p| format!("0.{e}.{p}")).into())
        .collect();
    let mut catalog = ExpertCatalog::default();
    catalog
        .add(&Dense, &Tensors::new(), 0, params, &names)
        .unwrap();
    Arc::new(catalog)
}

/// A rank's experts `X`, read from tensors when they are asked for.
type Store<X> = OnDemand<Backend, SourceReader<X, Tensors>>;

/// The experts of `catalog` that `tensors` holds, with room for every one of the catalog.
fn stored<X: Experts>(catalog: &Arc<ExpertCatalog<X>>, tensors: Tensors) -> Store<X> {
    let experts: usize = catalog.layers().map(|(_, experts)| experts.count()).sum();
    let reader = SourceReader::new(Arc::clone(catalog), tensors);
    OnDemand::new(
        Arc::new(Backend::new()),
        u32::try_from(experts).unwrap(),
        reader,
    )
    .unwrap()
}

/// A block of experts `X` per layer: x, each layer's route → y.
struct Model<X: Experts = Plain> {
    catalog: Arc<ExpertCatalog<X>>,
    experts: Store<X>,
}

/// The model's crate claims exactness wherever the way its experts run is exact.
impl<X: Experts> ExactOn<Backend> for Model<X> where X::By: ExactExperts<Backend, X> {}

/// A step of two sequences, one row each.
const DECODE: StepShape = StepShape::Decode { sequences: 2 };

/// A step of `shape` through a block of experts per layer of `choices`, each with how its matrices' products are calculated.
fn layers(shape: StepShape, choices: &[(u16, RecordArithmetic)]) -> StepPlan<Backend> {
    let mut plan = StepPlan::new(shape);
    let mut x = plan.input(ValueKind::Activation);
    for (layer, arithmetic) in choices {
        let route = plan.input(ValueKind::Route);
        let y = plan.value(ValueKind::Activation);
        let block = Block::Moe {
            layer: *layer,
            arithmetic: arithmetic.clone(),
            shared: false,
        };
        plan.push(block, Lane::Gpu, [x, route], [y]);
        x = y;
    }
    plan
}

impl<X: Experts> Architecture<Backend> for Model<X>
where
    X::By: RunsExperts<Backend, X>,
{
    type Config = ();
    type State = ();
    type Experts = X;

    fn experts(&self) -> Option<&ExpertCatalog<X>> {
        Some(&self.catalog)
    }

    /// Layer 0, with its weights as they are stored; [`layers`] plans others.
    fn plan(&(): &(), shape: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        Ok(layers(shape, &[(0, RecordArithmetic::default())]))
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Moe { .. })
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        let Block::Moe {
            layer, arithmetic, ..
        } = &stage.block
        else {
            unreachable!("owns only Moe");
        };
        let route = cx.values.route(stage.inputs[1])?;
        let experts = request(&self.experts, *layer, &Picks::all(route), Priority::Demand)?;
        let x = cx.values.buffer(stage.inputs[0])?;
        let mut out = Buffer::from_bytes(vec![0; x.byte_len()]);
        let records = self.catalog.layer(*layer)?;
        let params = records.params();
        X::By::block(
            &Backend, cx.batch, params, records, arithmetic, x, route, experts, &mut out,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Values as bytes.
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The bits of `f32` values.
fn bits(bytes: &[u8]) -> Vec<u32> {
    let (values, _) = bytes.as_chunks();
    values.iter().map(|&v| u32::from_le_bytes(v)).collect()
}

/// Runs `plan`, lowered with `lowerers`, on `rows` routed layer by layer as `routes` say; returns `y`'s bytes. Each split layer
/// after the first begins a segment that waits for the one before: an exchange sends its rows when it is encoded.
fn run_on(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    rows: &[u8],
    routes: &[Routing],
) -> Result<Vec<u8>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [x, inputs @ ..] = plan.inputs() else {
        unreachable!("rows, then routes");
    };
    values.bind(*x, Bound::Buffer(Buffer::from_bytes(rows.to_vec())))?;
    for (&input, route) in inputs.iter().zip(routes) {
        values.bind(input, Bound::Route(route.clone()))?;
    }
    let later = plan.stages().iter().enumerate().skip(1);
    let cuts: Vec<Cut> = later
        .filter(|(_, stage)| matches!(stage.block, Block::Dispatch { .. }))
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

/// The same on rows `x` through one layer; returns `y`'s bits.
fn run(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    x: &[f32],
    route: &Routing,
) -> Vec<u32> {
    bits(&run_on(plan, lowerers, &bytes(x), slice::from_ref(route)).unwrap())
}

/// A layer of a step: how its experts' products are calculated, and its route.
type Layer = (RecordArithmetic, Routing);

/// One plan of the layers of `step`, and their routes.
fn planned(step: &[Layer]) -> (StepPlan<Backend>, Vec<Routing>) {
    let layers = (0..).zip(step);
    let (choices, routes): (Vec<_>, Vec<_>) = layers
        .map(|(layer, (choice, route))| ((layer, choice.clone()), route.clone()))
        .unzip();
    (self::layers(DECODE, &choices), routes)
}

/// What one rank makes of `rows` through the layers of `step`, and what the real pass makes of them over `ranks` ranks in one
/// step, telling `guesses`, after `change` to the plan it rewrote; then how many requests each serving rank answered. Rank 0
/// routes, expert `e` is rank `e % ranks`'s, and each rank holds only its own: a layer left whole there can't run.
fn on_ranks<X: Experts>(
    (ranks, guesses): (u16, impl Guesses),
    (catalog, tensors): (&Arc<ExpertCatalog<X>>, &Tensors),
    (rows, step): (&[u8], &[Layer]),
    change: impl Fn(&mut StepPlan<Backend>),
) -> ([Result<Vec<u8>>; 2], Vec<usize>)
where
    X::By: RunsExperts<Backend, X>,
{
    let (mut plan, routes) = planned(step);
    let whole = Model {
        catalog: Arc::clone(catalog),
        experts: stored(catalog, tensors.clone()),
    };
    let single = run_on(&plan, &(Arch(&whole),), rows, &routes);
    let of = |rank: u16| stored(catalog, tensors.of(|expert| expert % ranks == rank));
    let (links, servers): (BTreeMap<_, _>, Vec<_>) = (1..ranks)
        .map(|rank| {
            let (requester, link) = inproc::link();
            let (catalog, store) = (Arc::clone(catalog), of(rank));
            let server = thread::spawn(move || {
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store).unwrap()
            });
            ((rank, requester), server)
        })
        .unzip();
    let counts: Vec<_> = (catalog.layers())
        .map(|(layer, experts)| (layer, experts.count()))
        .collect();
    let placement = Placement::by_rule(0, counts, |key| key.expert % ranks);
    let model = Model {
        catalog: Arc::clone(catalog),
        experts: of(0),
    };
    let pass = ExpertParallel::<Backend, X, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        Arc::new(Linked::new(links)),
        of(0),
    )
    .guessing(guesses);
    // In a tuple, as an engine's passes are.
    let passes = ((), pass);
    passes.run(&mut plan).unwrap();
    change(&mut plan);
    let lowerers = pass::lowerer::<Backend, Model<X>, _>(&passes, &model);
    let split = run_on(&plan, &(Arch(&model), lowerers), rows, &routes);
    drop(passes);
    let answered = servers.into_iter().map(|server| server.join().unwrap());
    ([single, split], answered.collect())
}

/// How many requests each serving rank gets of `step` over `ranks` ranks: one for each layer with a pick of its own.
fn requests(ranks: u16, step: &[Layer]) -> Vec<usize> {
    let asked = |rank: u16| {
        let picked = |(_, route): &&Layer| {
            let mut ids = route.rows.iter().flat_map(|row| &row.ids);
            ids.any(|expert| expert % ranks == rank)
        };
        step.iter().filter(picked).count()
    };
    (1..ranks).map(asked).collect()
}

/// As [`on_ranks`], of a step that both run: what each made, every serving rank having answered what the step asks of it.
fn ran_on_ranks<X: Experts>(
    ranks: u16,
    experts: (&Arc<ExpertCatalog<X>>, &Tensors),
    (rows, step): (&[u8], &[Layer]),
    change: impl Fn(&mut StepPlan<Backend>),
) -> [Vec<u8>; 2]
where
    X::By: RunsExperts<Backend, X>,
{
    let (made, answered) = on_ranks((ranks, ()), experts, (rows, step), change);
    assert_eq!(answered, requests(ranks, step), "{ranks} ranks");
    made.map(Result::unwrap)
}

/// What one rank makes of a step, and what the real pass makes of it with the odd experts on a serving rank.
fn on_one_and_two(params: SwigluParams, x: &[f32], route: &Routing) -> [Vec<u32>; 2] {
    let (catalog, rows) = (catalog(params), bytes(x));
    let step = [(RecordArithmetic::default(), route.clone())];
    let made = ran_on_ranks(2, (&catalog, &Tensors::new()), (&rows, &step), |_| ());
    made.map(|made| bits(&made))
}

#[test]
fn a_model_is_exact_where_the_way_its_experts_run_is() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let catalog = catalog(PARAMS);
    exact(&Model {
        experts: stored(&catalog, Tensors::new()),
        catalog,
    });
}

#[test]
fn the_pass_over_ranks_gives_one_ranks_rows_of_experts_that_weigh_their_picks() {
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![2, 1, 0],
                weights: vec![0.75, 0.25, -0.5],
            },
            RouteRow {
                ids: vec![1, 3, 2],
                weights: vec![1.5, -0.5, 0.125],
            },
        ],
        order: CombineOrder::ExpertId,
    };
    let x = [1.0, -2.0, 0.5, 3.0, 0.25, 1.0, -1.5, 2.0];
    let [single, split] = on_one_and_two(PARAMS, &x, &route);
    assert_eq!(single, split);
    // Weights on the outputs give other rows.
    let plain = SwigluParams {
        arithmetic: SwigluArithmetic::DEFAULT,
        ..PARAMS
    };
    assert_ne!(on_one_and_two(plain, &x, &route)[0], single);
}

/// A reply that isn't as long as its request asked fails the step, and isn't among the answers; what the step picked is counted.
#[test]
fn a_short_reply_is_no_answer() {
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![0, 1],
            weights: vec![0.75, 0.25],
        }],
        order: CombineOrder::ExpertId,
    };
    let catalog = catalog(PARAMS);
    let (mut plan, routes) = planned(&[(RecordArithmetic::default(), route)]);
    let model = Model {
        catalog: Arc::clone(&catalog),
        experts: stored(&catalog, Tensors::new()),
    };

    let (requester, link) = inproc::link();
    let server = thread::spawn(move || {
        let request = link.next(None).unwrap().unwrap();
        link.reply(request, &[0]).unwrap();
        assert!(link.next(None).unwrap().is_none());
    });
    let pass = ExpertParallel::<Backend, Plain, _, _>::new(
        Arc::new(Backend::new()),
        Placement::by_rule(0, [(0, catalog.layer(0).unwrap().count())], |key| {
            key.expert % 2
        }),
        Arc::new(Linked::new(BTreeMap::from([(1, requester)]))),
        stored(&catalog, Tensors::new()),
    );
    pass.run(&mut plan).unwrap();

    let lowerer = pass::lowerer::<Backend, Model<Plain>, _>(&pass, &model);
    let made = run_on(
        &plan,
        &(Arch(&model), lowerer),
        &bytes(&[1.0, -2.0, 0.5, 3.0]),
        &routes,
    );
    // The failure names the rank, and what it sent.
    let failed = made.unwrap_err();
    assert!(failed.to_string().contains("rank 1"), "{failed}");
    assert_matches!(cause(&failed), ExchangeError::Reply { got: 1, .. });
    let marks = pass.marks();
    assert!(marks.answers().kept.is_empty());
    assert_eq!(marks.picks(), [(0, 0, 1), (0, 1, 1)]);

    drop(pass);
    server.join().unwrap();
}

/// A guesser that is on and guesses nothing: the pass splits every layer for it, a peer or not.
struct On;

impl Guesses for On {
    fn observing(&self) -> Observing {
        Observing::NOTHING
    }
}

#[test]
fn rows_beyond_the_routes_are_refused_as_the_block_refuses_them() {
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![2, 1],
                weights: vec![0.75, 0.25],
            },
            RouteRow {
                ids: vec![1, 3],
                weights: vec![1.5, -0.5],
            },
        ],
        order: CombineOrder::ExpertId,
    };
    // Three rows for a route of two.
    let rows = bytes(&[0.5; 3 * 4]);
    let (catalog, step) = (catalog(PARAMS), [(RecordArithmetic::default(), route)]);
    let split = |plan: &mut StepPlan<Backend>| {
        let stages = plan.stages().iter();
        assert!(
            stages
                .clone()
                .any(|s| matches!(s.block, Block::Dispatch { .. }))
        );
        assert!(!stages.clone().any(|s| matches!(s.block, Block::Moe { .. })));
    };
    let refused = |made: Result<Vec<u8>>| made.expect_err("rows beyond the route's").to_string();
    let experts = (&catalog, &Tensors::new());
    let ([block, local], _) = on_ranks((1, On), experts, (&rows, &step), split);
    let ([_, peer], answered) = on_ranks((2, ()), experts, (&rows, &step), split);
    let refusal = refused(block);
    assert_eq!(refused(local), refusal, "every expert local");
    assert_eq!(refused(peer), refusal, "over two ranks");
    // Refused before the peer was asked.
    assert_eq!(answered, [0]);
}

/// Experts of `bf16` weights, 128 wide, with rare exponents that escape, each stored escaped or not as `escaped` says: the tensors of
/// those `held` names, and the others described by their tensors' descriptors alone, as a rank describes a peer's.
fn wide(escaped: impl Fn(u16) -> bool, held: impl Fn(u16) -> bool) -> (Tensors, Described) {
    let (mut tensors, mut described) = (HashMap::new(), Vec::new());
    for e in 0..4_u16 {
        for (part, shape) in [
            ("gate", [128, 128]),
            ("up", [128, 128]),
            ("down", [128, 128]),
        ] {
            let name = format!("0.{e}.{part}");
            let seed = usize::from(e) * 7 + part.len();
            let values: Vec<u8> = (0..128 * 128)
                .flat_map(|i| {
                    let v =
                        f32::from(u16::try_from((i * 13 + seed * 31) % 89).unwrap()) / 89.0 - 0.5;
                    u16::try_from((if i % (17 + seed) == 3 { v * 1e-7 } else { v }).to_bits() >> 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            let plain = DenseLayout::Plain(DType::BF16);
            let (layout, parts) = if escaped(e) {
                let view = TensorView::new(TensorDesc::new(DType::BF16, shape), &values).unwrap();
                quant::escape(&plain, shape, &[view]).unwrap().unwrap()
            } else {
                (plain, vec![values])
            };
            for (n, desc, bytes) in quant::named::<Dense>(&name, &layout, shape, parts).unwrap() {
                if held(e) {
                    tensors.insert(n, (desc, bytes));
                } else {
                    described.push((n, desc));
                }
            }
        }
    }
    (Tensors(tensors), Described::new(described))
}

/// Every expert of `wide`, plain or escaped.
fn all_wide(escaped: bool) -> Tensors {
    wide(|_| escaped, |_| true).0
}

const WIDE: SwigluParams = SwigluParams {
    dtype: DType::F32,
    hidden: 128,
    intermediate: 128,
    clamp: None,
    stacked: false,
    arithmetic: SwigluArithmetic::DEFAULT,
};

/// The catalog of `source`'s four experts.
fn wide_catalog(source: &impl TensorSource) -> Arc<ExpertCatalog<Plain>> {
    let names: Vec<Vec<String>> = (0..4)
        .map(|e| ["gate", "up", "down"].map(|p| format!("0.{e}.{p}")).into())
        .collect();
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, source, 0, WIDE, &names).unwrap();
    Arc::new(catalog)
}

/// Ranks that hold their experts plain or escaped, each as it chooses, give one plain rank's rows: on 2 and 3 ranks, with uneven
/// budgets, the routing rank holding the even experts and cataloging the others from a peer's descriptions alone.
#[test]
fn ranks_of_plain_and_escaped_experts_give_one_plain_ranks_rows() {
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![2, 1, 0],
                weights: vec![0.75, 0.25, -0.5],
            },
            RouteRow {
                ids: vec![1, 3, 2],
                weights: vec![1.5, -0.5, 0.125],
            },
        ],
        order: CombineOrder::ExpertId,
    };
    let x: Vec<f32> = (0..2 * 128)
        .map(|i| f32::from(u16::try_from(i % 23).unwrap()) / 23.0 - 0.5)
        .collect();
    let shape = StepShape::Decode { sequences: 2 };
    let rows = |catalog: Arc<ExpertCatalog<Plain>>, tensors: Tensors, slots: u32| {
        OnDemand::new(
            Arc::new(Backend::new()),
            slots,
            SourceReader::new(catalog, tensors),
        )
        .unwrap()
    };
    // One rank, every expert plain.
    let whole = wide_catalog(&all_wide(false));
    let model = Model {
        catalog: Arc::clone(&whole),
        experts: rows(Arc::clone(&whole), all_wide(false), 4),
    };
    let plan = Model::<Plain>::plan(&(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    let want = run(&plan, &(Arch(&model),), &x, &route);
    // The routing rank's escaping, then each peer's, by rank; each peer's budget.
    for (ours, peers, slots) in [
        (false, vec![true], vec![2]),
        (true, vec![false], vec![3]),
        (true, vec![true, false], vec![1, 3]),
        (false, vec![true, true], vec![2, 1]),
    ] {
        let ranks = u16::try_from(peers.len() + 1).unwrap();
        let (links, servers) = serving(&peers, &slots);
        // Odd experts are the peers'; the routing rank describes each as its owner stores it.
        let owner = move |e: u16| {
            if e.is_multiple_of(2) {
                0
            } else {
                1 + e / 2 % (ranks - 1)
            }
        };
        let escaping = |e: u16| match owner(e) {
            0 => ours,
            rank => peers[usize::from(rank) - 1],
        };
        let (own, described) = wide(escaping, |e| owner(e) == 0);
        let catalog = wide_catalog(&Layered(&own, &described));
        // Every expert is laid out as its owner holds it, escapes and all.
        for expert in 0..4 {
            let key = ExpertKey { layer: 0, expert };
            let layouts = |catalog: &ExpertCatalog<Plain>| {
                let layout = catalog.layout(key).unwrap();
                layout
                    .matrices()
                    .iter()
                    .map(|m| m.layout)
                    .collect::<Vec<_>>()
            };
            let got = layouts(&catalog);
            assert_eq!(got, layouts(&wide_catalog(&all_wide(escaping(expert)))));
            let escaped =
                |l: &DenseLayout| matches!(l, DenseLayout::Escaped { escapes } if *escapes > 0);
            assert!(
                got.iter().all(|l| escaped(l) == escaping(expert)),
                "{expert}: {got:?}"
            );
        }
        let placement = Placement::by_rule(0, [(0, 4)], move |key| owner(key.expert));
        let store = || {
            OnDemand::new(
                Arc::new(Backend::new()),
                4,
                SourceReader::new(Arc::clone(&catalog), own.clone()),
            )
        };
        let model = Model {
            catalog: Arc::clone(&catalog),
            experts: store().unwrap(),
        };
        let mut plan =
            Model::<Plain>::plan(&(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
        let pass = ExpertParallel::<Backend, Plain, _, _>::new(
            Arc::new(Backend::new()),
            placement,
            Arc::new(Linked::new(links)),
            store().unwrap(),
        );
        pass.run(&mut plan).unwrap();
        let lowerer = pass::lowerer::<Backend, Model, _>(&pass, &model);
        let got = run(&plan, &(Arch(&model), lowerer), &x, &route);
        drop(pass);
        let answered: Vec<usize> = servers.into_iter().map(|s| s.join().unwrap()).collect();
        assert_eq!(got, want, "ours escaped {ours}, peers {peers:?}");
        assert!(answered.iter().all(|&n| n > 0), "{answered:?}");
    }
}

/// Ranks `1..` serving every expert, each escaped or not as `escaped` says, with `slots` slots: their links and threads.
fn serving(
    escaped: &[bool],
    slots: &[u32],
) -> (BTreeMap<u16, Requester>, Vec<thread::JoinHandle<usize>>) {
    (1..)
        .zip(escaped.iter().zip(slots))
        .map(|(rank, (&escaped, &slots))| {
            let (requester, link) = inproc::link();
            let server = thread::spawn(move || {
                let tensors = all_wide(escaped);
                let catalog = wide_catalog(&tensors);
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                let reader = SourceReader::new(Arc::clone(&catalog), tensors);
                let store = OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap();
                rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store).unwrap()
            });
            ((rank, requester), server)
        })
        .unzip()
}

/// Each row's picks in the first layer, and in the second.
const PICKS: [[[u16; 4]; 2]; 2] = [[[6, 1, 3, 4], [3, 0, 7, 6]], [[2, 5, 4, 0], [1, 2, 6, 5]]];

/// Their weights.
const WEIGHTS: [f32; 4] = [0.4, 0.3, 0.2, 0.1];

/// What layer `layer` chooses for a step of `picks` picks. Layer 1 rounds its weights from 8 picks on, which a whole step of two
/// rows has, but no rank's part of it.
fn arithmetic(layer: u16, picks: usize) -> RecordArithmetic {
    if layer == 1 && picks >= 8 {
        RecordArithmetic::from([WeightArithmetic::Rounded; 3])
    } else {
        RecordArithmetic::default()
    }
}

/// Two layers of a step of two rows of four picks: each one's choice, made for the whole step, and its route of [`PICKS`].
fn two_layers() -> [Layer; 2] {
    let row = |ids: [u16; 4]| RouteRow {
        ids: ids.into(),
        weights: WEIGHTS.into(),
    };
    [0, 1].map(|layer: u16| {
        let route = Routing {
            rows: PICKS[usize::from(layer)].map(row).into(),
            order: CombineOrder::ExpertId,
        };
        (arithmetic(layer, 2 * 4), route)
    })
}

mod unquantized {
    //! Two layers of eight unquantized experts each: what the pass makes of their plan, and of a step through them over ranks.

    use half::f16;
    use rheon_core::{Activations, QuantFormat, Records};
    use rheon_layers::moe::{Binary, ByParts, ExpertSteps, Formula, Steps, Unary, Values};

    use super::*;

    const HIDDEN: usize = 4;
    const INTER: usize = 2;

    /// Parameters of each layer, of `arithmetic`. The clamp is low enough that it changes the result.
    fn params(arithmetic: SwigluArithmetic) -> [SwigluParams; 2] {
        [Some(0.5), None].map(|clamp| SwigluParams {
            dtype: DType::F32,
            hidden: HIDDEN,
            intermediate: INTER,
            clamp,
            stacked: false,
            arithmetic,
        })
    }

    /// An expert's gate, up and down, one after the other.
    fn weights(layer: u16, expert: u16) -> Vec<f32> {
        (0..3 * INTER * HIDDEN)
            .map(|i| {
                let v =
                    u16::try_from((usize::from(layer) * 5 + usize::from(expert) * 31 + i * 7) % 13)
                        .unwrap();
                f32::from(v) / 8.0 - 0.7
            })
            .collect()
    }

    /// Both layers' experts, each in the type that `dtype` gives for its layer and id.
    fn tensors(dtype: impl Fn(u16, u16) -> DType) -> Tensors {
        let mut tensors = HashMap::new();
        for (layer, expert) in (0..2).flat_map(|layer| (0..8).map(move |expert| (layer, expert))) {
            let values = weights(layer, expert);
            let [by_inputs, by_outputs] = [[INTER, HIDDEN], [HIDDEN, INTER]];
            let parts = [("gate", by_inputs), ("up", by_inputs), ("down", by_outputs)];
            for ((part, shape), values) in parts.into_iter().zip(values.chunks(INTER * HIDDEN)) {
                let dtype = dtype(layer, expert);
                let bytes = if dtype == DType::F16 {
                    let halves = values.iter().map(|&v| f16::from_f32(v));
                    halves.flat_map(f16::to_le_bytes).collect()
                } else {
                    bytes(values)
                };
                let desc = TensorDesc::new(dtype, shape);
                tensors.insert(format!("{layer}.{expert}.{part}.weight"), (desc, bytes));
            }
        }
        Tensors(tensors)
    }

    /// Layer 1's experts in `f16`, so that the two layers have different layouts.
    fn by_layer() -> Tensors {
        tensors(|layer, _| [DType::F32, DType::F16][usize::from(layer)])
    }

    /// Every third expert in `f16`, so that each layer has two layouts, and on two ranks each rank has experts of both.
    fn by_expert() -> Tensors {
        tensors(|_, expert| [DType::F32, DType::F32, DType::F16][usize::from(expert % 3)])
    }

    /// Unquantized experts with a SwiGLU's matrices.
    trait OfSwigluShape: Experts<Kind: Expert<Params = SwigluParams>, Quant = Dense> {}

    impl<X: Experts<Kind: Expert<Params = SwigluParams>, Quant = Dense>> OfSwigluShape for X {}

    /// The catalog of `tensors`' two layers, their experts of `arithmetic`.
    fn catalog<X: OfSwigluShape>(
        tensors: &Tensors,
        arithmetic: SwigluArithmetic,
    ) -> Arc<ExpertCatalog<X>> {
        let mut catalog = ExpertCatalog::default();
        for (layer, params) in (0..).zip(params(arithmetic)) {
            let names: Vec<Vec<String>> = (0..8)
                .map(|e| {
                    ["gate", "up", "down"]
                        .map(|p| format!("{layer}.{e}.{p}"))
                        .into()
                })
                .collect();
            catalog.add(&Dense, tensors, layer, params, &names).unwrap();
        }
        Arc::new(catalog)
    }

    /// One row per sequence.
    const ROWS: [f32; 2 * HIDDEN] = [0.5, -1.0, 0.25, 2.0, -0.75, 1.5, 3.0, -2.0];

    /// The pass over `ranks` ranks of the two layers, expert `e` on rank `e % ranks`, for what it makes of a plan: nobody serves
    /// its links, and it has no store.
    fn rewriting(ranks: u16) -> ExpertParallel<Backend, Plain, Linked<Backend, Requester>, ()> {
        let placement = Placement::by_rule(0, [(0, 8), (1, 8)], |key| key.expert % ranks);
        let links = (1..ranks).map(|rank| (rank, inproc::link().0));
        ExpertParallel::new(
            Arc::new(Backend::new()),
            placement,
            Arc::new(Linked::new(links.collect())),
            (),
        )
    }

    /// The part of a split layer that `block` is, by its name, and the layer.
    fn part(block: &Block) -> Option<(&'static str, u16)> {
        match block {
            Block::Dispatch { layer, .. }
            | Block::MoeLocal { layer, .. }
            | Block::Exchange { layer, .. }
            | Block::Combine { layer, .. } => Some((block.name(), *layer)),
            _ => None,
        }
    }

    #[test]
    fn a_split_layers_exchanges_run_beside_its_own_experts_and_its_sum_waits_for_all() {
        for ranks in [2, 3] {
            let (mut plan, _) = planned(&two_layers());
            rewriting(ranks).run(&mut plan).unwrap();
            plan.validate().unwrap();
            let stages = plan.stages();
            assert!(stages.iter().all(|s| !matches!(s.block, Block::Moe { .. })));
            for layer in 0..2 {
                let places = |name| -> Vec<usize> {
                    let places = 0..stages.len();
                    places
                        .filter(|&at| part(&stages[at].block) == Some((name, layer)))
                        .collect()
                };
                let [local, combine] = ["moe-local", "combine"].map(|name| {
                    let places = places(name);
                    assert_eq!(places.len(), 1, "{name} of layer {layer}, {ranks} ranks");
                    places[0]
                });
                let exchanges = places("exchange");
                assert_eq!(exchanges.len(), usize::from(ranks) - 1);
                for &exchange in &exchanges {
                    let case = format!("layer {layer}, {ranks} ranks, stage {exchange}");
                    assert!(!plan.depends_on(local, exchange), "{case}");
                    assert!(!plan.depends_on(exchange, local), "{case}");
                    let others = exchanges.iter().filter(|&&other| other != exchange);
                    let waits = others.filter(|&&other| plan.depends_on(exchange, other));
                    assert_eq!(waits.count(), 0, "{case}");
                    assert!(plan.depends_on(combine, exchange), "{case}");
                    // On the link's lane.
                    assert_eq!(stages[exchange].lane, Lane::Nic, "{case}");
                }
                assert!(plan.depends_on(combine, local), "{layer}, {ranks} ranks");
            }
        }
    }

    /// One rank's model of all the experts of `tensors`.
    fn whole<X: OfSwigluShape>(tensors: Tensors, arithmetic: SwigluArithmetic) -> Model<X> {
        let catalog = catalog::<X>(&tensors, arithmetic);
        Model {
            experts: stored(&catalog, tensors),
            catalog,
        }
    }

    #[test]
    fn rows_fewer_than_the_routes_are_refused_on_one_rank_and_over_ranks() {
        let tensors = by_layer();
        let catalog = catalog::<Plain>(&tensors, SwigluArithmetic::DEFAULT);
        let step = (&bytes(&ROWS[..HIDDEN])[..], &two_layers()[..]);
        let ([single, split], _) = on_ranks((2, ()), (&catalog, &tensors), step, |_| ());
        assert_matches!(single, Err(Error::Mismatch(_)));
        assert_matches!(split, Err(Error::Mismatch(_)));
    }

    #[test]
    fn rows_beyond_the_routes_are_refused_on_one_rank() {
        let model = whole::<Plain>(by_layer(), SwigluArithmetic::DEFAULT);
        let (plan, routes) = planned(&two_layers());
        let rows = bytes(&[ROWS, ROWS].concat());
        let made = run_on(&plan, &(Arch(&model),), &rows, &routes);
        assert_matches!(made, Err(Error::Mismatch(_)));
    }

    #[test]
    fn a_rewritten_plan_is_refused_without_the_passs_lowerer() {
        let model = whole::<Plain>(by_layer(), SwigluArithmetic::DEFAULT);
        let (mut plan, routes) = planned(&two_layers());
        let rows = bytes(&ROWS);
        run_on(&plan, &(Arch(&model),), &rows, &routes).unwrap();
        rewriting(2).run(&mut plan).unwrap();
        assert_matches!(
            run_on(&plan, &(Arch(&model),), &rows, &routes),
            Err(Error::Capability(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(LowerError::Unowned { block: "dispatch" }))
        );
    }

    /// Layer 1's experts are of another type than layer 0's.
    #[test]
    fn layers_stored_differently_give_over_ranks_what_one_rank_does() {
        let tensors = by_layer();
        let catalog = catalog::<Plain>(&tensors, SwigluArithmetic::DEFAULT);
        // On three ranks, the last has no pick in the first layer.
        let asked = [2, 3].map(|ranks| requests(ranks, &two_layers()));
        assert_eq!(asked, [vec![2], vec![2, 1]]);
        for ranks in [2, 3] {
            let step = (&bytes(&ROWS)[..], &two_layers()[..]);
            let [single, split] = ran_on_ranks(ranks, (&catalog, &tensors), step, |_| ());
            let mut values = bits(&single).into_iter().map(f32::from_bits);
            assert!(values.any(|v| v != 0.0));
            assert_eq!(single, split, "{ranks} ranks");
        }
    }

    /// What one rank and `ranks` ranks make of the same rows, with experts `X` of `arithmetic`, each layer's stored in two ways.
    fn on_one_and_many<X: OfSwigluShape>(ranks: u16, arithmetic: SwigluArithmetic) -> [Vec<u32>; 2]
    where
        X::By: RunsExperts<Backend, X>,
    {
        let tensors = by_expert();
        let catalog = catalog::<X>(&tensors, arithmetic);
        let step = (&bytes(&ROWS)[..], &two_layers()[..]);
        let made = ran_on_ranks(ranks, (&catalog, &tensors), step, |_| ());
        made.map(|made| bits(&made))
    }

    /// The same experts, run in steps instead of by the backend's kernels.
    type Stepped = Set<Swiglu, Dense, ByParts>;

    /// Experts that weigh their picks' activations, and round them once.
    const WEIGHING: SwigluArithmetic = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Activation,
    };

    #[test]
    fn experts_stored_in_two_ways_give_over_ranks_what_one_rank_does_by_kernels_and_by_steps() {
        let layouts = |layer| {
            let catalog = catalog::<Plain>(&by_expert(), SwigluArithmetic::DEFAULT);
            catalog.layer(layer).unwrap().layouts().len()
        };
        assert_eq!([0, 1].map(layouts), [2, 2]);
        for ranks in [2, 3] {
            let kernels = on_one_and_many::<Plain>(ranks, SwigluArithmetic::DEFAULT);
            assert_eq!(kernels[0], kernels[1], "{ranks} ranks");
            let steps = on_one_and_many::<Stepped>(ranks, SwigluArithmetic::DEFAULT);
            assert_eq!(steps, kernels, "{ranks} ranks");
        }
    }

    /// Experts that weigh their picks' activations, of unequal weights: each owning peer weighs a pick as the routing rank does.
    #[test]
    fn experts_stored_in_two_ways_weigh_each_pick_over_ranks_as_one_rank_does() {
        let plain = on_one_and_many::<Plain>(2, SwigluArithmetic::DEFAULT);
        for ranks in [2, 3] {
            let [single, split] = on_one_and_many::<Plain>(ranks, WEIGHING);
            assert_eq!(single, split, "{ranks} ranks");
            assert_ne!(single, plain[0]);
        }
    }

    /// Steps round each to `T` and have no weight of a pick: they refuse such experts, however they are stored.
    #[test]
    fn steps_refuse_experts_stored_in_two_ways_that_weigh_their_picks() {
        let model = whole::<Stepped>(by_expert(), WEIGHING);
        let (plan, routes) = planned(&two_layers());
        let made = run_on(&plan, &(Arch(&model),), &bytes(&ROWS), &routes);
        assert_matches!(made, Err(Error::Capability(_)));
    }

    /// An expert that no crate of rheon has: `down · (relu(gate · x) + up · x)`.
    struct Foreign;

    impl Expert for Foreign {
        type Params = SwigluParams;

        fn shapes(params: &SwigluParams) -> Vec<[usize; 2]> {
            Swiglu::shapes(params)
        }

        fn activations(params: &SwigluParams) -> Activations {
            Swiglu::activations(params)
        }
    }

    impl Formula for Foreign {
        fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
            steps: &mut Steps<'_, B, Q, R>,
            _: &SwigluParams,
            x: &Values<B>,
        ) -> Result<Values<B>> {
            let (gate, up) = (steps.product(0, x)?, steps.product(1, x)?);
            let gate = steps.unary(Unary::Relu, &gate)?;
            let sum = steps.binary(Binary::Add, &gate, &up)?;
            steps.product(2, &sum)
        }
    }

    /// Each rank's store has only its own experts, so each runs the foreign kind on them.
    #[test]
    fn a_foreign_kind_is_itself_on_every_rank() {
        type Mine = Set<Foreign, Dense, ByParts>;
        let single = on_one_and_many::<Mine>(2, SwigluArithmetic::DEFAULT)[0].clone();
        for ranks in [2, 3] {
            let made = on_one_and_many::<Mine>(ranks, SwigluArithmetic::DEFAULT);
            assert_eq!(made, [single.clone(), single.clone()], "{ranks} ranks");
        }
        // As its definition says.
        let product = |m: &[f32], x: &[f32]| -> Vec<f32> {
            let rows = m.chunks(x.len());
            rows.map(|m| m.iter().zip(x).map(|(m, x)| m * x).sum())
                .collect()
        };
        let mut x = ROWS.to_vec();
        for (layer, picks) in (0..).zip(PICKS) {
            let rows = x.chunks(HIDDEN).zip(picks);
            x = rows
                .flat_map(|(x, ids)| {
                    let mut sum = vec![0.0_f32; HIDDEN];
                    for (expert, weight) in ids.into_iter().zip(WEIGHTS) {
                        let values = weights(layer, expert);
                        let half = |v: f32| match expert % 3 {
                            2 => f16::from_f32(v).to_f32(),
                            _ => v,
                        };
                        let values: Vec<f32> = values.into_iter().map(half).collect();
                        let [gate, up, down] =
                            [0, 1, 2].map(|i| &values[i * INTER * HIDDEN..][..INTER * HIDDEN]);
                        let (gate, up) = (product(gate, x), product(up, x));
                        let act = gate.iter().zip(&up).map(|(g, u)| g.max(0.0) + u);
                        let made = product(down, &act.collect::<Vec<_>>());
                        sum.iter_mut().zip(made).for_each(|(s, m)| *s += weight * m);
                    }
                    sum
                })
                .collect();
        }
        for (got, want) in single.into_iter().map(f32::from_bits).zip(&x) {
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
    }
}

mod quantized {
    //! Two layers of eight 4-bit experts each. Layer 1 rounds its weights, as the choice was made for the whole step.

    use half::bf16;
    use rheon_quant_mlx::{Affine, AffineParams, AffineWeight};

    use super::*;

    /// Quantized experts, run by the backend's kernels.
    type Packed = Set<Swiglu, Affine, Own>;

    /// Width of a row, and between an expert's projections.
    const WIDTH: usize = 32;

    fn params() -> [SwigluParams; 2] {
        [Some(0.5), None].map(|clamp| SwigluParams {
            dtype: DType::BF16,
            hidden: WIDTH,
            intermediate: WIDTH,
            clamp,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        })
    }

    fn name(layer: u16, expert: u16, part: &str) -> String {
        format!("{layer}.{expert}.{part}")
    }

    /// The experts of both layers. If `copied`, those of layer 1 are unquantized copies of their rounded weights.
    fn tensors(copied: bool) -> (Affine, Tensors) {
        let mut tensors = HashMap::new();
        let mut format = Affine {
            default: Some(AffineParams::new(4, WIDTH).unwrap()),
            overrides: BTreeMap::new(),
        };
        for (layer, expert) in (0..2).flat_map(|layer| (0..8).map(move |expert| (layer, expert))) {
            for (at, part) in (0..).zip(["gate", "up", "down"]) {
                let name = name(layer, expert, part);
                let seed = u32::from(layer * 100 + expert * 10) + at;
                let words: Vec<u8> = (0..u32::try_from(WIDTH * WIDTH / 8).unwrap())
                    .flat_map(|i| (i.wrapping_mul(0x9E37_79B9) ^ (seed * 7919)).to_le_bytes())
                    .collect();
                let scale = |i: usize| {
                    let v = u16::try_from((i * 37 + seed as usize * 13) % 97).unwrap();
                    f32::from(v) / 4000.0 + 0.008
                };
                let part = |factor: f32| -> Vec<u8> {
                    let values = (0..WIDTH).map(|i| bf16::from_f32(scale(i) * factor));
                    values.flat_map(bf16::to_le_bytes).collect()
                };
                let group = TensorDesc::new(DType::BF16, [WIDTH, 1]);
                let parts = [
                    (TensorDesc::new(DType::U32, [WIDTH, WIDTH / 8]), words),
                    (group.clone(), part(1.0)),
                    (group, part(-7.4)),
                ];
                if layer == 1 && copied {
                    let [weight, scales, biases] = parts
                        .each_ref()
                        .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap());
                    let params = AffineParams::new(4, WIDTH).unwrap();
                    let matrix = AffineWeight::new(&weight, &scales, &biases, params).unwrap();
                    let values = (0..WIDTH).flat_map(|row| matrix.embedding(row));
                    let bytes = values
                        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
                        .collect();
                    let desc = TensorDesc::new(DType::BF16, [WIDTH, WIDTH]);
                    tensors.insert(format!("{name}.weight"), (desc, bytes));
                    format.overrides.insert(name, None);
                } else {
                    let names = ["weight", "scales", "biases"].map(|p| format!("{name}.{p}"));
                    tensors.extend(names.into_iter().zip(parts));
                }
            }
        }
        (format, Tensors(tensors))
    }

    /// The catalog of the two layers, and their tensors.
    fn catalog(copied: bool) -> (Arc<ExpertCatalog<Packed>>, Tensors) {
        let (format, tensors) = tensors(copied);
        let mut catalog = ExpertCatalog::default();
        for (layer, params) in (0..).zip(params()) {
            let names: Vec<Vec<String>> = (0..8)
                .map(|e| ["gate", "up", "down"].map(|p| name(layer, e, p)).into())
                .collect();
            catalog
                .add(&format, &tensors, layer, params, &names)
                .unwrap();
        }
        (Arc::new(catalog), tensors)
    }

    fn rows() -> Vec<u8> {
        let values = (0..2 * WIDTH).map(|i| {
            let v = u16::try_from((i * 29 + i * i * 3) % 89).unwrap();
            bf16::from_f32(f32::from(v) / 40.0 - 1.1)
        });
        values.flat_map(bf16::to_le_bytes).collect()
    }

    /// What one rank's plan gives, and the one rewritten for `ranks` ranks after `change`.
    fn on_one_and_many(
        ranks: u16,
        copied: bool,
        change: impl Fn(&mut StepPlan<Backend>),
    ) -> [Vec<u8>; 2] {
        let (catalog, tensors) = catalog(copied);
        let step = (&rows()[..], &two_layers()[..]);
        ran_on_ranks(ranks, (&catalog, &tensors), step, change)
    }

    #[test]
    fn every_rank_uses_the_choice_made_for_the_whole_step() {
        for ranks in [2, 3] {
            let [single, split] = on_one_and_many(ranks, false, |_| ());
            assert_eq!(single, split, "{ranks} ranks");
            // The choice is to round: with rounded copies of layer 1's weights, nothing changes.
            assert_eq!(
                on_one_and_many(ranks, true, |_| ()),
                [single.clone(), single.clone()],
                "{ranks} ranks"
            );
            // It reaches each rank: where one loses it, at its own experts or at its exchange, the result changes.
            for lost in 0..usize::from(ranks) {
                let [whole, changed] = on_one_and_many(ranks, false, |plan| {
                    let blocks = plan.stages_mut().iter_mut().map(|stage| &mut stage.block);
                    // The parts of the layer that rounds, a rank each.
                    let mut parts = blocks.filter_map(|block| match block {
                        Block::MoeLocal {
                            layer: 1,
                            arithmetic,
                            ..
                        }
                        | Block::Exchange {
                            layer: 1,
                            arithmetic,
                            ..
                        } => Some(arithmetic),
                        _ => None,
                    });
                    *parts.nth(lost).expect("a part of each rank") = RecordArithmetic::default();
                });
                assert_eq!(whole, single, "{ranks} ranks, part {lost}");
                assert_ne!(changed, single, "{ranks} ranks, part {lost}");
            }
        }
    }
}
