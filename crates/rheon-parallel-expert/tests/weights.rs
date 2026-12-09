//! Experts that weigh their own picks' activations, asked of an owning peer: each pick's weight goes with its request, so the peer's
//! outputs are those the routing rank's own experts would give.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
    thread,
};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture, Backend as _, CombineOrder, Completion as _, DType, Dense, DenseLayout,
    DeviceBuffer as _, ExpertCatalog, Picks, Priority, Queue as _, RecordArithmetic, RecordLayout,
    Result, RouteRow, Routing, Sequence, Set, Step, TensorDesc, TensorSource, TensorView,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
};
use rheon_experts::{MemoryReader, OnDemand, SourceReader};
use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding};
use rheon_layers_moe::{MoeExperts, Own, RunsExperts, Swiglu, pick_order, request, swiglu_shapes};
use rheon_parallel_expert::{ExpertParallel, Placement, pack, unpack};
use rheon_plan::Pass as _;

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
        swiglu_shapes(&PARAMS).map(|[rows, cols]| (rows, cols, DenseLayout(DType::F32))),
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

/// The four experts of [`store`], as named tensors of layer 0.
struct Tensors(HashMap<String, (TensorDesc, Vec<u8>)>);

impl Tensors {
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

fn experts_of(
    catalog: &Arc<ExpertCatalog<Plain>>,
) -> OnDemand<Backend, SourceReader<Plain, Tensors>> {
    let reader = SourceReader::new(Arc::clone(catalog), Tensors::new());
    OnDemand::new(Arc::new(Backend::new()), 4, reader).unwrap()
}

/// One block of layer 0's experts: x, route → y.
struct Model {
    catalog: Arc<ExpertCatalog<Plain>>,
    experts: OnDemand<Backend, SourceReader<Plain, Tensors>>,
}

impl Architecture<Backend> for Model {
    type Config = ();
    type State = ();
    type Experts = Plain;

    fn experts(&self) -> Option<&ExpertCatalog<Plain>> {
        Some(&self.catalog)
    }

    fn plan(&(): &(), shape: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        let mut plan = StepPlan::new(shape);
        let x = plan.input(ValueKind::Activation);
        let route = plan.input(ValueKind::Route);
        let y = plan.value(ValueKind::Activation);
        let block = Block::Moe {
            layer: 0,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        };
        plan.push(block, Lane::Gpu, [x, route], [y]);
        Ok(plan)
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
        <Own as RunsExperts<Backend, Plain>>::block(
            &Backend, cx.batch, params, records, arithmetic, x, route, experts, &mut out,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Runs `plan`, lowered with `lowerers`, on rows `x` routed as `route`; returns `y`'s bits.
fn run(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    x: &[f32],
    route: &Routing,
) -> Vec<u32> {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut values = Bindings::new(plan);
    let [rows, routed] = plan.inputs()[..] else {
        unreachable!("two inputs");
    };
    values
        .bind(rows, Bound::Buffer(Buffer::from_f32s(x)))
        .unwrap();
    values.bind(routed, Bound::Route(route.clone())).unwrap();
    let [mut a, mut b] = [(); 2].map(|()| Sequence::<(), Backend>::new(()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    step.stage(&mut b, 1).unwrap();
    step.encode(plan, lowerers, &mut values, &[&a, &b]).unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut a, &mut b], &[1, 1])
        .unwrap();
    let y = plan.stages().last().unwrap().outputs[0];
    values
        .buffer(y)
        .unwrap()
        .to_f32s()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// What one rank makes of a step, and what the real pass makes of it with the odd experts on a serving rank.
fn on_one_and_two(params: SwigluParams, x: &[f32], route: &Routing) -> [Vec<u32>; 2] {
    let catalog = catalog(params);
    let model = Model {
        catalog: Arc::clone(&catalog),
        experts: experts_of(&catalog),
    };
    let shape = StepShape::Decode { sequences: 2 };
    let mut plan = Model::plan(&(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    let single = run(&plan, &(Arch(&model),), x, route);
    let (requester, link) = rheon_transport_inproc::link();
    let serving = {
        let catalog = Arc::clone(&catalog);
        thread::spawn(move || {
            let backend = Backend::new();
            let queue = backend.new_queue().unwrap();
            rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &experts_of(&catalog))
                .unwrap()
        })
    };
    let placement = Placement::by_rule(0, [(0, 4)], |key| key.expert % 2);
    let pass = ExpertParallel::<Backend, Plain, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        BTreeMap::from([(1, requester)]),
        experts_of(&catalog),
    );
    pass.run(&mut plan).unwrap();
    let lowerer = rheon_plan::lowerer::<Backend, Model, _>(&pass, &model);
    let split = run(&plan, &(Arch(&model), lowerer), x, route);
    drop(pass);
    assert!(serving.join().unwrap() > 0);
    [single, split]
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
