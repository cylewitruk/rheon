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
    Described, DeviceBuffer as _, ExpertCatalog, ExpertKey, Layered, Picks, Priority, Queue as _,
    RecordArithmetic, RecordLayout, Result, RouteRow, Routing, Sequence, Set, Step, TensorDesc,
    TensorSource, TensorView,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
    quant,
};
use rheon_experts::{MemoryReader, OnDemand, SourceReader};
use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding};
use rheon_layers_moe::{MoeExperts, Own, RunsExperts, Swiglu, pick_order, request, swiglu_shapes};
use rheon_parallel_expert::{ExpertParallel, Placement, pack, unpack};
use rheon_plan::Pass as _;
use rheon_transport_inproc::Requester;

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

/// The four experts of [`store`], as named tensors of layer 0.
#[derive(Clone)]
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
    (Tensors(tensors), Described::new(described, Vec::new()))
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
    let plan = Model::plan(&(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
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
        let mut plan = Model::plan(&(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
        let pass = ExpertParallel::<Backend, Plain, _, _>::new(
            Arc::new(Backend::new()),
            placement,
            links,
            store().unwrap(),
        );
        pass.run(&mut plan).unwrap();
        let lowerer = rheon_plan::lowerer::<Backend, Model, _>(&pass, &model);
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
            let (requester, link) = rheon_transport_inproc::link();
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
