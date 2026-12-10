//! A shared expert beside routed experts that weigh their own picks: a term of their `f32` sum before it rounds, as DeepSeek-V4.1's
//! is. On one rank, and with the experts split over two ranks through the real pass.

use std::{assert_matches, collections::BTreeMap, sync::Arc, thread};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as _, CombineOrder, Completion as _, DType, Dense, DenseMatrix,
    Error, Picks, Priority, Queue as _, Result, Sequence, TensorDesc, TensorView,
    ir::{Block, PlanCtx, StepPlan},
    lower::{Arch, Lower},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, KeptOf, Layout, Loaded, Model, NoTokens, Part, Routed, Table,
    TableParams, TableWeights, Work,
};
use rheon_experts::Resident;
use rheon_layers_base::{Add as _, Linear};
use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding, SwigluWeights};
use rheon_layers_moe::{
    Best, MoeCombine as _, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
    PartedWeights, PickRows, RunsExperts, Softmax, Sum, pick_order, request,
};
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_parallel_expert::{ExpertParallel, Placement};
use rheon_plan::Pass as _;
use rheon_states::States;

use made::{Experts, How, Probe, Ran, experts, run, shape, store, typed, values};

mod made;

const T: DType = DType::BF16;
const HIDDEN: usize = 8;
const INNER: usize = 4;
const SHARED: usize = 6;
const COUNT: usize = 4;
const VOCAB: usize = 12;
const PROMPT: [u32; 6] = [3, 1, 4, 5, 9, 2];

/// Whether the model says its shared expert is in the experts' sum, whether the experts weigh their own picks, whether the layer
/// of experts is used twice, and whether its second use has no shared expert.
type Config = [bool; 4];

/// One layer: routed experts and a shared one beside them.
struct Summed;

impl Model for Summed {
    type Config = Config;
    type Quant = Dense;
    type Mixer = Probe;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout(&[.., twice, bare]: &Config) -> Result<Layout> {
        let uses =
            (0..=usize::from(twice)).map(|at| Work::Experts(0, (at == 0 || !bare).then_some(())));
        Ok(uses.collect())
    }

    fn shared_in_sum(&[in_sum, ..]: &Config, _: u16) -> bool {
        in_sum
    }
}

type Route = Parted<Softmax, Best, OfScores>;
type Toy = Decoder<Summed, Backend, Routed<Backend, Experts, Route, Resident<Backend>>>;
type Seq = Sequence<States<Backend, KeptOf<Summed, Backend>>, Backend>;

fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    let bytes = typed(T, &values(rows * cols, seed));
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// `SwiGLUs` that round once, and weigh their picks on the activation if `weigh`.
fn swiglu(intermediate: usize, weigh: bool) -> SwigluParams {
    SwigluParams {
        dtype: T,
        hidden: HIDDEN,
        intermediate,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic {
            rounding: SwigluRounding::Once,
            weight: if weigh {
                PickWeight::Activation
            } else {
                PickWeight::Output
            },
        },
    }
}

fn toy(config: Config) -> Result<Toy> {
    let catalog = experts(swiglu(INNER, config[1]), COUNT);
    let route = PartedParams {
        dtype: T,
        logits: T,
        hidden: HIDDEN,
        experts: COUNT,
        top: 2,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.5,
            to: Some(T),
        },
        order: CombineOrder::ExpertId,
    };
    let router = PartedWeights {
        matrix: Buffer::from_f32s(&values(COUNT * HIDDEN, 50)),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let made = Routed {
        store: store(&catalog, COUNT),
        catalog,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    };
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    let loaded = Loaded {
        states: Vec::new(),
        parts: (0..=usize::from(config[2]))
            .map(|at| {
                let shared = GatedWeights::Plain(SwigluWeights {
                    gate: matrix(SHARED, HIDDEN, 60 + 3 * at),
                    up: matrix(SHARED, HIDDEN, 61 + 3 * at),
                    down: matrix(HIDDEN, SHARED, 62 + 3 * at),
                });
                let shared = (at == 0 || !config[3]).then(|| (swiglu(SHARED, false), shared));
                Part {
                    work: Work::Experts(0, shared),
                    shortcut: Some(PlainWeights {
                        norm: Buffer::from_f32s(&[1.0; HIDDEN]),
                    }),
                }
            })
            .collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: Buffer::from_f32s(&[1.0; HIDDEN]),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: None,
    };
    Decoder::with_experts(Arc::new(Backend::new()), config, loaded, made)
}

fn plan(toy: &Toy) -> StepPlan<Backend> {
    let backend = Backend::new();
    let shape = shape(1, PROMPT.len(), false);
    Toy::plan(toy.config(), shape, &mut PlanCtx::new(&backend)).unwrap()
}

fn fresh(toy: &Toy) -> Seq {
    Sequence::new(toy.state().unwrap())
}

/// The prompt's step of `toy`, lowered by `lowerers`, every value kept.
fn step(
    toy: &Toy,
    lowerers: &impl Lower<Backend, States<Backend, KeptOf<Summed, Backend>>>,
    plan: StepPlan<Backend>,
) -> Ran {
    let pinned = How {
        pinned: true,
        ..How::default()
    };
    run(
        toy,
        lowerers,
        plan,
        (&mut [&mut fresh(toy)], &PROMPT),
        &pinned,
    )
}

fn bits(buffer: &Buffer) -> Vec<u16> {
    buffer
        .to_bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

#[test]
fn a_shared_expert_in_the_sum_runs_first_and_is_the_blocks_last_term() {
    let toy = toy([true, true, false, false]).unwrap();
    let plan = plan(&toy);
    let at = |wanted: fn(&Block) -> bool| plan.stages().iter().position(|s| wanted(&s.block));
    let feed = at(|block| matches!(block, Block::FeedForward { .. })).unwrap();
    let moe = at(|block| matches!(block, Block::Moe { shared: true, .. })).unwrap();
    assert!(feed < moe);
    assert_eq!(plan.stages()[moe].inputs[2], plan.stages()[feed].outputs[0]);
    assert!(at(|block| *block == Block::Add).is_none());
}

#[test]
fn the_shared_expert_is_a_term_of_the_experts_sum_not_added_after() {
    let toy = toy([true, true, false, false]).unwrap();
    let ran = step(&toy, &Arch(&toy), plan(&toy));
    let moe = ran.stage(|block| matches!(block, Block::Moe { .. }));
    let v = &ran.values;
    let (x, route, shared) = (
        v.buffer(moe.inputs[0]).unwrap(),
        v.route(moe.inputs[1]).unwrap(),
        v.buffer(moe.inputs[2]).unwrap(),
    );
    let got = v.buffer(moe.outputs[0]).unwrap();
    // The experts' rows of each pick, then their combine: with the shared term, or with the shared output added after.
    let b = Backend::new();
    let catalog = toy.experts().catalog.clone();
    let layer = catalog.layer(0).unwrap();
    let activations = rheon_core::Activations {
        dtype: T,
        width: HIDDEN,
    };
    let picked = request(
        &toy.experts().store,
        0,
        &Picks::all(route),
        Priority::Demand,
    )
    .unwrap();
    let picks = pick_order(&picked);
    let mut rows = b.alloc(&activations.rows(picks.len())).unwrap();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let arithmetic = rheon_core::RecordArithmetic::default();
    <Own as RunsExperts<Backend, Experts>>::experts(
        &b,
        &mut batch,
        layer.params(),
        layer,
        &arithmetic,
        x,
        picked,
        &mut rows,
    )
    .unwrap();
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    let mut summed = b.alloc(&activations.rows(PROMPT.len())).unwrap();
    let sum = Sum::Added {
        shared: Some(shared),
    };
    b.moe_combine(&mut batch, &activations, route, &parts, sum, &mut summed)
        .unwrap();
    let mut alone = b.alloc(&activations.rows(PROMPT.len())).unwrap();
    let sum = Sum::Added { shared: None };
    b.moe_combine(&mut batch, &activations, route, &parts, sum, &mut alone)
        .unwrap();
    let mut after = b.alloc(&activations.rows(PROMPT.len())).unwrap();
    b.add(&mut batch, T, &alone, shared, &mut after).unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(bits(got), bits(&summed));
    assert_ne!(bits(got), bits(&after));
}

#[test]
fn experts_split_over_two_ranks_with_the_shared_term_give_one_ranks_scores() {
    let toy = toy([true, true, false, false]).unwrap();
    let single = step(&toy, &Arch(&toy), plan(&toy));
    let catalog = toy.experts().catalog.clone();
    let (requester, link) = rheon_transport_inproc::link();
    let serving = {
        let catalog = Arc::clone(&catalog);
        thread::spawn(move || {
            let backend = Backend::new();
            let queue = backend.new_queue().unwrap();
            rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store(&catalog, COUNT))
                .unwrap()
        })
    };
    let placement = Placement::by_rule(0, [(0, COUNT)], |key| key.expert % 2);
    let pass = ExpertParallel::<Backend, Experts, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        BTreeMap::from([(1, requester)]),
        store(&catalog, COUNT),
    );
    let mut split = plan(&toy);
    pass.run(&mut split).unwrap();
    let combine = split
        .stages()
        .iter()
        .find(|s| matches!(s.block, Block::Combine { .. }));
    assert_matches!(combine.unwrap().block, Block::Combine { shared: true, .. });
    toy.accepts(&split).unwrap();
    let lowerer = rheon_plan::lowerer::<Backend, Toy, _>(&pass, &toy);
    let ran = step(&toy, &(Arch(&toy), lowerer), split);
    drop(pass);
    assert!(serving.join().unwrap() > 0);
    assert_eq!(ran.scores(), single.scores());
}

#[test]
fn a_shared_expert_whose_place_in_the_sum_isnt_its_experts_is_refused() {
    assert!(toy([false, false, false, false]).is_ok());
    for config in [[true, false, false, false], [false, true, false, false]] {
        assert_matches!(
            toy(config).map(|_| ()),
            Err(Error::InvalidConfig(_)),
            "{config:?}"
        );
    }
}

#[test]
fn a_plan_whose_block_takes_the_shared_term_otherwise_is_refused() {
    let toy = toy([true, true, false, false]).unwrap();
    let own = plan(&toy);
    toy.accepts(&own).unwrap();
    let other = toy_plan_without_term();
    assert_matches!(toy.accepts(&other), Err(Error::InvalidConfig(_)));
}

/// The plan of the same layout whose shared expert is added after its experts' sum.
fn toy_plan_without_term() -> StepPlan<Backend> {
    let backend = Backend::new();
    let shape = shape(1, PROMPT.len(), false);
    Toy::plan(
        &[false, true, false, false],
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap()
}

#[test]
fn a_layer_of_experts_used_twice_takes_each_uses_own_shared_term() {
    let toy = toy([true, true, true, false]).unwrap();
    let own = plan(&toy);
    toy.accepts(&own).unwrap();
    let terms = own
        .stages()
        .iter()
        .filter(|s| matches!(s.block, Block::Moe { shared: true, .. }));
    assert_eq!(terms.count(), 2);
    step(&toy, &Arch(&toy), own);
}

/// `plan` with the feed beside the experts reading the embedded rows instead of the rows the experts read.
fn miswired(mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let embedded = plan
        .stages()
        .iter()
        .find(|s| s.block == Block::Embed)
        .unwrap()
        .outputs[0];
    let feed = plan
        .stages()
        .iter()
        .position(|s| matches!(s.block, Block::FeedForward { .. }));
    plan.stages_mut()[feed.unwrap()].inputs[0] = embedded;
    plan
}

/// `plan` split over two ranks by the expert-parallel pass.
fn split(toy: &Toy, mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let catalog = toy.experts().catalog.clone();
    let (requester, _link) = rheon_transport_inproc::link();
    let placement = Placement::by_rule(0, [(0, COUNT)], |key| key.expert % 2);
    let pass = ExpertParallel::<Backend, Experts, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        BTreeMap::from([(1, requester)]),
        store(&catalog, COUNT),
    );
    pass.run(&mut plan).unwrap();
    plan
}

/// `plan`, split, with its combine reading its first part twice and its second not.
fn repeated(mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let at = (plan.stages().iter()).position(|s| matches!(s.block, Block::Combine { .. }));
    let inputs = &mut plan.stages_mut()[at.unwrap()].inputs;
    (inputs[3], inputs[4]) = (inputs[1], inputs[2]);
    plan
}

#[test]
fn a_combine_of_one_part_twice_is_refused() {
    let toy = toy([true, true, false, false]).unwrap();
    let split = split(&toy, plan(&toy));
    toy.accepts(&split).unwrap();
    assert_matches!(toy.accepts(&repeated(split)), Err(Error::InvalidConfig(_)));
}

/// `plan` with its second shared feed named as the first use's, still of the second use's rows.
fn relabeled(mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let feeds: Vec<_> = (plan.stages().iter().enumerate())
        .filter_map(|(at, s)| matches!(s.block, Block::FeedForward { .. }).then_some(at))
        .collect();
    let first = plan.stages()[feeds[0]].block.clone();
    plan.stages_mut()[feeds[1]].block = first;
    plan
}

#[test]
fn a_shared_term_named_as_another_uses_is_refused_whole_and_split() {
    let toy = toy([true, true, true, false]).unwrap();
    assert_matches!(
        toy.accepts(&relabeled(plan(&toy))),
        Err(Error::InvalidConfig(_))
    );
    let split = split(&toy, plan(&toy));
    toy.accepts(&split).unwrap();
    assert_matches!(toy.accepts(&relabeled(split)), Err(Error::InvalidConfig(_)));
}

/// `plan` with its second use's experts' sum reading the first use's rows and shared term, by its own route.
fn crossed(mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let moes: Vec<_> = (plan.stages().iter().enumerate())
        .filter_map(|(at, s)| matches!(s.block, Block::Moe { .. }).then_some(at))
        .collect();
    let first = plan.stages()[moes[0]].inputs.clone();
    let second = &mut plan.stages_mut()[moes[1]].inputs;
    (second[0], second[2]) = (first[0], first[2]);
    plan
}

#[test]
fn experts_routed_by_another_uses_route_are_refused_whole_and_split() {
    let toy = toy([true, true, true, false]).unwrap();
    assert_matches!(
        toy.accepts(&crossed(plan(&toy))),
        Err(Error::InvalidConfig(_))
    );
    let split = split(&toy, crossed(plan(&toy)));
    assert_matches!(toy.accepts(&split), Err(Error::InvalidConfig(_)));
}

/// `plan` with the experts' sum of its first use of the layer taking no shared term.
fn without_first_term(mut plan: StepPlan<Backend>) -> StepPlan<Backend> {
    let at =
        (plan.stages().iter()).position(|s| matches!(s.block, Block::Moe { shared: true, .. }));
    let stage = &mut plan.stages_mut()[at.unwrap()];
    let Block::Moe {
        layer, arithmetic, ..
    } = stage.block.clone()
    else {
        unreachable!()
    };
    stage.block = Block::Moe {
        layer,
        arithmetic,
        shared: false,
    };
    stage.inputs.pop();
    plan
}

#[test]
fn a_layer_used_with_and_without_a_shared_expert_takes_its_term_only_where_it_has_one() {
    let toy = toy([true, true, true, true]).unwrap();
    let own = plan(&toy);
    toy.accepts(&own).unwrap();
    let moes: Vec<_> = (own.stages().iter())
        .filter_map(|s| match s.block {
            Block::Moe { shared, .. } => Some(shared),
            _ => None,
        })
        .collect();
    assert_eq!(moes, [true, false]);
    step(&toy, &Arch(&toy), own);
    assert_matches!(
        toy.accepts(&without_first_term(plan(&toy))),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn a_shared_term_of_other_rows_than_its_experts_is_refused_whole_and_split() {
    let toy = toy([true, true, false, false]).unwrap();
    assert_matches!(
        toy.accepts(&miswired(plan(&toy))),
        Err(Error::InvalidConfig(_))
    );
    let split = split(&toy, plan(&toy));
    toy.accepts(&split).unwrap();
    assert_matches!(toy.accepts(&miswired(split)), Err(Error::InvalidConfig(_)));
}
