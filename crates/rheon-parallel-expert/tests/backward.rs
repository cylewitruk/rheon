//! The backward of a block of experts split over ranks.

use std::{assert_matches, collections::BTreeMap, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, DType, Dense, Error, Expert, Guesses, Need, Observing, ParamUse, RecordArithmetic,
    Result, Set,
    ir::{
        Bindings, Block, Effect, FragmentOutput, Lane, Observed, Seeds, Stage, StateUse, StepPlan,
        StepShape, ValueId, ValueKind, backward, part_cuts,
    },
    pass::Pass as _,
};
use rheon_parallel_expert::{ExpertParallel, Linked, Placement};
use rheon_transport::inproc::{self, Requester};

struct Kind;
impl Expert for Kind {
    type Params = usize;
    fn shapes(n: &usize) -> Vec<[usize; 2]> {
        vec![[*n, *n]]
    }
    fn activations(n: &usize) -> Activations {
        Activations {
            dtype: DType::F32,
            width: *n,
        }
    }
}

type Split = ExpertParallel<Backend, Set<Kind, Dense, ()>, Linked<Backend, Requester>, ()>;

/// A routed layer whose rows come from a feed that trains: embed, feed, router, experts, shared expert, add, head, statistics.
/// Returns the plan, and its statistics.
fn routed() -> (StepPlan<Backend>, ValueId) {
    routed_reading(false)
}

/// The same, its router reading the embedding's rows, which it says are of `f32`, if `apart`, else the experts' rows.
fn routed_reading(apart: bool) -> (StepPlan<Backend>, ValueId) {
    use ValueKind::{Activation, Route, Tokens};
    let arithmetic = RecordArithmetic::default;
    let mut plan = StepPlan::new(StepShape::Prefill { tokens: 4 });
    let tokens = plan.input(Tokens);
    let targets = plan.input(Tokens);
    let [h, x, routed, shared, y, scores, stats] = [Activation; 7].map(|kind| plan.value(kind));
    let route = plan.value(Route);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [h]);
    let feed = |sublayer| Block::FeedForward {
        sublayer,
        arithmetic: arithmetic(),
    };
    let at = plan.push(feed(0), Lane::Gpu, [h], [x]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    let router_block = Block::Router {
        layer: 0,
        tokens: false,
        rows: apart.then_some(Activations {
            dtype: DType::F32,
            width: 8,
        }),
    };
    plan.push(
        router_block,
        Lane::Gpu,
        [if apart { h } else { x }],
        [route],
    );
    let moe = Block::Moe {
        layer: 0,
        arithmetic: arithmetic(),
        shared: false,
    };
    let at = plan.push(moe, Lane::Gpu, [x, route], [routed]);
    plan.train(at, [ParamUse::Experts(0)]).unwrap();
    plan.push(feed(1), Lane::Gpu, [x], [shared]);
    plan.push(Block::Add, Lane::Gpu, [routed, shared], [y]);
    plan.push(Block::Head, Lane::Gpu, [y], [scores]);
    plan.push(
        Block::Stats { targets: Tokens },
        Lane::Gpu,
        [scores, targets],
        [stats],
    );
    plan.validate().unwrap();
    (plan, stats)
}

/// `plan` with layer 0's experts on `ranks` ranks, rank 0 routing.
fn split(mut plan: StepPlan<Backend>, ranks: u16) -> StepPlan<Backend> {
    try_split(&mut plan, ranks).unwrap();
    plan.validate().unwrap();
    plan
}

/// Splits `plan`'s layer 0 over `ranks` ranks, rank 0 routing, if the pass can.
fn try_split(plan: &mut StepPlan<Backend>, ranks: u16) -> Result<()> {
    try_split_for(plan, ranks, ())
}

/// The same, for a guesser `guesses` on rank 0.
fn try_split_for(plan: &mut StepPlan<Backend>, ranks: u16, guesses: impl Guesses) -> Result<()> {
    let owners = BTreeMap::from([(0, (0..8).map(|expert| expert % ranks).collect())]);
    let placement = Placement::new(0, owners);
    let links = (1..ranks).map(|rank| (rank, inproc::link().0)).collect();
    let pass: Split = ExpertParallel::new(
        Arc::new(Backend::new()),
        placement,
        Arc::new(Linked::new(links)),
        (),
    );
    pass.guessing(guesses).run(plan)
}

/// A guesser shown the rows each layer's router read.
struct Shown;

impl Guesses for Shown {
    fn observing(&self) -> Observing {
        Observing {
            router_input: true,
            picks: Need::No,
        }
    }
}

/// The places of the contributions to the gradient of the trained feed's output, in the order they are added.
fn sum_order(plan: &StepPlan<Backend>, stats: ValueId) -> Vec<u32> {
    let derived = backward(
        plan,
        &Seeds {
            values: vec![stats],
            ..Seeds::default()
        },
    )
    .unwrap();
    let stages = derived.plan.stages();
    // The value's gradient is what the backward of its producer, the feed of place 1, reads.
    let feed = stages
        .iter()
        .find(|s| matches!(&s.block, Block::Back(back) if back.of == Block::FeedForward { sublayer: 0, arithmetic: RecordArithmetic::default() }))
        .unwrap();
    let gradient = feed.inputs[0];
    let sum = stages.iter().find(|s| s.outputs == [gradient]).unwrap();
    assert_matches!(sum.block, Block::GradSum { parts: 3, .. });
    let origin_of = |v: ValueId| {
        stages
            .iter()
            .find(|s| s.outputs.contains(&v))
            .unwrap()
            .origin
    };
    sum.inputs.iter().map(|&v| origin_of(v)).collect()
}

#[test]
fn a_layers_input_gradient_sums_shared_then_experts_then_router_on_any_count_of_ranks() {
    let (plan, stats) = routed();
    // Places: embed 0, feed 1, router 2, experts 3, shared expert 4.
    let one = sum_order(&plan, stats);
    assert_eq!(one, [4, 3, 2]);
    for ranks in [2, 3] {
        let (plan, stats) = routed();
        let plan = split(plan, ranks);
        assert_eq!(sum_order(&plan, stats), one, "{ranks} ranks");
    }
}

#[test]
fn a_split_layers_backward_is_its_passs_fragment() {
    for ranks in [2, 3] {
        let (plan, stats) = routed();
        let plan = split(plan, ranks);
        assert_eq!(plan.fragments().len(), 1);
        let derived = backward(
            &plan,
            &Seeds {
                values: vec![stats],
                ..Seeds::default()
            },
        )
        .unwrap();
        let backs: Vec<_> = derived
            .plan
            .stages()
            .iter()
            .filter_map(|s| match &s.block {
                Block::Back(back) => Some(back.of.name()),
                _ => None,
            })
            .collect();
        let exchanges = backs.iter().filter(|&&b| b == "exchange").count();
        assert_eq!(exchanges, usize::from(ranks - 1), "{backs:?}");
        assert!(
            backs.contains(&"moe-local") && backs.contains(&"dispatch"),
            "{backs:?}"
        );
        let local = backs
            .iter()
            .position(|&block| block == "moe-local")
            .unwrap();
        let sent = backs.iter().position(|&block| block == "exchange").unwrap();
        let gathered = backs.iter().position(|&block| block == "dispatch").unwrap();
        assert!(local < sent && sent < gathered, "{backs:?}");
        // The combine, exchanges and local experts have no backward of their own beside the fragment's.
        assert!(!backs.contains(&"combine"), "{backs:?}");
        // Every fragment stage takes the replaced block's place; the parts, which run experts, add to their parameters, and the
        // gather in the dispatch's place to none.
        for stage in derived.plan.stages() {
            let Block::Back(back) = &stage.block else {
                continue;
            };
            let params: &[ParamUse] = match back.of {
                Block::MoeLocal { .. } | Block::Exchange { .. } => &[ParamUse::Experts(0)],
                Block::Dispatch { .. } => &[],
                _ => continue,
            };
            assert_eq!(stage.params, params, "{:?}", back.of);
            assert_eq!(stage.origin, 3);
        }
    }
}

/// For each forward value with a gradient, the places of its contributions, in the order they are added.
fn all_sums(plan: &StepPlan<Backend>, stats: ValueId) -> BTreeMap<ValueId, Vec<u32>> {
    let derived = backward(
        plan,
        &Seeds {
            values: vec![stats],
            ..Seeds::default()
        },
    )
    .unwrap();
    let stages = derived.plan.stages();
    let made = |v: ValueId| {
        stages
            .iter()
            .find(|s| s.outputs.contains(&v))
            .map_or(u32::MAX, |s| s.origin)
    };
    let sums = derived.gradients.iter().map(|&(forward, gradient)| {
        let places = match stages.iter().find(|s| s.outputs == [gradient]) {
            Some(sum) if matches!(sum.block, Block::GradSum { .. }) => {
                sum.inputs.iter().map(|&v| made(v)).collect()
            }
            _ => vec![made(gradient)],
        };
        (forward, places)
    });
    sums.collect()
}

#[test]
fn every_gradient_sums_the_same_contributions_on_any_count_of_ranks() {
    let (plan, stats) = routed();
    let one = all_sums(&plan, stats);
    for ranks in [2, 3] {
        let (plan, stats) = routed();
        let plan = split(plan, ranks);
        // Values the pass added (pick sets, per-pick outputs) have no gradient of their own.
        assert_eq!(all_sums(&plan, stats), one, "{ranks} ranks");
    }
}

#[test]
fn rows_a_guesser_is_shown_apart_from_the_experts_change_no_gradient_and_keep_nothing_more() {
    // A block as it computes: this rank's part, and a backward of it, the same whatever its guesser is shown.
    let unshown = |block: &Block| match block {
        Block::MoeLocal {
            layer, arithmetic, ..
        } => Block::MoeLocal {
            layer: *layer,
            arithmetic: arithmetic.clone(),
            observed: Observed::No,
        },
        Block::Back(back) => {
            let mut back = back.clone();
            if let Block::MoeLocal { observed, .. } = &mut back.of {
                *observed = Observed::No;
            }
            Block::Back(back)
        }
        other => other.clone(),
    };
    // Every stage of the backward of `plan` from `stats`, whatever its blocks' guesser was shown, and the forward values it keeps,
    // takes and gives.
    let derived = |plan: &StepPlan<Backend>, stats| {
        let seeds = Seeds {
            values: vec![stats],
            ..Seeds::default()
        };
        let derived = backward(plan, &seeds).unwrap();
        let stages: Vec<Stage> = (derived.plan.stages().iter())
            .map(|stage| Stage {
                block: unshown(&stage.block),
                ..stage.clone()
            })
            .collect();
        (stages, derived.saved, derived.seeds, derived.gradients)
    };
    for ranks in [2, 3] {
        let (plain, stats) = routed_reading(true);
        let plain = split(plain, ranks);

        let (mut shown, _) = routed_reading(true);
        try_split_for(&mut shown, ranks, Shown).unwrap();
        shown.validate().unwrap();
        // The router's rows are this rank's part's last operand.
        let local = (shown.stages().iter())
            .find(|stage| matches!(stage.block, Block::MoeLocal { .. }))
            .unwrap();
        assert_eq!(local.inputs.len(), 3, "{ranks} ranks");

        // The same backward, stage for stage, of the same values, keeping no value more.
        assert_eq!(
            derived(&shown, stats),
            derived(&plain, stats),
            "{ranks} ranks"
        );
    }
}

#[test]
fn a_plan_that_trains_nothing_gets_no_backward_from_the_pass() {
    let (mut plan, _) = routed();
    for stage in plan.stages_mut() {
        stage.params.clear();
    }
    let plan = split(plan, 2);
    assert_eq!(plan.fragments().len(), 0);
}

#[test]
fn a_plan_whose_experts_alone_train_or_that_trains_through_its_state_gets_the_fragment() {
    // Only the block of experts trains: it is taken out before the pass would see the plan train.
    let (mut plan, stats) = routed();
    for stage in plan.stages_mut() {
        if !matches!(stage.block, Block::Moe { .. }) {
            stage.params.clear();
        }
    }
    let plan = split(plan, 2);
    assert_eq!(plan.fragments().len(), 1);
    let mut derived = backward(
        &plan,
        &Seeds {
            values: vec![stats],
            ..Seeds::default()
        },
    )
    .unwrap();
    derived.plan.drop_unread();

    // Each owner still has parameter work, but its cotangents need no buffers or reply payload.
    let mut binds = Bindings::new(&derived.plan);
    let parts: Vec<_> = derived
        .plan
        .stages()
        .iter()
        .filter(|s| s.params == [ParamUse::Experts(0)])
        .collect();
    assert_eq!(parts.len(), 2);
    for part in &parts {
        assert_eq!(part.outputs.len(), 2);
        assert!(part.outputs.iter().all(|&value| !binds.needs(value)));
    }
    let value = parts[0].outputs[0];
    binds.keep(value);
    assert!(binds.needs(value));

    // Nothing trains here, but the plan is a training forward: its state's kept part lies below an earlier chunk's parameters.
    let (mut plan, _) = routed();
    for stage in plan.stages_mut() {
        stage.params.clear();
    }
    plan.for_training();
    assert_eq!(split(plan, 2).fragments().len(), 1);
}

#[test]
fn a_split_layer_keeps_the_gradients_its_block_declared_on_any_count_of_ranks() {
    // A block of experts that gives its rows' gradient, its route's, or neither: its experts' alone.
    for [into_x, into_route] in [[true, false], [false, true], [false, false]] {
        let declared = || {
            let (mut plan, stats) = routed();
            let mut grads = plan.stages()[3].block.grads();
            grads.differentiable = vec![into_x, into_route];
            plan.declare(3, grads).unwrap();
            (plan, stats)
        };
        let (plan, stats) = declared();
        let [x, route] = [1, 2].map(|at| plan.stages()[at].outputs[0]);
        let one = all_sums(&plan, stats);
        assert_eq!(one.contains_key(&route), into_route);
        for ranks in [2, 3] {
            let (plan, stats) = declared();
            let plan = split(plan, ranks);
            let case = format!("{into_x} {into_route}, {ranks} ranks");
            assert_eq!(all_sums(&plan, stats), one, "{case}");
            // Its gather gives what was declared, and with nothing declared there is none.
            let given: Vec<_> = [(into_x, x), (into_route, route)]
                .into_iter()
                .filter_map(|(given, value)| given.then_some(FragmentOutput::Contribution(value)))
                .collect();
            let last = plan.fragments()[0].stages.last().unwrap();
            let gather = matches!(&last.block, Block::Back(back) if matches!(back.of, Block::Dispatch { .. }));
            if given.is_empty() {
                assert!(!gather, "{case}");
            } else {
                assert!(gather, "{case}");
                assert_eq!(last.outputs, given, "{case}");
            }
            // The parts add to the experts' gradients, whatever else is read.
            let mut derived = backward(
                &plan,
                &Seeds {
                    values: vec![stats],
                    ..Seeds::default()
                },
            )
            .unwrap();
            derived.plan.drop_unread();
            let parts = derived
                .plan
                .stages()
                .iter()
                .filter(|s| s.params == [ParamUse::Experts(0)]);
            assert_eq!(parts.count(), usize::from(ranks), "{case}");
        }
    }
}

#[test]
fn a_block_of_experts_with_a_state_is_refused_for_training_and_the_plan_left_as_it_was() {
    let (mut plan, _) = routed();
    plan.stages_mut()[3].states.push(StateUse {
        state: 0,
        effect: Effect::Writes,
    });
    plan.validate().unwrap();
    let before = plan.stages().to_vec();
    assert_matches!(try_split(&mut plan, 2), Err(Error::Capability(_)));
    assert_eq!(plan.stages(), before);
    plan.validate().unwrap();
}

/// A part of a feed, then one of routed experts, both training, each entered and left through the residual; and the statistics.
fn two_parts() -> (StepPlan<Backend>, ValueId) {
    use ValueKind::{Activation, Mix, Route, Tokens};
    let mut plan = StepPlan::new(StepShape::Prefill { tokens: 4 });
    let (tokens, targets) = (plan.input(Tokens), plan.input(Tokens));
    let mut streams = plan.value(Activation);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [streams]);
    for part in 0..2 {
        let [x, y, next] = [Activation; 3].map(|kind| plan.value(kind));
        let mix = plan.value(Mix);
        let entry = Block::ResidualEnter {
            sublayer: part,
            previous: false,
        };
        plan.push(entry, Lane::Gpu, [streams], [x, mix]);
        let arithmetic = RecordArithmetic::default();
        if part == 0 {
            let feed = Block::FeedForward {
                sublayer: part,
                arithmetic,
            };
            let at = plan.push(feed, Lane::Gpu, [x], [y]);
            plan.train(at, [ParamUse::Part(part)]).unwrap();
        } else {
            let route = plan.value(Route);
            let router = Block::Router {
                layer: 0,
                tokens: false,
                rows: None,
            };
            plan.push(router, Lane::Gpu, [x], [route]);
            let moe = Block::Moe {
                layer: 0,
                arithmetic,
                shared: false,
            };
            let at = plan.push(moe, Lane::Gpu, [x, route], [y]);
            plan.train(at, [ParamUse::Experts(0)]).unwrap();
        }
        let exit = Block::ResidualExit { sublayer: part };
        plan.push(exit, Lane::Gpu, [streams, y, mix], [next]);
        streams = next;
    }
    let [last, stats] = [Activation; 2].map(|kind| plan.value(kind));
    let merge = Block::ResidualMerge {
        norm: 0,
        previous: false,
    };
    plan.push(merge, Lane::Gpu, [streams], [last]);
    let head = Block::HeadStats {
        targets: Tokens,
        block: None,
    };
    plan.push(head, Lane::Gpu, [last, targets], [stats]);
    plan.validate().unwrap();
    (plan, stats)
}

#[test]
fn a_split_layers_stages_stay_in_its_parts_segment_forward_and_backward() {
    // The places where the second part and the end begin.
    let beginnings = |plan: &StepPlan<Backend>| {
        let begins = |stage: &&Stage| {
            matches!(
                stage.block,
                Block::ResidualEnter { sublayer: 1, .. } | Block::ResidualMerge { .. }
            )
        };
        let all = plan.stages().iter().filter(begins).map(|s| s.origin);
        all.collect::<Vec<u32>>()
    };
    for ranks in 1..=3 {
        let (plan, stats) = two_parts();
        let plan = split(plan, ranks);
        let seeds = Seeds {
            values: vec![stats],
            ..Seeds::default()
        };
        let derived = backward(&plan, &seeds).unwrap();
        let places = beginnings(&plan);
        let part = |origin: u32| places.iter().filter(|&&place| place <= origin).count();
        for (which, of, order) in [
            ("forward", &plan, [0, 1, 2]),
            ("backward", &derived.plan, [2, 1, 0]),
        ] {
            let cuts = part_cuts(&plan, of);
            let ends = cuts
                .iter()
                .map(|cut| cut.stage())
                .chain([of.stages().len()]);
            let mut start = 0;
            let parts: Vec<Vec<usize>> = (ends)
                .map(|end| {
                    let stages = &of.stages()[start..end];
                    start = end;
                    let sum = |s: &&Stage| !matches!(s.block, Block::GradSum { .. });
                    let mut parts: Vec<_> =
                        stages.iter().filter(sum).map(|s| part(s.origin)).collect();
                    parts.dedup();
                    parts
                })
                .collect();
            assert_eq!(
                parts,
                order.map(|part| vec![part]),
                "{ranks} ranks, {which}"
            );
        }
    }
}

#[test]
fn training_only_the_shared_term_needs_no_routed_backward() {
    let (mut plan, stats) = routed();
    let mut shared = plan.stages_mut().remove(4);
    let mut routed = plan.stages_mut().remove(3);
    let join = plan.stages_mut().remove(3);
    shared.origin = 3;
    routed.origin = 4;
    routed.block = Block::Moe {
        layer: 0,
        arithmetic: RecordArithmetic::default(),
        shared: true,
    };
    routed.grads = routed.block.grads();
    routed.inputs.push(shared.outputs[0]);
    routed.outputs = join.outputs;
    plan.stages_mut().splice(3..3, [shared, routed]);

    plan.stages_mut()[1].params.clear();
    plan.stages_mut()[4].params.clear();
    plan.train(3, [ParamUse::Part(1)]).unwrap();
    let forward = split(plan, 3);
    let mut backward = backward(
        &forward,
        &Seeds {
            values: vec![stats],
            ..Seeds::default()
        },
    )
    .unwrap()
    .plan;
    let is_exchange = |stage: &Stage| matches!(&stage.block, Block::Back(back) if matches!(back.of, Block::MoeLocal { .. } | Block::Exchange { .. } | Block::Dispatch { .. }));
    assert!(backward.stages().iter().any(is_exchange));

    backward.drop_unread();
    assert!(!backward.stages().iter().any(is_exchange));
    assert!(
        backward
            .stages()
            .iter()
            .any(|stage| stage.params == [ParamUse::Part(1)])
    );
}
