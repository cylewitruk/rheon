//! The backward of a block of experts split over ranks.

use std::{assert_matches, collections::BTreeMap, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, DType, Dense, Error, Expert, ParamUse, RecordArithmetic, Result, Set,
    ir::{
        Block, Effect, FragmentOutput, Lane, Seeds, StateUse, StepPlan, StepShape, ValueId,
        ValueKind, backward,
    },
};
use rheon_parallel_expert::{ExpertParallel, Placement};
use rheon_plan::Pass as _;
use rheon_transport_inproc::Requester;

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

type Split = ExpertParallel<Backend, Set<Kind, Dense, ()>, Requester, ()>;

/// A routed layer whose rows come from a feed that trains: embed, feed, router, experts, shared expert, add, head, statistics.
/// Returns the plan, and its statistics.
fn routed() -> (StepPlan<Backend>, ValueId) {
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
    };
    plan.push(router_block, Lane::Gpu, [x], [route]);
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
    let owners = BTreeMap::from([(0, (0..8).map(|expert| expert % ranks).collect())]);
    let placement = Placement::new(0, owners);
    let links = (1..ranks)
        .map(|rank| (rank, rheon_transport_inproc::link().0))
        .collect();
    let pass: Split = ExpertParallel::new(Arc::new(Backend::new()), placement, links, ());
    pass.run(plan)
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
    let (mut plan, _) = routed();
    for stage in plan.stages_mut() {
        if !matches!(stage.block, Block::Moe { .. }) {
            stage.params.clear();
        }
    }
    assert_eq!(split(plan, 2).fragments().len(), 1);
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
    assert_matches!(try_split(&mut plan, 2), Err(Error::Unsupported(_)));
    assert_eq!(plan.stages(), before);
    plan.validate().unwrap();
}
