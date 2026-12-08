//! The backward of a block of experts split over ranks.

use std::{collections::BTreeMap, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, DType, Dense, Expert, ParamUse, RecordArithmetic, Set,
    ir::{Block, Lane, Seeds, StepPlan, StepShape, ValueId, ValueKind, backward},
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
    let owners = BTreeMap::from([(0, (0..8).map(|expert| expert % ranks).collect())]);
    let placement = Placement::new(0, owners);
    let links = (1..ranks)
        .map(|rank| (rank, rheon_transport_inproc::link().0))
        .collect();
    let pass: Split = ExpertParallel::new(Arc::new(Backend::new()), placement, links, ());
    pass.run(&mut plan).unwrap();
    plan.validate().unwrap();
    plan
}

/// The places of the contributions to the gradient of the trained feed's output, in the order they are added.
fn sum_order(plan: &StepPlan<Backend>, stats: ValueId) -> Vec<u32> {
    let derived = backward(
        plan,
        &Seeds {
            values: vec![stats],
            states: Vec::new(),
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
    assert!(
        matches!(sum.block, Block::GradSum { parts: 3, .. }),
        "{:?}",
        sum.block
    );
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
                states: Vec::new(),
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
        // Every fragment stage takes the experts' parameters and the replaced block's place.
        let fragment = derived.plan.stages().iter().filter(|s| {
            matches!(&s.block, Block::Back(back) if matches!(back.of, Block::MoeLocal { .. } | Block::Exchange { .. } | Block::Dispatch { .. }))
        });
        for stage in fragment {
            assert_eq!(stage.params, [ParamUse::Experts(0)]);
            assert_eq!(stage.origin, 3);
        }
    }
}
