//! Backward plans derived from forward ones.

use std::assert_matches;

use rheon_backend_cpu::Backend;
use rheon_core::{
    Error, ParamUse, RecordArithmetic,
    ir::{
        Back, Block, Grads, Lane, Operands, Seeds, Signature, StepPlan, StepShape, ValueId,
        ValueKind, backward,
    },
};

fn prefill() -> StepPlan<Backend> {
    StepPlan::new(StepShape::Prefill { tokens: 4 })
}

fn feed(sublayer: u16) -> Block {
    Block::FeedForward {
        sublayer,
        arithmetic: RecordArithmetic::default(),
    }
}

/// The blocks of `plan`'s backward stages, as the forward blocks they are the backward of.
fn backs(plan: &StepPlan<Backend>) -> Vec<Block> {
    let stages = plan.stages().iter().filter_map(|s| match &s.block {
        Block::Back(back) => Some(back.of.clone()),
        _ => None,
    });
    stages.collect()
}

/// A layer whose feed trains: embed, enter, feed, exit, merge, head, statistics.
struct Layer {
    plan: StepPlan<Backend>,
    stats: ValueId,
    input: ValueId,
}

fn layer() -> Layer {
    use ValueKind::{Activation, Mix, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let targets = plan.input(Tokens);
    let [streams, input, mix, out, after, last, scores, stats] = [
        Activation, Activation, Mix, Activation, Activation, Activation, Activation, Activation,
    ]
    .map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [streams]);
    plan.push(
        Block::ResidualEnter { sublayer: 0 },
        Lane::Gpu,
        [streams],
        [input, mix],
    );
    let at = plan.push(feed(0), Lane::Gpu, [input], [out]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(Block::ResidualExit, Lane::Gpu, [streams, out, mix], [after]);
    plan.push(Block::ResidualMerge { norm: 0 }, Lane::Gpu, [after], [last]);
    plan.push(Block::Head, Lane::Gpu, [last], [scores]);
    let targets_kind = Block::Stats { targets: Tokens };
    plan.push(targets_kind, Lane::Gpu, [scores, targets], [stats]);
    plan.validate().unwrap();
    Layer { plan, stats, input }
}

#[test]
fn a_backward_walks_back_from_the_seeds_and_stops_below_the_lowest_parameter() {
    let Layer { plan, stats, input } = layer();
    let seeds = Seeds {
        values: vec![stats],
        states: Vec::new(),
    };
    let derived = backward(&plan, &seeds).unwrap();
    // Nothing below the feed trains: neither the embedding nor the entry has a backward.
    assert_eq!(
        backs(&derived.plan),
        [
            Block::Stats {
                targets: ValueKind::Tokens
            },
            Block::Head,
            Block::ResidualMerge { norm: 0 },
            Block::ResidualExit,
            feed(0),
        ]
    );
    // The feed's backward gives no gradient of its input, but reads it.
    let feed_back = derived.plan.stages().last().unwrap();
    assert_eq!(feed_back.outputs, Vec::<ValueId>::new());
    assert_eq!(feed_back.params, [ParamUse::Part(0)]);
    assert!(derived.saved.iter().any(|&(forward, _)| forward == input));
    assert_eq!(derived.seeds.len(), 1);
}

#[test]
fn the_exit_gives_only_the_gradient_of_what_lies_below_a_parameter() {
    let Layer { plan, stats, .. } = layer();
    let derived = backward(
        &plan,
        &Seeds {
            values: vec![stats],
            states: Vec::new(),
        },
    )
    .unwrap();
    let exit = derived.plan.stages().iter().find_map(|s| match &s.block {
        Block::Back(back) if back.of == Block::ResidualExit => Some((**back).clone()),
        _ => None,
    });
    let Some(Back {
        operands: Operands::Derived { emitted, .. },
        ..
    }) = exit
    else {
        panic!("no backward of the exit");
    };
    // Of streams, output and mix, only the feed's output lies below a parameter.
    assert_eq!(emitted, [false, true, false]);
}

#[test]
fn several_readers_sum_in_backward_order_of_the_plan_before_passes() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let targets = plan.input(Tokens);
    let [embedded, trained, first, second, sum, stats] =
        [Activation; 6].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let at = plan.push(feed(0), Lane::Gpu, [embedded], [trained]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(feed(1), Lane::Gpu, [trained], [first]);
    plan.push(feed(2), Lane::Gpu, [trained], [second]);
    plan.push(Block::Add, Lane::Gpu, [first, second], [sum]);
    plan.push(
        Block::Stats { targets: Tokens },
        Lane::Gpu,
        [sum, targets],
        [stats],
    );
    // As a pass that moved one reader before the other would leave it: their places stay.
    plan.stages_mut().swap(2, 3);
    plan.validate().unwrap();

    let derived = backward(
        &plan,
        &Seeds {
            values: vec![stats],
            states: Vec::new(),
        },
    )
    .unwrap();
    let stages = derived.plan.stages();
    let grad_sum = stages
        .iter()
        .find(|s| matches!(s.block, Block::GradSum { .. }))
        .expect("the trained output has two readers");
    let origin_of = |value: ValueId| {
        let at = stages
            .iter()
            .position(|s| s.outputs.contains(&value))
            .unwrap();
        stages[at].origin
    };
    let origins: Vec<_> = grad_sum.inputs.iter().map(|&v| origin_of(v)).collect();
    // The reader pushed last (feed 2, place 3) first, whatever the order of the stages now.
    assert_eq!(origins, [3, 2]);
}

#[test]
fn stages_that_no_gradient_reaches_have_no_backward() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let targets = plan.input(Tokens);
    let [embedded, trained, scores, stats] = [Activation; 4].map(|kind| plan.value(kind));
    let best = plan.value(Tokens);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let at = plan.push(feed(0), Lane::Gpu, [embedded], [trained]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(Block::Head, Lane::Gpu, [trained], [scores]);
    plan.push(Block::Best, Lane::Gpu, [scores], [best]);
    plan.push(
        Block::Stats { targets: Tokens },
        Lane::Gpu,
        [scores, targets],
        [stats],
    );
    let derived = backward(
        &plan,
        &Seeds {
            values: vec![stats],
            states: Vec::new(),
        },
    )
    .unwrap();
    assert!(!backs(&derived.plan).contains(&Block::Best));
    // A seed nobody trains under gives an empty backward.
    let mut frozen = prefill();
    let t = frozen.input(Tokens);
    let [g, s] = [Activation; 2].map(|kind| frozen.value(kind));
    frozen.push(Block::Embed, Lane::Gpu, [t], [g]);
    frozen.push(Block::Head, Lane::Gpu, [g], [s]);
    let derived = backward(
        &frozen,
        &Seeds {
            values: vec![s],
            states: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(derived.plan.stages().len(), 0);
}

#[test]
fn a_seed_without_a_gradient_is_refused() {
    let Layer { plan, .. } = layer();
    let tokens = plan.inputs()[0];
    let seeds = Seeds {
        values: vec![tokens],
        states: Vec::new(),
    };
    assert_matches!(backward(&plan, &seeds), Err(Error::InvalidConfig(_)));
}

#[test]
fn a_backward_of_a_backward_is_refused() {
    let mut plan = prefill();
    let dy = plan.value(ValueKind::Activation);
    let input = plan.input(ValueKind::Activation);
    let inner = Back {
        of: Block::Head,
        operands: Operands::Declared(Signature {
            inputs: vec![ValueKind::Activation],
            outputs: vec![ValueKind::Activation],
        }),
    };
    let outer = Back {
        of: Block::Back(Box::new(inner)),
        operands: Operands::Declared(Signature {
            inputs: vec![ValueKind::Activation],
            outputs: vec![ValueKind::Activation],
        }),
    };
    plan.push(Block::Back(Box::new(outer)), Lane::Gpu, [input], [dy]);
    assert_matches!(plan.validate(), Err(Error::InvalidConfig(_)));
}

#[test]
fn declared_grads_must_fit_the_block() {
    let Layer { mut plan, .. } = layer();
    let wrong = Grads {
        differentiable: vec![true, true],
        reads_inputs: vec![true],
        reads_outputs: vec![false],
    };
    assert_matches!(plan.declare(2, wrong), Err(Error::InvalidConfig(_)));
}
