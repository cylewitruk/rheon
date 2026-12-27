//! Backward plans derived from forward ones.

mod common;

use std::{
    assert_matches, collections::BTreeSet, convert::Infallible, error::Error as _, ops::Range,
};

use common::{Backend, Buffer};
use rheon_core::{
    Activations, Architecture, Cut, DType, Dense, DeviceBuffer as _, Error, Expert, ParamKey,
    ParamUse, ProductKey, RecordArithmetic, Result, Set,
    capability::{Stats, Trains},
    ir::{
        Back, BackwardError, Block, Effect, Fragment, FragmentError, FragmentInput, FragmentOutput,
        FragmentStage, GradientUse, Grads, Lane, Operands, Passing, PlanCtx, Seeds, Signature,
        Stage, StateUse, StepPlan, StepShape, Training, ValueId, ValueKind, backward,
        between_chunks, part_cuts,
    },
    lower::{self, Arch, ArchBack, Captures, LowerCx},
    params::Lent,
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

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The fixture refused to plan this operation.
    #[error("planned by the test")]
    Planned,
    /// The fixture cannot encode this operation.
    #[error("encoded by no test")]
    Encode,
    /// Training is unsupported by this fixture.
    #[error("trained by no test")]
    Train,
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
    /// What the backwards read: scores and targets, the merged row, the streams after the exit, what the exit read, and the
    /// feed's input.
    read: BTreeSet<ValueId>,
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
        Block::ResidualEnter {
            sublayer: 0,
            previous: false,
        },
        Lane::Gpu,
        [streams],
        [input, mix],
    );
    let at = plan.push(feed(0), Lane::Gpu, [input], [out]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(
        Block::ResidualExit { sublayer: 0 },
        Lane::Gpu,
        [streams, out, mix],
        [after],
    );
    plan.push(
        Block::ResidualMerge {
            norm: 0,
            previous: false,
        },
        Lane::Gpu,
        [after],
        [last],
    );
    plan.push(Block::Head, Lane::Gpu, [last], [scores]);
    let targets_kind = Block::Stats { targets: Tokens };
    plan.push(targets_kind, Lane::Gpu, [scores, targets], [stats]);
    plan.validate().unwrap();
    let read = BTreeSet::from([scores, targets, last, after, streams, out, mix, input]);
    Layer { plan, stats, read }
}

#[test]
fn a_backward_walks_back_from_the_seeds_and_stops_below_the_lowest_parameter() {
    let Layer { plan, stats, read } = layer();
    let seeds = Seeds {
        values: vec![stats],
        ..Seeds::default()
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
            Block::ResidualMerge {
                norm: 0,
                previous: false
            },
            Block::ResidualExit { sublayer: 0 },
            feed(0),
        ]
    );
    // The feed's backward gives no gradient of its input, but reads it.
    let feed_back = derived.plan.stages().last().unwrap();
    assert_eq!(feed_back.outputs, Vec::<ValueId>::new());
    assert_eq!(feed_back.params, [ParamUse::Part(0)]);
    let saved: BTreeSet<_> = derived.saved.iter().map(|&(forward, _)| forward).collect();
    assert_eq!(saved, read);
    assert_eq!(derived.seeds.len(), 1);
    // The feed's backward writes nothing but its parameters' gradients, and stays.
    let mut pruned = derived.plan;
    pruned.drop_unread();
    assert_eq!(backs(&pruned).last(), Some(&feed(0)));
}

#[test]
fn the_exit_gives_only_the_gradient_of_what_lies_below_a_parameter() {
    let Layer { plan, stats, .. } = layer();
    let derived = backward(
        &plan,
        &Seeds {
            values: vec![stats],
            ..Seeds::default()
        },
    )
    .unwrap();
    let exit = derived.plan.stages().iter().find_map(|s| match &s.block {
        Block::Back(back) if back.of == Block::ResidualExit { sublayer: 0 } => {
            Some((**back).clone())
        }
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
            ..Seeds::default()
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
            ..Seeds::default()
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
            ..Seeds::default()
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
        ..Seeds::default()
    };
    assert_matches!(backward(&plan, &seeds), Err(Error::Contract(_)));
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
        states: Vec::new(),
        reads: Vec::new(),
        forward: None,
    };
    let outer = Back {
        of: Block::Back(Box::new(inner)),
        operands: Operands::Declared(Signature {
            inputs: vec![ValueKind::Activation],
            outputs: vec![ValueKind::Activation],
        }),
        states: Vec::new(),
        reads: Vec::new(),
        forward: None,
    };
    plan.push(Block::Back(Box::new(outer)), Lane::Gpu, [input], [dy]);
    assert_matches!(plan.validate(), Err(Error::Contract(_)));
}

#[test]
fn declared_grads_must_fit_the_block() {
    let Layer { mut plan, .. } = layer();
    let wrong = Grads {
        differentiable: vec![true, true],
        reads_inputs: vec![true],
        reads_outputs: vec![false],
        again: false,
    };
    assert_matches!(plan.declare(2, wrong), Err(Error::Contract(_)));
}

fn seeded(values: Vec<ValueId>) -> Seeds {
    Seeds {
        values,
        ..Seeds::default()
    }
}

/// The places of the stages that write `value`'s contributions in `plan`, in the order they are added.
fn contributions(plan: &StepPlan<Backend>, gradient: ValueId) -> Vec<u32> {
    let stages = plan.stages();
    let made = |v: ValueId| {
        stages
            .iter()
            .find(|s| s.outputs.contains(&v))
            .map_or(u32::MAX, |s| s.origin)
    };
    match stages.iter().find(|s| s.outputs == [gradient]) {
        Some(sum) if matches!(sum.block, Block::GradSum { .. }) => {
            sum.inputs.iter().map(|&v| made(v)).collect()
        }
        _ => vec![made(gradient)],
    }
}

#[test]
fn a_seed_is_one_contribution_beside_those_of_the_values_readers() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, trained, doubled] = [Activation; 3].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let at = plan.push(feed(0), Lane::Gpu, [embedded], [trained]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(Block::Add, Lane::Gpu, [trained, trained], [doubled]);
    let derived = backward(&plan, &seeded(vec![trained, doubled])).unwrap();
    let gradient = derived
        .gradients
        .iter()
        .find(|&&(v, _)| v == trained)
        .unwrap()
        .1;
    // The seed first, then the add's two.
    assert_eq!(contributions(&derived.plan, gradient), [u32::MAX, 2, 2]);
    assert_matches!(
        backward(&plan, &seeded(vec![trained, trained])),
        Err(Error::Contract(_))
    );
}

#[test]
fn backwards_that_add_to_one_parameter_or_one_states_gradient_are_ordered() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, first, second, sum] = [Activation; 4].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    // A matrix used twice: one parameter, two stages. The first writes state 0, the second reads it.
    let write = StateUse {
        state: 0,
        effect: Effect::Writes,
    };
    let read = StateUse {
        state: 0,
        effect: Effect::ReadsStep,
    };
    let at = plan.push_stateful(
        Block::Attention {
            sublayer: 0,
            passing: Passing::NONE,
        },
        Lane::Gpu,
        [embedded],
        [first],
        [write],
    );
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    let at = plan.push_stateful(
        Block::Attention {
            sublayer: 1,
            passing: Passing::NONE,
        },
        Lane::Gpu,
        [embedded],
        [second],
        [read],
    );
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(Block::Add, Lane::Gpu, [first, second], [sum]);
    let derived = backward(&plan, &seeded(vec![sum])).unwrap();
    let at = |sublayer| {
        derived.plan.stages().iter().position(
            |s| matches!(&s.block, Block::Back(back) if back.of == Block::Attention { sublayer, passing: Passing::NONE }),
        )
    };
    let (reader, writer) = (at(1).unwrap(), at(0).unwrap());
    // The reader's backward adds to the state's gradient before the writer's reads it, and to the parameter first.
    assert!(reader < writer);
    assert!(derived.plan.depends_on(writer, reader));
    let uses = |at: usize| match &derived.plan.stages()[at].block {
        Block::Back(back) => back.states.clone(),
        _ => Vec::new(),
    };
    assert_eq!(
        uses(reader),
        [GradientUse {
            state: 0,
            reads: false,
            adds_step: true,
            adds_kept: false
        }]
    );
    assert_eq!(
        uses(writer),
        [GradientUse {
            state: 0,
            reads: true,
            adds_step: false,
            adds_kept: false
        }]
    );
}

#[test]
fn a_state_carries_gradients_from_the_next_chunk_and_to_the_one_before() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, out] = [Activation; 2].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let write = StateUse {
        state: 0,
        effect: Effect::Writes,
    };
    let at = plan.push_stateful(
        Block::Attention {
            sublayer: 0,
            passing: Passing::NONE,
        },
        Lane::Gpu,
        [embedded],
        [out],
        [write],
    );
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    // Only the next chunk's gradient of the state reaches the stage.
    let only_state = Seeds {
        states: vec![0],
        ..Seeds::default()
    };
    let derived = backward(&plan, &only_state).unwrap();
    assert_eq!(
        backs(&derived.plan),
        [Block::Attention {
            sublayer: 0,
            passing: Passing::NONE
        }]
    );

    // A frozen stage that reads what an earlier chunk's parameters lie below has a backward, adding to that gradient.
    let mut frozen = prefill();
    let tokens = frozen.input(Tokens);
    let [embedded, out] = [Activation; 2].map(|kind| frozen.value(kind));
    frozen.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let kept = StateUse {
        state: 0,
        effect: Effect::ReadsKept,
    };
    frozen.push_stateful(
        Block::Attention {
            sublayer: 0,
            passing: Passing::NONE,
        },
        Lane::Gpu,
        [embedded],
        [out],
        [kept],
    );
    let earlier = Seeds {
        values: vec![out],
        kept: vec![0],
        ..Seeds::default()
    };
    let derived = backward(&frozen, &earlier).unwrap();
    let back = derived.plan.stages().iter().find_map(|s| match &s.block {
        Block::Back(back) => Some((**back).clone()),
        _ => None,
    });
    assert_eq!(
        back.unwrap().states,
        [GradientUse {
            state: 0,
            reads: false,
            adds_step: false,
            adds_kept: true
        }]
    );
    assert_eq!(
        backward(&frozen, &seeded(vec![out]))
            .unwrap()
            .plan
            .stages()
            .len(),
        0
    );
}

#[test]
fn a_trained_table_keeps_the_tokens_it_read() {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let targets = plan.input(Tokens);
    let [embedded, stats] = [Activation; 2].map(|kind| plan.value(kind));
    let at = plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    plan.train(at, [ParamUse::Rows(0)]).unwrap();
    let head = Block::HeadStats {
        targets: Tokens,
        block: None,
    };
    plan.push(head, Lane::Gpu, [embedded, targets], [stats]);
    let derived = backward(&plan, &seeded(vec![stats])).unwrap();
    let saved: BTreeSet<_> = derived.saved.iter().map(|&(forward, _)| forward).collect();
    // The head's statistics read the rows and the targets; the table's backward, the tokens.
    assert_eq!(saved, BTreeSet::from([tokens, targets, embedded]));
    assert_eq!(
        backs(&derived.plan),
        [
            Block::HeadStats {
                targets: Tokens,
                block: None,
            },
            Block::Embed,
        ]
    );
}

/// A plan of one trained feed whose output a fragment's one stage covers, and that stage.
fn covered() -> (StepPlan<Backend>, ValueId, ValueId) {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, trained, out] = [Activation; 3].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let at = plan.push(feed(0), Lane::Gpu, [embedded], [trained]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(feed(1), Lane::Gpu, [trained], [out]);
    (plan, trained, out)
}

fn declared(inputs: Vec<ValueKind>, outputs: Vec<ValueKind>) -> Block {
    Block::Back(Box::new(Back {
        of: feed(1),
        operands: Operands::Declared(Signature { inputs, outputs }),
        states: Vec::new(),
        reads: Vec::new(),
        forward: None,
    }))
}

#[test]
fn a_fragment_that_doesnt_fit_the_plan_is_refused() {
    use ValueKind::Activation;
    // A fragment that reads the covered value's gradient, as it must, and writes `outputs` of `kinds`: checked by failure kind.
    let refused = |outputs: Vec<FragmentOutput>,
                   kinds: Vec<ValueKind>,
                   check: fn(&FragmentError) -> bool| {
        let (mut plan, _, out) = covered();
        plan.add_fragment(Fragment {
            covers: vec![out],
            origin: 2,
            stages: vec![FragmentStage {
                block: declared(vec![Activation], kinds),
                lane: Lane::Gpu,
                inputs: vec![FragmentInput::Gradient(out)],
                outputs,
                params: Vec::new(),
            }],
        });
        assert_matches!(
            backward(&plan, &seeded(vec![out])),
            Err(Error::Contract(cause)) if cause.source().and_then(|e| e.downcast_ref()).is_some_and(check)
        );
    };
    // The declared backward expects one more output than the fragment supplies.
    refused(Vec::new(), vec![Activation], |e| {
        matches!(
            e,
            FragmentError::Signature {
                stage: 0,
                block: "feed-forward",
                outputs: 0,
                ..
            }
        )
    });
    // A value the plan hasn't declared: one of a larger plan.
    let mut larger = prefill();
    let undeclared = (0..100).map(|_| larger.value(Activation)).last().unwrap();
    refused(
        vec![FragmentOutput::Contribution(undeclared)],
        vec![Activation],
        |e| matches!(e, FragmentError::Boundary { .. }),
    );
    // A local written twice.
    refused(
        vec![FragmentOutput::Local(0), FragmentOutput::Local(0)],
        vec![Activation; 2],
        |e| matches!(e, FragmentError::Local { value: 0 }),
    );
    // A contribution of another kind than the value's gradient.
    let (_, trained, _) = covered();
    refused(
        vec![FragmentOutput::Contribution(trained)],
        vec![ValueKind::Weights],
        |e| {
            matches!(
                e,
                FragmentError::Kind {
                    want: ValueKind::Weights,
                    ..
                }
            )
        },
    );
}

fn one_stage_fragment(trained: ValueId, out: ValueId, params: Vec<ParamUse>) -> Fragment {
    use ValueKind::Activation;
    Fragment {
        covers: vec![out],
        origin: 2,
        stages: vec![FragmentStage {
            block: declared(vec![Activation, Activation], vec![Activation]),
            lane: Lane::Gpu,
            inputs: vec![FragmentInput::Gradient(out), FragmentInput::Saved(trained)],
            outputs: vec![FragmentOutput::Contribution(trained)],
            params,
        }],
    }
}

#[test]
fn a_fragment_keeps_only_values_the_plan_has() {
    let (mut plan, _, out) = covered();
    // Declared, but neither taken nor written by any stage.
    let orphan = plan.value(ValueKind::Activation);
    plan.add_fragment(one_stage_fragment(orphan, out, Vec::new()));
    assert_matches!(backward(&plan, &seeded(vec![out])), Err(Error::Contract(_)));
}

#[test]
fn a_fragment_names_its_stages_by_what_they_write_and_must_be_up_to_date() {
    let (mut plan, trained, out) = covered();
    plan.train(2, [ParamUse::Part(1)]).unwrap();
    plan.add_fragment(one_stage_fragment(trained, out, vec![ParamUse::Part(1)]));
    // Declared after the fragment, but as it says: the stage is still the one it covers.
    plan.declare(
        2,
        Block::FeedForward {
            sublayer: 1,
            arithmetic: RecordArithmetic::default(),
        }
        .grads(),
    )
    .unwrap();
    let derived = backward(&plan, &seeded(vec![out])).unwrap();
    let stages = derived.plan.stages();
    assert_eq!(stages.iter().map(|s| s.origin).collect::<Vec<_>>(), [2, 1]);
    assert_eq!(stages[0].params, [ParamUse::Part(1)]);

    // A parameter the fragment doesn't say: refused rather than lost.
    let (mut plan, trained, out) = covered();
    plan.add_fragment(one_stage_fragment(trained, out, Vec::new()));
    plan.train(2, [ParamUse::Part(1)]).unwrap();
    assert_matches!(backward(&plan, &seeded(vec![out])), Err(Error::Contract(_)));
}

fn reordered(add: impl Fn(&mut StepPlan<Backend>, ValueId, ValueId, ValueId)) -> StepPlan<Backend> {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, first, second, sum] = [Activation; 4].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    add(&mut plan, embedded, first, second);
    plan.push(Block::Add, Lane::Gpu, [first, second], [sum]);
    plan
}

#[test]
fn a_seeded_input_of_the_plan_has_its_gradient_too() {
    let mut plan = prefill();
    let rows = plan.input(ValueKind::Activation);
    let out = plan.value(ValueKind::Activation);
    let at = plan.push(feed(0), Lane::Gpu, [rows], [out]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    let derived = backward(&plan, &seeded(vec![rows, out])).unwrap();
    assert!(derived.gradients.iter().any(|&(v, _)| v == rows));
    assert!(derived.gradients.iter().any(|&(v, _)| v == out));
}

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

/// An architecture of one attention layer that keeps state 0, whose backward it lowers; it encodes nothing here.
struct Stateful;
impl Architecture<Backend> for Stateful {
    type Config = ();
    type State = ();
    type Experts = Set<Kind, Dense, ()>;

    fn plan(&(): &(), _: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        Err(Error::capability(FixtureError::Planned))
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Attention { .. })
    }

    fn states(&self, _: &Block) -> Vec<StateUse> {
        vec![StateUse {
            state: 0,
            effect: Effect::Writes,
        }]
    }

    fn lower(&self, _: &Stage, _: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        Err(Error::capability(FixtureError::Encode))
    }
}

impl Stats<Backend> for Stateful {
    fn owns_stats(&self, _: &Block) -> bool {
        false
    }

    fn lower_stats(&self, _: &Stage, _: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        Err(Error::capability(FixtureError::Encode))
    }

    fn statistics(&self, _: usize) -> Result<Training> {
        Ok(Training::default())
    }
}

impl Trains<Backend> for Stateful {
    type Grads = Infallible;
    type Gradient = Infallible;
    type Record = Infallible;
    type Written = Infallible;
    type KeptGrad = Infallible;

    fn state(&self) -> Result<()> {
        Ok(())
    }

    fn uses(&self, _: &[ParamKey], _: usize) -> Result<Training> {
        Err(Error::capability(FixtureError::Train))
    }

    fn grads(&self, _: &ParamKey) -> Result<Infallible> {
        Err(Error::capability(FixtureError::Train))
    }

    fn finish(
        &self,
        _: &mut <Backend as rheon_core::Backend>::Batch,
        grads: Infallible,
    ) -> Result<Infallible> {
        match grads {}
    }

    fn gradients(gradient: Infallible) -> Vec<Buffer> {
        match gradient {}
    }

    fn params(&self, _: &ParamKey) -> Result<Vec<&Buffer>> {
        Err(Error::capability(FixtureError::Train))
    }

    fn rebuilt(&self, _: &ParamKey, _: Vec<Buffer>) -> Result<Infallible> {
        Err(Error::capability(FixtureError::Train))
    }

    fn kept_grads(&self, _: &[u16], _: &[Range<usize>]) -> Result<Vec<Option<Infallible>>> {
        Err(Error::capability(FixtureError::Train))
    }

    fn take_kept(grad: &mut Infallible, _: Range<usize>) -> Option<Infallible> {
        match *grad {}
    }

    fn publish(&mut self, _: Vec<(ParamKey, Infallible)>) -> Result<()> {
        Ok(())
    }

    fn owns_back(&self, back: &Back) -> bool {
        matches!(back.of, Block::Attention { .. })
    }

    fn lower_back(
        &self,
        _: &Stage,
        _: &impl Lent<Infallible, Infallible, Infallible>,
        _: &mut LowerCx<'_, Backend, ()>,
    ) -> Result<()> {
        Err(Error::capability(FixtureError::Encode))
    }
}

/// Lends nothing.
struct Nothing;

impl Lent<Infallible, Infallible, Infallible> for Nothing {
    fn take(&self, _: &ParamKey) -> Option<Infallible> {
        None
    }

    fn give(&self, _: &ParamKey, grads: Infallible) {
        match grads {}
    }

    fn places(&self, _: u16, _: usize) -> Vec<Option<Infallible>> {
        Vec::new()
    }

    fn give_places(&self, _: u16, _: Vec<Option<Infallible>>) {}

    fn kept(&self, _: u16, _: usize) -> Vec<Option<Infallible>> {
        Vec::new()
    }

    fn give_kept(&self, _: u16, _: Vec<Option<Infallible>>) {}
}

#[test]
fn a_stateful_layers_backward_passes_the_lowering_check() {
    let mut plan = prefill();
    let rows = plan.input(ValueKind::Activation);
    let out = plan.value(ValueKind::Activation);
    let write = StateUse {
        state: 0,
        effect: Effect::Writes,
    };
    let at = plan.push_stateful(
        Block::Attention {
            sublayer: 0,
            passing: Passing::NONE,
        },
        Lane::Gpu,
        [rows],
        [out],
        [write],
    );
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    lower::check(&plan, &Arch(&Stateful)).unwrap();
    let seeds = Seeds {
        values: vec![out],
        states: vec![0],
        ..Seeds::default()
    };
    let derived = backward(&plan, &seeds).unwrap();
    lower::check(&derived.plan, &ArchBack(&Stateful, &Nothing)).unwrap();
}

#[test]
fn stages_that_add_to_one_parameter_or_state_add_latest_place_first_wherever_a_pass_moved_them() {
    // Parameters only: one matrix used by two independent stages.
    let tied = |plan: &mut StepPlan<Backend>, x, first, second| {
        for (sublayer, out) in [(0, first), (1, second)] {
            let at = plan.push(feed(sublayer), Lane::Gpu, [x], [out]);
            plan.train(at, [ParamUse::Part(0)]).unwrap();
        }
    };
    // States only: two readers of the step's part a trained stage wrote.
    let read = |plan: &mut StepPlan<Backend>, x, first, second| {
        let written = plan.value(ValueKind::Activation);
        let write = StateUse {
            state: 0,
            effect: Effect::Writes,
        };
        let reads = StateUse {
            state: 0,
            effect: Effect::ReadsStep,
        };
        let at = plan.push_stateful(
            Block::Attention {
                sublayer: 0,
                passing: Passing::NONE,
            },
            Lane::Gpu,
            [x],
            [written],
            [write],
        );
        plan.train(at, [ParamUse::Part(9)]).unwrap();
        plan.push_stateful(
            Block::Attention {
                sublayer: 1,
                passing: Passing::NONE,
            },
            Lane::Gpu,
            [x],
            [first],
            [reads],
        );
        plan.push_stateful(
            Block::Attention {
                sublayer: 2,
                passing: Passing::NONE,
            },
            Lane::Gpu,
            [x],
            [second],
            [reads],
        );
    };
    for (name, add) in [
        ("parameters", &tied as &dyn Fn(&mut _, _, _, _)),
        ("states", &read),
    ] {
        let plan = reordered(add);
        let sum = plan.stages().last().unwrap().outputs[0];
        let order = |plan: &StepPlan<Backend>| {
            let derived =
                backward(plan, &seeded(vec![sum])).unwrap_or_else(|e| panic!("{name}: {e}"));
            derived
                .plan
                .stages()
                .iter()
                .map(|s| s.origin)
                .collect::<Vec<_>>()
        };
        let mut moved = reordered(add);
        let n = moved.stages().len();
        moved.stages_mut().swap(n - 3, n - 2);
        // The same places, latest first, as if nothing had moved.
        assert_eq!(order(&moved), order(&plan), "{name}");
        assert!(order(&plan).windows(2).all(|w| w[0] >= w[1]), "{name}");
    }
}

#[test]
fn a_plan_whose_places_a_pass_broke_is_refused() {
    let (mut plan, _, out) = covered();
    // The trained feed now claims a later place than the one that reads it.
    plan.stages_mut()[1].origin = 7;
    assert_matches!(backward(&plan, &seeded(vec![out])), Err(Error::Contract(_)));
}

#[test]
fn a_seed_the_plan_neither_takes_nor_writes_is_refused() {
    let (mut plan, _, _) = covered();
    let orphan = plan.value(ValueKind::Activation);
    assert_matches!(
        backward(&plan, &seeded(vec![orphan])),
        Err(Error::Contract(_))
    );
}

/// A trained feed `x` read by a block a pass split into two stages of one place, the second reading the first's `part` and writing
/// `out`, with a trained feed of a later place reading `x` between them; and their fragment, which runs on `out`'s gradient.
struct Split {
    plan: StepPlan<Backend>,
    x: ValueId,
    part: ValueId,
    out: ValueId,
}

fn split_in_two() -> Split {
    split_in_two_with(&|_, _| {})
}

/// As [`split_in_two`], it and its fragment changed by `change` before the fragment is added.
fn split_in_two_with(change: &dyn Fn(&mut Fragment, &mut Split)) -> Split {
    use ValueKind::{Activation, Tokens};
    let mut plan = prefill();
    let tokens = plan.input(Tokens);
    let [embedded, x, part, other, out] = [Activation; 5].map(|kind| plan.value(kind));
    plan.push(Block::Embed, Lane::Gpu, [tokens], [embedded]);
    let at = plan.push(feed(0), Lane::Gpu, [embedded], [x]);
    plan.train(at, [ParamUse::Part(0)]).unwrap();
    plan.push(feed(1), Lane::Gpu, [x], [part]);
    let at = plan.push(feed(3), Lane::Gpu, [x], [other]);
    plan.train(at, [ParamUse::Part(3)]).unwrap();
    plan.push(feed(2), Lane::Gpu, [part], [out]);
    // The pass's two stages take the replaced block's place.
    plan.stages_mut()[2].origin = 2;
    plan.stages_mut()[3].origin = 3;
    plan.stages_mut()[4].origin = 2;
    let stage = |input: FragmentInput, output: FragmentOutput| FragmentStage {
        block: declared(vec![Activation], vec![Activation]),
        lane: Lane::Gpu,
        inputs: vec![input],
        outputs: vec![output],
        params: Vec::new(),
    };
    let mut fragment = Fragment {
        covers: vec![part, out],
        origin: 2,
        stages: vec![
            stage(FragmentInput::Gradient(out), FragmentOutput::Local(0)),
            stage(FragmentInput::Local(0), FragmentOutput::Contribution(x)),
        ],
    };
    let mut split = Split { plan, x, part, out };
    change(&mut fragment, &mut split);
    split.plan.validate().unwrap();
    split.plan.add_fragment(fragment);
    split
}

#[test]
fn a_fragment_runs_whole_on_its_outputs_gradient_or_not_at_all() {
    let Split { plan, x, out, .. } = split_in_two();
    let derived = backward(&plan, &seeded(vec![out])).unwrap();
    assert_eq!(
        derived
            .plan
            .stages()
            .iter()
            .map(|s| s.origin)
            .collect::<Vec<_>>(),
        [2, 2, 1]
    );
    assert!(derived.gradients.iter().any(|&(v, _)| v == x));

    // Its output's gradient absent: the later feed's alone reaches x.
    let Split { mut plan, x, .. } = split_in_two();
    let other = plan.stages()[3].outputs[0];
    let derived = backward(&plan, &seeded(vec![other])).unwrap();
    let gradient = derived.gradients.iter().find(|&&(v, _)| v == x).unwrap().1;
    assert_eq!(contributions(&derived.plan, gradient), [3]);
    // As when its output is read by a stage whose gradient is absent.
    let sum = plan.value(ValueKind::Activation);
    let out = plan.stages()[4].outputs[0];
    let add = plan.push(Block::Add, Lane::Gpu, [other, out], [sum]);
    plan.stages_mut()[add].origin = 4;
    assert!(backward(&plan, &seeded(vec![other])).is_ok());
}

#[test]
fn a_fragments_output_read_twice_by_one_stage_is_still_its_one_output() {
    let Split { mut plan, out, .. } = split_in_two();
    let sum = plan.value(ValueKind::Activation);
    let add = plan.push(Block::Add, Lane::Gpu, [out, out], [sum]);
    plan.stages_mut()[add].origin = 3;
    let derived = backward(&plan, &seeded(vec![sum])).unwrap();
    assert_eq!(
        contributions(
            &derived.plan,
            derived
                .gradients
                .iter()
                .find(|&&(v, _)| v == out)
                .unwrap()
                .1
        ),
        [3, 3]
    );
}

#[test]
fn a_fragment_comes_where_the_stages_it_covers_are_whatever_lies_between() {
    let Split {
        mut plan, x, out, ..
    } = split_in_two();
    // The other reader of x, of a later place, is physically between the covered stages: its backward comes first.
    let other = plan.stages()[3].outputs[0];
    let sum = plan.value(ValueKind::Activation);
    let add = plan.push(Block::Add, Lane::Gpu, [out, other], [sum]);
    plan.stages_mut()[add].origin = 4;
    let derived = backward(&plan, &seeded(vec![sum])).unwrap();
    let gradient = derived.gradients.iter().find(|&&(v, _)| v == x).unwrap().1;
    // The later feed's contribution, then the fragment's.
    assert_eq!(contributions(&derived.plan, gradient), [3, 2]);
}

#[test]
fn a_fragment_that_doesnt_stand_for_one_stateless_block_is_refused() {
    let refused = |seed: fn(&Split) -> ValueId, change: &dyn Fn(&mut Fragment, &mut Split)| {
        let split = split_in_two_with(change);
        assert_matches!(
            backward(&split.plan, &seeded(vec![seed(&split)])),
            Err(Error::Contract(_))
        );
    };
    let out = |split: &Split| split.out;
    // Also the embedding, of an earlier place.
    refused(out, &|fragment, split| {
        fragment.covers.push(split.plan.stages()[0].outputs[0]);
    });
    // A stage that uses a state's gradient.
    refused(out, &|fragment, _| {
        if let Block::Back(back) = &mut fragment.stages[0].block {
            back.states.push(GradientUse {
                state: 0,
                reads: true,
                adds_step: false,
                adds_kept: false,
            });
        }
    });
    // A covered stage that uses a state.
    refused(out, &|_, split| {
        split.plan.stages_mut()[2].states.push(StateUse {
            state: 0,
            effect: Effect::Writes,
        });
    });
    // A contribution to the embedding's rows, which no covered stage reads.
    refused(out, &|fragment, split| {
        fragment.stages[1].outputs[0] =
            FragmentOutput::Contribution(split.plan.stages()[0].outputs[0]);
    });
    // A contribution to x, which the covered stage reads without a gradient.
    refused(out, &|_, split| {
        let mut grads = feed(1).grads();
        grads.differentiable[0] = false;
        split.plan.declare(2, grads).unwrap();
    });
    // The gradients of two values.
    refused(out, &|fragment, split| {
        fragment.stages[0].inputs[0] = FragmentInput::Gradient(split.part);
        fragment.stages[1].inputs[0] = FragmentInput::Gradient(split.out);
    });
    // A covered value besides its output read outside it, or seeded.
    refused(out, &|_, split| {
        let best = split.plan.value(ValueKind::Tokens);
        let at = split
            .plan
            .push(Block::Best, Lane::Gpu, [split.part], [best]);
        split.plan.stages_mut()[at].origin = 3;
    });
    for inputs in [[1, 0], [0, 1]] {
        refused(out, &move |_, split| {
            let read = inputs.map(|n| [split.out, split.part][n]);
            let sum = split.plan.value(ValueKind::Activation);
            let at = split.plan.push(Block::Add, Lane::Gpu, read, [sum]);
            split.plan.stages_mut()[at].origin = 3;
        });
    }
    refused(|split| split.part, &|_, _| {});
    // Its output read by a stage of its own place, which backward would visit after it.
    refused(out, &|_, split| {
        let best = split.plan.value(ValueKind::Tokens);
        let at = split.plan.push(Block::Best, Lane::Gpu, [split.out], [best]);
        split.plan.stages_mut()[at].origin = 2;
    });
}

#[test]
fn captures_are_kept_by_their_forward_stages_place_and_key_and_taken_once() {
    let Layer {
        mut plan, stats, ..
    } = layer();
    // The exit at the feed's origin, as a pass's replacements share theirs: captures are kept by place, not origin.
    plan.stages_mut()[3].origin = plan.stages()[2].origin;
    let seeds = Seeds {
        values: vec![stats],
        ..Seeds::default()
    };
    let derived = backward(&plan, &seeds).unwrap();
    // Each backward names its forward stage's place: the feed is the plan's third stage.
    let of_feed = (derived.plan.stages().iter()).find_map(|s| match &s.block {
        Block::Back(back) if back.of == feed(0) => back.forward,
        _ => None,
    });
    assert_eq!(of_feed, Some(2));
    let [gate, up] =
        ["parts.0.gate", "parts.0.up"].map(|p| ParamKey::Term(ProductKey::parse(p).unwrap()));
    let mut captures = Captures::<Backend>::new(&derived.plan, &[gate.clone(), up.clone()]);
    assert_eq!(captures.wanted(2).count(), 2);
    // The embedding and the entry have no backward: nothing of theirs is wanted.
    assert_eq!(captures.wanted(0).count(), 0);
    assert_eq!(captures.wanted(1).count(), 0);
    let [kept, again, apart] = [(); 3].map(|()| Buffer::new());
    let [kept_id, apart_id] = [kept.id(), apart.id()];
    assert_matches!(
        captures.put(0, gate.clone(), Buffer::new()),
        Err(Error::Contract(_))
    );
    captures.put(2, gate.clone(), kept).unwrap();
    assert_matches!(
        captures.put(2, gate.clone(), again),
        Err(Error::Contract(_))
    );
    // The same key at another stage of the same origin is apart.
    captures.put(3, gate.clone(), apart).unwrap();
    let taken = captures.take(2);
    assert_eq!(taken.len(), 1);
    assert_eq!(taken[&gate].id(), kept_id);
    assert!(captures.take(2).is_empty());
    assert_eq!(captures.take(3)[&gate].id(), apart_id);
    assert_eq!(captures.counts(), [2, 2]);
}

#[test]
fn the_states_between_chunks_are_those_any_chunks_plan_reaches() {
    // A trained feed, then a writer of state 0, or the writer first: a chunk of the second alone passes no gradient back.
    let chunk = |trained_first: bool| {
        let mut plan = prefill();
        let rows = plan.input(ValueKind::Activation);
        let (mid, out) = (
            plan.value(ValueKind::Activation),
            plan.value(ValueKind::Activation),
        );
        let write = StateUse {
            state: 0,
            effect: Effect::Writes,
        };
        let block = Block::Attention {
            sublayer: 1,
            passing: Passing::NONE,
        };
        if trained_first {
            let at = plan.push(feed(0), Lane::Gpu, [rows], [mid]);
            plan.train(at, [ParamUse::Part(0)]).unwrap();
            plan.push_stateful(block, Lane::Gpu, [mid], [out], [write]);
        } else {
            plan.push_stateful(block, Lane::Gpu, [rows], [mid], [write]);
            let at = plan.push(feed(0), Lane::Gpu, [mid], [out]);
            plan.train(at, [ParamUse::Part(0)]).unwrap();
        }
        plan
    };
    let (full, tail) = (chunk(true), chunk(false));
    assert_eq!(between_chunks(&[&tail]).unwrap(), Vec::<u16>::new());
    assert_eq!(between_chunks(&[&full]).unwrap(), [0]);
    assert_eq!(between_chunks(&[&full, &tail]).unwrap(), [0]);
    // The tail after a full chunk reads its kept rows' gradient.
    let between = between_chunks(&[&full, &tail]).unwrap();
    let seeds = Seeds::chunk(&tail, Vec::new(), &between, (true, true));
    assert_eq!(seeds.kept, [0]);
}

/// Marks stage `at` of `plan` to run again for its backward.
fn mark_again(plan: &mut StepPlan<Backend>, at: usize) {
    let grads = Grads {
        again: true,
        ..plan.stages()[at].grads.clone()
    };
    plan.declare(at, grads).unwrap();
}

#[test]
fn a_stage_run_again_comes_right_before_the_first_that_reads_it_and_what_it_reads_is_kept() {
    let Layer {
        mut plan,
        stats,
        mut read,
    } = layer();
    mark_again(&mut plan, 1);
    let entry = plan.stages()[1].clone();
    let derived = backward(&plan, &seeded(vec![stats])).unwrap();

    // The exit's backward is the first to read what the entry wrote, its mix.
    let stages = derived.plan.stages();
    let again: Vec<usize> = (0..stages.len())
        .filter(|&at| stages[at].block == entry.block)
        .collect();
    let [again] = again[..] else {
        panic!("run again {} times", again.len())
    };
    assert_matches!(&stages[again + 1].block, Block::Back(back) if back.of == Block::ResidualExit { sublayer: 0 });
    assert_eq!(stages[again].origin, entry.origin);
    // Both of its outputs are read: the mix there, the input by the feed's backward.
    let [input, mix] = stages[again].outputs[..] else {
        panic!("an input and a mix")
    };
    assert!(stages[again + 1].inputs.contains(&mix));
    assert!(stages.last().unwrap().inputs.contains(&input));

    // Its outputs aren't kept. Its streams are, once, for it and the exit.
    for output in &entry.outputs {
        assert!(read.remove(output));
    }
    let saved: BTreeSet<_> = derived.saved.iter().map(|&(forward, _)| forward).collect();
    assert_eq!((saved.len(), &saved), (derived.saved.len(), &read));
}

#[test]
fn a_stage_that_takes_more_than_the_device_a_state_or_a_parameter_isnt_run_again() {
    let refused = |plan: &StepPlan<Backend>, stats: ValueId, at: usize| {
        let refused = backward(plan, &seeded(vec![stats]));
        assert_matches!(
            refused,
            Err(Error::Contract(cause)) if matches!(
                cause.source().and_then(|e| e.downcast_ref()),
                Some(&BackwardError::Again { at: found, .. }) if found == at
            )
        );
    };
    // A router, whose route lands on the host.
    let Layer {
        mut plan, stats, ..
    } = layer();
    let input = plan.stages()[2].inputs[0];
    let route = plan.value(ValueKind::Route);
    let router = Block::Router {
        layer: 0,
        tokens: false,
        rows: None,
    };
    let at = plan.push(router, Lane::Gpu, [input], [route]);
    mark_again(&mut plan, at);
    refused(&plan, stats, at);
    // An entry that uses a state, and one that trains.
    let Layer {
        mut plan, stats, ..
    } = layer();
    mark_again(&mut plan, 1);
    plan.stages_mut()[1].states = vec![StateUse {
        state: 0,
        effect: Effect::Writes,
    }];
    refused(&plan, stats, 1);
    plan.stages_mut()[1].states.clear();
    plan.train(1, [ParamUse::Part(0)]).unwrap();
    refused(&plan, stats, 1);
}

/// Parts of a feed each, those of `trained` training: embed, then each part's entry, feed and exit, then merge and statistics; and the
/// statistics. The entries run again if `again`.
fn parts(trained: &[bool], again: bool) -> (StepPlan<Backend>, ValueId) {
    use ValueKind::{Activation, Mix, Tokens};
    let mut plan = prefill();
    let (tokens, targets) = (plan.input(Tokens), plan.input(Tokens));
    let mut streams = plan.value(Activation);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [streams]);
    for (part, &trains) in (0..).zip(trained) {
        let [input, mix, out, next] =
            [Activation, Mix, Activation, Activation].map(|kind| plan.value(kind));
        let entry = Block::ResidualEnter {
            sublayer: part,
            previous: false,
        };
        let at = plan.push(entry, Lane::Gpu, [streams], [input, mix]);
        if again {
            mark_again(&mut plan, at);
        }
        let at = plan.push(feed(part), Lane::Gpu, [input], [out]);
        if trains {
            plan.train(at, [ParamUse::Part(part)]).unwrap();
        }
        let exit = Block::ResidualExit { sublayer: part };
        plan.push(exit, Lane::Gpu, [streams, out, mix], [next]);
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

/// The forward stages whose backwards each segment of `plan` holds, by place, as `cuts` end them.
fn segments(plan: &StepPlan<Backend>, cuts: &[Cut]) -> Vec<Vec<u32>> {
    let ends = cuts.iter().map(|cut| cut.stage());
    let ends = ends.chain([plan.stages().len()]);
    let mut start = 0;
    ends.map(|end| {
        let stages = &plan.stages()[start..end];
        start = end;
        let backs = stages.iter().filter(|s| matches!(s.block, Block::Back(_)));
        backs.map(|s| s.origin).collect()
    })
    .collect()
}

#[test]
fn a_training_plan_is_cut_where_one_parts_work_ends() {
    // The forward: a part begins with its entry, the embedding goes with the first, and the merge begins the end.
    let (plan, _) = parts(&[true; 3], false);
    let cuts = part_cuts(&plan, &plan);
    assert_eq!(cuts, [4, 7, 10].map(Cut::Submit));

    // Its backward, the same whether an entry's outputs are kept or made again: a segment of the end, then one a part, last first.
    // The first part's entry has none, as nothing below it trains; the middle one's feed trains nothing in the second case, and
    // still passes the gradient on; nothing below the last part trains in the third, so it alone has a backward.
    let cases: [(&[bool], &[&[u32]]); 3] = [
        (&[true; 3], &[&[11, 10], &[9, 8, 7], &[6, 5, 4], &[3, 2]]),
        (
            &[true, false, true],
            &[&[11, 10], &[9, 8, 7], &[6, 5, 4], &[3, 2]],
        ),
        (&[false, false, true], &[&[11, 10], &[9, 8]]),
    ];
    for (trained, want) in cases {
        for again in [false, true] {
            let (plan, stats) = parts(trained, again);
            let derived = backward(&plan, &seeded(vec![stats])).unwrap();
            let cuts = part_cuts(&plan, &derived.plan);
            assert_eq!(segments(&derived.plan, &cuts), want, "{trained:?}, {again}");

            // A sum, and a stage run again, are in the segment of what reads them.
            let ends: Vec<usize> = cuts.iter().map(|cut| cut.stage()).collect();
            for (at, stage) in derived.plan.stages().iter().enumerate() {
                if matches!(stage.block, Block::Back(_)) {
                    continue;
                }
                let read = (derived.plan.stages().iter())
                    .position(|s| s.inputs.iter().any(|v| stage.outputs.contains(v)))
                    .unwrap();
                let segment = |at: usize| ends.partition_point(|&end| end <= at);
                assert_eq!(segment(at), segment(read), "{}", stage.block.name());
            }
        }
    }
}

#[test]
fn sums_after_the_last_backward_stay_in_its_segment() {
    use ValueKind::Activation;
    let (plan, stats) = parts(&[true; 2], false);
    let mut derived = backward(&plan, &seeded(vec![stats])).unwrap().plan;
    let before = part_cuts(&plan, &derived);
    let [a, b] = [Activation; 2].map(|kind| derived.input(kind));
    let sum = derived.value(Activation);
    let block = Block::GradSum {
        kind: Activation,
        parts: 2,
    };
    derived.push(block, Lane::Gpu, [a, b], [sum]);
    assert_eq!(part_cuts(&plan, &derived), before);

    // Nothing to cut in a plan without stages.
    assert_eq!(part_cuts(&plan, &prefill()), []);
}
