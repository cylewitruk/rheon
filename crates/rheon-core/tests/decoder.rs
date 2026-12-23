//! The step IR can describe hyper-connected residuals, layers without experts, shared experts and a draft that starts from
//! the backbone's final row.

mod common;

use std::{assert_matches, error::Error as _};

use common::Backend;
use rheon_core::{
    Error, RecordArithmetic,
    ir::{
        BindingError, Bindings, Block, Bound, Lane, Mix, Passing, PlanError, StepPlan, StepShape,
        ValueId, ValueKind,
    },
};

/// Builds a plan whose sublayers are joined by residual blocks.
struct Builder {
    plan: StepPlan<Backend>,
    streams: ValueId,
    input: ValueId,
    mix: ValueId,
    /// The sublayer entered last.
    sublayer: u16,
}

impl Builder {
    /// Starts at sublayer `first`, from streams that `make` produces.
    fn new(first: u16, make: impl FnOnce(&mut StepPlan<Backend>) -> ValueId) -> Self {
        let mut plan = StepPlan::new(StepShape::Decode { sequences: 1 });
        let streams = make(&mut plan);
        let enter = Block::ResidualEnter {
            sublayer: first,
            previous: false,
        };
        let [input, mix] = push(&mut plan, enter, &[streams]);
        Self {
            plan,
            streams,
            input,
            mix,
            sublayer: first,
        }
    }

    /// Pushes `block` on the current sublayer's input.
    fn sublayer(&mut self, block: Block) -> ValueId {
        let [output] = push(&mut self.plan, block, &[self.input]);
        output
    }

    /// Writes `output` back and enters sublayer `next`.
    fn step(&mut self, output: ValueId, next: u16) {
        let inputs = [self.streams, output, self.mix];
        [self.streams, self.input, self.mix] =
            push(&mut self.plan, Block::ResidualStep { next }, &inputs);
        self.sublayer = next;
    }

    /// Writes `output` back, merges the streams with norm `norm` and ends in the head. Returns the merged row.
    fn finish(mut self, output: ValueId, norm: u16) -> (StepPlan<Backend>, ValueId) {
        let inputs = [self.streams, output, self.mix];
        let exit = Block::ResidualExit {
            sublayer: self.sublayer,
        };
        let [streams] = push(&mut self.plan, exit, &inputs);
        let [row] = push(
            &mut self.plan,
            Block::ResidualMerge {
                norm,
                previous: false,
            },
            &[streams],
        );
        let [_logits] = push(&mut self.plan, Block::Head, &[row]);
        (self.plan, row)
    }
}

/// Appends `block` with fresh outputs.
fn push<const N: usize>(
    plan: &mut StepPlan<Backend>,
    block: Block,
    inputs: &[ValueId],
) -> [ValueId; N] {
    let outputs: Vec<_> = block
        .signature()
        .outputs
        .into_iter()
        .map(|kind| plan.value(kind))
        .collect();
    plan.push(block, Lane::Gpu, inputs, outputs.as_slice());
    outputs.try_into().expect("the block's outputs")
}

/// A dense layer, then a layer with routed and shared experts.
fn backbone() -> (StepPlan<Backend>, ValueId) {
    let mut b = Builder::new(0, |plan| {
        let tokens = plan.input(ValueKind::Tokens);
        let [streams] = push(plan, Block::Embed, &[tokens]);
        streams
    });
    let attention = b.sublayer(Block::Attention {
        sublayer: 0,
        passing: Passing::NONE,
    });
    b.step(attention, 1);
    let dense = b.sublayer(Block::FeedForward {
        sublayer: 1,
        arithmetic: RecordArithmetic::default(),
    });
    b.step(dense, 2);
    let attention = b.sublayer(Block::Attention {
        sublayer: 2,
        passing: Passing::NONE,
    });
    b.step(attention, 3);

    let route = b.sublayer(Block::Router {
        layer: 0,
        tokens: false,
        rows: None,
    });
    let input = b.input;
    let [routed] = push(
        &mut b.plan,
        Block::Moe {
            layer: 0,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        },
        &[input, route],
    );
    let shared = b.sublayer(Block::FeedForward {
        sublayer: 3,
        arithmetic: RecordArithmetic::default(),
    });
    let [sum] = push(&mut b.plan, Block::Add, &[routed, shared]);
    b.finish(sum, 0)
}

fn index(plan: &StepPlan<Backend>, block: &Block) -> usize {
    plan.stages()
        .iter()
        .position(|s| s.block == *block)
        .unwrap()
}

#[test]
fn a_decoder_with_dense_and_expert_layers_is_valid() {
    let (plan, row) = backbone();
    plan.validate().unwrap();

    // Routed and shared experts can overlap; their sum needs both.
    let routed = index(
        &plan,
        &Block::Moe {
            layer: 0,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        },
    );
    let shared = index(
        &plan,
        &Block::FeedForward {
            sublayer: 3,
            arithmetic: RecordArithmetic::default(),
        },
    );
    let add = index(&plan, &Block::Add);
    assert!(!plan.depends_on(routed, shared) && !plan.depends_on(shared, routed));
    assert!(plan.depends_on(add, routed) && plan.depends_on(add, shared));
    // Routed output first: the shared experts are added to the finished sum.
    assert_eq!(plan.producer(plan.stages()[add].inputs[0]), Some(routed));

    // The head reads the merged row, which a draft can read too.
    assert_eq!(plan.stages().last().unwrap().inputs, [row]);
}

#[test]
fn a_draft_starts_from_the_final_row_and_has_its_own_norm() {
    let mut b = Builder::new(0, |plan| {
        let row = plan.input(ValueKind::Activation);
        let next = plan.input(ValueKind::Tokens);
        let [joined] = push(plan, Block::DraftInput, &[row, next]);
        joined
    });
    let attention = b.sublayer(Block::Attention {
        sublayer: 0,
        passing: Passing::NONE,
    });
    b.step(attention, 1);
    let dense = b.sublayer(Block::FeedForward {
        sublayer: 1,
        arithmetic: RecordArithmetic::default(),
    });
    let (plan, _) = b.finish(dense, 1);
    plan.validate().unwrap();
    assert!(plan.stages().iter().any(|s| s.block
        == Block::ResidualMerge {
            norm: 1,
            previous: false
        }));
}

#[test]
fn fused_shared_experts_take_the_place_of_the_routed_block() {
    let (moe, fused) = (
        Block::Moe {
            layer: 0,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        },
        Block::MoeShared {
            layer: 0,
            routed: RecordArithmetic::default(),
            shared: RecordArithmetic::default(),
        },
    );
    assert_eq!(moe.signature(), fused.signature());
}

#[test]
fn a_mix_cannot_stand_in_for_an_activation() {
    let (mut plan, _) = backbone();
    let at = plan
        .stages()
        .iter()
        .position(|s| matches!(s.block, Block::ResidualExit { .. }))
        .unwrap();
    plan.stages_mut()[at].inputs.swap(1, 2);
    assert_matches!(plan.validate(), Err(Error::Contract(_)));
}

#[test]
fn a_route_and_the_rows_it_routes_cannot_change_places() {
    let (mut plan, _) = backbone();
    let moe = Block::Moe {
        layer: 0,
        arithmetic: RecordArithmetic::default(),
        shared: false,
    };
    let at = index(&plan, &moe);
    plan.stages_mut()[at].inputs.reverse();
    assert_matches!(plan.validate(), Err(Error::Contract(_)));
}

#[test]
fn a_value_cannot_be_read_before_it_is_written() {
    let (mut plan, row) = backbone();
    // The head reads the merged row before the merge writes it.
    let head = plan.stages_mut().pop().unwrap();
    assert_eq!((&head.block, &head.inputs[..]), (&Block::Head, &[row][..]));
    plan.stages_mut().insert(0, head);
    assert_matches!(plan.validate(), Err(Error::Contract(_)));
}

#[test]
fn a_mix_is_bound_as_itself() {
    let mut plan = StepPlan::<Backend>::new(StepShape::Decode { sequences: 1 });
    let mix = plan.input(ValueKind::Mix);
    let mut values = Bindings::new(&plan);
    values.bind(mix, Bound::Mix(Mix::Unit)).unwrap();
    assert_matches!(values.mix(mix), Ok(Mix::Unit));
    assert_matches!(values.buffer(mix), Err(Error::Contract(cause))
        if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(PlanError::Binding{value,source:BindingError::Buffer}) if *value==mix));
}
