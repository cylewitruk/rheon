//! Static pass composition.

use std::{
    assert_matches,
    sync::atomic::{AtomicUsize, Ordering},
};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture, Backend as _, Dense, Error, ExpertCatalog, Experts, NoExpert, RecordArithmetic,
    Result, Sequence, SequenceState, Set, Step,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
};
use rheon_plan::{Pass, Takes};

/// Appends a router stage for `layer`.
struct AddRouter(u16);
impl<B: rheon_core::Backend> Pass<B> for AddRouter {
    type Lower<'a, X: Experts> = ();

    fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> Self::Lower<'a, X> {}

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        let x = plan.input(ValueKind::Activation);
        let route = plan.value(ValueKind::Route);
        plan.push(
            Block::Router {
                layer: self.0,
                tokens: false,
            },
            Lane::Gpu,
            [x],
            [route],
        );
        Ok(())
    }
}

/// Counts runs.
struct Count<'a>(&'a AtomicUsize);
impl<B: rheon_core::Backend> Pass<B> for Count<'_> {
    type Lower<'a, X: Experts>
        = ()
    where
        Self: 'a;

    fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> Self::Lower<'a, X> {}

    fn run(&self, _: &mut StepPlan<B>) -> Result<()> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn decode() -> StepPlan<Backend> {
    StepPlan::new(StepShape::Decode { sequences: 1 })
}

#[test]
fn unit_pass_is_identity() {
    let mut plan = decode();
    let tokens = plan.input(ValueKind::Tokens);
    let h = plan.value(ValueKind::Activation);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [h]);
    ().run(&mut plan).unwrap();
    assert_eq!(plan.stages().len(), 1);
}

#[test]
fn tuple_runs_passes_in_order() {
    let runs = AtomicUsize::new(0);
    let mut plan = decode();
    (AddRouter(0), Count(&runs), AddRouter(1))
        .run(&mut plan)
        .unwrap();
    let layers: Vec<_> = plan
        .stages()
        .iter()
        .map(|s| match s.block {
            Block::Router { layer, .. } => layer,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(layers, [0, 1]);
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    plan.validate().unwrap();
}

/// Appends its block, which makes a row of a row, to the plan's last value. Its lowerer is itself: for that block alone, each value
/// as its function makes it.
struct Maps(Block, fn(f32) -> f32);

impl<B: rheon_core::Backend> Pass<B> for Maps {
    type Lower<'a, X: Experts> = &'a Self;

    fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> &'a Self {
        self
    }

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        let last = plan.stages().last().map(|stage| stage.outputs[0]);
        let x = last.unwrap_or_else(|| plan.input(ValueKind::Activation));
        let y = plan.value(ValueKind::Activation);
        plan.push(self.0.clone(), Lane::Gpu, [x], [y]);
        Ok(())
    }
}

impl<X: Experts> Takes<X> for Maps {}

impl<S: SequenceState> Lower<Backend, S> for Maps {
    fn owns(&self, block: &Block) -> bool {
        *block == self.0
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, S>) -> Result<()> {
        let x = cx.values.buffer(stage.inputs[0])?.to_f32s();
        let y: Vec<f32> = x.into_iter().map(self.1).collect();
        let y = Bound::Buffer(Buffer::from_f32s(&y));
        cx.values.bind(stage.outputs[0], y)
    }
}

/// A model without blocks of its own, or experts.
struct Bare;

impl Architecture<Backend> for Bare {
    type Config = ();
    type State = ();
    type Experts = Set<NoExpert, Dense, ()>;

    fn plan(&(): &(), _: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        Err(Error::Unsupported("planned by the test"))
    }

    fn owns(&self, _: &Block) -> bool {
        false
    }

    fn lower(&self, stage: &Stage, _: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        Err(Error::Unsupported(stage.block.name()))
    }
}

/// Runs `plan`, lowered with `lowerers`, on the row `x`; returns its last value.
fn run(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    x: &[f32],
) -> Result<Vec<f32>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_f32s(x)))?;
    let mut sequence = Sequence::<(), Backend>::new(());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 1)?;
    step.encode(plan, lowerers, &mut values, &[&sequence])?;
    step.submit(&queue)?.finish(&mut [&mut sequence], &[1])?;
    let y = plan.stages().last().unwrap().outputs[0];
    Ok(values.buffer(y)?.to_f32s())
}

#[test]
fn a_tuple_of_passes_gives_a_tuple_of_lowerers_each_for_its_own_blocks() {
    let feed = Block::FeedForward {
        sublayer: 0,
        arithmetic: RecordArithmetic::default(),
    };
    let passes = (Maps(Block::Head, |v| v + 1.0), (), Maps(feed, |v| v * 2.0));
    let mut plan = decode();
    passes.run(&mut plan).unwrap();
    plan.validate().unwrap();
    let x = [1.0, -3.0];
    let lowerers = rheon_plan::lowerer::<Backend, Bare, _>(&passes, &Bare);
    assert_eq!(run(&plan, &lowerers, &x).unwrap(), [4.0, -4.0]);
    // One pass's lowerer doesn't lower another's block, and the model's none.
    let (first, (), last) = &passes;
    let lowerers = rheon_plan::lowerer::<Backend, Bare, _>(first, &Bare);
    let refused = run(&plan, &lowerers, &x);
    assert_matches!(refused, Err(Error::Unsupported("feed-forward")));
    let lowerers = rheon_plan::lowerer::<Backend, Bare, _>(last, &Bare);
    assert_matches!(run(&plan, &lowerers, &x), Err(Error::Unsupported("head")));
    let refused = run(&plan, &(Arch(&Bare),), &x);
    assert_matches!(refused, Err(Error::Unsupported("head")));
}
