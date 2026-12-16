//! Static pass composition.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use common::Backend;
use rheon_core::{
    ExpertCatalog, Experts, Result,
    ir::{Block, Lane, StepPlan, StepShape, ValueKind},
    pass::Pass,
};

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
                rows: None,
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
