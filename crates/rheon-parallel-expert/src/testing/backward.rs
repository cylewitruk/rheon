//! Every trained stage of a prompt has a backward, on one rank and, where its plan has experts, on several; and each gradient sums
//! the same contributions in the same order on every count of ranks.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use rheon_core::{
    Architecture, Backend, ParamUse,
    ir::{Backward, Block, PlanCtx, Seeds, Stage, StepPlan, StepShape, ValueId, backward},
    pass::Pass as _,
};
use rheon_sched_single::testing::Loaded;
use rheon_transport::inproc::{self, Requester};

use super::{Trained, layers};
use crate::{ExpertParallel, Placement};

/// For each forward value with a gradient in `derived`, the places of its contributions, in the order they are added.
fn sums<B: Backend>(derived: &Backward<B>) -> BTreeMap<ValueId, Vec<u32>> {
    let stages = derived.plan.stages();
    let made = |v| {
        (stages.iter())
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

/// Marks every attention, feed and block of experts of `plan` as trained, and returns the places of those before `draft`.
fn train_all<B: Backend>(plan: &mut StepPlan<B>, draft: u32) -> BTreeSet<u32> {
    let uses: Vec<_> = (plan.stages().iter().enumerate())
        .filter_map(|(at, stage)| {
            let used = match stage.block {
                Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } => {
                    ParamUse::Part(sublayer)
                }
                Block::Moe { layer, .. } => ParamUse::Experts(layer),
                _ => return None,
            };
            Some((at, used))
        })
        .collect();
    let mut trunk = BTreeSet::new();
    for (at, used) in uses {
        plan.train(at, [used]).unwrap();
        let origin = plan.stages()[at].origin;
        if origin < draft {
            trunk.insert(origin);
        }
    }
    trunk
}

/// Every trained stage of a prompt's trunk has a backward, on one rank and, where the plan has experts, on two and three; the
/// layer that guesses the next token, if the model has one, and the embedding have none; and each gradient sums the same
/// contributions, in the same order, on every count of ranks. Its plans have experts and a layer that guesses where the subject says.
pub fn every_trained_stage_of_a_prompt_has_a_backward_on_one_rank_and_several<S: Trained>(
    subject: &S,
) {
    let Loaded {
        backend,
        model,
        config,
        ..
    } = subject.model();
    let experts: BTreeMap<u16, usize> = (model.experts()).map_or_else(BTreeMap::new, |catalog| {
        layers(catalog).into_iter().collect()
    });
    assert_eq!(!experts.is_empty(), S::EXPERTS, "the model's experts");
    let counts: &[u16] = if S::EXPERTS { &[1, 2, 3] } else { &[1] };
    let mut one = None;
    for &ranks in counts {
        let shape = StepShape::Prefill { tokens: 4 };
        let mut plan = S::Model::plan(&config, shape, &mut PlanCtx::new(&*backend)).unwrap();
        // Where the layer that guesses begins, if there is one.
        let draft = (plan.stages().iter())
            .find(|s| matches!(s.block, Block::DraftInput))
            .map_or(u32::MAX, |s| s.origin);
        assert_eq!(draft < u32::MAX, S::DRAFTS, "a layer that guesses");
        let moe = |s: &Stage| matches!(s.block, Block::Moe { .. });
        assert_eq!(
            plan.stages().iter().any(moe),
            S::EXPERTS,
            "blocks of experts"
        );
        let trunk = train_all(&mut plan, draft);
        if ranks > 1 {
            // Each layer's experts dealt round the ranks; a layer whose experts are all on one rank stays whole.
            let owners: BTreeMap<u16, Vec<u16>> = (plan.stages().iter())
                .filter_map(|s| match s.block {
                    Block::Moe { layer, .. } => {
                        let owners =
                            (0..experts[&layer]).map(|e| u16::try_from(e).unwrap() % ranks);
                        Some((layer, owners.collect()))
                    }
                    _ => None,
                })
                .collect();
            let parts = |layer: &u16| owners[layer].iter().collect::<BTreeSet<_>>().len();
            let split = owners.keys().filter(|&layer| parts(layer) > 1).count();
            let whole = owners.len() - split;

            let placement = Placement::new(0, owners.clone());
            let links = (1..ranks).map(|rank| (rank, inproc::link().0)).collect();
            let pass: ExpertParallel<_, _, Requester, ()> =
                ExpertParallel::<_, <S::Model as Architecture<_>>::Experts, _, _>::new(
                    Arc::clone(&backend),
                    placement,
                    links,
                    (),
                );
            pass.run(&mut plan).unwrap();

            // Each split layer is dispatched to as many parts as ranks own its experts, its backward the pass's fragment.
            assert_eq!(
                plan.stages().iter().filter(|s| moe(s)).count(),
                whole,
                "{ranks} ranks: blocks left whole"
            );
            for stage in plan.stages() {
                if let Block::Dispatch { layer, parts: got } = stage.block {
                    assert_eq!(
                        usize::from(got),
                        parts(&layer),
                        "{ranks} ranks: layer {layer}"
                    );
                }
            }
            assert_eq!(plan.fragments().len(), split, "{ranks} ranks: fragments");
        }
        // The trunk's head scores; the layer that guesses has no seed here.
        let head = (plan.stages().iter())
            .find(|s| s.block == Block::Head && s.origin < draft)
            .unwrap();
        let seeds = Seeds {
            values: head.outputs.clone(),
            ..Seeds::default()
        };
        let derived = backward(&plan, &seeds).unwrap();
        let backs = || {
            (derived.plan.stages().iter()).filter_map(|s| match &s.block {
                Block::Back(back) => Some((s.origin, &back.of)),
                _ => None,
            })
        };
        let with_back: BTreeSet<u32> = backs().map(|(origin, _)| origin).collect();
        assert!(
            trunk.is_subset(&with_back),
            "{ranks} ranks: {trunk:?} not in {with_back:?}"
        );
        assert!(
            with_back.iter().all(|&o| o < draft),
            "{ranks} ranks: a backward of the layer that guesses"
        );
        assert!(
            backs().all(|(_, of)| *of != Block::Embed),
            "{ranks} ranks: a backward of the embedding"
        );
        let each = sums(&derived);
        match &one {
            None => one = Some(each),
            Some(one) => assert_eq!(&each, one, "{ranks} ranks"),
        }
    }
}
