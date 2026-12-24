//! What a guesser of experts is shown of the rows a layer's router read, as the pass splits the layer: those rows by what they are,
//! where a router says what it reads; and, of the ranks that serve, what each acknowledged, checked layer by layer as each plan has
//! them, whether it can be shown them before whether its gates fit them.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, DType, Dense, Expert, Guesses, Need, Observing, RecordArithmetic, Result, Set,
    ir::{Block, Lane, Observed, StepPlan, StepShape, ValueId, ValueKind},
    pass::Pass as _,
};
use rheon_parallel_expert::{
    Acknowledged, ExpertParallel, Linked, ObservationError, Peers, Placement,
};
use rheon_testing::cause;
use rheon_transport::inproc::{self, Requester, Server};

struct Kind;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Unsupported gate shape.
    #[error("no gate of {rows:?}")]
    Gate {
        /// Number of rows.
        rows: Activations,
    },
}

impl Expert for Kind {
    type Params = usize;

    fn shapes(n: &usize) -> Vec<[usize; 2]> {
        vec![[*n, *n]]
    }

    fn activations(n: &usize) -> Activations {
        rows(*n)
    }
}

type Experts = Set<Kind, Dense, ()>;

/// Rows of `width` values of `f32`.
const fn rows(width: usize) -> Activations {
    Activations {
        dtype: DType::F32,
        width,
    }
}

/// The experts' rows.
const EXPERTS: Activations = rows(8);

/// A guesser that guesses if `on`, observes as `observing` says, and can't score the rows of the layers in `refuses`.
struct Shown {
    on: bool,
    observing: Observing,
    refuses: BTreeSet<u16>,
}

impl Shown {
    fn rows() -> Self {
        Self {
            on: true,
            observing: ROWS,
            refuses: BTreeSet::new(),
        }
    }
}

impl Guesses for Shown {
    fn on(&self) -> bool {
        self.on
    }

    fn observing(&self) -> Observing {
        self.observing
    }

    fn accepts(&self, layer: u16, rows: Activations) -> Result<()> {
        if self.refuses.contains(&layer) {
            return Err(rheon_core::Error::request(FixtureError::Gate { rows }));
        }
        Ok(())
    }
}

/// Observes the router's rows.
const ROWS: Observing = Observing {
    router_input: true,
    picks: Need::No,
};

/// How a layer's route comes to its experts.
#[derive(Clone, Copy)]
enum Routed {
    /// From a router that reads the experts' rows.
    OnTheirRows,
    /// From a router that reads other rows, of this type.
    OnOthers(Activations),
    /// From a router that doesn't say what it reads.
    Undescribed,
    /// From a router that reads tokens beside the experts' rows.
    ByTokens,
    /// As an input of the step.
    Given,
}

/// A plan of `layers`, each a layer of experts on rows `x`, routed as its entry says. Its rows, and each layer's routed rows.
fn plan(layers: &[Routed]) -> (StepPlan<Backend>, ValueId, Vec<ValueId>) {
    let mut plan = StepPlan::new(StepShape::Decode { sequences: 2 });
    let x = plan.input(ValueKind::Activation);
    let tokens = plan.input(ValueKind::Tokens);
    let other = plan.input(ValueKind::Activation);
    let mut outputs = Vec::new();
    for (layer, &routed) in (0..).zip(layers) {
        let router = |rows, tokens| Block::Router {
            layer,
            tokens,
            rows,
        };
        let read = match routed {
            Routed::OnTheirRows => Some((router(Some(EXPERTS), false), vec![x])),
            Routed::OnOthers(rows) => Some((router(Some(rows), false), vec![other])),
            Routed::Undescribed => Some((router(None, false), vec![x])),
            Routed::ByTokens => Some((router(Some(EXPERTS), true), vec![x, tokens])),
            Routed::Given => None,
        };
        let route = if let Some((block, inputs)) = read {
            let route = plan.value(ValueKind::Route);
            plan.push(block, Lane::Gpu, inputs, [route]);
            route
        } else {
            plan.input(ValueKind::Route)
        };
        let out = plan.value(ValueKind::Activation);
        let moe = Block::Moe {
            layer,
            arithmetic: RecordArithmetic::default(),
            shared: false,
        };
        plan.push(moe, Lane::Gpu, [x, route], [out]);
        outputs.push(out);
    }
    (plan, other, outputs)
}

/// Each layer's own part, as `guesses` on the rank that routes splits `plan` over `ranks` ranks, each layer's experts taking turns,
/// with what the others acknowledged if they did: its operands and what it shows the guesser.
fn split<G: Guesses>(
    plan: &mut StepPlan<Backend>,
    (ranks, layers): (u16, u16),
    guesses: G,
    acknowledged: Option<BTreeMap<u16, Acknowledged>>,
) -> Result<Vec<(Vec<ValueId>, Observed)>> {
    let owners = (0..layers)
        .map(|layer| (layer, (0..4).map(|expert| expert % ranks).collect()))
        .collect();
    let placement = Placement::new(0, owners);
    let (links, servers): (BTreeMap<u16, Requester>, Vec<Server>) = (1..ranks)
        .map(|rank| {
            let (requester, server) = inproc::link();
            ((rank, requester), server)
        })
        .unzip();
    let pass = ExpertParallel::<Backend, Experts, _, ()>::new(
        Arc::new(Backend::new()),
        placement,
        Arc::new(Linked::new(links)),
        (),
    )
    .guessing(guesses);
    if let Some(acknowledged) = acknowledged {
        let rows = (0..layers).map(|layer| (layer, EXPERTS)).collect();
        pass.told(Peers { acknowledged, rows })?;
    }
    pass.run(plan)?;
    drop(servers);
    let locals = plan.stages().iter().filter_map(|stage| match stage.block {
        Block::MoeLocal { observed, .. } => Some((stage.inputs.clone(), observed)),
        _ => None,
    });
    Ok(locals.collect())
}

/// Rank 1's acknowledgement: what it observes, and the layers it refuses.
fn of_rank_1(observing: Observing, refused: &[u16]) -> BTreeMap<u16, Acknowledged> {
    let refused = refused.iter().copied().collect();
    BTreeMap::from([(1, Acknowledged { observing, refused })])
}

#[test]
fn a_guesser_is_shown_the_rows_the_router_read_by_what_they_are() {
    // The experts' own rows: no other operand, so nothing lives longer.
    let (mut on_theirs, _, _) = plan(&[Routed::OnTheirRows]);
    let [(inputs, observed)] = split(&mut on_theirs, (1, 1), Shown::rows(), None)
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!(observed, Observed::X(EXPERTS));
    assert_eq!(inputs.len(), 2);

    // Other rows, as wide as the experts' but not theirs, of another type: a last operand, of the router's type, which carries no
    // gradient and which the backward doesn't read.
    let bf16 = Activations {
        dtype: DType::BF16,
        width: 8,
    };
    let (mut apart, other, _) = plan(&[Routed::OnOthers(bf16)]);
    let [(inputs, observed)] = split(&mut apart, (1, 1), Shown::rows(), None)
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!(observed, Observed::Apart(bf16));
    assert_eq!(inputs[2], other);
    let local = (apart.stages().iter())
        .find(|stage| matches!(stage.block, Block::MoeLocal { .. }))
        .unwrap();
    assert_eq!(local.grads.differentiable[1..], [false, false]);
    assert_eq!(local.grads.reads_inputs, [true, true, false]);

    // A route by tokens: its rows are shown, for later layers' routers.
    let (mut by_tokens, _, _) = plan(&[Routed::ByTokens]);
    let [(_, observed)] = split(&mut by_tokens, (1, 1), Shown::rows(), None)
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!(observed, Observed::X(EXPERTS));

    // A guesser that observes nothing of them is shown nothing, and the rows aren't an operand.
    let nothing = Shown {
        observing: Observing::NOTHING,
        ..Shown::rows()
    };
    let (mut apart, _, _) = plan(&[Routed::OnOthers(bf16)]);
    let [(inputs, observed)] = split(&mut apart, (1, 1), nothing, None)
        .unwrap()
        .try_into()
        .unwrap();
    assert_eq!((inputs.len(), observed), (2, Observed::No));
}

#[test]
fn a_guesser_that_must_be_shown_rows_no_router_describes_is_refused_naming_the_layer() {
    for routed in [Routed::Given, Routed::Undescribed] {
        let (mut given, _, _) = plan(&[Routed::OnTheirRows, routed]);
        let why = split(&mut given, (1, 2), Shown::rows(), None).unwrap_err();
        std::assert_matches!(cause(&why), ObservationError::Undescribed { layer: 1 });
    }
    // Without one, the layer splits as it did.
    let (mut given, _, _) = plan(&[Routed::Given]);
    let locals = split(&mut given, (2, 1), (), None).unwrap();
    assert_eq!(locals[0].1, Observed::No);
}

#[test]
fn a_guesser_is_held_to_the_rows_it_is_shown_only_once_it_can_be_shown_them() {
    // This rank's guesser refuses the rows of layer 1.
    let refusing = || Shown {
        refuses: BTreeSet::from([1]),
        ..Shown::rows()
    };
    let (mut both, _, _) = plan(&[Routed::OnTheirRows, Routed::OnTheirRows]);
    let why = split(&mut both, (1, 2), refusing(), None).unwrap_err();
    std::assert_matches!(cause(&why), FixtureError::Gate { .. });
    // Where the route is given, being shown nothing comes first.
    let (mut given, _, _) = plan(&[Routed::OnTheirRows, Routed::Given]);
    let why = split(&mut given, (1, 2), refusing(), None).unwrap_err();
    std::assert_matches!(cause(&why), ObservationError::Undescribed { layer: 1 });

    // One that guesses nothing is held to nothing, though it would refuse and the second layer's route is given: shown nothing.
    let off = Shown {
        on: false,
        ..refusing()
    };
    let (mut both, _, _) = plan(&[Routed::OnTheirRows, Routed::Given]);
    let locals = split(&mut both, (2, 2), off, None).unwrap();
    assert_eq!(locals.len(), 2);
    assert!(locals.iter().all(|(_, observed)| *observed == Observed::No));
}

#[test]
fn a_serving_ranks_guesser_is_checked_layer_by_layer_as_it_acknowledged() {
    let two = || plan(&[Routed::OnTheirRows, Routed::OnTheirRows]).0;
    let latent = || plan(&[Routed::OnTheirRows, Routed::OnOthers(rows(32))]).0;

    // Of two layers, only the later refused: refused, naming it.
    let why = split(&mut two(), (2, 2), (), Some(of_rank_1(ROWS, &[1]))).unwrap_err();
    std::assert_matches!(
        cause(&why),
        ObservationError::Score {
            peer: 1,
            layer: 1,
            width: 8,
            ..
        }
    );

    // A layer it refuses that the plan doesn't have, as an extra layer that runs only while drafting: no refusal.
    let (mut first, _, _) = plan(&[Routed::OnTheirRows]);
    split(&mut first, (2, 2), (), Some(of_rank_1(ROWS, &[1]))).unwrap();

    // Rows its requests don't carry: refused for that first, though its gates don't fit them either.
    let why = split(&mut latent(), (2, 2), (), Some(of_rank_1(ROWS, &[1]))).unwrap_err();
    std::assert_matches!(cause(&why), ObservationError::Rows { peer: 1, layer: 1 });

    // One that observes nothing, or only optional picks, isn't held to anything.
    let optional = Observing {
        router_input: false,
        picks: Need::Optional,
    };
    for observing in [Observing::NOTHING, optional] {
        split(
            &mut latent(),
            (2, 2),
            (),
            Some(of_rank_1(observing, &[0, 1])),
        )
        .unwrap();
    }

    // Whole routes, which only the rank that routes has, refused if required.
    let required = Observing {
        router_input: false,
        picks: Need::Required,
    };
    let why = split(&mut two(), (2, 2), (), Some(of_rank_1(required, &[]))).unwrap_err();
    std::assert_matches!(cause(&why), ObservationError::Whole { peer: 1 });

    // Not told: nothing of theirs is checked.
    split(&mut latent(), (2, 2), (), None).unwrap();
}

#[test]
fn the_routers_rows_are_the_experts_where_requests_carry_them() {
    // The router says it reads rows of another type than the experts read, though the same value: a description that is wrong.
    let mut plan = plan(&[Routed::OnTheirRows]).0;
    for stage in plan.stages_mut() {
        if let Block::Router { rows, .. } = &mut stage.block {
            *rows = Some(Activations {
                dtype: DType::F16,
                width: 8,
            });
        }
    }
    let why = split(&mut plan, (2, 1), (), Some(of_rank_1(ROWS, &[]))).unwrap_err();
    std::assert_matches!(cause(&why), ObservationError::Layout { layer: 0, .. });
}
