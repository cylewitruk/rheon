//! A made-up model composed in code whose route picks by a table of tokens (`Parted<S, Table, W>`), the table its description's: it
//! gives the picks and scores of the same route made by hand, read whole and token by token, for several sequences in one step, and
//! for a router told other tokens than the model reads.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    CombineOrder, Dense, Drive, ExpertCatalog, Result, Sequence,
    ir::{Block, PlanCtx, StepShape, ValueKind},
    lower::Arch,
};
use rheon_decoder::spec::Difference;
use rheon_decoder::spec::ExpertSpecError;
use rheon_decoder::{
    Decoder, Gated, Landing, Never, NoDraft, NoTokens, Routed, Table,
    spec::{
        self, ComparedChoices as _, Composed, GatedSpec, OfScoresSpec, RouteChoice as _, RouteSpec,
        RoutedExperts, RoutesSpec, Spec, TokenTable, build_with,
    },
};
use rheon_experts::Resident;
use rheon_layers::{
    ffn::SwigluArithmetic,
    moe::{
        Normalize, OfScores, OfScoresParams, OnHost, Parted, PartedParams, PartedWeights, Sigmoid,
        Swiglu, Table as ByTable,
    },
    residual::Plain,
};
use rheon_mixers::Attention;
use rheon_testing::cause;

use made::{
    Experts, How,
    alone::{self, Alone, COUNT, HIDDEN, T, VOCAB},
    experts, run, store,
};

mod made;

const INNER: usize = 4;
const TOP: usize = 2;
const PROMPT: [u32; 3] = [3, 1, 4];

/// Picks by the token's table: each token's experts those after its number.
type Route = Parted<Sigmoid, ByTable, OfScores>;

/// The experts of `token`, as the table has them.
fn experts_of(token: usize) -> Vec<u16> {
    (0..TOP)
        .map(|at| u16::try_from((token + at) % COUNT).unwrap())
        .collect()
}

/// The table: every token's experts, in order.
fn table() -> Arc<[u16]> {
    (0..VOCAB).flat_map(experts_of).collect()
}

type Toy = Decoder<Alone, Backend, Routed<Backend, Experts, Route, Resident<Backend>>>;

/// The toy's model composed in code: attention is a choice it makes no part of.
type Choices =
    Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, Route>>;
type Built = spec::Built<Choices, Backend, Dense, Resident<Backend>>;

/// The toy made by hand, its router's picks the table's.
fn by_hand() -> Toy {
    let catalog = experts(alone::swiglu(INNER), COUNT);
    let route = PartedParams {
        dtype: T,
        logits: T,
        hidden: HIDDEN,
        experts: COUNT,
        top: TOP,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 1e-20,
            scale: 2.5,
            to: Some(T),
        },
        order: CombineOrder::ExpertId,
    };
    let router = PartedWeights {
        matrix: Buffer::from_f32s(&alone::router()),
        bias: None,
        pick: table(),
        eligible: Vec::new(),
    };
    let made = Routed {
        store: store(&catalog, COUNT),
        catalog,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    };

    Decoder::with_experts(Arc::new(Backend::new()), (), alone::loaded(), made).unwrap()
}

/// The toy's route, described, picking by `table`.
fn route(table: TokenTable) -> RouteSpec<OfScoresSpec, TokenTable> {
    RouteSpec {
        rounded: true,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 1e-20,
            scale: 2.5,
            rounded: true,
        },
        pick: table,
    }
}

/// The toy described, its route picking by `table`.
fn described(table: TokenTable) -> Spec<Choices> {
    let routes = RoutesSpec {
        experts: COUNT,
        top: TOP,
        route: route(table),
    };
    let expert = GatedSpec {
        names: ["gate", "up", "down"].map(String::from),
        ..GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
    };
    alone::described(routes, expert, None)
}

/// The model that [`described`] describes, picking by `table`, its experts all held.
fn composed(table: TokenTable) -> Result<Built> {
    let file = alone::swiglu_tensors(&alone::swiglu(INNER));
    let resolved = described(table).resolve()?.typed(&Dense, &file)?;
    let mut catalog: ExpertCatalog<Experts> = ExpertCatalog::default();
    for (names, params) in resolved.experts()? {
        catalog.add_held(&Dense, &file, params, &names)?;
    }
    let catalog = Arc::new(catalog);
    let store = alone::held(&catalog, &file);
    build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        &file,
        (catalog, store),
    )
}

/// What a step of `model` gives: each row's picks, as its routes land, and the bits of its scores. Each of `sequences` reads as many of
/// `tokens`, a decode of one each, else a prompt; the router reads `told` in their place, if given.
fn step<A: Drive<Backend, Landing = Landing<Never>>>(
    (model, config): (&A, &A::Config),
    sequences: &mut [&mut Sequence<A::State, Backend>],
    tokens: &[u32],
    told: Option<&[u32]>,
) -> (Vec<Vec<u16>>, Vec<u32>) {
    let each = tokens.len() / sequences.len();
    let shape = match each {
        1 => StepShape::Decode {
            sequences: sequences.len(),
        },
        _ => StepShape::Prefill { tokens: each },
    };

    // The router told other tokens, by an input of their own, which the step binds last.
    let mut plan = A::plan(config, shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    if told.is_some() {
        let other = plan.input(ValueKind::Tokens);
        for stage in plan.stages_mut() {
            if matches!(stage.block, Block::Router { .. }) {
                stage.inputs[1] = other;
            }
        }
        plan.validate().unwrap();
    }
    let how = How {
        pinned: true,
        targets: told,
        ..How::default()
    };
    let ran = run(model, &Arch(model), plan, (sequences, tokens), &how);

    let (_, landings) = model.cuts(&ran.plan);
    let picks = landings.iter().flat_map(|landing| {
        let Landing::Route(boundary) = landing else {
            unreachable!("only routes land");
        };
        let route = ran.values.route(boundary.route).unwrap();
        route
            .rows
            .iter()
            .map(|row| row.ids.clone())
            .collect::<Vec<_>>()
    });
    (picks.collect(), ran.scores())
}

#[test]
fn a_route_by_a_table_of_tokens_composed_in_code_is_the_one_made_by_hand() {
    let model = composed(TokenTable::given(table())).unwrap();
    let toy = by_hand();
    let (model, toy) = ((&model, model.config()), (&toy, toy.config()));
    let fresh = |model: &Built| Sequence::new(model.state().unwrap());
    let fresh_toy = |toy: &Toy| Sequence::new(toy.state().unwrap());

    // Read whole: the table's picks, and the hand-built route's scores.
    let (picked, scores) = step(model, &mut [&mut fresh(model.0)], &PROMPT, None);
    let want: Vec<Vec<u16>> = PROMPT.iter().map(|&t| experts_of(t as usize)).collect();
    assert_eq!(picked, want);
    let by_hand = step(toy, &mut [&mut fresh_toy(toy.0)], &PROMPT, None);
    assert_eq!((&picked, &scores), (&by_hand.0, &by_hand.1));

    // Decoded token by token, the same picks and scores.
    let mut one = fresh(model.0);
    let decoded: Vec<_> = (PROMPT.iter())
        .map(|&token| step(model, &mut [&mut one], &[token], None))
        .collect();
    assert_eq!(
        decoded.iter().flat_map(|d| d.0.clone()).collect::<Vec<_>>(),
        want
    );
    assert_eq!(
        decoded.iter().flat_map(|d| d.1.clone()).collect::<Vec<_>>(),
        scores
    );

    // Two sequences in one step, whose router is told other tokens, of other experts: the picks of those, as made by hand.
    let [mut a, mut b] = [(); 2].map(|()| fresh(model.0));
    let got = step(model, &mut [&mut a, &mut b], &[3, 1], Some(&[6, 4]));
    assert_eq!(got.0, [experts_of(6), experts_of(4)]);
    assert_ne!(got.0, [experts_of(3), experts_of(1)]);
    assert_ne!(experts_of(6), experts_of(4));
    let [mut a, mut b] = [(); 2].map(|()| fresh_toy(toy.0));
    assert_eq!(
        got,
        step(toy, &mut [&mut a, &mut b], &[3, 1], Some(&[6, 4]))
    );
}

#[test]
fn a_table_that_cant_pick_for_the_model_is_refused_before_the_decoders_weights_are_uploaded() {
    let refused = |entries: Vec<u16>| composed(TokenTable::given(entries)).map(drop);

    // Part of a token's picks past every token's, a token too few, none, and an expert past the last.
    let partial: Vec<u16> = table().iter().chain(&[0]).copied().collect();
    let short = table()[..(VOCAB - 1) * TOP].to_vec();
    for entries in [partial, short, Vec::new()] {
        let count = entries.len();
        let error = refused(entries).unwrap_err();
        assert_matches!(cause::<ExpertSpecError>(&error),
            ExpertSpecError::Table { entries, vocab: 12, .. } if *entries == count);
    }
    let mut past = table().to_vec();
    past[5] = u16::try_from(COUNT).unwrap();
    assert_matches!(
        cause::<ExpertSpecError>(&refused(past).unwrap_err()),
        ExpertSpecError::Pick {
            past: 4,
            experts: 4
        }
    );

    // A bias to pick by, which no table takes.
    let bias = Route::pick(&route(TokenTable::given(table())), Some(vec![0.0; COUNT]));
    assert_matches!(
        cause::<ExpertSpecError>(&bias.unwrap_err()),
        ExpertSpecError::Bias
    );
}

#[test]
fn ranks_compare_a_table_of_tokens_by_its_length() {
    let compared = |entries: Arc<[u16]>| {
        Choices::compared(&described(TokenTable::given(entries)).resolve().unwrap())
    };

    // Other entries of the same length agree; a longer table doesn't.
    let reversed: Arc<[u16]> = table().iter().rev().copied().collect();
    spec::agree(&compared(table()), &compared(reversed)).unwrap();
    let longer: Arc<[u16]> = table().iter().chain(&[0, 1]).copied().collect();
    let error = spec::agree(&compared(table()), &compared(longer)).unwrap_err();
    assert_eq!(
        cause::<Difference>(&error).path,
        "routes.route.settings.pick.settings.entries"
    );
}
