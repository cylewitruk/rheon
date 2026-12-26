//! The made-up model with routed experts, composed in code, on the CPU: whether its routes land on the host or its experts run from
//! them on the device, it gives the logits and keeps the rows of the model made by hand, step by step, and so it does through the
//! builder, over tensors in memory; its experts numbered otherwise, out of order or with gaps, change nothing; a feed beside them is
//! added to theirs; and what can't be is refused when it is resolved, or when it is built. A guesser's gates rank as the route does,
//! by the bias it picks by too. A family's model that is its spec, and a release of it, is built from a folder, guessed in the order
//! it runs its experts; its ranks, whatever its config's source, agree on the spec they serve and what its options change, unless both
//! trust each other, and a release of it runs over them. Experts declared for their records alone may be missing whole, on a rank alone
//! or between ranks, but not in part.

#![cfg(unix)]

use rheon::{
    builder::{
        ExpertPool, LinkedExperts, LocalExperts, ServedExperts, Worker, parts::AgreementError,
        placement::HelperShare, provider::OwnDevice, worker::SessionEnded,
    },
    cluster::{
        Host,
        join::{Join, Listen},
    },
    cpu::Cpu,
    decoder::spec::Difference,
    records::RecordError,
    testing::{Given as InPlace, cores, rejection, worker},
};
use std::{
    assert_matches,
    error::Error as _,
    net::TcpListener,
    path::Path,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
};

use crate::experts_only::ExpertsOnly;
use jaccl_rs::fake::Fabric;
use rheon::{
    Backend as _, CombineOrder, DType, Dense, Drive, Engine, Error, ExpertCatalog, ExpertKey,
    LayerNames, Result, Sequence, Set, TensorDesc, TensorFile,
    builder::{
        BuildError, StoreError,
        composed::FromSpec,
        guesser::{Lookahead, Routers},
        parts::ExpertError,
        store::{EqualSlots, Faded, Given},
    },
    cpu::Backend,
    decoder::{
        Gated, NoDraft, NoTokens, Table, Work,
        spec::{
            AttentionSpec, CatalogMismatch, Choices, Composed, Declaration, Describe,
            ExpertSpecError, ExpertsOn, ExpertsSpec, GatedSpec, GroupedSpec, HeadSizes, Name,
            OfScoresSpec, PartKind, Passed, PlainSpec, ResolveError, Resolved, RouteSpec,
            RoutedExperts, RouterSpec, RoutesSpec, Spec, TableSpec, TokenTable, UsedState,
            build_with,
        },
    },
    experts_store::Home,
    experts_store::{Resident, SourceReader, testing::KeepAll},
    family::{
        self, ConfigSource, Family, Names, Reads, Release, Routed, Size, Sizes, Specced, Tensors,
        tagged_as,
    },
    layers::{
        attn::{Softmax as Combine, sources::All},
        ffn::FeedForwardError,
        ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
        moe::RouteError,
        moe::{
            Best, ByParts, Early, Fused, Listed, Normalize, OfScores, OfScoresParams, OnHost, Own,
            Packed, Parted, PartedParams, ROUTER_EPSILON, Softmax, Swiglu, Table as ByTable,
            parted_rows,
        },
        residual::{NormRounding, Plain},
        testing::{self as counted, Counting},
    },
    mixers::{Attention, Grouped, NoNorms, NoRotation},
    safetensors::Checkpoint,
    sched_single::{self, Settings as EngineSettings},
    states::{KeptPaired, Paired, Rows, States},
    testing::{
        self, Config, DTYPE, Lands, MadeUpFamily, MadeUpRouted, Options, ROUTED, Stays, Written,
        given::{sourced, sourced_experts, without_config},
        picks, slots, weights,
    },
    tokens::Tokens,
    transport::inproc,
};
use rheon_testing::cause;
use rheon_testing::{steps::step, values};
use rheon_transport_jaccl::{JacclPair, Over, Rdma, builder::OnFabric};

/// The made-up model's attention: every head a query's and a key's, without places.
type Made = Attention<Grouped, All, Combine, NoNorms, NoRotation>;

/// Its choices, its experts routed by `R`, run as `W` says, each block as `E` does.
type Picked<R, W, E = Own> =
    Composed<Made, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, R, W, E>>;

/// Routes that land on the host.
type Landing = Picked<Parted<Softmax, Best, OfScores>, OnHost>;

/// Routes that stay on the device, where a layer's experts all stay.
type Staying = Picked<Packed<Softmax, Best, OfScores>, Listed>;

/// Routes that land on the host, the experts run by parts.
type InParts = Picked<Parted<Softmax, Best, OfScores>, OnHost, ByParts>;

/// Routes that land on the host, each token's experts its table's.
type Tabled = Picked<Parted<Softmax, ByTable, OfScores>, OnHost>;

/// The fused route, landed on the host.
type FusedLanding = Picked<Fused, OnHost>;

/// The fused route, layers started early from it, counted.
type FusedEarly = Picked<Fused, Counting<Early>>;

/// The experts of a made-up model, in `Dense`.
type Experts = Set<Swiglu, Dense, Own>;

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
type Kept = Vec<(usize, usize, Vec<u8>)>;

/// What the model gives and keeps after each step.
type Stepped = Vec<(Vec<u32>, Kept)>;

/// The prompt, in two pieces, then two tokens decoded.
const STEPS: [&[u32]; 4] = [&[1, 70, 33, 202, 8], &[104, 6, 1, 33, 250], &[44], &[7]];

/// The prompt an engine reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 8;

/// The made-up model's attention, described.
fn attention(c: &Config) -> AttentionSpec<GroupedSpec, (), (), (), ()> {
    let head = c.hidden / c.heads;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "rounded to f32"
    )]
    let scale = (head as f64).sqrt().recip() as f32;
    AttentionSpec {
        heads: HeadSizes {
            heads: c.heads,
            key_heads: c.heads,
            key: head,
            value: head,
            scale,
        },
        shift: 0,
        keys: GroupedSpec {
            names: ["q", "k", "v", "o"].map(String::from),
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
    }
}

/// A gated feed of width `inner` between its products, named as the made-up model names them.
fn gated(c: &Config) -> GatedSpec {
    GatedSpec {
        clamp: c.clamp,
        names: ["gate", "up", "down"].map(String::from),
        ..GatedSpec::new(c.inner, SwigluArithmetic::DEFAULT)
    }
}

/// Its experts: records under `experts`, a router `router` whose weights are of the rows' type.
fn experts(c: &Config) -> ExpertsSpec<GatedSpec> {
    ExpertsSpec {
        router: RouterSpec {
            name: "router".into(),
            rounded: true,
            pick: None,
        },
        ..ExpertsSpec::new(gated(c))
    }
}

/// A route described as [`Parted`]'s and [`Packed`]'s are, of their settings and what it picks by besides its scores.
trait Route: Describe {
    /// It, of `route`'s settings, for the made-up model of `c`.
    fn described(route: RouteSpec<OfScoresSpec>, c: &Config) -> Self::Description;
}

/// The best by score pick by nothing else.
impl<S: 'static> Route for Parted<S, Best, OfScores> {
    fn described(route: RouteSpec<OfScoresSpec>, _: &Config) -> RouteSpec<OfScoresSpec> {
        route
    }
}

impl<S: 'static> Route for Packed<S, Best, OfScores> {
    fn described(route: RouteSpec<OfScoresSpec>, _: &Config) -> RouteSpec<OfScoresSpec> {
        route
    }
}

/// The fused route, finished on the device: its scores a sigmoid, whatever the made-up route's, and nothing rounded, its weights' sum
/// added its kernel's epsilon, which is all it does.
impl Route for Fused {
    fn described(route: RouteSpec<OfScoresSpec>, _: &Config) -> RouteSpec<OfScoresSpec> {
        RouteSpec {
            rounded: false,
            weigh: OfScoresSpec {
                epsilon: ROUTER_EPSILON,
                rounded: false,
                ..route.weigh
            },
            ..route
        }
    }
}

/// A made-up table: each token's experts those after its number.
impl<S: 'static> Route for Parted<S, ByTable, OfScores> {
    fn described(
        route: RouteSpec<OfScoresSpec>,
        c: &Config,
    ) -> RouteSpec<OfScoresSpec, TokenTable> {
        let entries = (0..c.vocab * c.top).map(|at| u16::try_from(at % c.experts).unwrap());
        RouteSpec {
            rounded: route.rounded,
            order: route.order,
            weigh: route.weigh,
            pick: TokenTable::given(entries.collect::<Vec<_>>()),
        }
    }
}

/// Routes `R` to `top` of `experts` of the made-up model of `c`, their weights divided by their sum; where `R` is described as `Parted`'s
/// and `Packed`'s are, scored by a softmax of logits of the rows' type.
fn routes<R: Route>(c: &Config) -> RoutesSpec<R::Description> {
    let route = RouteSpec {
        rounded: true,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            rounded: true,
        },
        pick: (),
    };
    RoutesSpec {
        experts: c.experts,
        top: c.top,
        route: R::described(route, c),
    }
}

/// The made-up model of `c`, of choices `C` whose route `R` is described as [`Parted`]'s and [`Packed`]'s are, with nothing declared
/// yet: its routes, joins and ends.
fn bare<C, R, W, E>(c: &Config) -> Spec<C>
where
    C: Choices<Experts = RoutedExperts<Swiglu, R, W, E>, Shortcut = Plain, Ends = Table>,
    R: Route,
    W: 'static,
    E: 'static,
{
    Spec::new(c.hidden)
        .routes(routes::<R>(c))
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed"),
            head: Name::under("head"),
            tied: false,
        })
        .last("norm")
}

/// The made-up model of `c`, each layer's attention and then its experts, named as the layer is, numbered in the store as it is.
fn spec<C, R, W, E>(c: &Config) -> Spec<C>
where
    C: Choices<
            TokenMixer = Made,
            Experts = RoutedExperts<Swiglu, R, W, E>,
            Shortcut = Plain,
            Ends = Table,
        >,
    R: Route,
    W: 'static,
    E: 'static,
{
    spec_of(c, &experts(c))
}

/// [`spec`]'s model, each layer's experts described as `experts`.
fn spec_of<C, R, W, E>(c: &Config, experts: &ExpertsSpec<GatedSpec>) -> Spec<C>
where
    C: Choices<
            TokenMixer = Made,
            Experts = RoutedExperts<Swiglu, R, W, E>,
            Shortcut = Plain,
            Ends = Table,
        >,
    R: Route,
    W: 'static,
    E: 'static,
{
    bare(c).layers(c.layers, |layer| {
        layer.token_mixer(attention(c), "attn").after("attn_norm");
        layer.experts(experts.clone(), "").after("feed_norm");
    })
}

/// The catalog of `resolved`'s experts that `source` holds, as its spec names them, of the rows of the type `source` stores.
fn catalog<C, R, W, E>(
    resolved: &Resolved<C>,
    source: &TensorFile,
) -> Arc<ExpertCatalog<Set<Swiglu, Dense, E>>>
where
    C: Choices<Experts = RoutedExperts<Swiglu, R, W, E>>,
    R: Describe,
    W: 'static,
    E: 'static,
{
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts().unwrap() {
        catalog.add_held(&Dense, source, params, &names).unwrap();
    }
    Arc::new(catalog)
}

/// Every expert of `catalog`, loaded from `source`, and held.
fn resident<E: 'static>(
    catalog: &Arc<ExpertCatalog<Set<Swiglu, Dense, E>>>,
    source: &TensorFile,
) -> Resident<Backend> {
    let reader = SourceReader::new(Arc::clone(catalog), source);
    Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap()
}

/// The bits of `model`'s scores of every row, and what its sequence keeps, after each of [`STEPS`] from `state`, an empty one's.
fn steps<A>(model: &A, config: &A::Config, state: A::State) -> Stepped
where
    A: Drive<Backend, State = States<Backend, Paired<Rows>>>,
{
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    let mut stepped = Vec::new();
    for tokens in STEPS {
        let scores = step(&backend, (model, config), &mut sequence, tokens, None);
        let mut kept = Vec::new();
        let mut state = 0;
        while let Some(KeptPaired::Plain(rows)) = sequence.state().kept(state) {
            for tensor in [0, 1] {
                let cached = rows.tensor(tensor);
                kept.extend(
                    cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())),
                );
            }
            state += 1;
        }
        stepped.push((scores.into_iter().map(f32::to_bits).collect(), kept));
    }
    stepped
}

/// What the made-up model made by hand gives and keeps, routed as `W` says.
fn by_hand<W: testing::Routing<Backend, Dense>>(source: &TensorFile) -> Stepped {
    let config = Config::routed();
    let catalog = Arc::new(testing::catalog(&config, &Dense, source).unwrap());
    let store = resident(&catalog, source);
    let backend = Arc::new(Backend::new());
    let model =
        testing::load_routed::<W, _, _, _>(backend, config, &Dense, source, (catalog, store))
            .unwrap();
    steps(&model, model.config(), model.state().unwrap())
}

/// What the model that `spec` describes gives and keeps, its experts all held.
fn composed<C, R, W, E>(spec: Spec<C>, source: &TensorFile) -> Result<Stepped>
where
    C: Choices<
            TokenMixer = Made,
            Feed = Gated,
            Tokens = NoTokens,
            Join = NoDraft,
            Experts = RoutedExperts<Swiglu, R, W, E>,
            Shortcut = Plain,
            Ends = Table,
        >,
    RoutedExperts<Swiglu, R, W, E>: ExpertsOn<
            Backend,
            Dense,
            Resident<Backend>,
            Input = (Arc<ExpertCatalog<Set<Swiglu, Dense, E>>>, Resident<Backend>),
        >,
    R: Describe,
    W: 'static,
    E: 'static,
{
    let resolved = spec.resolve()?.typed(&Dense, source)?;
    let catalog = catalog(&resolved, source);
    let store = resident(&catalog, source);
    let backend = Arc::new(Backend::new());
    let model = build_with(resolved, backend, &Dense, source, (catalog, store))?;
    let state = model.state()?;
    Ok(steps(&model, model.config(), state))
}

#[test]
fn a_model_with_routed_experts_composed_in_code_is_the_one_made_by_hand() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));

    // Routes that land on the host.
    let want = by_hand::<Lands>(&file);
    assert!(
        want.iter()
            .all(|(scores, kept)| !scores.is_empty() && !kept.is_empty())
    );
    assert_eq!(composed(spec::<Landing, _, _, _>(&c), &file).unwrap(), want);

    // Routes that stay on the device, where every expert of a layer does.
    let want = by_hand::<Stays>(&file);
    assert_eq!(composed(spec::<Staying, _, _, _>(&c), &file).unwrap(), want);
}

#[test]
fn experts_numbered_out_of_order_or_with_gaps_change_nothing() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let want = composed(spec::<Landing, _, _, _>(&c), &file).unwrap();

    // Each layer's experts declared apart, the first numbered 9 and the second 2.
    for keys in [[9, 2], [4, 7]] {
        let resolved = reordered(&c, keys).resolve().unwrap();
        let ran: Vec<_> = (resolved.layout().iter())
            .filter_map(|work| match work {
                Work::Experts(key, _) => Some(*key),
                _ => None,
            })
            .collect();
        assert_eq!(ran, keys);
        let typed = resolved.typed(&Dense, &file).unwrap();
        let named: Vec<u16> = typed
            .experts()
            .unwrap()
            .iter()
            .map(|(names, _)| names.layer)
            .collect();
        let mut sorted = keys;
        sorted.sort_unstable();
        assert_eq!(named, sorted);
        let catalog = catalog(&typed, &file);
        let store = resident(&catalog, &file);
        let model = build_with(
            typed,
            Arc::new(Backend::new()),
            &Dense,
            &file,
            (catalog, store),
        )
        .unwrap();
        assert_eq!(
            steps(&model, model.config(), model.state().unwrap()),
            want,
            "{keys:?}"
        );
        assert!(
            model
                .experts()
                .catalog
                .keys()
                .all(|key: ExpertKey| keys.contains(&key.layer))
        );
    }
}

/// A store with `slots` slots, of experts read from the tensors given.
fn held(slots: usize) -> EqualSlots<Faded, Given> {
    EqualSlots::with_slots(u32::try_from(slots).unwrap()).read_by(Given)
}

/// The picks of an engine of its own over the model that `spec` describes, built by hand of `file`, its experts all held.
fn picked_by_hand(spec: Spec<Landing>, file: &TensorFile) -> Vec<u8> {
    let resolved = spec.resolve().unwrap().typed(&Dense, file).unwrap();
    let catalog = catalog(&resolved, file);
    let store = resident(&catalog, file);
    let backend = Arc::new(Backend::new());
    let model = build_with(
        resolved,
        Arc::clone(&backend),
        &Dense,
        file,
        (catalog, store),
    )
    .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    // As the builder makes them of the `engine` section, with no folder's ends.
    let settings = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: None,
    };
    let queue = backend.new_queue().unwrap();
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    picks(&mut engine, &PROMPT, NEW)
}

#[test]
fn a_model_with_routed_experts_composed_in_code_through_the_builder_is_the_one_built_by_hand() {
    let c = Config::routed();
    let tensors = Tensors::of(weights(&c)).stored_as::<Dense>();
    let file = &*tensors.source;
    let every = c.layers * c.experts;

    // Its experts read from the tensors given, all held, routes landing on the host and staying on the device: logits and kept rows.
    let want = composed(spec::<Landing, _, _, _>(&c), file).unwrap();
    let mut ready = Engine::composed(spec::<Landing, _, _, _>(&c))
        .with_tensors(tensors.clone())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(held(every)))
        .build()
        .unwrap();
    let model = ready.engine().model();
    assert_eq!(steps(model, model.config(), model.state().unwrap()), want);
    ready.finish(Ok(())).unwrap();

    let want = composed(spec::<Staying, _, _, _>(&c), file).unwrap();
    let mut ready = Engine::composed(spec::<Staying, _, _, _>(&c))
        .with_tensors(tensors.clone())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(held(every)))
        .build()
        .unwrap();
    let model = ready.engine().model();
    assert_eq!(steps(model, model.config(), model.state().unwrap()), want);
    ready.finish(Ok(())).unwrap();

    // Its tokens, every expert held, then room for a layer's and one more, read as routes pick them and guessed ahead in the order
    // the spec runs them, numbered out of order.
    let want = picked_by_hand(spec::<Landing, _, _, _>(&c), file);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    let picked = |spec: Spec<Landing>, slots, ahead: &[usize]| {
        let lookahead = Lookahead::ahead(ahead.iter().copied());
        let mut ready = Engine::composed(spec)
            .with_tensors(tensors.clone())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(held(slots)).guessed_by(lookahead))
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        let guessed = ready.guessed();
        ready.finish(Ok((got, guessed))).unwrap()
    };
    assert_eq!(picked(spec::<Landing, _, _, _>(&c), every, &[]).0, want);
    let (got, guessed) = picked(reordered(&c, [9, 2]), c.experts + 1, &[1]);
    assert_eq!(got, want);
    assert!(
        guessed.is_some_and(|[guessed, _]| guessed > 0),
        "{guessed:?}"
    );
}

#[test]
fn experts_run_by_parts_are_carried_through_the_builder_and_its_catalog() {
    let c = Config::routed();
    let file = Arc::new(weights(&c));
    let every = c.layers * c.experts;

    // Built by hand of its spec: SwiGLU's steps round as its kernels do here, so it gives what the model made by hand does.
    let want = composed(spec::<InParts, _, _, _>(&c), &file).unwrap();
    assert_eq!(want, by_hand::<Lands>(&file));

    // Through the builder, every expert held.
    let built = |slots, ahead: &[usize]| {
        let lookahead = Lookahead::ahead(ahead.iter().copied());
        Engine::composed(spec::<InParts, _, _, _>(&c))
            .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(held(slots)).guessed_by(lookahead))
            .build()
            .unwrap()
    };
    let mut ready = built(every, &[]);
    let model = ready.engine().model();
    assert_eq!(steps(model, model.config(), model.state().unwrap()), want);
    let held = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();

    // Read as routes pick them into room for a layer's and one more, and guessed ahead.
    let mut ready = built(c.experts + 1, &[1]);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), held);
    let guessed = ready.guessed();
    ready.finish(Ok(())).unwrap();
    assert!(
        guessed.is_some_and(|[guessed, _]| guessed > 0),
        "{guessed:?}"
    );
}

#[test]
fn experts_run_by_parts_of_settings_their_steps_cant_run_are_refused_when_built() {
    let c = Config::routed();
    let file = Arc::new(weights(&c));
    let every = c.layers * c.experts;

    // Their activation rounding once, or weighing its pick: refused naming the layer, by hand and through the builder.
    for (rounding, weight) in [
        (SwigluRounding::Once, PickWeight::Output),
        (SwigluRounding::Twice, PickWeight::Activation),
    ] {
        let mut described = experts(&c);
        described.expert.arithmetic = SwigluArithmetic { rounding, weight };
        let refused = composed(spec_of::<InParts, _, _, _>(&c, &described), &file);
        let error = refused.unwrap_err();
        assert_matches!(error, Error::Layer { layer: 0, .. });
        assert_matches!(error.primary(), Error::Capability(_));
        assert_matches!(
            cause::<FeedForwardError>(&error),
            FeedForwardError::Arithmetic
        );

        let built = Engine::composed(spec_of::<InParts, _, _, _>(&c, &described))
            .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(held(every)))
            .build()
            .map(drop);
        assert_matches!(
            built,
            Err(BuildError::Expert(ExpertError::Layer { layer: 0, .. })),
            "{rounding:?}"
        );

        // Their own kernels run them.
        composed(spec_of::<Landing, _, _, _>(&c, &described), &file).unwrap();
    }
}

#[test]
fn a_rank_that_runs_none_of_its_experts_by_parts_isnt_refused_what_its_steps_cant_run() {
    let c = Config::routed();
    let file = Arc::new(weights(&c));
    let every = c.layers * c.experts;
    let mut described = experts(&c);
    described.expert.arithmetic = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Output,
    };
    // Every expert the serving rank's, where there is one.
    macro_rules! built {
        ($spec:expr) => {
            Engine::composed($spec)
                .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
                .on(&cores())
                .with_experts(|experts| experts.cached_in(held(every)))
        };
    }

    // Alone, its own kernels run them.
    let mut ready = built!(spec_of::<Landing, _, _, _>(&c, &described))
        .build()
        .unwrap();
    let want = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();

    // The rank that routes would run them by parts, but every one is the serving rank's, which runs them with its own kernels.
    let (requester, server) = inproc::link();
    let (routing, serving) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let tensors = Tensors::of(Arc::clone(&file)).stored_as::<Dense>();
            let spec = spec_of::<Landing, _, _, _>(&c, &described);
            let experts = ServedExperts::of_spec(spec, tensors).cached_in(held(every));
            worker(&cores(), experts).run_over(server)
        });
        let routing = built!(spec_of::<InParts, _, _, _>(&c, &described))
            .with_experts(|experts| {
                let share = HelperShare::of(1.0);
                experts.provided_by(LinkedExperts::over(requester).placed_by(share))
            })
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    });
    assert_eq!(routing.unwrap(), want);
    assert!(serving.unwrap().answered > 0);
}

/// A worker joins engines, over a cable between the two hosts, and serves what its spec describes.
#[test]
fn a_model_composed_in_code_uses_another_hosts_device() {
    let c = Config::routed();
    let file = Arc::new(weights(&c));
    let every = c.layers * c.experts;
    let fabric = Arc::new(Fabric::default());
    let pair = || Over::new(JacclPair::new(), OnFabric(Arc::clone(&fabric)));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();

    let hosts = [("desk", "shelf"), ("shelf", "desk")].map(|(own, other)| {
        let host = Host::local(own);
        let port = host
            .port("left")
            .offers(Rdma::device(format!("rdma_{own}")));
        port.leads_to(&Host::remote(other));
        let gpu = host.device("gpu").driven_by(Cpu).host_memory();
        (host, gpu)
    });
    let [(_, desk), (shelf, there)] = &hosts;
    let tensors = || Tensors::of(Arc::clone(&file)).stored_as::<Dense>();
    let engine = || {
        Engine::composed(spec::<Landing, _, _, _>(&c))
            .with_tensors(tensors())
            .on(desk)
            .with_experts(|experts| experts.cached_in(held(every)))
    };
    let mut ready = engine().build().unwrap();
    let want = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();

    let (hears, ended) = mpsc::channel();
    let experts = ServedExperts::of_spec(spec::<Landing, _, _, _>(&c), tensors());
    let worker = Worker::on(shelf)
        .connecting(pair())
        .serving(there, experts.cached_in(held(every)))
        .on_session_ended(move |ended| hears.send(ended).unwrap())
        .start(Join::to(at))
        .unwrap();
    // One engine after another, which the same worker serves.
    let shared = Host::remote("shelf").device("gpu");
    for _ in 0..2 {
        // Joined first, as steps may come in either order.
        let mut ready = engine()
            .connecting(pair())
            .joined_at(Listen::on(listener.try_clone().unwrap()))
            .with_experts(|experts| {
                let pool = ExpertPool::over(OwnDevice).and(&shared);
                experts.provided_by(pool.placed_by(HelperShare::of(1.0)))
            })
            .build()
            .unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
        ready.finish(Ok(())).unwrap();
        assert_matches!(ended.recv(), Ok(SessionEnded::Served(did)) if did.answered > 0);
    }
    worker.stop().unwrap();
}

#[test]
fn a_route_by_a_table_of_tokens_is_guessed_nothing_of_and_runs_through_the_builder() {
    let c = Config::routed();
    let file = Arc::new(weights(&c));
    let every = c.layers * c.experts;

    // A guesser has no token: it has no gates of the route, and no table is made for it.
    let tensors = Tensors::of(Arc::clone(&file)).stored_as::<Dense>();
    let prepared = FromSpec::open(spec::<Tabled, _, _, _>(&c), &tensors).unwrap();
    let gates = <Spec<Tabled> as Routers<Dense>>::routers(&prepared).unwrap();
    assert_eq!(gates.len(), 0);

    // Through the builder, every expert held; then read as routes pick them, guesses asked for, none made.
    let built = |slots, ahead: &[usize]| {
        let lookahead = Lookahead::ahead(ahead.iter().copied());
        Engine::composed(spec::<Tabled, _, _, _>(&c))
            .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(held(slots)).guessed_by(lookahead))
            .build()
            .unwrap()
    };
    let mut ready = built(every, &[]);
    let want = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    assert_ne!(want, picked_by_hand(spec::<Landing, _, _, _>(&c), &file));

    let mut ready = built(c.experts + 1, &[1]);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    let guessed = ready.guessed();
    ready.finish(Ok(())).unwrap();
    assert!(
        guessed.is_none_or(|[guessed, _]| guessed == 0),
        "{guessed:?}"
    );
}

/// Held by the tests of layers started early, one at a time, as they count these.
static EARLY: Mutex<()> = Mutex::new(());

#[test]
fn layers_started_early_from_the_fused_route_through_the_builder_are_the_ones_built_by_hand() {
    let c = Config::routed();
    let file = Arc::new(with_bias(&weights(&c), &c));
    let every = c.layers * c.experts;
    let _alone = EARLY.lock().unwrap_or_else(PoisonError::into_inner);

    // Picking by a bias besides its scores. Built by hand, its routes landed on the host; through the builder, its experts read from
    // the tensors given and kept, layers started early with them.
    let want = composed(spec_of::<FusedLanding, _, _, _>(&c, &picking(&c)), &file).unwrap();
    let mut ready = Engine::composed(spec_of::<FusedEarly, _, _, _>(&c, &picking(&c)))
        .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(held(every).evicted_by(KeepAll)))
        .build()
        .unwrap();
    let before = counted::started();
    let model = ready.engine().model();
    assert_eq!(steps(model, model.config(), model.state().unwrap()), want);
    ready.finish(Ok(())).unwrap();
    assert!(counted::started() > before);
}

/// Beside layers started early, one split over two devices, in either order, with just as many slots on each as a layer asks for.
#[test]
fn a_layer_started_early_leaves_its_slots_to_one_split_over_devices() {
    let c = Config::routed();
    let file = Arc::new(with_bias(&weights(&c), &c));
    let desk = Host::local("desk");
    let [gpu, beside] =
        ["gpu", "beside"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
    let _alone = EARLY.lock().unwrap_or_else(PoisonError::into_inner);
    let run = |room, layers: Vec<Vec<u16>>| {
        let store = |slots| held(slots).evicted_by(KeepAll);
        let mut ready = Engine::composed(spec_of::<FusedEarly, _, _, _>(&c, &picking(&c)))
            .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
            .on(&gpu)
            .with_experts(|experts| {
                let local = LocalExperts::on(&beside).cached_in(store(3));
                let pool = ExpertPool::over(OwnDevice).and(local);
                (experts.cached_in(store(room))).provided_by(pool.placed_by(Written(layers)))
            })
            .build()
            .unwrap();
        let before = counted::started();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready
            .finish(Ok((got, counted::started() - before)))
            .unwrap()
    };

    let (whole, split) = (vec![0; 6], vec![0, 1, 0, 1, 0, 1]);
    let (want, _) = run(c.layers * c.experts, vec![whole.clone(), whole.clone()]);
    for layers in [[whole.clone(), split.clone()], [split, whole]] {
        let (got, started) = run(c.experts, layers.to_vec());
        assert_eq!(got, want, "{layers:?}");
        assert!(started > 0, "{layers:?}");
    }
}

#[test]
fn experts_without_a_folder_arent_read_from_disks() {
    let c = Config::routed();
    let tensors = Tensors::of(Arc::new(weights(&c))).stored_as::<Dense>();
    let refused = |error: BuildError| {
        assert_matches!(cause(&error), StoreError::Folder);
    };

    let got = Engine::composed(spec::<Landing, _, _, _>(&c))
        .with_tensors(tensors.clone())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(EqualSlots::with_slots(12)))
        .build();
    refused(got.map(drop).unwrap_err());

    // Nor on a rank that serves them.
    let (_ask, answer) = inproc::link();
    let shelf = cores();
    let experts = ServedExperts::of_spec(spec::<Landing, _, _, _>(&c), tensors);
    let got = Worker::on(&shelf.host())
        .serving(&shelf, experts.cached_in(EqualSlots::with_slots(12)))
        .run_over(answer);
    refused(got.map(drop).unwrap_err());
}

/// [`spec`]'s model, but each layer's experts declared apart and numbered as `keys` say, in the order the layers run.
fn reordered(c: &Config, keys: [u16; 2]) -> Spec<Landing> {
    let mut spec = bare::<Landing, _, _, _>(c);
    let layers = spec.declare_layers(c.layers, |layer| {
        layer.token_mixer(attention(c), "attn").after("attn_norm");
    });
    for (at, (layer, key)) in layers.iter().zip(keys).enumerate() {
        let name = format!("layers.{at}");
        let experts = spec.declare_experts(
            experts(c),
            Name::under(&name),
            Name::under(&format!("{name}.feed_norm")),
            key,
        );
        spec.run_part(layer.runs()[0].part, None, Passed::default())
            .unwrap();
        spec.run_part(experts, None, Passed::default()).unwrap();
    }
    spec
}

/// `file` with a gated feed of the model's width beside each layer's experts, `shared`, its products' weights made up, its last
/// product's of zeros if `nothing`.
fn with_shared(file: &TensorFile, c: &Config, nothing: bool) -> TensorFile {
    let mut file = file.clone();
    for layer in 0..c.layers {
        for (part, shape) in [
            ("gate", [c.inner, c.hidden]),
            ("up", [c.inner, c.hidden]),
            ("down", [c.hidden, c.inner]),
        ] {
            let count = shape[0] * shape[1];
            let made = if nothing && part == "down" {
                vec![0.0; count]
            } else {
                values::around(count, layer * 7 + part.len(), 0.5)
            };
            let name = format!("layers.{layer}.shared.{part}.weight");
            file.insert(
                name,
                TensorDesc::new(DTYPE, shape),
                values::bytes(DTYPE, &made),
            )
            .unwrap();
        }
    }
    file
}

#[test]
fn a_feed_beside_experts_adds_to_theirs() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let alone = composed(spec::<Landing, _, _, _>(&c), &file).unwrap();
    let beside = |file: &TensorFile| {
        let spec = bare::<Landing, _, _, _>(&c).layers(c.layers, |layer| {
            layer.token_mixer(attention(&c), "attn").after("attn_norm");
            layer
                .experts(experts(&c), "")
                .beside(gated(&c), "shared")
                .after("feed_norm");
        });
        composed(spec, file).unwrap()
    };
    // A feed that adds nothing changes nothing; one that adds something changes the scores of every step.
    assert_eq!(beside(&with_shared(&file, &c, true)), alone);
    let added = beside(&with_shared(&file, &c, false));
    assert!(
        added
            .iter()
            .zip(&alone)
            .all(|((added, _), (alone, _))| added != alone)
    );
}

#[test]
fn what_cant_be_routed_is_refused() {
    let c = Config::routed();
    let refused = |spec: Spec<Landing>, expected: ResolveError| {
        let error = spec.resolve().map(drop).unwrap_err();
        assert_eq!(cause::<ResolveError>(&error), &expected);
    };

    // Experts without routes.
    let mut unrouted = Spec::<Landing>::new(c.hidden)
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed"),
            head: Name::under("head"),
            tied: false,
        })
        .last("norm");
    unrouted = unrouted.layers(1, |layer| {
        layer.experts(experts(&c), "").after("feed_norm");
    });
    refused(unrouted, ResolveError::Routes);

    // Two parts numbered alike.
    let mut twice = bare::<Landing, _, _, _>(&c);
    for key in [3, 3] {
        let experts = twice.declare_experts(
            experts(&c),
            Name::under("layers.0"),
            Name::under("layers.0.feed_norm"),
            key,
        );
        twice.run_part(experts, None, Passed::default()).unwrap();
    }
    refused(twice, ResolveError::Duplicate { layer: 3 });

    // One part run twice.
    let mut again = bare::<Landing, _, _, _>(&c);
    let experts_once = again.declare_experts(
        experts(&c),
        Name::under("layers.0"),
        Name::under("layers.0.feed_norm"),
        0,
    );
    for _ in 0..2 {
        again
            .run_part(experts_once, None, Passed::default())
            .unwrap();
    }
    refused(again, ResolveError::Shared { at: 0 });

    // Routes to none of the experts, to more than there are, or to more than a `u16` numbers.
    for [experts, top] in [[6, 0], [6, 7], [1 << 17, 2]] {
        let sized = Config {
            experts,
            top,
            ..c.clone()
        };
        let got = spec::<Landing, _, _, _>(&c)
            .routes(routes::<Parted<Softmax, Best, OfScores>>(&sized))
            .resolve()
            .map(drop);
        let error = got.unwrap_err();
        assert_matches!(
            cause::<RouteError>(&error),
            RouteError::Sizes { experts: actual, top: picks }
                if (*actual, *picks) == (experts, top)
        );
    }

    // Experts given states.
    let mut given = bare::<Landing, _, _, _>(&c);
    let part = given.declare_experts(
        experts(&c),
        Name::under("layers.0"),
        Name::under("layers.0.feed_norm"),
        0,
    );
    let own = Some(vec![UsedState::own()]);
    given.run_part(part, own, Passed::default()).unwrap();
    refused(
        given,
        ResolveError::Kind {
            at: 0,
            kind: PartKind::Experts,
        },
    );

    // Experts of biased products, which a record doesn't hold: when what is known of them is asked.
    let biased = bare::<Landing, _, _, _>(&c).layers(1, |layer| {
        let mut experts = experts(&c);
        experts.expert.biased = true;
        layer.experts(experts, "").after("feed_norm");
    });
    let typed = biased
        .resolve()
        .unwrap()
        .typed(&Dense, &weights(&c))
        .unwrap();
    assert_matches!(
        cause::<ExpertSpecError>(&typed.experts().unwrap_err()),
        ExpertSpecError::Biased
    );
    assert!(
        typed
            .declarations()
            .iter()
            .any(|declaration| matches!(declaration, Declaration::Experts(_)))
    );
}

#[test]
fn rows_are_typed_by_either_table_or_said() {
    let c = Config::routed();
    let file = weights(&c);
    let resolved = || spec::<Landing, _, _, _>(&c).resolve().unwrap();

    // The embedding's type; the head's, where there is no embedding; none where neither is, unless the spec says it.
    assert_eq!(resolved().typed(&Dense, &file).unwrap().rows(), Some(DTYPE));
    let mut headless = file.clone();
    headless.tensors.remove("embed.weight");
    assert_eq!(
        resolved().typed(&Dense, &headless).unwrap().rows(),
        Some(DTYPE)
    );
    headless.tensors.remove("head.weight");
    let got = resolved().typed(&Dense, &headless).map(drop);
    assert_matches!(
        cause::<ResolveError>(&got.unwrap_err()),
        ResolveError::RowType
    );
    let said = spec::<Landing, _, _, _>(&c).rows(DTYPE).resolve().unwrap();
    assert_eq!(said.typed(&Dense, &headless).unwrap().rows(), Some(DTYPE));
}

#[test]
fn a_catalog_other_than_the_spec_describes_is_refused() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let typed = || {
        let resolved = spec::<Landing, _, _, _>(&c).resolve().unwrap();
        resolved.typed(&Dense, &file).unwrap()
    };
    let built = |catalog: ExpertCatalog<Experts>| {
        let catalog = Arc::new(catalog);
        let store = resident(&catalog, &file);
        build_with(
            typed(),
            Arc::new(Backend::new()),
            &Dense,
            &file,
            (catalog, store),
        )
        .map(drop)
    };

    // Experts of a setting it doesn't describe, a limit on the activation's inputs; fewer of them than it routes to; and all of them
    // named, but one that the tensors don't hold, a gap.
    let mut lacking = file.clone();
    lacking
        .tensors
        .retain(|name, _| !name.starts_with("layers.0.experts.5."));
    let (mut clamped, mut fewer, mut gapped) = Default::default();
    for (mut names, params) in typed().experts().unwrap() {
        let limited = SwigluParams {
            clamp: Some(1.0),
            ..params
        };
        ExpertCatalog::add_held(&mut clamped, &Dense, &file, limited, &names).unwrap();
        ExpertCatalog::add_held(&mut gapped, &Dense, &lacking, params, &names).unwrap();
        names.experts.truncate(4);
        ExpertCatalog::add_held(&mut fewer, &Dense, &file, params, &names).unwrap();
    }
    let error = built(clamped).unwrap_err();
    let params = cause::<CatalogMismatch<SwigluParams>>(&error);
    assert_eq!(params.actual_params.clamp, Some(1.0));
    assert_eq!(params.expected_params.clamp, None);

    let error = built(fewer).unwrap_err();
    let counts = cause::<CatalogMismatch<SwigluParams>>(&error);
    assert_eq!((counts.actual, counts.expected), (4, c.experts));

    assert_matches!(
        built(gapped), Err(Error::Request(cause))
            if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::Gap { layer: 0, expert: 5, .. }))
    );
}

/// The family of [`SpecOfMadeUp`]: the made-up family's config, options and names, its experts its spec's.
/// Its experts named by their spec's names, or, if `SWAPPED`, the first two of each layer's named as each other: same-shaped records
/// that a folder keeps alike.
struct SpecFamily<const SWAPPED: bool>;

impl<const SWAPPED: bool> Family for SpecFamily<SWAPPED> {
    const NAME: &'static str = "spec-of-made-up";
    type Config = Config;
    type Options = Options;

    fn names() -> Names {
        MadeUpFamily::names()
    }

    fn running(config: Config, options: &Options) -> Config {
        MadeUpFamily::running(config, options)
    }

    fn validate(config: &Config) -> Result<()> {
        MadeUpFamily::validate(config)
    }

    fn experts(config: &Config, options: &Options, home: Home) -> Result<Vec<LayerNames>> {
        let resolved = SpecOfMadeUp::<SWAPPED>::spec(config, options, home, None)?.resolve()?;
        let mut layers: Vec<LayerNames> = (resolved.experts()?.into_iter())
            .map(|(names, _)| names)
            .collect();
        if SWAPPED {
            for layer in &mut layers {
                layer.experts.swap(0, 1);
            }
        }
        Ok(layers)
    }

    fn reads(config: &Config, options: &Options) -> impl Fn(&str) -> Reads {
        MadeUpFamily::reads(config, options)
    }
}

/// The made-up model with routed experts as a family's model that is its spec: its experts numbered 9 and 2, in the order they run,
/// their clamp the options' if they say one; its family names them swapped if `SWAPPED`. Ranks share its options, under a name that
/// the builder's own share takes too (`activations`).
struct SpecOfMadeUp<const SWAPPED: bool = false>;

impl<const SWAPPED: bool> family::Model for SpecOfMadeUp<SWAPPED> {
    type Family = SpecFamily<SWAPPED>;
    type Kind = Routed;

    fn tagged(document: &serde_json::Value) -> bool {
        tagged_as(document, &[ROUTED], &[])
    }
}

impl<const SWAPPED: bool> Specced for SpecOfMadeUp<SWAPPED> {
    type Choices = Landing;

    fn spec(config: &Config, _: &Options, _: Home, _: Option<&Tokens>) -> Result<Spec<Landing>> {
        Ok(reordered(config, [9, 2]).rows(DTYPE))
    }

    fn shared(
        options: &Options,
        _: &serde_json::Value,
    ) -> Result<serde_json::Map<String, serde_json::Value>> {
        let model = serde_json::to_value(options).map_err(Error::request)?;
        Ok([("activations".to_owned(), model)].into_iter().collect())
    }
}

/// [`SpecOfMadeUp`] in the sizes of [`Config::routed`].
struct SpecSizes;

impl Sizes for SpecSizes {
    type Model = SpecOfMadeUp;
    const NAME: &'static str = "Spec-Of-Made-Up";

    fn sizes(config: &Config) -> Vec<Size> {
        vec![Size::new("layers", config.layers, Config::routed().layers)]
    }
}

#[test]
fn a_release_of_a_model_that_is_its_spec_guesses_in_the_order_it_runs_its_experts() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let alone = || {
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(12)))
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(got)).unwrap()
    };
    let want = alone();

    // Room for a layer's experts and one more, read as routes pick them, each layer's guessed from the one before it: 2's from 9's.
    let mut ready = Engine::for_model::<Release<SpecSizes>>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| (experts.cached_in(slots(7))).guessed_by(Lookahead::ahead([1])))
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    let guessed = ready.guessed();
    assert!(
        guessed.is_some_and(|[guessed, _]| guessed > 0),
        "{guessed:?}"
    );
    ready.finish(Ok(())).unwrap();
}

/// How a rank is told to run.
#[derive(Clone, Default)]
struct Told {
    options: Options,
    /// Whether it compares nothing of the model with the other.
    trusts: bool,
}

/// The rank that routes and one that serves of `$model`, in one process, each over its folder, run as it is told, its config
/// taken as its source says: the routing rank's picks, and what the serving rank did, or why each failed.
macro_rules! two_ranks {
    ($model:ty, ($lead:expr, $lead_told:expr, $lead_source:expr), ($helper:expr, $helper_told:expr, $helper_source:expr)) => {{
        let (lead, helper): (&Path, &Path) = ($lead, $helper);
        let (lead_tensors, helper_tensors) = (
            Checkpoint::read(lead).unwrap(),
            Checkpoint::read(helper).unwrap(),
        );
        let built = |dir, tensors, told: Told| {
            let builder = Engine::for_model::<$model>()
                .with_tensors(Tensors::new(dir, tensors).stored_as::<Dense>())
                .on(&cores())
                .with_options(|_| told.options)
                .with_experts(|experts| experts.cached_in(slots(12)));
            // What is said last holds.
            let builder = builder.without_model_agreement();
            if told.trusts {
                builder
            } else {
                builder.with_model_agreement()
            }
        };
        let (requester, server) = inproc::link();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                let tensors = Tensors::new(helper, &helper_tensors).stored_as::<Dense>();
                let experts = ServedExperts::of_model::<$model>(tensors).cached_in(slots(12));
                let told: Told = $helper_told;
                let experts = experts.with_options(|_| told.options);
                let experts = experts.without_model_agreement();
                let experts = if told.trusts {
                    experts
                } else {
                    experts.with_model_agreement()
                };
                worker(&cores(), sourced_experts(experts, $helper_source)).run_over(server)
            });
            let routing = sourced(built(lead, &lead_tensors, $lead_told), $lead_source)
                .with_experts(|experts| {
                    let share = HelperShare::of(0.5);
                    experts.provided_by(LinkedExperts::over(requester).placed_by(share))
                })
                .build()
                .and_then(|mut ready| {
                    let got = picks(ready.engine(), &PROMPT, NEW);
                    ready.finish(Ok(got)).map_err(Into::into)
                });
            (routing, serving.join().unwrap())
        })
    }};
}

/// What [`SpecOfMadeUp`] alone over `dir` picks, its config taken as `source` says.
fn spec_alone(dir: &Path, source: ConfigSource<Config>) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let builder = Engine::for_model::<SpecOfMadeUp>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(12)));
    let mut ready = sourced(builder, source).build().unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(got)).unwrap()
}

#[test]
fn ranks_of_a_model_that_is_its_spec_agree_on_the_spec_they_serve_whatever_its_configs_source() {
    let made = MadeUpRouted::folder();
    let bare = without_config(&made.0);
    let read = Config::routed();
    let want = spec_alone(&made.0, ConfigSource::Read);

    // Read, given or overridden as the file reads, the rank that routes without a file of its own: one rank's bytes.
    for (lead, helper) in [
        (
            (&made, ConfigSource::Read),
            ConfigSource::Given(read.clone()),
        ),
        (
            (&bare, ConfigSource::Given(read.clone())),
            ConfigSource::Overridden(read.clone()),
        ),
        (
            (&made, ConfigSource::Overridden(read.clone())),
            ConfigSource::Read,
        ),
    ] {
        let (got, served) = two_ranks!(
            SpecOfMadeUp,
            (&lead.0.0, Told::default(), lead.1),
            (&made.0, Told::default(), helper)
        );
        assert_eq!(got.unwrap(), want);
        assert!(served.unwrap().answered > 0);
    }

    // Both overridden alike: one rank's bytes of that config, which no file says.
    let clamped = Config {
        clamp: Some(0.25),
        ..read.clone()
    };
    let want = spec_alone(&made.0, ConfigSource::Overridden(clamped.clone()));
    let (got, served) = two_ranks!(
        SpecOfMadeUp,
        (
            &made.0,
            Told::default(),
            ConfigSource::Overridden(clamped.clone())
        ),
        (
            &made.0,
            Told::default(),
            ConfigSource::Overridden(clamped.clone())
        )
    );
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);

    // One rank overridden in a setting the spec it serves reads: both refuse, naming the place.
    let refused = rejection(two_ranks!(
        SpecOfMadeUp,
        (&made.0, Told::default(), ConfigSource::Read),
        (
            &made.0,
            Told::default(),
            ConfigSource::Overridden(clamped.clone())
        )
    ));
    assert_matches!(cause(&refused), Difference { path, .. } if path.rsplit('.').next() == Some("clamp"));

    // The same spec, of the routing rank's options and the serving rank's config: both refuse, as its options are shared too, under a
    // name the builder's own share takes (`activations`).
    let refused = rejection(two_ranks!(
        SpecOfMadeUp,
        (
            &made.0,
            Told {
                options: Options::default().with_clamp(0.25),
                trusts: false
            },
            ConfigSource::Read
        ),
        (&made.0, Told::default(), ConfigSource::Overridden(clamped))
    ));
    assert_matches!(cause(&refused), AgreementError::Setting { key, .. } if key == "settings");
}

/// A release tells what its model does: ranks overridden alike in what no file says agree, and one overridden alone is refused at the
/// place in the spec it serves.
#[test]
fn a_release_of_a_model_that_is_its_spec_runs_over_ranks() {
    let made = MadeUpRouted::folder();
    let clamped = Config {
        clamp: Some(0.25),
        ..Config::routed()
    };
    let overridden = || ConfigSource::Overridden(clamped.clone());
    let want = spec_alone(&made.0, overridden());
    let (got, served) = two_ranks!(
        Release<SpecSizes>,
        (&made.0, Told::default(), overridden()),
        (&made.0, Told::default(), overridden())
    );
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);

    let refused = rejection(two_ranks!(
        Release<SpecSizes>,
        (&made.0, Told::default(), ConfigSource::Read),
        (&made.0, Told::default(), overridden())
    ));
    assert_matches!(cause(&refused), Difference { path, .. } if path.rsplit('.').next() == Some("clamp"));
}

#[test]
fn ranks_that_trust_each_other_compare_nothing_and_still_hold_tensors_to_their_shapes() {
    let made = MadeUpRouted::folder();
    let read = Config::routed();
    let clamped = Config {
        clamp: Some(0.25),
        ..read.clone()
    };
    let trust = || Told {
        trusts: true,
        ..Told::default()
    };

    // Levels that differ are refused, either way, naming both.
    for (lead, helper) in [(trust(), Told::default()), (Told::default(), trust())] {
        let refused = rejection(two_ranks!(
            SpecOfMadeUp,
            (&made.0, lead, ConfigSource::Read),
            (&made.0, helper, ConfigSource::Read)
        ));
        assert_matches!(cause(&refused), AgreementError::Level { here, there } if here != there);
    }

    // Both trusting: specs that differ aren't compared.
    let (got, served) = two_ranks!(
        SpecOfMadeUp,
        (&made.0, trust(), ConfigSource::Read),
        (&made.0, trust(), ConfigSource::Overridden(clamped))
    );
    got.unwrap();
    assert!(served.unwrap().answered > 0);

    // But a rank's experts are still held to the shapes its config reads them at.
    let wider = Config {
        inner: read.inner + 8,
        ..read
    };
    let (got, served) = two_ranks!(
        SpecOfMadeUp,
        (&made.0, trust(), ConfigSource::Read),
        (&made.0, trust(), ConfigSource::Overridden(wider))
    );
    assert!(got.is_err());
    assert_matches!(
        cause(&served.unwrap_err()),
        RecordError::Dimensions { name, rows: 32, cols: 16, .. }
            if name.contains(".experts.")
    );
}

#[test]
fn a_model_that_is_its_spec_reads_its_experts_by_its_specs_names_whatever_its_family_names() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    // The picks of the model `$model`, alone, every expert held.
    macro_rules! picked {
        ($model:ty) => {{
            let mut ready = Engine::for_model::<$model>()
                .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
                .on(&cores())
                .with_experts(|experts| experts.cached_in(slots(12)))
                .build()
                .unwrap();
            let got = picks(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).unwrap()
        }};
    }

    // A family that names two same-shaped records of each layer as each other loads neither in the other's place.
    assert_eq!(picked!(SpecOfMadeUp<true>), picked!(SpecOfMadeUp));
}

/// The made-up model's experts, their router picking by a bias beside it, `bias`.
fn picking(c: &Config) -> ExpertsSpec<GatedSpec> {
    let mut experts = experts(c);
    experts.router.pick = Some("bias".into());
    experts
}

/// Layer `layer`'s bias to pick by, made up.
fn bias(c: &Config, layer: usize) -> Vec<f32> {
    values::around(c.experts, 90 + layer, 0.5)
}

/// `file` with each layer's bias to pick by, [`bias`], beside its router.
fn with_bias(file: &TensorFile, c: &Config) -> TensorFile {
    let mut file = file.clone();
    for layer in 0..c.layers {
        let name = format!("layers.{layer}.router.bias");
        let desc = TensorDesc::new(DType::F32, [c.experts]);
        file.insert(name, desc, values::bytes(DType::F32, &bias(c, layer)))
            .unwrap();
    }
    file
}

/// The experts that the route of the made-up model picks for `row` of a router of `matrix` and `bias`: its logits of `f64` sums, then
/// its scores and picks as a route lands them.
fn route_picks(c: &Config, (matrix, bias): (&[f32], &Vec<f32>), row: &[f32]) -> Vec<u16> {
    #[expect(clippy::cast_possible_truncation, reason = "a logit, in f32")]
    let mut logits: Vec<f32> = (matrix.chunks_exact(c.hidden))
        .map(|weights| {
            let dot: f64 = weights.iter().zip(row).map(|(w, x)| f64::from(w * x)).sum();
            dot as f32
        })
        .collect();
    let params = PartedParams {
        dtype: DTYPE,
        logits: DTYPE,
        hidden: c.hidden,
        experts: c.experts,
        top: c.top,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            to: None,
        },
        order: CombineOrder::ExpertId,
    };
    let rows = parted_rows::<Softmax, Best, OfScores>(&params, (bias, &[]), &mut logits, &[]);
    rows.unwrap().remove(0).ids
}

#[test]
fn a_guessers_gates_rank_as_the_route_does_by_the_bias_it_picks_by_too() {
    let c = Config::routed();
    let file = Arc::new(with_bias(&weights(&c), &c));
    let tensors = Tensors::of(Arc::clone(&file)).stored_as::<Dense>();
    let prepared = FromSpec::open(spec_of::<Landing, _, _, _>(&c, &picking(&c)), &tensors).unwrap();
    let gates = <Spec<Landing> as Routers<Dense>>::routers(&prepared).unwrap();

    // Each layer's gate picks for each row what the route does of its router and bias, which changes what some rows pick.
    let routers = testing::routers(&c, &*file).unwrap();
    assert_eq!(
        gates.keys().collect::<Vec<_>>(),
        routers.keys().collect::<Vec<_>>()
    );
    let rows: Vec<Vec<f32>> = (0..32)
        .map(|seed| values::around(c.hidden, seed, 1.0))
        .collect();
    for (layer, matrix) in routers {
        let bias = bias(&c, layer.into());
        let mut moved = false;
        for row in &rows {
            let picked = route_picks(&c, (&matrix, &bias), row);
            assert_eq!(gates[&layer].best(row, c.top), picked, "{layer}");
            moved |= picked != route_picks(&c, (&matrix, &Vec::new()), row);
        }
        assert!(moved, "{layer}");
    }
}

#[test]
fn a_bias_is_read_as_stored_and_a_matrix_under_its_name_is_none_the_spec_reads() {
    let c = Config::routed();
    let resolved = spec_of::<Landing, _, _, _>(&c, &picking(&c))
        .resolve()
        .unwrap();
    let names = resolved.names();
    assert!((0..c.layers).all(|layer| !names.contains(&format!("layers.{layer}.router.bias"))));

    // A quantized matrix of that name, which a plain format doesn't hold, is left alone.
    let mut file = with_bias(&weights(&c), &c);
    for layer in 0..c.layers {
        let name = format!("layers.{layer}.router.bias.weight");
        let desc = TensorDesc::new(DType::U32, [c.experts, 1]);
        file.insert(name, desc, vec![0; c.experts * 4]).unwrap();
    }
    let file = Arc::new(file);
    let tensors = Tensors::of(Arc::clone(&file)).stored_as::<Dense>();
    FromSpec::open(spec_of::<Landing, _, _, _>(&c, &picking(&c)), &tensors).unwrap();
}

#[test]
fn a_bias_to_pick_by_changes_a_routes_picks_and_a_packed_route_that_runs_refuses_one() {
    let c = Config::routed();
    let file = with_bias(&weights(&c), &c);

    // Picking by a bias, the made-up model scores otherwise.
    let plain = composed(spec::<Landing, _, _, _>(&c), &file).unwrap();
    let picked = composed(spec_of::<Landing, _, _, _>(&c, &picking(&c)), &file).unwrap();
    assert_ne!(plain, picked);

    // A packed route, finished on the device, picks by its scores alone: refused before the bias is read, and before the decoder's
    // weights are uploaded.
    let unread = weights(&c);
    let got = composed(spec_of::<Staying, _, _, _>(&c, &picking(&c)), &unread).map(drop);
    assert_matches!(
        cause::<ExpertSpecError>(&got.unwrap_err()),
        ExpertSpecError::Bias
    );

    // Experts declared and run nowhere, only records, may name one.
    let mut records = spec::<Staying, _, _, _>(&c);
    let (name, entry) = (Name::under("layers.0"), Name::under("layers.0.feed_norm"));
    records.declare_experts(picking(&c), name, entry, 5);
    composed(records, &unread).unwrap();
}

/// [`spec`]'s model, and extra experts declared for their records alone, which a checkpoint may lack, numbered after its layers.
fn with_records(c: &Config) -> Spec<Landing> {
    let mut spec = spec::<Landing, _, _, _>(c);
    let records = ExpertsSpec {
        optional: true,
        ..experts(c)
    };
    let key = u16::try_from(c.layers).unwrap();
    spec.declare_records(records, Name::under("extra"), key);
    spec
}

/// `file`, and those of `held` of the extra experts: layer 0's records, under their name.
fn with_extra(file: &TensorFile, held: &[usize]) -> TensorFile {
    let mut extra = file.clone();
    for (name, tensor) in &file.tensors {
        let Some(record) = name.strip_prefix("layers.0.experts.") else {
            continue;
        };
        let expert: usize = record.split('.').next().unwrap().parse().unwrap();
        if held.contains(&expert) {
            (extra.tensors).insert(format!("extra.experts.{record}"), tensor.clone());
        }
    }
    extra
}

#[test]
fn records_alone_may_be_missing_whole_but_not_in_part_on_a_rank_alone_or_between_ranks() {
    let c = Config::routed();
    let file = weights(&c);
    let (every, extra) = ((c.layers + 1) * c.experts, c.layers);
    macro_rules! built {
        ($spec:expr, $file:expr) => {
            Engine::composed($spec)
                .with_tensors(Tensors::of($file).stored_as::<Dense>())
                .on(&cores())
                .with_experts(|experts| experts.cached_in(held(every)))
        };
    }
    let alone = |spec: Spec<Landing>, file: &TensorFile| {
        built!(spec, file.clone()).build().and_then(|mut ready| {
            let got = picks(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).map_err(Into::into)
        })
    };
    let want = alone(spec::<Landing, _, _, _>(&c), &file).unwrap();
    let all: Vec<usize> = (0..c.experts).collect();

    // Alone: none of them, or all, change nothing; some of them alone are refused, naming the first missing.
    for held in [&[][..], &all] {
        let got = alone(with_records(&c), &with_extra(&file, held));
        assert_eq!(got.unwrap(), want, "{held:?}");
    }
    let got = alone(with_records(&c), &with_extra(&file, &[1, 2])).map(drop);

    assert_matches!(
        got, Err(BuildError::Component(Error::Request(cause)))
            if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::Gap { layer, expert: 0, .. }) if usize::from(*layer) == extra)
    );

    // Two ranks: all of them between them, or none, change nothing; some of them between them are refused.
    let ranks = |lead: &[usize], helper: &[usize]| {
        let (lead, helper) = (with_extra(&file, lead), with_extra(&file, helper));
        let (requester, server) = inproc::link();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                let tensors = Tensors::of(helper.clone()).stored_as::<Dense>();
                let experts = ServedExperts::of_spec(with_records(&c), tensors);
                worker(&cores(), experts.cached_in(held(every))).run_over(server)
            });
            let routing = built!(with_records(&c), lead.clone())
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(requester)))
                .build()
                .and_then(|mut ready| {
                    let got = picks(ready.engine(), &PROMPT, NEW);
                    ready.finish(Ok(got)).map_err(Into::into)
                });
            (routing, serving.join().unwrap())
        })
    };
    for (lead, helper) in [(&[1, 3][..], &[0, 2, 4, 5][..]), (&[], &[])] {
        let (got, served) = ranks(lead, helper);
        assert_eq!(got.unwrap(), want, "{lead:?}, {helper:?}");
        served.unwrap();
    }
    let (got, _) = ranks(&[1, 3], &[2]);
    assert_matches!(
        cause(&got.unwrap_err()),
        RecordError::Gap { layer, expert: 0, .. }
            if usize::from(*layer) == extra
    );
}

/// A device whose backend couldn't run them, and with fewer slots than they are, may hold experts declared for their records alone: it is
/// asked for neither.
#[test]
fn records_alone_need_a_device_that_holds_them_and_no_more() {
    let c = Config::routed();
    let mut file = with_extra(&weights(&c), &(0..c.experts).collect::<Vec<_>>());
    for (name, (desc, bytes)) in &mut file.tensors {
        if name.starts_with("extra.") {
            *bytes = values::bytes(DType::BF16, &values::floats(desc.dtype, bytes));
            desc.dtype = DType::BF16;
        }
    }
    let file = Arc::new(file);
    let desk = Host::local("desk");
    let gpu = desk.device("gpu").driven_by(Cpu).host_memory();
    let run = |name, layers: [Vec<u16>; 3]| {
        let driver = InPlace::new(ExpertsOnly::refusing(DType::BF16), ());
        let narrow = desk.device(name).driven_by(driver).own_memory();
        let store = |slots| held(slots).evicted_by(KeepAll);
        let built = Engine::composed(with_records(&c))
            .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
            .on(&gpu)
            .with_experts(|experts| {
                let local = LocalExperts::on(&narrow).cached_in(store(3));
                let pool = ExpertPool::over(OwnDevice).and(local);
                let placed = Written(layers.into());
                experts
                    .cached_in(store(3 * c.experts))
                    .provided_by(pool.placed_by(placed))
            })
            .build();
        built.and_then(|mut ready| {
            let got = picks(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).map_err(Into::into)
        })
    };

    let (own, split, beside) = (vec![0; 6], vec![0, 1, 0, 1, 0, 1], vec![1; 6]);
    let want = run("idle", [own.clone(), own.clone(), own]).unwrap();
    let got = run("narrow", [split.clone(), split, beside]).unwrap();
    assert_eq!(got, want);
}
