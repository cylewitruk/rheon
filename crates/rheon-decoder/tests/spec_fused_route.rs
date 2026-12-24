//! A made-up model composed in code routed by the fused route (a sigmoid router with a bias it picks by, finished on the device): it
//! gives the bytes of the same route made by hand whichever way its experts run, from routes landed on the host (`OnHost`), listed on
//! the device (`Listed`), or started early (`Early`), each of which runs its experts so. It is described as the route in parts is, a spec
//! of either one of the other, which ranks tell apart, and refuses what its kernel doesn't do.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::tensor::TensorError;
use rheon_core::{
    CombineOrder, DType, Dense, ExpertCatalog, ExpertStore, Result, TensorDesc, TensorFile,
    capability::ExactOn,
};
use rheon_decoder::spec::Difference;
use rheon_decoder::spec::ExpertSpecError;
use rheon_decoder::{
    Decoder, Gated, NoDraft, NoTokens, Routed, Table,
    spec::{
        self, ComparedChoices, Composed, ExpertsOn, GatedSpec, OfScoresSpec, PickSizes,
        RouteChoice as _, RouteSpec, RoutedExperts, RoutesSpec, Spec, build_with,
    },
};
use rheon_experts::{OnDemand, Resident, SourceReader, testing::KeepAll};
use rheon_layers::{
    ffn::SwigluArithmetic,
    moe::{
        Best, Early, Fused, Listed, Normalize, OfScores, OnHost, Parted, ROUTER_EPSILON,
        RouterParams, RouterWeights, Sigmoid, Swiglu,
    },
    residual::Plain,
    testing::{self as counted, Counting},
};
use rheon_mixers::Attention;
use rheon_testing::cause;

use made::{
    Experts,
    alone::{self, Alone, COUNT, HIDDEN, T},
    experts, store, typed, values,
};

mod made;

const INNER: usize = 4;
const TOP: usize = 2;
const PROMPT: [u32; 5] = [3, 1, 4, 5, 9];
const DECODED: [u32; 2] = [2, 6];

/// How a test holds its experts: all of them, each in a room of its own.
trait Holds: ExpertStore<Backend> + Send + Sync + Sized + 'static {
    /// Every expert of `catalog`, read from `file`.
    fn hold(catalog: &Arc<ExpertCatalog<Experts>>, file: &Arc<TensorFile>) -> Self;
}

/// Loaded once.
impl Holds for Resident<Backend> {
    fn hold(catalog: &Arc<ExpertCatalog<Experts>>, file: &Arc<TensorFile>) -> Self {
        alone::held(catalog, file)
    }
}

/// Read as routes pick them, then kept: a layer may start early with them.
type Keeping = OnDemand<Backend, SourceReader<Experts, Arc<TensorFile>>, KeepAll>;

impl Holds for Keeping {
    fn hold(catalog: &Arc<ExpertCatalog<Experts>>, file: &Arc<TensorFile>) -> Self {
        let reader = SourceReader::new(Arc::clone(catalog), Arc::clone(file));
        let rooms = u32::try_from(COUNT).unwrap();
        OnDemand::with_rule(Arc::new(Backend::new()), rooms, reader, KeepAll).unwrap()
    }
}

/// The model made by hand, its routes landed on the host.
type Toy = Decoder<Alone, Backend, Routed<Backend, Experts, Fused, Resident<Backend>, OnHost>>;

/// The model composed in code, routed by `R`, its experts run as `W` says.
type RoutedBy<R, W> =
    Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, R, W>>;
type Choices<W> = RoutedBy<Fused, W>;
type Built<W, S> = spec::Built<Choices<W>, Backend, Dense, S>;

/// The route that the fused one computes, in parts.
type InParts = Parted<Sigmoid, Best, OfScores>;

/// What the router picks by besides its scores.
fn bias() -> Vec<f32> {
    values(COUNT, 70)
}

/// The model made by hand.
fn by_hand() -> Toy {
    let catalog = experts(alone::swiglu(INNER), COUNT);
    let route = RouterParams {
        dtype: T,
        hidden: HIDDEN,
        experts: COUNT,
        top: TOP,
        normalize: Normalize::Always,
        scale: 2.5,
        order: CombineOrder::ExpertId,
    };
    let router = RouterWeights {
        matrix: Buffer::from_f32s(&alone::router()),
        bias: Buffer::from_f32s(&bias()),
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

/// The hand-made route, described: its weights divided by their sum and the kernel's epsilon, scaled, nothing rounded.
fn route() -> RouteSpec<OfScoresSpec> {
    RouteSpec {
        rounded: false,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: ROUTER_EPSILON,
            scale: 2.5,
            rounded: false,
        },
        pick: (),
    }
}

/// The model described, its router picking by `pick` besides its scores, if named.
fn described<W: 'static>(pick: Option<&str>) -> Spec<Choices<W>> {
    let routes = RoutesSpec {
        experts: COUNT,
        top: TOP,
        route: route(),
    };
    let expert = GatedSpec {
        names: ["gate", "up", "down"].map(String::from),
        ..GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
    };
    alone::described(routes, expert, pick)
}

/// The model that [`described`] describes, its router picking by `pick`, its experts held in `S`.
fn composed<W, S>(pick: Option<&str>) -> Result<Built<W, S>>
where
    W: 'static,
    S: Holds,
    RoutedExperts<Swiglu, Fused, W>:
        ExpertsOn<Backend, Dense, S, Input = (Arc<ExpertCatalog<Experts>>, S)>,
{
    built(described::<W>(pick))
}

/// The made-up model's tensors, a bias to pick by among them.
fn tensors() -> TensorFile {
    let mut file = alone::swiglu_tensors(&alone::swiglu(INNER));
    let bias = (
        TensorDesc::new(DType::F32, [COUNT]),
        typed(DType::F32, &bias()),
    );
    file.tensors.insert("layers.0.router.bias".into(), bias);
    file
}

/// The model that `spec` describes, of [`tensors`], its experts held in `S`.
fn built<W, S>(spec: Spec<Choices<W>>) -> Result<Built<W, S>>
where
    W: 'static,
    S: Holds,
    RoutedExperts<Swiglu, Fused, W>:
        ExpertsOn<Backend, Dense, S, Input = (Arc<ExpertCatalog<Experts>>, S)>,
{
    built_of(spec, tensors())
}

/// The model that `spec` describes, of `file`, its experts held in `S`.
fn built_of<W, S>(spec: Spec<Choices<W>>, file: TensorFile) -> Result<Built<W, S>>
where
    W: 'static,
    S: Holds,
    RoutedExperts<Swiglu, Fused, W>:
        ExpertsOn<Backend, Dense, S, Input = (Arc<ExpertCatalog<Experts>>, S)>,
{
    let file = Arc::new(file);
    let resolved = spec.resolve()?.typed(&Dense, &*file)?;
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts()? {
        catalog.add_held(&Dense, &*file, params, &names)?;
    }
    let catalog = Arc::new(catalog);
    let store = S::hold(&catalog, &file);
    build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        &*file,
        (catalog, store),
    )
}

/// What the model composed in code gives, its router picking by `pick`, its experts held in `S` and run as `W` says.
fn ran<W, S>(pick: Option<&str>) -> Vec<u32>
where
    W: 'static,
    S: Holds,
    RoutedExperts<Swiglu, Fused, W>:
        ExpertsOn<Backend, Dense, S, Input = (Arc<ExpertCatalog<Experts>>, S)>,
{
    let model = composed::<W, S>(pick).unwrap();
    let start = |model: &Built<W, S>| model.state().unwrap();
    alone::scores((&model, model.config()), start, [&PROMPT, &DECODED])
}

/// The bits of every row's scores of the model composed in code, its experts held in `S` and run as `W` says, the prompt and the
/// decoded tokens read in steps of each of `cuts`.
fn cut<W, S>(cuts: &[&[usize]]) -> Vec<Vec<u32>>
where
    W: 'static,
    S: Holds,
    RoutedExperts<Swiglu, Fused, W>:
        ExpertsOn<Backend, Dense, S, Input = (Arc<ExpertCatalog<Experts>>, S)>,
{
    let model = composed::<W, S>(Some("bias")).unwrap();
    let start = |model: &Built<W, S>| model.state().unwrap();
    let tokens: Vec<u32> = PROMPT.iter().chain(&DECODED).copied().collect();
    (cuts.iter())
        .map(|cuts| alone::scores_cut((&model, model.config()), start, (&tokens, cuts)))
        .collect()
}

#[test]
fn a_fused_route_composed_in_code_gives_each_row_alone_however_a_prompt_is_cut() {
    fn exact<A: ExactOn<Backend>>() {}
    exact::<Built<OnHost, Resident<Backend>>>();
    exact::<Built<Listed, Resident<Backend>>>();
    exact::<Built<Early, Keeping>>();

    // Whole, then decoded; in pieces; a token a step; all at once.
    let cuts: [&[usize]; 4] = [&[5, 1, 1], &[2, 3, 1, 1], &[1; 7], &[7]];
    let ways = [
        ("on the host", cut::<OnHost, Resident<Backend>>(&cuts)),
        ("listed", cut::<Listed, Resident<Backend>>(&cuts)),
        ("early", cut::<Early, Keeping>(&cuts)),
    ];
    for (way, read) in ways {
        let whole = &read[0];
        assert_ne!(*whole, Vec::<u32>::new());
        for (pieces, scores) in cuts.iter().zip(&read) {
            assert_eq!(scores, whole, "{way}, {pieces:?}");
        }
    }
}

#[test]
fn a_fused_route_composed_in_code_is_the_one_made_by_hand_whichever_way_its_experts_run() {
    let toy = by_hand();
    let start = |toy: &Toy| toy.state().unwrap();
    let want = alone::scores((&toy, toy.config()), start, [&PROMPT, &DECODED]);
    assert_ne!(want, Vec::<u32>::new());

    // Routes landed on the host.
    assert_eq!(ran::<OnHost, Resident<Backend>>(Some("bias")), want);

    // Listed on the device, each layer's experts all staying: blocks run from them.
    let blocks = counted::blocks();
    assert_eq!(
        ran::<Counting<Listed>, Resident<Backend>>(Some("bias")),
        want
    );
    assert!(counted::blocks() > blocks);

    // Started early, with the experts the store keeps.
    let started = counted::started();
    assert_eq!(ran::<Counting<Early>, Keeping>(Some("bias")), want);
    assert!(counted::started() > started);

    // The bias it picks by counts: a router that names none picks by its scores alone.
    assert_ne!(ran::<OnHost, Resident<Backend>>(None), want);
}

#[test]
fn a_fused_route_is_described_as_the_route_in_parts_and_ranks_tell_them_apart() {
    // A spec of either is one of the other, every description moved over unchanged.
    let fused = described::<OnHost>(Some("bias"));
    let parted = fused.chosen::<RoutedBy<InParts, OnHost>>();
    assert_eq!(parted.routes_of().unwrap().route, route());
    let again = parted.chosen::<Choices<OnHost>>();
    assert_eq!(again.routes_of().unwrap().route, route());

    // Ranks of the two disagree, naming the route.
    let fused = <Choices<OnHost> as ComparedChoices>::compared(&again.resolve().unwrap());
    let parted = described::<OnHost>(Some("bias")).chosen::<RoutedBy<InParts, OnHost>>();
    let parted =
        <RoutedBy<InParts, OnHost> as ComparedChoices>::compared(&parted.resolve().unwrap());
    let error = spec::agree(&fused, &parted).unwrap_err();
    let difference = cause::<Difference>(&error);
    assert!(difference.path.ends_with("routes.route.piece"), "{error}");
    assert_eq!(difference.here.as_ref().unwrap(), "fused");
    assert_eq!(difference.there.as_ref().unwrap(), "parted");
}

#[test]
fn a_fused_route_refuses_what_its_kernel_does_not_do() {
    let sizes = PickSizes {
        experts: COUNT,
        top: TOP,
        vocab: alone::VOCAB,
    };
    Fused::check(&route(), sizes).unwrap();

    // Logits rounded to the rows' type, weights rounded so, or an epsilon of another sum.
    let refused = [
        (
            ExpertSpecError::RoundedLogits,
            RouteSpec {
                rounded: true,
                ..route()
            },
        ),
        (
            ExpertSpecError::RoundedWeights,
            RouteSpec {
                weigh: OfScoresSpec {
                    rounded: true,
                    ..route().weigh
                },
                ..route()
            },
        ),
        (
            ExpertSpecError::Epsilon {
                actual: 0.0,
                expected: ROUTER_EPSILON,
            },
            RouteSpec {
                weigh: OfScoresSpec {
                    epsilon: 0.0,
                    ..route().weigh
                },
                ..route()
            },
        ),
    ];
    for (why, desc) in refused {
        let got = Fused::check(&desc, sizes);
        assert_eq!(cause::<ExpertSpecError>(&got.unwrap_err()), &why);
    }

    // Asked before the decoder's weights are read: a missing one is refused otherwise, but the route first.
    let rounded = || {
        described::<OnHost>(Some("bias")).routes(RoutesSpec {
            experts: COUNT,
            top: TOP,
            route: RouteSpec {
                rounded: true,
                ..route()
            },
        })
    };
    let got = built::<OnHost, Resident<Backend>>(rounded()).map(drop);
    assert_matches!(
        cause::<ExpertSpecError>(&got.unwrap_err()),
        ExpertSpecError::RoundedLogits
    );

    let mut lacking = tensors();
    lacking.tensors.remove("norm.weight").unwrap();
    let lacks = built_of::<OnHost, Resident<Backend>>(described(Some("bias")), lacking.clone());
    let error = lacks.map(drop).unwrap_err();
    assert_matches!(cause(&error), TensorError::Missing { name } if name == "norm.weight");
    let got = built_of::<OnHost, Resident<Backend>>(rounded(), lacking).map(drop);
    assert_matches!(
        cause::<ExpertSpecError>(&got.unwrap_err()),
        ExpertSpecError::RoundedLogits
    );
}
