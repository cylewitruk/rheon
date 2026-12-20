//! A made-up model composed in code routed by the fused route (a sigmoid router with a bias it picks by, finished on the device): it
//! gives the bytes of the same route made by hand whichever way its experts run, from routes landed on the host (`OnHost`), listed on
//! the device (`Listed`), or started early (`Early`), each of which runs its experts so.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    CombineOrder, DType, Dense, ExpertCatalog, ExpertStore, Result, TensorDesc, TensorFile,
    capability::ExactOn,
};
use rheon_decoder::{
    Decoder, Gated, NoDraft, NoTokens, Routed, Table,
    spec::{
        self, Composed, ExpertsOn, FusedSpec, GatedSpec, RoutedExperts, RoutesSpec, Spec,
        build_with,
    },
};
use rheon_experts::{OnDemand, Resident, SourceReader, testing::KeepAll};
use rheon_layers::{
    ffn::SwigluArithmetic,
    moe::{Early, Fused, Listed, Normalize, OnHost, RouterParams, RouterWeights, Swiglu},
    residual::Plain,
    testing::{self as counted, Counting},
};
use rheon_mixers::Attention;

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

/// The model composed in code, its experts run as `W` says.
type Choices<W> =
    Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, Fused, W>>;
type Built<W, S> = spec::Built<Choices<W>, Backend, Dense, S>;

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

/// The model described, its router picking by `pick` besides its scores, if named.
fn described<W: 'static>(pick: Option<&str>) -> Spec<Choices<W>> {
    let routes = RoutesSpec {
        experts: COUNT,
        top: TOP,
        route: FusedSpec {
            normalize: Normalize::Always,
            scale: 2.5,
            order: CombineOrder::ExpertId,
        },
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
    let mut file = alone::swiglu_tensors(&alone::swiglu(INNER));
    let bias = (
        TensorDesc::new(DType::F32, [COUNT]),
        typed(DType::F32, &bias()),
    );
    file.tensors.insert("layers.0.router.bias".into(), bias);
    let file = Arc::new(file);

    let resolved = described::<W>(pick).resolve()?.typed(&Dense, &*file)?;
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
