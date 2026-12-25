//! A model composed in code ([`Engine::composed`](super::Engine::composed)), built from tensors of a folder or without one, with routed
//! experts or without them:
//!
//! ```ignore
//! let mut ready = rheon::Engine::composed(spec)
//!     .with_tensors(Tensors::of(&source).stored_as::<Dense>())
//!     .on(gpu)
//!     .build()?;
//! ```
//!
//! Its spec says what it is: no `config.json` describes it. A folder's, if it has one, says what it does of how its weights are
//! quantized, and nothing else is read of the folder. Every matrix that the spec loads is held against the format before a value is
//! read ([`Tensors::format`]; [`Opened::described`] with experts, whose records are held too), as the source holds it; tensors that it
//! doesn't load are left alone. A reply ends at the spec's stops alone.
//!
//! A model with routed experts reads them, unless told otherwise, from the tensors it is given ([`Given`]), which a folder needn't hold.
//! Its loading contract is its spec's ([`FromSpec`]), and a family's model that is its spec has it too
//! ([`Specced`](super::family::Specced)). It runs alone, and over ranks as a family's model does
//! ([`LinkedExperts`](super::LinkedExperts), `serving_over`) when each of its chosen pieces is compared ([`ComparedChoices`]): the rank that routes tells each other its spec as it compares it,
//! which that rank checks against its own, naming the first setting that differs; names of tensors aren't compared. A dense model has
//! no experts to choose for:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, decoder::spec::{Composed, Spec}, mixers::Attention};
//! # fn composed(spec: Spec<Composed<Attention>>) {
//! let builder = Engine::composed(spec).with_experts(|experts| experts.without_guesses());
//! # }
//! ```
//!
//! Nor other ranks to route to:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::LinkedExperts, decoder::spec::{Composed, Spec}, mixers::Attention};
//! # use rheon::transport::inproc::Requester;
//! # fn composed(spec: Spec<Composed<Attention>>, link: Requester) {
//! let builder = Engine::composed(spec)
//!     .with_experts(|experts| experts.provided_by(LinkedExperts::over(link)));
//! # }
//! ```
//!
//! And a family's model, which its folder's `config.json` describes, isn't built from tensors without one:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, TensorFile, builder::Opens, cluster::{Device, InMemory}, family::Tensors};
//! # use rheon::{layers::base::{BestTokens, ChooseTokens}, testing::{MadeUp, Ops}};
//! # fn folderless(gpu: &Device<impl Opens<Backend: Ops + BestTokens + ChooseTokens>, InMemory>, file: &TensorFile) {
//! let ready = Engine::for_model::<MadeUp>()
//!     .with_tensors(Tensors::of(file).stored_as::<Dense>())
//!     .on(gpu)
//!     .build();
//! # }
//! ```

use std::{
    collections::{BTreeMap, BTreeSet},
    mem,
    path::Path,
    sync::Arc,
};

use rheon_core::{
    Architecture, Backend, Drive, Error, Expert, ExpertArithmetic, ExpertCatalog, ExpertKey,
    ExpertStore, Experts, FromFiles, Listed, QuantFormat, ReadBack, Result, SequenceState, Set,
    TensorSource, prepare::Prepare,
};
use rheon_decoder::{
    Decoder, DraftJoin, Ends, Feed, NoExperts, Picking, TokenPart,
    spec::{
        self, Built, Choices, ComparedChoices, DenseKind, Desc, Describe, Described, DescribesEnds,
        DescribesExpert, DraftKind, ExpertsChoice, LoadEnds, LoadFeed, LoadJoin, LoadJoinShortcut,
        LoadOn, LoadShortcut, LoadTokenMixer, LoadTokens, Map, Named, NamedJoin, NamedShortcut,
        Resolved, RouteChoice, RouteOn, RoutedExperts, RoutedKind, Spec, TokenPartOf, Value,
    },
};
use rheon_devices::VisitDevices;
use rheon_experts_ssd::DiskRows;
use rheon_layers::{
    base::{Add, BestTokens, ChoosingOn, Linear},
    moe::{MakeRouted, MoeCombine, Pick, RunsExperts},
    residual::{Residual, ResidualKind},
};
use rheon_mixers::TokenMixer;
use rheon_predict::{Gate, Order};
use rheon_settings::Settings;
use rheon_topology::DeviceRef;

use super::{
    Agreement, Build, BuildResult, Builder, EngineOn, ExpertBackend, ExpertChoices, ExpertProvider,
    MakeServing, ModelError, NoText, On, Opens, RankFiles, ReadyAlone, ReadyOn, ReadyRouted,
    RoutedBackend, RoutedModel, RunsModel, Served, ServingOver, Slot, Source,
    family::{
        self, ExpertParts, ExpertSource, Form, LoadRouted, Loaded, Loading, Opened, Reads, Tensors,
        has_tables,
    },
    guesser::{MakeGuesser, Routers},
    opened,
    parts::ExpertError,
    parts::{self, Ending},
    routing,
    sections::{self, ComposedRoutedSettings, ComposedSettings, Own, ServingParts, Validation},
    serve,
    store::{Faded, Given, MakeStore, OnDemand},
    tensors::Dir,
    with_provider,
};

/// A model composed in code of choices `C`, its matrices stored in format `Q`, on backend `B`, its tables' rows read from disk if the
/// builder's `tables` settings say so.
pub type ComposedModel<B, C, Q> = Decoder<Described<C, Q, DiskRows>, B>;

/// Its engine, alone.
pub type ComposedEngine<B, C, Q> = EngineOn<B, ComposedModel<B, C, Q>>;

/// Its engine, ready.
pub type ReadyComposed<B, C, Q> = ReadyOn<B, ComposedModel<B, C, Q>>;

/// A model composed in code with routed experts, of choices `C`, its matrices stored in format `Q` among tensors `T`, alone and ready,
/// its store made by `S` and its guesser by `G`.
pub type ReadyComposedRouted<B, C, Q, T, S = GivenStore, G = super::Lookahead> =
    ReadyAlone<B, Spec<C>, Q, T, (), S, G>;

/// What makes the store of a model composed in code unless told otherwise: experts loaded when they are asked for, read from the tensors
/// it is given, kept as uses fade.
pub type GivenStore = OnDemand<Faded, Given>;

/// What is chosen about a model composed in code's experts unless told otherwise: [`GivenStore`], and guessing ahead.
pub type ComposedChoices = ExpertChoices<GivenStore>;

/// The experts of a model composed in code with choices `C`, stored in format `Q`.
pub type ExpertsOf<C, Q> = <Spec<C> as ExpertSource<Q>>::Experts;

/// Whether a model composed in code is dense ([`DenseKind`]) or routes to experts ([`RoutedKind`]): how the rank that runs it builds, of tensors `T`
/// stored as `F` says in the folder `D` or none, with what `E` chooses about its experts.
pub trait SpecKind<'a, V, C: Choices, T, F, D, E> {
    /// What it builds.
    type Ready;

    /// Builds the model `spec` describes.
    fn built(
        spec: Spec<C>,
        device: DeviceRef<V>,
        tensors: Tensors<'a, T, F, D>,
        settings: Settings,
        experts: E,
    ) -> BuildResult<Self::Ready>;
}

impl<'a, V, C, T, F, D, E> Build<DeviceRef<V>, Spec<C>, Tensors<'a, T, F, D>, NoText, E>
    for RunsModel
where
    C: Choices,
    <C::Experts as ExpertsChoice>::Kind: SpecKind<'a, V, C, T, F, D, E>,
{
    type Ready = <<C::Experts as ExpertsChoice>::Kind as SpecKind<'a, V, C, T, F, D, E>>::Ready;

    fn build(
        self,
        spec: Spec<C>,
        device: DeviceRef<V>,
        tensors: Tensors<'a, T, F, D>,
        settings: Settings,
        NoText: NoText,
        experts: E,
    ) -> BuildResult<Self::Ready> {
        <C::Experts as ExpertsChoice>::Kind::built(spec, device, tensors, settings, experts)
    }
}

impl<'a, V, B, C, T, F, D, E> SpecKind<'a, V, C, T, F, D, E> for DenseKind
where
    V: Opens<Backend = B>,
    B: Prepare + BestTokens + ReadBack,
    C: Choices,
    Spec<C>: DenseSpec<B, F::Quant, Choices = C>,
    T: Listed,
    F: Form,
    D: Dir,
    Desc<C::TokenMixer>: Named,
    Desc<C::Feed>: Named,
    Desc<C::Tokens>: Named,
    Desc<C::Shortcut>: NamedShortcut,
    Desc<C::Ends>: Named,
    Desc<C::Join>: NamedJoin,
    Desc<C::Experts>: Named,
    <DenseSpecModel<B, C, F::Quant> as Architecture<B>>::State: SequenceState,
    <<DenseSpecModel<B, C, F::Quant> as Architecture<B>>::State as SequenceState>::Checkpoint:
        Clone,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyOn<B, DenseSpecModel<B, C, F::Quant>>;

    /// Reads the engine's, the tables' (where its choices may have them) and the backend's settings; resolves the spec; makes the
    /// format of the tensors' files and the call, every matrix that the spec loads held against it, its tables not; prepares the
    /// backend; loads the model, its tables read as their settings say; makes the engine, which ends a reply at the spec's stops.
    /// Fails for a folder of experts of their own, which it doesn't read.
    fn built(
        spec: Spec<C>,
        device: DeviceRef<V>,
        tensors: Tensors<'a, T, F, D>,
        mut settings: Settings,
        _: E,
    ) -> BuildResult<Self::Ready> {
        let own = ComposedSettings::<B>::read(&mut settings, device.id(), has_tables::<C>())?;
        no_folder_of_experts(tensors.experts)?;
        let tables = sections::opener(own.tables.as_ref(), tensors.dir.folder())?;

        let resolved = spec.resolve()?;
        let names = (resolved.names(), resolved.tables());
        let format = tensors.format(&|tensor: &str| reads::<F::Quant>(&names, None, tensor))?;

        let (backend, mut devices) = opened(&device, &own.backend)?;
        let mut with = Loading {
            tables: &tables,
            devices: &mut devices,
            settings: &mut settings,
        };
        let source = tensors.source;
        let loaded = <Spec<C> as DenseSpec<B, F::Quant>>::load(
            resolved,
            Arc::clone(&backend),
            &format,
            source,
            &mut with,
        )?;

        // No folder's end tokens: the spec's alone.
        let engine =
            parts::engine_settings(&own.engine, Ending::Own, &[]).map_err(ModelError::from)?;
        let on_device = own.engine.choose_on_device;
        ReadyOn::new(
            (backend, devices),
            (loaded, &tables),
            (engine, on_device),
            (),
        )
    }
}

/// A spec without routed experts that loads on backend `B`, its matrices stored in format `Q`: a dense model composed in code, and what
/// a family's dense model that is its spec forwards to ([`Specced`](family::Specced)).
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a dense spec that loads on `{B}` from matrices stored as `{Q}`",
    note = "a dense spec's choices route to no experts, and `{B}` has the ops of every piece they choose, its layer that guesses' too"
)]
pub trait DenseSpec<B: Backend, Q: FromFiles> {
    /// The choices of the spec.
    type Choices: Choices;
    /// The model, on `B`, which runs with the resolved spec and what loading found.
    type Model: Drive<B>;

    /// The model `resolved` describes, on `backend`, its rows' type known of `source`, whose matrices it reads in `format`; its tables'
    /// rows read from disk where `with` opens them, else into memory, and the devices that its pieces name opened by it.
    fn load(
        resolved: Resolved<Self::Choices>,
        backend: Arc<B>,
        format: &Q,
        source: &impl TensorSource,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model>>;
}

/// The model a dense spec of choices `C` loads on backend `B`, its matrices stored in format `Q`.
pub type DenseSpecModel<B, C, Q> = <Spec<C> as DenseSpec<B, Q>>::Model;

/// The decoder its spec describes, sharing it by `Arc`, its layer that guesses too, if it has one.
impl<B, Q, C> DenseSpec<B, Q> for Spec<C>
where
    B: Linear<Q> + Residual<C::Shortcut> + Residual<DraftKind<C>> + ReadBack,
    Q: FromFiles,
    C: Choices<Experts = NoExperts, Shortcut: ResidualKind, Join: DraftJoin<B, Q>>,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q, Picking: Picking<B>>,
    TokenPartOf<C, DiskRows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, DiskRows>, DiskRows>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    type Choices = C;
    type Model = ComposedModel<B, C, Q>;

    fn load(
        resolved: Resolved<C>,
        backend: Arc<B>,
        format: &Q,
        source: &impl TensorSource,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, ComposedModel<B, C, Q>>> {
        let resolved = Arc::new(resolved.typed(format, source)?);
        resolved.devices(with)?;
        let on = LoadOn::from(backend).beside(with.devices);
        let model = spec::build_shared(resolved, on, format, source, (), with.tables)?;
        Loaded::of_decoder(model)
    }
}

impl<'a, V, B, C, T, F, D, S, G, P> SpecKind<'a, V, C, T, F, D, ExpertChoices<S, G, P>>
    for RoutedKind
where
    V: Opens<Backend = B>,
    B: RoutedBackend<ExpertsOf<C, F::Quant>>,
    C: Choices,
    Spec<C>: FromSpec<F::Quant> + LoadRouted<B, F::Quant>,
    T: Listed + 'a,
    F: Form,
    D: Dir + 'a,
    P: ExpertProvider<B, RankFiles<'a, Spec<C>, F::Quant, T, OfSpec>>,
    S: MakeStore<B, ExpertsOf<C, F::Quant>, T>,
    G: MakeGuesser<B, S::Store, Spec<C>, F::Quant>,
    <RoutedModel<B, Spec<C>, F::Quant, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, Spec<C>, F::Quant, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint:
        Clone,
    <ExpertsOf<C, F::Quant> as Experts>::By: RunsExperts<B, ExpertsOf<C, F::Quant>>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyRouted<B, Spec<C>, F::Quant, T, P::Running, (), S, G>;

    /// Reads the engine's, the backend's and its parts' settings; prepares the backend and starts what provides its experts; resolves the
    /// spec, and opens the tensors by the names it gives them, every matrix it loads and every record of its experts held against the
    /// format; makes the catalog of its experts, its store and its guesser; loads the model; makes the engine, which ends a reply at the
    /// spec's stops. Fails for a folder of experts of their own, which it doesn't read.
    fn built(
        spec: Spec<C>,
        device: DeviceRef<V>,
        tensors: Tensors<'a, T, F, D>,
        mut settings: Settings,
        experts: ExpertChoices<S, G, P>,
    ) -> BuildResult<Self::Ready> {
        let ExpertChoices {
            store,
            guesser,
            provider,
        } = experts;
        provider.check()?;
        let providing = provider.settings(&mut settings, device.id())?;
        let read = ComposedRoutedSettings::<B, Own<(S::Settings, G::Settings)>>::read(
            &mut settings,
            device.id(),
            has_tables::<C>(),
        )?;
        no_folder_of_experts(tensors.experts)?;
        let tables = sections::opener(read.tables.as_ref(), tensors.dir.folder())?;
        let made = opened(&device, &read.backend)?;
        with_provider(device.id(), made, provider, &providing, |made, stage| {
            let own = RankFiles::of_spec(spec, &tensors, read.build.validation)?;
            // No folder's end tokens nor text: the spec's stops alone.
            let text = (Ending::Own, (), (|(), _| Ok(())) as fn(&(), &[u32]) -> BuildResult<()>);
            let parts = (device.id(), &read.parts, &providing);
            let parts = (parts, (&read.engine, &tables, &mut settings));
            let chosen = (store, guesser);
            routing::<B, Spec<C>, F::Quant, T, _, P, _, S, G>(
                &own, parts, made, stage, text, chosen,
            )
        })
    }
}

impl<C, T, F, D, V, B, L, S, G>
    Builder<Spec<C>, Tensors<'_, T, F, D>, On<V>, ServingOver<L>, NoText, ExpertChoices<S, G>>
where
    C: ComparedChoices,
    Spec<C>: FromSpec<F::Quant, Choices = C>,
    T: Listed,
    F: Form,
    D: Dir,
    V: Opens<Backend = B>,
    B: Prepare,
{
    /// Serves this rank's experts to the rank that routes until it stops, as a family's rank that serves does, but of its spec, which it
    /// compares with that rank's.
    pub fn serve_experts(self) -> BuildResult<Served>
    where
        L: MakeServing<B>,
        S: MakeStore<B, ExpertsOf<C, F::Quant>, T>,
        G: MakeGuesser<B, S::Store, Spec<C>, F::Quant>,
        B: ExpertBackend<ExpertsOf<C, F::Quant>>,
        <ExpertsOf<C, F::Quant> as Experts>::By: RunsExperts<B, ExpertsOf<C, F::Quant>>,
    {
        let ServingOver(link) = self.role;
        let (tensors, mut settings, On(device)) = (self.tensors, self.settings, self.device);
        let settings = ComposedRoutedSettings::<
            B,
            ServingParts<S::Settings, G::Settings, L::Settings>,
        >::read(&mut settings, device.id(), has_tables::<C>())?;
        no_folder_of_experts(tensors.experts)?;
        let level = settings.build.validation;
        let own = RankFiles::of_spec(self.model, &tensors, level)?;
        let made = opened(&device, &settings.backend)?;
        let (Own((stored, guessing)), linking) = &settings.parts;
        let parts = (stored, guessing, linking);
        serve(&own, (device.id(), made), parts, link, self.experts)
    }
}

/// What is said of a model composed in code beside its tensors: nothing, as its spec, which these are prepared with, says it all.
pub struct OfSpec;

impl<'a, C: Choices, T: Listed + 'a, Q: FromFiles> RankFiles<'a, Spec<C>, Q, T, OfSpec>
where
    Spec<C>: FromSpec<Q>,
{
    /// Those of `tensors`, opened as [`FromSpec::open`] opens them for `spec`, its rows' type known, held to the others as `level` says.
    fn of_spec(
        spec: Spec<C>,
        tensors: &Tensors<'a, T, impl Form<Quant = Q>, impl Dir + 'a>,
        level: Validation,
    ) -> BuildResult<Self> {
        let prepared = spec.open(tensors)?;
        Ok(Self {
            source: Source { prepared },
            said: OfSpec,
            validation: level,
        })
    }
}

impl<'a, C, T, Q> RankFiles<'a, Spec<C>, Q, T, OfSpec>
where
    C: ComparedChoices,
    Spec<C>: FromSpec<Q, Choices = C>,
    T: TensorSource + 'a,
    Q: FromFiles,
{
    /// The spec, as ranks compare it.
    fn tree(&self) -> Value {
        C::compared(<Spec<C> as FromSpec<Q>>::resolved(&self.source.prepared))
    }
}

/// Its spec, as ranks compare it; nothing besides.
impl<'a, C, T, Q> Agreement for RankFiles<'a, Spec<C>, Q, T, OfSpec>
where
    C: ComparedChoices,
    Spec<C>: FromSpec<Q, Choices = C>,
    T: TensorSource + 'a,
    Q: FromFiles,
{
    fn told(&self) -> Result<Value> {
        Ok(self.tree())
    }

    fn shared(&self) -> Value {
        Value::Object(Map::new())
    }

    fn agrees(&self, theirs: &Value) -> Result<()> {
        spec::agree(&self.tree(), theirs)
    }
}

/// Fails for a folder of experts of their own, which a model composed in code doesn't read.
fn no_folder_of_experts<T>(experts: Option<(&Path, &T)>) -> BuildResult<()> {
    match experts {
        Some(_) => Err(ModelError::ExpertFolder("a model composed in code").into()),
        None => Ok(()),
    }
}

/// What a spec that loads the matrices `names` and reads the tables `tables`, and whose experts' records are of the matrices `records`,
/// reads `tensor` as: part of a matrix, of an expert's, or of a table, whole or a shard of it (`{table}.shard_{i}`), if it is a part of
/// one of them as format `Q` names it; else nothing.
fn reads<Q: QuantFormat>(
    (names, tables): &(BTreeSet<String>, BTreeSet<String>),
    records: Option<&BTreeSet<String>>,
    tensor: &str,
) -> Reads {
    let of_table = |matrix: &str| {
        let whole = matrix
            .rsplit_once(".shard_")
            .and_then(|(table, shard)| shard.parse::<u16>().is_ok().then_some(table));
        tables.contains(whole.unwrap_or(matrix))
    };
    match Q::matrix_of(tensor) {
        Some(matrix) if names.contains(matrix) => Reads::Matrix,
        Some(matrix) if records.is_some_and(|records| records.contains(matrix)) => Reads::Expert,
        Some(matrix) if of_table(matrix) => Reads::Table,
        _ => Reads::Nothing,
    }
}

/// A model that a spec describes, with routed experts stored in format `Q`, prepared of tensors: what a family's model that is its spec
/// forwards to ([`Specced`](family::Specced)).
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a spec of routed experts stored as `{Q}` that the builder loads",
    note = "a spec's choices route to experts of a kind described as its records hold them (`RoutedExperts<K, R, W, E>`, `DescribesExpert<K>`), its ends typing its rows (`DescribesEnds`)"
)]
pub trait FromSpec<Q: FromFiles>: ExpertSource<Q> + Sized {
    /// The choices of the spec.
    type Choices: Choices;

    /// It, of `tensors` opened as a family's folder is: resolved, its rows' type known, as it says or as its ends are stored; its experts'
    /// records named as it names them, in place of the family's.
    fn prepare<'a, T: TensorSource + 'a>(
        self,
        tensors: Opened<'a, T, Q>,
    ) -> Result<Self::Prepared<'a, T>>;

    /// It, of `tensors` opened by the names it gives them ([`Opened::described`]): every matrix that it loads, and every record of its
    /// experts, held against the format; its rows' type known.
    fn open<'a, T: Listed + 'a>(
        self,
        tensors: &Tensors<'a, T, impl Form<Quant = Q>, impl Dir + 'a>,
    ) -> Result<Self::Prepared<'a, T>>;

    /// It resolved, its rows' type known.
    fn resolved<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Resolved<Self::Choices>;
}

/// A spec of choices `C` resolved, its rows' type known, and the tensors `T` it was prepared of, stored in format `Q`: what a model
/// composed in code is on no backend.
pub struct SpecSource<'a, C: Choices, T, Q> {
    resolved: Arc<Resolved<C>>,
    opened: Opened<'a, T, Q>,
}

impl<'a, C: Choices, T, Q> SpecSource<'a, C, T, Q> {
    /// The resolved spec, which the model it loads shares.
    pub const fn resolved(&self) -> &Arc<Resolved<C>> {
        &self.resolved
    }

    /// The tensors.
    pub const fn opened(&self) -> &Opened<'a, T, Q> {
        &self.opened
    }
}

/// Every expert of each part that its spec declares, which the catalog describes as its records' names and the settings its expert's
/// description gives.
impl<Q, C, K, R, W, E> ExpertSource<Q> for Spec<C>
where
    Q: FromFiles,
    C: Choices<Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: RouteChoice,
    W: 'static,
    E: 'static,
{
    type Experts = Set<K, Q, E>;
    type Prepared<'a, T: TensorSource + 'a> = SpecSource<'a, C, T, Q>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p SpecSource<'a, C, T, Q>,
    ) -> &'p Opened<'a, T, Q> {
        &prepared.opened
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &SpecSource<'a, C, T, Q>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        // The records' names as the spec named them when it was prepared, each layer's settings the spec's.
        let (experts, params) = (&prepared.opened.experts, prepared.resolved.expert_params()?);
        let layers = experts.names.iter().map(|names| {
            let params = params
                .get(&names.layer)
                .ok_or_else(|| Error::request(ExpertError::Spec { layer: names.layer }))?;
            Ok((names, params.clone()))
        });
        let layers = layers.collect::<Result<Vec<_>>>()?;
        ExpertCatalog::held(&experts.format, source, layers)
    }

    /// Those of the parts that run: experts declared and run nowhere are only records, as a migration takes them.
    fn runs<'a, T: TensorSource + 'a>(prepared: &SpecSource<'a, C, T, Q>, key: ExpertKey) -> bool {
        prepared.resolved.runs_experts(key.layer)
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p SpecSource<'a, C, T, Q>,
    ) -> &'p impl ExpertArithmetic<Self::Experts> {
        &*prepared.resolved
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &SpecSource<'a, C, T, Q>) -> usize {
        prepared.resolved.routes().map_or(0, |routes| routes.top)
    }
}

impl<Q, C, K, R, W, E> FromSpec<Q> for Spec<C>
where
    Q: FromFiles,
    C: Choices<Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: RouteChoice,
    W: 'static,
    E: 'static,
    Desc<C::TokenMixer>: Named,
    Desc<C::Feed>: Named,
    Desc<C::Tokens>: Named,
    Desc<C::Shortcut>: NamedShortcut,
    Desc<C::Ends>: DescribesEnds,
    Desc<C::Join>: NamedJoin,
{
    type Choices = C;

    fn prepare<'a, T: TensorSource + 'a>(
        self,
        tensors: Opened<'a, T, Q>,
    ) -> Result<SpecSource<'a, C, T, Q>> {
        let resolved = self.resolve()?.typed(&tensors.format, &tensors.tensors)?;
        // One description of the records, the spec's, for the catalog and whatever else reads them by name.
        let mut tensors = tensors;
        // The family's names go before the spec's are made.
        drop(mem::take(&mut tensors.experts.names));
        tensors.experts.names = (resolved.experts()?.into_iter())
            .map(|(names, _)| names)
            .collect();
        Ok(SpecSource {
            resolved: Arc::new(resolved),
            opened: tensors,
        })
    }

    /// Each tensor read as the spec reads it: a matrix it loads, an expert's of its records, a table's, or nothing.
    fn open<'a, T: Listed + 'a>(
        self,
        tensors: &Tensors<'a, T, impl Form<Quant = Q>, impl Dir + 'a>,
    ) -> Result<SpecSource<'a, C, T, Q>> {
        let resolved = self.resolve()?;
        let (names, records) = ((resolved.names(), resolved.tables()), resolved.records()?);
        let read_as = |tensor: &str| reads::<Q>(&names, Some(&records), tensor);
        let (opened, resolved) = Opened::described(tensors, &read_as, |format, view| {
            let typed = resolved.typed(format, view)?;
            let experts = typed.experts()?.into_iter().map(|(names, _)| names);
            Ok((experts.collect(), typed))
        })?;
        Ok(SpecSource {
            resolved: Arc::new(resolved),
            opened,
        })
    }

    fn resolved<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p SpecSource<'a, C, T, Q>,
    ) -> &'p Resolved<C> {
        &prepared.resolved
    }
}

/// The router of each part of the trunk, and the bias it picks by, read as its description says, ranking as the spec's route does;
/// every part in the order the spec runs them, the layer that guesses' last, which isn't guessed.
impl<Q, C, K, R, W, E> Routers<Q> for Spec<C>
where
    Q: FromFiles,
    C: Choices<Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: RouteChoice,
    W: 'static,
    E: 'static,
{
    type Score = R::Score;
    type Pick = R::Pick;

    /// None for a route that picks by tokens: a guesser has none, and guesses nothing of it.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &SpecSource<'a, C, T, Q>,
    ) -> Result<BTreeMap<u16, Gate<R::Score, R::Pick>>> {
        if <R::Pick as Pick>::TOKENS {
            return Ok(BTreeMap::new());
        }

        let (resolved, opened) = (&prepared.resolved, &prepared.opened);
        let (spec, rows) = (resolved.routes()?, resolved.activations()?);
        let routers = resolved
            .routers(&opened.format, &opened.tensors)?
            .into_iter();
        let routers = routers
            .map(|(key, router)| Ok((key, router.matrix, R::pick(&spec.route, router.pick)?)));
        let logits = R::logits(&spec.route, rows.dtype);
        family::gates(routers, spec.experts, logits)
    }

    fn order<'a, T: TensorSource + 'a>(prepared: &SpecSource<'a, C, T, Q>) -> Order {
        Order::listed(prepared.resolved.experts_order())
    }
}

/// The decoder its spec describes, over any store of its experts, its tables' rows read from disk if the builder's settings say so.
impl<B, Q, C, K, R, W, E> LoadRouted<B, Q> for Spec<C>
where
    B: Linear<Q> + Residual<C::Shortcut> + Residual<DraftKind<C>> + MoeCombine + Add + ReadBack,
    Q: FromFiles,
    C: Choices<Shortcut: ResidualKind, Join: DraftJoin<B, Q>, Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: RouteChoice + RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Set<K, Q, E>, R>,
    E: RunsExperts<B, Set<K, Q, E>>,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q, Picking: Picking<B>>,
    TokenPartOf<C, DiskRows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, DiskRows>, DiskRows>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    type Model<S: ExpertStore<B> + 'static> = Built<C, B, Q, Arc<S>, DiskRows>;

    fn devices<'a, T: TensorSource + 'a>(
        prepared: &SpecSource<'a, C, T, Q>,
        visit: &mut impl VisitDevices,
    ) -> Result<()> {
        prepared.resolved.devices(visit)
    }

    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &SpecSource<'a, C, T, Q>,
        experts: ExpertParts<Set<K, Q, E>, S>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        let (resolved, opened) = (Arc::clone(&prepared.resolved), &prepared.opened);
        let (format, source) = (&opened.format, &opened.tensors);
        let on = LoadOn::from(backend).beside(with.devices);
        let model = spec::build_shared(resolved, on, format, source, experts, with.tables)?;
        Loaded::of_decoder(model)
    }
}
