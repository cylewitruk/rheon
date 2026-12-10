//! The builder: [`Engine::builder`] collects a backend, a family's folder and its settings, and a rank's role among several; `build`
//! (or `serve_experts`, for a rank that serves) does the work, in the order it must happen.
//!
//! ```ignore
//! let mut ready = rheon::Engine::builder()
//!     .with_backend(metal::Backend::new()?)
//!     .with_model::<Qwen4, _>(Folder::new(&dir, &tensors))
//!     .with_settings(settings)
//!     .build()?;
//! ```
//!
//! A step that's missing is named:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, cpu, ready::{family::Folder, llama::Llama}, safetensors::Checkpoint};
//! # fn no_backend(folder: Folder<'_, Checkpoint<Vec<u8>>>) {
//! let ready = Engine::builder().with_model::<Llama, _>(folder).build();
//! # }
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, cpu};
//! let ready = Engine::builder().with_backend(cpu::Backend::new()).build();
//! ```
//!
//! A dense family has no other ranks to route to:
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, cpu, ready::{family::Folder, llama::Llama}, safetensors::Checkpoint};
//! # fn dense(folder: Folder<'_, Checkpoint<Vec<u8>>>, link: rheon::transport_inproc::Requester) {
//! let ready = Engine::builder()
//!     .with_backend(cpu::Backend::new())
//!     .with_model::<Llama, _>(folder)
//!     .routing(move |_: &_, _: &_| Ok(link));
//! # }
//! ```
//!
//! And a rank that serves experts builds no engine:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, cpu, ready::{family::Folder, qwen4::Qwen4}, safetensors::Checkpoint};
//! # fn serving(folder: Folder<'_, Checkpoint<Vec<u8>>>, link: rheon::transport_inproc::Server) {
//! let ready = Engine::builder()
//!     .with_backend(cpu::Backend::new())
//!     .with_model::<Qwen4, _>(folder)
//!     .serving(move |_: &_, _: &_| Ok(link))
//!     .build();
//! # }
//! ```

use std::{cell::Cell, collections::BTreeMap, sync::Arc};

use rheon_core::{
    Architecture, Backend, Described, ExpertCatalog, ExpertKey, ExpertLayout, Experts, ReadBack,
    Result, SequenceState, TensorSource,
    ir::{Scored, StepShape},
};
use rheon_experts::Recording;
use rheon_experts_ssd::{Reads as SourceReads, RowReads};
use rheon_layers_base::{BestTokens, ChoosingOn, OnDevice, Reads};
use rheon_layers_moe::{MoeCombine, RunsExperts};
use rheon_parallel_expert::{Copied, Exchange, FromCatalog, Marks, Placement};
use rheon_predict::Accuracy;
use rheon_transport::{Requests, Serves};

use super::{
    Routing, Split,
    family::{Family, Folder, LoadDense, LoadRouted, Loaded, Tables},
    give_up,
    parts::{self, Guesser, Saved},
    routing_on,
    sections::{HostSettings, LinkSettings, LoadSettings},
    serving,
};

pub use super::parts::Store;

/// The engine a builder makes: [`Engine::builder`].
pub struct Engine;

impl Engine {
    /// A builder with no step taken.
    pub const fn builder() -> Builder<Unset, Unset, Alone> {
        Builder {
            backend: Unset,
            model: Unset,
            role: Alone,
        }
    }
}

/// A builder, with its backend `Bk`, its model `M` and its rank's role `R`, each collected but not yet used.
pub struct Builder<Bk, M, R> {
    backend: Bk,
    model: M,
    role: R,
}

/// A step not taken yet.
pub struct Unset;

/// A backend given.
pub struct Backed<B>(B);

/// A family's folder given, and its settings if they are.
pub struct Modeled<'a, F: Family, T> {
    folder: Folder<'a, T>,
    settings: Option<F::Settings>,
}

/// One rank alone.
pub struct Alone;

/// The rank that routes, over the link that its connector makes.
pub struct RoutingOver<C>(C);

/// A rank that serves experts to the rank that routes, over the link that its connector makes.
pub struct ServingOver<C>(C);

/// The steps a builder may lack.
pub mod step {
    /// A backend: `with_backend`.
    pub struct Backend;
    /// A model: `with_model::<F, _>(folder)`.
    pub struct Model;
}

/// What a builder's state holds once the step `S` is taken.
#[diagnostic::on_unimplemented(
    message = "this builder has no {S} step yet",
    label = "taken before every step it needs",
    note = "call `with_backend(…)` and `with_model::<F, _>(folder)` before `build`"
)]
pub trait Given<S> {
    /// What the step gave.
    type Value;

    /// It.
    fn given(self) -> Self::Value;
}

impl<B> Given<step::Backend> for Backed<B> {
    type Value = B;

    fn given(self) -> B {
        self.0
    }
}

impl<F: Family, T> Given<step::Model> for Modeled<'_, F, T> {
    type Value = Self;

    fn given(self) -> Self {
        self
    }
}

impl<M, R> Builder<Unset, M, R> {
    /// Runs everything on `backend`, which the host's settings prepare once they are read.
    pub fn with_backend<B: Prepare>(self, backend: B) -> Builder<Backed<B>, M, R> {
        Builder {
            backend: Backed(backend),
            model: self.model,
            role: self.role,
        }
    }
}

impl<Bk, R> Builder<Bk, Unset, R> {
    /// The model of family `F` in `folder`.
    pub fn with_model<F: Family, T: TensorSource>(
        self,
        folder: Folder<'_, T>,
    ) -> Builder<Bk, Modeled<'_, F, T>, R> {
        Builder {
            backend: self.backend,
            model: Modeled {
                folder,
                settings: None,
            },
            role: self.role,
        }
    }
}

impl<Bk, F: Family, T, R> Builder<Bk, Modeled<'_, F, T>, R> {
    /// The family's settings: its preset's if not given.
    #[must_use]
    pub fn with_settings(mut self, settings: F::Settings) -> Self {
        self.model.settings = Some(settings);
        self
    }
}

impl<'a, B: Prepare, F: LoadRouted<B>, T> Builder<Backed<B>, Modeled<'a, F, T>, Alone> {
    /// This rank routes, over the link to a rank that serves experts that `connect` makes, once the backend is prepared, of the link's
    /// settings.
    pub fn routing<L, C>(self, connect: C) -> Builder<Backed<B>, Modeled<'a, F, T>, RoutingOver<C>>
    where
        L: Requesting<B>,
        C: FnOnce(&Arc<B>, &LinkSettings) -> Result<L>,
    {
        Builder {
            backend: self.backend,
            model: self.model,
            role: RoutingOver(connect),
        }
    }

    /// This rank serves experts to the rank that routes, over the link that `connect` makes, once the backend is prepared, of the
    /// link's settings.
    pub fn serving<V, C>(self, connect: C) -> Builder<Backed<B>, Modeled<'a, F, T>, ServingOver<C>>
    where
        V: ServingLink<B>,
        C: FnOnce(&Arc<B>, &LinkSettings) -> Result<V>,
    {
        Builder {
            backend: self.backend,
            model: self.model,
            role: ServingOver(connect),
        }
    }
}

impl<Bk, M, R> Builder<Bk, M, R> {
    /// Builds the engine: reads the settings; reads and checks the config, and prepares the folder; prepares the backend; for a
    /// family with routed experts, makes the catalog, then the store, places the experts, lets them stay and preloads them; loads the
    /// model; makes the engine. The rank that routes prepares the backend and links to the other rank first, then reads its folder,
    /// agrees with the other and takes its experts' descriptions, and once its engine is made tells the other the placement; any
    /// failure once it is linked lets the other rank go.
    pub fn build<Ready>(self) -> Result<Ready>
    where
        Self: Builds<Ready>,
    {
        Builds::build(self)
    }
}

/// A builder that builds a `Ready`, once it has every step it needs.
pub trait Builds<Ready> {
    /// Builds it.
    fn build(self) -> Result<Ready>;
}

impl<Bk, M, R> Builds<R::Ready> for Builder<Bk, M, R>
where
    Bk: Given<step::Backend>,
    M: Given<step::Model>,
    R: Build<Bk::Value, M::Value>,
{
    fn build(self) -> Result<R::Ready> {
        self.role.build(self.backend.given(), self.model.given())
    }
}

impl<B: Prepare, F: LoadRouted<B>, T: TensorSource, C>
    Builder<Backed<B>, Modeled<'_, F, T>, ServingOver<C>>
{
    /// Serves this rank's experts to the rank that routes until it stops: everything this rank runs first, then the link; it runs the
    /// experts the placement gives it, and closes the link at the end.
    pub fn serve_experts<V>(self) -> Result<Served>
    where
        V: ServingLink<B>,
        C: FnOnce(&Arc<B>, &LinkSettings) -> Result<V>,
        B: RoutedBackend<F::Experts>,
        <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    {
        let ServingOver(connect) = self.role;
        serve::<B, F, T, V>(self.backend.0, &self.model, connect)
    }
}

/// A backend the builder prepares, once the host's settings are read: what it keeps while it runs, such as a hold that keeps it awake.
pub trait Prepare: Backend + Sized {
    /// What it keeps.
    type Hold;

    /// Prepares it as `host` says, keeping `keep_freed` bytes of freed memory for reuse.
    fn prepare(self, host: &HostSettings, keep_freed: usize) -> Result<(Arc<Self>, Self::Hold)>;
}

/// A link of the rank that routes, as the builder uses it.
pub trait Requesting<B: Backend>: Requests + Send + Sync + Sized + 'static {
    /// How the replies come back.
    type Exchange: Exchange<B, Arc<Self>>;
    /// What it counts of its exchanges.
    type Counts: Send + Sync + 'static;

    /// Its counts, if it keeps any.
    fn counts(&self) -> Option<Arc<Self::Counts>>;

    /// Closes it, once nothing else holds it.
    fn close(self) -> Result<()>;
}

/// A link of a rank that serves experts, as the builder uses it.
pub trait ServingLink<B: Backend>: Serves + Sized {
    /// How requests are read.
    type Reads: rheon_parallel_expert::Reads<B, Self>;

    /// Requests read where they landed, so far.
    fn in_place(&self) -> u64;

    /// Closes it.
    fn close(self) -> Result<()>;
}

/// No link: one rank alone.
pub enum Unlinked {}

impl Requests for Unlinked {
    type Ticket = ();

    fn submit(&self, _: u64, _: &[u8], _: usize, _: Option<std::time::Instant>) -> Result<()> {
        match *self {}
    }

    fn wait(&self, (): (), _: &mut [u8], _: Option<std::time::Instant>) -> Result<usize> {
        match *self {}
    }

    fn stop(&self) -> Result<()> {
        match *self {}
    }
}

impl<B: Backend> Requesting<B> for Unlinked {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        match *self {}
    }

    fn close(self) -> Result<()> {
        match self {}
    }
}

/// What a backend must do to run a family with routed experts `X` on the builder's store.
pub trait RoutedBackend<X: Experts>:
    Prepare + BestTokens + ReadBack + MoeCombine + Reads<ExpertLayout<X>>
{
}

impl<B, X> RoutedBackend<X> for B
where
    X: Experts,
    B: Prepare + BestTokens + ReadBack + MoeCombine + Reads<ExpertLayout<X>>,
{
}

/// A role a builder builds an engine for, on backend `B` with the model `M`.
#[diagnostic::on_unimplemented(
    message = "a builder whose rank is `{Self}` doesn't build an engine of this family on this backend",
    note = "a rank that serves experts ends with `serve_experts()`; `routing` needs a family with routed experts; the family must load on the backend"
)]
pub trait Build<B, M> {
    /// What it builds.
    type Ready;

    /// Builds it.
    fn build(self, backend: B, model: M) -> Result<Self::Ready>;
}

/// Whether a family is dense or routes to experts: how it builds alone.
pub trait Kind<'a, B, F: Family, T> {
    /// What it builds alone.
    type Ready;

    /// Builds it.
    fn alone(backend: B, model: Modeled<'a, F, T>) -> Result<Self::Ready>;
}

/// A dense family.
pub struct Dense;

/// A family with routed experts.
pub struct Routed;

impl<'a, B, F, T> Build<B, Modeled<'a, F, T>> for Alone
where
    F: Family,
    F::Kind: Kind<'a, B, F, T>,
{
    type Ready = <F::Kind as Kind<'a, B, F, T>>::Ready;

    fn build(self, backend: B, model: Modeled<'a, F, T>) -> Result<Self::Ready> {
        F::Kind::alone(backend, model)
    }
}

/// Where the engine chooses: on the device if its settings say so.
pub type Slot = Option<OnDevice>;

/// A dense family's model.
type DenseModel<B, F> = <F as LoadDense<B>>::Model;

/// The engine of a dense family alone.
pub type DenseEngine<B, F> =
    rheon_sched_single::Engine<B, DenseModel<B, F>, (), <B as Backend>::Queue, (), Slot>;

/// A dense family's engine, ready.
pub struct ReadyDense<B: Prepare, F: LoadDense<B>> {
    engine: DenseEngine<B, F>,
    tables: Tables,
    _hold: B::Hold,
}

impl<'a, B, F, T> Kind<'a, B, F, T> for Dense
where
    B: Prepare + BestTokens + ReadBack,
    F: LoadDense<B>,
    T: TensorSource,
    <DenseModel<B, F> as Architecture<B>>::State: SequenceState,
    <<DenseModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyDense<B, F>;

    fn alone(backend: B, model: Modeled<'a, F, T>) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        reads_folder::<F, T>(&model.folder)?;
        let (backend, hold) = backend.prepare(F::host(&settings), 0)?;
        let Loaded {
            model: loaded,
            config,
            state,
            tables,
        } = F::load(Arc::clone(&backend), &model.folder, &settings)?;
        let engine_settings = parts::engine_settings(F::engine(&settings), model.folder.dir)?;
        let queue = backend.new_queue()?;
        let slot = F::engine(&settings).choose_on_device.then_some(OnDevice);
        let engine = rheon_sched_single::Engine::new(
            backend,
            loaded,
            config,
            state,
            queue,
            (),
            engine_settings,
            (),
        )?
        .choosing(slot);
        Ok(ReadyDense {
            engine,
            tables,
            _hold: hold,
        })
    }
}

impl<B: Prepare, F: LoadDense<B>> ReadyDense<B, F> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut DenseEngine<B, F> {
        &mut self.engine
    }

    /// What its n-gram tables read from disk have done so far.
    pub fn table_reads(&self) -> RowReads {
        self.tables.reads()
    }

    /// Ends it after a run that came to `outcome`.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        drop(self);
        outcome
    }
}

/// The settings given, else the preset's.
fn settings_of<F: Family, T>(model: &Modeled<'_, F, T>) -> Result<F::Settings> {
    let given = model.settings.clone();
    given.map_or_else(|| Ok(F::settings(F::layers())?.settings), Ok)
}

/// Fails for a folder of experts given to a family that reads none.
fn reads_folder<F: Family, T>(folder: &Folder<'_, T>) -> Result<()> {
    if folder.experts.is_some() && !F::OWN_EXPERTS {
        return Err(rheon_core::Error::InvalidConfig(format!(
            "{} reads no folder of experts of their own",
            F::NAME
        )));
    }
    Ok(())
}

/// A routed family's model over the builder's store.
pub type RoutedModel<B, F> = <F as LoadRouted<B>>::Model;

/// The engine of the rank that routes, over link `L`.
pub type RoutedEngine<B, F, L> = Split<
    B,
    RoutedModel<B, F>,
    L,
    Store<B, <F as LoadRouted<B>>::Experts>,
    Guesser<B, <F as LoadRouted<B>>::Experts>,
    <L as Requesting<B>>::Exchange,
    Slot,
>;

/// The routing rank over link `L`, as the builder makes it.
type RoutingRank<B, F, L> = Routing<
    B,
    RoutedModel<B, F>,
    L,
    Store<B, <F as LoadRouted<B>>::Experts>,
    Guesser<B, <F as LoadRouted<B>>::Experts>,
    <L as Requesting<B>>::Exchange,
    Slot,
>;

/// What a rank keeps while it runs: the backend, what the backend keeps, the catalog and the store, and its recording.
struct Host<B: Prepare, X: Experts> {
    backend: Arc<B>,
    _hold: B::Hold,
    catalog: Arc<ExpertCatalog<X>>,
    store: Arc<Store<B, X>>,
    /// Last, so that if it isn't saved before, it saves what the rest let go of.
    saved: Option<Saved>,
}

impl<B: Prepare, X: Experts> Host<B, X> {
    /// Saves the store's recording, if it records.
    fn save(&self) -> Result<()> {
        self.saved.as_ref().map_or(Ok(()), Saved::save)
    }

    /// The store's room: its slots, and bytes of each.
    fn room(&self) -> [usize; 2] {
        [self.store.slots(), self.store.slot_bytes()]
    }
}

/// The rank that routes, over link `L` (none, alone), ready.
pub struct ReadyRouted<B: Prepare, F: LoadRouted<B>, L: Requesting<B>> {
    routing: RoutingRank<B, F, L>,
    guesses: Guesser<B, F::Experts>,
    counts: Option<Arc<L::Counts>>,
    tables: Tables,
    host: Host<B, F::Experts>,
}

/// A rank alone, ready.
pub type ReadyAlone<B, F> = ReadyRouted<B, F, Unlinked>;

impl<B: Prepare, F: LoadRouted<B>, L: Requesting<B>> ReadyRouted<B, F, L> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut RoutedEngine<B, F, L> {
        self.routing.engine()
    }

    /// Where the exchanges spent their time, as they go on; of each layer's experts, how many were loaded already when asked for.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
    }

    /// What its n-gram tables read from disk have done so far.
    pub fn table_reads(&self) -> RowReads {
        self.tables.reads()
    }

    /// How many experts it guessed, and how many of them weren't loaded yet; none if it doesn't guess.
    pub fn guessed(&self) -> Option<[u64; 2]> {
        parts::guessed(&self.guesses)
    }

    /// What its guesser measured, if `guesses.measure` is set.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_ref()).map_or_else(Accuracy::new, |guesses| guesses.accuracy())
    }

    /// This rank's store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        self.host.room()
    }

    /// Bytes this rank's store read from each source, in the order of `store.sources`.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub fn reads(&self) -> Vec<SourceReads> {
        self.host.store.reader().reads_by_source()
    }

    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        self.host.store.recording().cloned()
    }

    /// Ends it after a run that came to `outcome`: tells the other rank that no more requests come, closes the link once the engine has
    /// let go of it, lets go of the guesser, and saves the store's recording, if it records. The run's failure first, then the stop's
    /// and the close's, then the recording's.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        let Self {
            routing,
            guesses,
            host,
            ..
        } = self;
        let finished = routing.finish(outcome, L::close);
        drop(guesses);
        let saved = host.save();
        let outcome = finished?;
        saved.map(|()| outcome)
    }
}

impl<B, F, L> ReadyRouted<B, F, L>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    L: Requesting<B>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    /// How its exchanges went, as the link counts them; and those copied as the other's of a layer landed.
    pub fn exchanges(&mut self) -> (Option<Arc<L::Counts>>, u64) {
        let policy = self.routing.engine().passes().copied_by_policy();
        (self.counts.clone(), policy)
    }

    /// How many times a step waits for the host: once for each layer whose route lands, for gathered table rows if any, and for the
    /// decision of a check; for a step that decodes a token, and for one that checks a guess.
    pub fn landings(&mut self) -> Result<[usize; 2]> {
        let shapes = [
            StepShape::Decode { sequences: 1 },
            StepShape::Verify { draft: 1 },
        ];
        let engine = self.routing.engine();
        let [decode, check] = shapes.map(|shape| engine.landings(shape, Scored::Every));
        Ok([decode?, check?])
    }
}

impl<'a, B, F, T> Kind<'a, B, F, T> for Routed
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyAlone<B, F>;

    fn alone(backend: B, model: Modeled<'a, F, T>) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        reads_folder::<F, T>(&model.folder)?;
        let mut prepared = F::prepare(&model.folder, &settings)?;
        let made = prepare::<B, F>(backend, &settings)?;
        let host = host::<B, F, T, Unlinked>(&mut prepared, &settings, made, None)?;
        let placement = parts::alone(&host.catalog);
        let disks = host.store.reader();
        parts::holds(&placement, 0, |key| disks.has(key))?;
        let stays = load::<B, F, T>(&host, &prepared, (&placement, 0), &settings)?;
        let guesses = guesser::<B, F, T>(&host, &prepared, (&placement, 0), &settings, stays)?;
        let parts = (placement, BTreeMap::new(), guesses.clone());
        let (routing, tables) =
            engine::<B, F, T, Unlinked>(&host, &prepared, model.folder.dir, parts, &settings)?;
        Ok(ReadyRouted {
            routing,
            guesses,
            counts: None,
            tables,
            host,
        })
    }
}

impl<'a, B, F, T, L, C> Build<B, Modeled<'a, F, T>> for RoutingOver<C>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requesting<B>,
    C: FnOnce(&Arc<B>, &LinkSettings) -> Result<L>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyRouted<B, F, L>;

    fn build(self, backend: B, model: Modeled<'a, F, T>) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        let made = prepare::<B, F>(backend, &settings)?;
        // After the backend, whose memory the link's small channel may use; before the folder is read, so that a folder that fails
        // lets the other rank go.
        let link = Arc::new((self.0)(&made.0, F::link(&settings))?);
        let built = routing::<B, F, T, L>(&model.folder, &settings, made, &link);
        match built {
            Ok(ready) => Ok(ready),
            Err(error) => give_up([link], L::close, error),
        }
    }
}

/// The backend, prepared as `settings` say.
fn prepare<B: Prepare, F: LoadRouted<B>>(
    backend: B,
    settings: &F::Settings,
) -> Result<(Arc<B>, B::Hold)> {
    let keep_freed = parts::bytes(F::store(settings).keep_freed_mib, 1 << 20)?;
    backend.prepare(F::host(settings), keep_freed)
}

/// The rank that routes, over `link`, once connected. Each expert is run on the other rank if this rank's disks lack it or the
/// placement's share gives it there.
fn routing<'a, B, F, T, L>(
    folder: &Folder<'a, T>,
    settings: &F::Settings,
    made: (Arc<B>, B::Hold),
    link: &Arc<L>,
) -> Result<ReadyRouted<B, F, L>>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requesting<B>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    reads_folder::<F, T>(folder)?;
    let prepared = &mut F::prepare(folder, settings)?;
    let host = host::<B, F, T, L>(prepared, settings, made, Some(&**link))?;
    let disks = host.store.reader();
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = F::placement(settings).helper_share;
    let owner = |key: ExpertKey| u16::from(!disks.has(key) || parts::in_share(key, share));
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), owner);
    let stays = load::<B, F, T>(&host, prepared, (&placement, 0), settings)?;
    let guesses = guesser::<B, F, T>(&host, prepared, (&placement, 0), settings, stays)?;
    let links = BTreeMap::from([(1, Arc::clone(link))]);
    let (routing, tables) = engine::<B, F, T, L>(
        &host,
        prepared,
        folder.dir,
        (placement, links, guesses.clone()),
        settings,
    )?;
    Ok(ReadyRouted {
        routing,
        guesses,
        counts: link.counts(),
        tables,
        host,
    })
}

/// The catalog and the store, as `settings` say. The rank that routes, given its `link`, first agrees with the other that they run the
/// same model, and builds its catalog with the experts its folder lacks as the other describes them.
fn host<'a, B, F, T, L>(
    prepared: &mut F::Prepared<'a, T>,
    settings: &F::Settings,
    (backend, hold): (Arc<B>, B::Hold),
    link: Option<&L>,
) -> Result<Host<B, F::Experts>>
where
    B: Prepare,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requests,
{
    let described = match link {
        Some(link) => {
            let agreed = parts::agreement(F::whole(prepared), &F::shared(prepared));
            rheon_parallel_expert::agree(link, &agreed)?;
            let names = F::expert_names(prepared)?;
            F::described(prepared, link, &names)?
        }
        None => Described::default(),
    };
    let catalog = F::catalog(prepared, described)?;
    let (dir, stacks) = F::experts(prepared);
    let store_settings = F::store(settings);
    let disks = parts::disks(Arc::clone(&catalog), dir, &stacks, store_settings)?;
    let store = parts::store(&backend, disks, store_settings)?;
    let saved = parts::saved(&store, store_settings);
    Ok(Host {
        backend,
        _hold: hold,
        catalog,
        store: Arc::new(store),
        saved,
    })
}

/// Readies the experts that `rank` runs by `placement`: fails unless the backend reads those the model runs; has them stay if the
/// family's `load.stay` and the store has room for every one of them; preloads them if `load.preload`. Returns whether they stay.
fn load<'a, B, F, T>(
    host: &Host<B, F::Experts>,
    prepared: &F::Prepared<'a, T>,
    (placement, rank): (&Placement, u16),
    settings: &F::Settings,
) -> Result<bool>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
{
    let runs = |key: &ExpertKey| F::runs(prepared, *key);
    let keys = placement.keys_of(rank).filter(runs);
    parts::reads(&*host.backend, &host.catalog, keys, F::arithmetic(prepared))?;
    let LoadSettings { preload, stay } = F::load_settings(settings);
    let stays = stay && placement.keys_of(rank).count() <= host.store.slots();
    host.store.set_stay(stays);
    if preload {
        parts::preload(&host.store, &host.catalog, |key| {
            placement.owner(key) == rank
        })?;
    }
    Ok(stays)
}

/// The guesser of the experts that `rank` runs by `placement`, as the family's settings say: none if they guess nothing, or its experts
/// stay (`stays`), as splitting would land layers that run from the route on the device.
fn guesser<'a, B, F, T>(
    host: &Host<B, F::Experts>,
    prepared: &F::Prepared<'a, T>,
    (placement, rank): (&Placement, u16),
    settings: &F::Settings,
    stays: bool,
) -> Result<Guesser<B, F::Experts>>
where
    B: Prepare,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
{
    if stays {
        return Ok(None);
    }
    let gates = || F::routers(prepared);
    let top = F::top(prepared);
    parts::guesser(
        &host.store,
        gates,
        (placement, rank),
        F::guesses(settings),
        top,
    )
}

/// The model and the engine of the rank that routes, over `links` to the others, by `placement`, guessing with `guesses`; and its
/// tables.
#[expect(
    clippy::type_complexity,
    reason = "the routing rank, as its parts make it"
)]
fn engine<'a, B, F, T, L>(
    host: &Host<B, F::Experts>,
    prepared: &F::Prepared<'a, T>,
    dir: &std::path::Path,
    (placement, links, guesses): (Placement, BTreeMap<u16, Arc<L>>, Guesser<B, F::Experts>),
    settings: &F::Settings,
) -> Result<(RoutingRank<B, F, L>, Tables)>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requesting<B>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    let parts = (Arc::clone(&host.catalog), Arc::clone(&host.store));
    let Loaded {
        model,
        config,
        state,
        tables,
    } = F::load(Arc::clone(&host.backend), prepared, parts)?;
    let queue = host.backend.new_queue()?;
    let engine_settings = parts::engine_settings(F::engine(settings), dir)?;
    let slot = F::engine(settings).choose_on_device.then_some(OnDevice);
    let parts = (placement, links, Arc::clone(&host.store), guesses);
    let routing = routing_on(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        parts,
        engine_settings,
        slot,
    )?;
    Ok((routing, tables))
}

/// What a rank that serves experts did.
#[derive(Clone, Debug)]
pub struct Served {
    /// Requests answered.
    pub answered: usize,
    /// Where their time went: each mark, whether of decoded rows, how often, its mean and its total in microseconds.
    pub marks: Vec<(&'static str, bool, u64, f64, f64)>,
    /// Of decoded rows, each layer's experts asked for, how many were loaded already, and how many were guessed but late.
    pub layers: Vec<(u16, u64, u64, u64)>,
    /// How many experts it guessed, and how many of them weren't loaded yet; none if it doesn't guess.
    pub guessed: Option<[u64; 2]>,
    /// Bytes read from each source, in the order of `store.sources`.
    pub read: Vec<u64>,
    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub reads: Vec<SourceReads>,
    /// Requests read where they landed.
    pub in_place: u64,
    /// The store's room: its slots, and bytes of each.
    pub room: [usize; 2],
}

/// Runs a rank that serves until the rank that routes stops: everything this rank runs first, then the link that `connect` makes; it
/// runs the experts that the placement gives it, and closes the link at the end.
fn serve<'a, B, F, T, V>(
    backend: B,
    model: &Modeled<'a, F, T>,
    connect: impl FnOnce(&Arc<B>, &LinkSettings) -> Result<V>,
) -> Result<Served>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    V: ServingLink<B>,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
{
    let settings = settings_of(model)?;
    reads_folder::<F, T>(&model.folder)?;
    let mut prepared = F::prepare(&model.folder, &settings)?;
    let made = prepare::<B, F>(backend, &settings)?;
    let host = host::<B, F, T, Unlinked>(&mut prepared, &settings, made, None)?;
    let names = F::expert_names(&prepared)?;
    let queue = host.backend.new_queue()?;
    let link = connect(&host.backend, F::link(&settings))?;
    let marks = Marks::default();
    let disks = host.store.reader();
    let shared = F::shared(&prepared);
    // Ready once its disks hold every expert that the placement gives it, and those are loaded if asked for.
    let stays = Cell::new(false);
    let ready = |placement: &Placement| {
        parts::holds(placement, 1, |key| disks.has(key))?;
        stays.set(load::<B, F, T>(
            &host,
            &prepared,
            (placement, 1),
            &settings,
        )?);
        Ok(())
    };
    let agree = |theirs: &[u8]| {
        parts::check(
            theirs,
            |config| F::agrees(&prepared, config),
            &shared,
            F::WAIVED,
        )
    };
    let answers = FromCatalog {
        catalog: &*host.catalog,
        names: &names,
        tensors: F::tensors(&prepared),
        agree,
        ready,
    };
    let guesses = |placement: &Placement| {
        guesser::<B, F, T>(&host, &prepared, (placement, 1), &settings, stays.get())
    };
    let served = serving::<V::Reads, _, _, _, _, _>(
        &link,
        (&*host.backend, &queue),
        (&*host.catalog, &*host.store),
        answers,
        guesses,
        Some(&marks),
    );
    let in_place = link.in_place();
    let closed = link.close();
    let (answered, guesses) = served?;
    closed?;
    let made = parts::guessed(&guesses);
    drop(guesses);
    host.save()?;
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        guessed: made,
        read: host.store.reader().bytes(),
        reads: host.store.reader().reads_by_source(),
        in_place,
        room: host.room(),
    })
}

/// The CPU needs nothing prepared.
#[cfg(feature = "cpu")]
impl Prepare for rheon_backend_cpu::Backend {
    type Hold = ();

    fn prepare(self, _: &HostSettings, _: usize) -> Result<(Arc<Self>, ())> {
        Ok((Arc::new(self), ()))
    }
}

/// A link to a rank in the same process: replies are copied.
#[cfg(feature = "inproc")]
impl<B: Backend> Requesting<B> for rheon_transport_inproc::Requester {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self) -> Result<()> {
        Ok(())
    }
}

/// The serving end of a link in the same process: requests are copied.
#[cfg(feature = "inproc")]
impl<B: Backend> ServingLink<B> for rheon_transport_inproc::Server {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn close(self) -> Result<()> {
        Ok(())
    }
}
