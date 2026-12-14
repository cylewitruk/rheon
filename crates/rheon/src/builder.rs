//! The builder: [`Engine::builder`] collects a backend, a family's folder and its settings, and a rank's role among several; `build`
//! (or `serve_experts`, for a rank that serves) does the work, in the order it must happen. A family is what implements the
//! contracts in [`family`] and [`text`], in a crate of its own; [`detect`] tells which of a list of them a folder is; the ranks it
//! puts together are in [`ranks`](crate::ranks). On Unix.
//!
//! With `F` a family's adapter, from its crate:
//!
//! ```ignore
//! let mut ready = rheon::Engine::builder()
//!     .with_backend(metal::Backend::new()?)
//!     .with_model::<F, _>(Folder::new(&dir, &tensors))
//!     .with_settings(settings)
//!     .build()?;
//! ```
//!
//! A step that's missing is named, whatever the backend:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, family::Folder, safetensors::Checkpoint, testing::MadeUp};
//! # fn no_backend(folder: Folder<'_, Checkpoint<Vec<u8>>>) {
//! let ready = Engine::builder().with_model::<MadeUp, _>(folder).build();
//! # }
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::Prepare};
//! # fn no_model(backend: impl Prepare) {
//! let ready = Engine::builder().with_backend(backend).build();
//! # }
//! ```
//!
//! A dense family has no other ranks to route to:
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, builder::Prepare, family::Folder, safetensors::Checkpoint, testing::MadeUp};
//! # use rheon::transport::inproc::Requester;
//! # fn dense(backend: impl Prepare, folder: Folder<'_, Checkpoint<Vec<u8>>>, link: Requester) {
//! let ready = Engine::builder()
//!     .with_backend(backend)
//!     .with_model::<MadeUp, _>(folder)
//!     .routing(move |_: &_, _: &_| Ok(link));
//! # }
//! ```
//!
//! A family without a chat format takes raw text only (`with_tokenizer`):
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::Prepare, family::Folder, safetensors::Checkpoint, testing::MadeUp};
//! # fn chat(backend: impl Prepare, folder: Folder<'_, Checkpoint<Vec<u8>>>) {
//! let ready = Engine::builder()
//!     .with_backend(backend)
//!     .with_model::<MadeUp, _>(folder)
//!     .with_text();
//! # }
//! ```
//!
//! A rank that serves experts reads no text files, in either order:
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, builder::Prepare, family::Folder, safetensors::Checkpoint};
//! # use rheon::{testing::{MadeUpRouted, RoutedOps}, transport::inproc::Server};
//! # fn serving<B: Prepare + RoutedOps>(backend: B, folder: Folder<'_, Checkpoint<Vec<u8>>>, link: Server) {
//! let served = Engine::builder()
//!     .with_backend(backend)
//!     .with_model::<MadeUpRouted, _>(folder)
//!     .with_text()
//!     .serving(move |_: &_, _: &_| Ok(link));
//! # }
//! ```
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, builder::Prepare, family::Folder, safetensors::Checkpoint};
//! # use rheon::{testing::{MadeUpRouted, RoutedOps}, transport::inproc::Server};
//! # fn serving<B: Prepare + RoutedOps>(backend: B, folder: Folder<'_, Checkpoint<Vec<u8>>>, link: Server) {
//! let served = Engine::builder()
//!     .with_backend(backend)
//!     .with_model::<MadeUpRouted, _>(folder)
//!     .serving(move |_: &_, _: &_| Ok(link))
//!     .with_text();
//! # }
//! ```
//!
//! And a rank that serves experts builds no engine:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::Prepare, family::Folder, safetensors::Checkpoint};
//! # use rheon::{testing::{MadeUpRouted, RoutedOps}, transport::inproc::Server};
//! # fn serving<B: Prepare + RoutedOps>(backend: B, folder: Folder<'_, Checkpoint<Vec<u8>>>, link: Server) {
//! let ready = Engine::builder()
//!     .with_backend(backend)
//!     .with_model::<MadeUpRouted, _>(folder)
//!     .serving(move |_: &_, _: &_| Ok(link))
//!     .build();
//! # }
//! ```

#[cfg(feature = "deepseek4")]
pub mod deepseek4;
pub mod detect;
pub mod family;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub mod metal;
pub mod parts;
pub mod sections;
pub mod text;

use std::{
    cell::Cell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon_chat::{Choosing, Completion, Event, Format, Report, Request};
use rheon_core::{
    Architecture, Backend, Described, Drive as _, ExpertCatalog, ExpertKey, ExpertLayout, Experts,
    ReadBack, Result, SequenceState, TensorSource,
    ir::{Scored, StepShape},
};
use rheon_experts::Recording;
use rheon_experts_ssd::{Reads as SourceReads, RowReads};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnDevice, Reads},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{Copied, Exchange, FromCatalog, Marks, Placement};
use rheon_predict::Accuracy;
use rheon_sample::TokenEngine;
use rheon_transport::{Requests, Serves, inproc};
use serde_json::{Value, json};

use crate::{
    ranks::{Routing, Split, give_up, routing_on, serving},
    timed::Timing,
};
use family::{Family, Folder, LoadDense, LoadRouted, Loaded, Tables};
pub use parts::Store;
use parts::{Guesser, Saved};
use sections::{HostSettings, LinkSettings, LoadSettings};
use text::{Answer, Chat, FromText, FromTokenizer, HasText, HasTokenizer, Raw};

/// The engine a builder makes: [`Engine::builder`].
pub struct Engine;

impl Engine {
    /// A builder with no step taken.
    pub const fn builder() -> Builder<Unset, Unset, Alone> {
        Builder {
            backend: Unset,
            model: Unset,
            role: Alone,
            text: NoText,
        }
    }
}

/// A builder, with its backend `Bk`, its model `M`, its rank's role `R` and its text files `X`, each collected but not yet used.
pub struct Builder<Bk, M, R, X = NoText> {
    backend: Bk,
    model: M,
    role: R,
    text: X,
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

/// A role whose rank reads text files: one alone, or the one that routes.
pub trait TakesText {}

impl TakesText for Alone {}

impl<C> TakesText for RoutingOver<C> {}

/// The rank that routes, over the link that its connector makes.
pub struct RoutingOver<C>(C);

/// A rank that serves experts to the rank that routes, over the link that its connector makes.
pub struct ServingOver<C>(C);

/// No text files: the engine takes ids.
pub struct NoText;

/// What a builder reads of family `F`'s text files once its folder is prepared, and holds the engine's end ids to once the model is
/// loaded.
pub trait TextFiles<F: Family> {
    /// What it reads.
    type Text;

    /// Reads it, from the model's folder `model` unless it names another.
    fn read(self, model: &Path) -> Result<Self::Text>;

    /// Fails unless `text` agrees with `ends`, the engine's end ids: the settings' if given, else the model's.
    fn agrees(text: &Self::Text, ends: &[u32]) -> Result<()>;
}

impl<F: Family> TextFiles<F> for NoText {
    type Text = ();

    fn read(self, _: &Path) -> Result<()> {
        Ok(())
    }

    fn agrees((): &(), _: &[u32]) -> Result<()> {
        Ok(())
    }
}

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

impl<M, R, X> Builder<Unset, M, R, X> {
    /// Runs everything on `backend`, which the host's settings prepare once they are read.
    pub fn with_backend<B: Prepare>(self, backend: B) -> Builder<Backed<B>, M, R, X> {
        Builder {
            backend: Backed(backend),
            model: self.model,
            role: self.role,
            text: self.text,
        }
    }
}

impl<Bk, R, X> Builder<Bk, Unset, R, X> {
    /// The model of family `F` in `folder`.
    pub fn with_model<F: Family, T: TensorSource>(
        self,
        folder: Folder<'_, T>,
    ) -> Builder<Bk, Modeled<'_, F, T>, R, X> {
        Builder {
            backend: self.backend,
            model: Modeled {
                folder,
                settings: None,
            },
            role: self.role,
            text: self.text,
        }
    }
}

impl<Bk, F: Family, T, R, X> Builder<Bk, Modeled<'_, F, T>, R, X> {
    /// The family's settings: its preset's if not given.
    #[must_use]
    pub fn with_settings(mut self, settings: F::Settings) -> Self {
        self.model.settings = Some(settings);
        self
    }
}

impl<'a, B: Prepare, F: LoadRouted<B>, T, X> Builder<Backed<B>, Modeled<'a, F, T>, Alone, X> {
    /// This rank routes, over the link to a rank that serves experts that `connect` makes, once the backend is prepared, of the link's
    /// settings.
    pub fn routing<L, C>(
        self,
        connect: C,
    ) -> Builder<Backed<B>, Modeled<'a, F, T>, RoutingOver<C>, X>
    where
        L: Requesting<B>,
        C: FnOnce(&Arc<B>, &LinkSettings) -> Result<L>,
    {
        Builder {
            backend: self.backend,
            model: self.model,
            role: RoutingOver(connect),
            text: self.text,
        }
    }
}

impl<'a, B: Prepare, F: LoadRouted<B>, T> Builder<Backed<B>, Modeled<'a, F, T>, Alone> {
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
            text: self.text,
        }
    }
}

impl<Bk, M, R, X> Builder<Bk, M, R, X> {
    /// Builds the engine: reads the settings; reads and checks the config, and prepares the folder; reads the text files; prepares the
    /// backend; for a family with routed experts, makes the catalog, then the store, places the experts, lets them stay and preloads
    /// them; loads the model, and checks that the engine's end ids are the chat format's; makes the engine. A dense family reads its
    /// config as it loads its model, so its text files are read first. The rank that routes prepares the backend and links to the
    /// other rank first, then reads its folder, agrees with the other and takes its experts' descriptions, and once its engine is
    /// made tells the other the placement; any failure once it is linked lets the other rank go.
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

impl<Bk, M, R, X> Builds<R::Ready> for Builder<Bk, M, R, X>
where
    Bk: Given<step::Backend>,
    M: Given<step::Model>,
    R: Build<Bk::Value, M::Value, X>,
{
    fn build(self) -> Result<R::Ready> {
        (self.role).build(self.backend.given(), self.model.given(), self.text)
    }
}

impl<B: Prepare, F: LoadRouted<B>, T: TensorSource, C>
    Builder<Backed<B>, Modeled<'_, F, T>, ServingOver<C>, NoText>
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

    /// `counts`, for a report.
    fn report(counts: &Self::Counts) -> Value {
        let _ = counts;
        Value::Null
    }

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

/// No link, at either end: one rank alone.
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

impl Serves for Unlinked {
    type Request = inproc::Incoming;

    fn next(&self, _: Option<std::time::Instant>) -> Result<Option<inproc::Incoming>> {
        match *self {}
    }

    fn reply(&self, _: inproc::Incoming, _: &[u8]) -> Result<()> {
        match *self {}
    }

    fn fail(&self, _: inproc::Incoming, _: &str) -> Result<()> {
        match *self {}
    }
}

impl<B: Backend> ServingLink<B> for Unlinked {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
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
pub trait Build<B, M, X> {
    /// What it builds.
    type Ready;

    /// Builds it, reading the text files as `text` says.
    fn build(self, backend: B, model: M, text: X) -> Result<Self::Ready>;
}

/// Whether a family is dense or routes to experts: how it builds alone, reading its text files as `X` says.
pub trait Kind<'a, B, F: Family, T, X> {
    /// What it builds alone.
    type Ready;

    /// Builds it.
    fn alone(backend: B, model: Modeled<'a, F, T>, text: X) -> Result<Self::Ready>;
}

/// A dense family.
pub struct Dense;

/// A family with routed experts.
pub struct Routed;

impl<'a, B, F, T, X> Build<B, Modeled<'a, F, T>, X> for Alone
where
    F: Family,
    F::Kind: Kind<'a, B, F, T, X>,
{
    type Ready = <F::Kind as Kind<'a, B, F, T, X>>::Ready;

    fn build(self, backend: B, model: Modeled<'a, F, T>, text: X) -> Result<Self::Ready> {
        F::Kind::alone(backend, model, text)
    }
}

/// Where the engine chooses: on the device if its settings say so.
pub type Slot = Option<OnDevice>;

/// A dense family's model.
type DenseModel<B, F> = <F as LoadDense<B>>::Model;

/// The engine of a dense family alone.
pub type DenseEngine<B, F> =
    rheon_sched_single::Engine<B, DenseModel<B, F>, (), <B as Backend>::Queue, (), Slot>;

/// A dense family's engine, ready, with what it read of its text files.
pub struct ReadyDense<B: Prepare, F: LoadDense<B>, X = ()> {
    engine: DenseEngine<B, F>,
    tables: Tables,
    text: X,
    _hold: B::Hold,
}

impl<'a, B, F, T, X> Kind<'a, B, F, T, X> for Dense
where
    B: Prepare + BestTokens + ReadBack,
    F: LoadDense<B>,
    T: TensorSource,
    X: TextFiles<F>,
    <DenseModel<B, F> as Architecture<B>>::State: SequenceState,
    <<DenseModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyDense<B, F, X::Text>;

    fn alone(backend: B, model: Modeled<'a, F, T>, text: X) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        model.folder.read_by::<F>()?;
        let text = text.read(model.folder.dir)?;
        let (backend, hold) = backend.prepare(F::host(&settings), 0)?;
        let Loaded {
            model: loaded,
            config,
            state,
            tables,
        } = F::load(Arc::clone(&backend), &model.folder, &settings)?;
        let engine_settings = parts::engine_settings(F::engine(&settings), model.folder.dir)?;
        X::agrees(&text, engine_settings.ends_for(loaded.ends()))?;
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
            text,
            _hold: hold,
        })
    }
}

impl<B: Prepare, F: LoadDense<B>, X> ReadyDense<B, F, X> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut DenseEngine<B, F> {
        &mut self.engine
    }

    /// What it read of its text files.
    pub const fn text(&self) -> &X {
        &self.text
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

/// The rank that routes, over link `L` (none, alone), ready, with what it read of its text files.
pub struct ReadyRouted<B: Prepare, F: LoadRouted<B>, L: Requesting<B>, X = ()> {
    routing: RoutingRank<B, F, L>,
    guesses: Guesser<B, F::Experts>,
    counts: Option<Arc<L::Counts>>,
    tables: Tables,
    text: X,
    host: Host<B, F::Experts>,
}

/// A rank alone, ready.
pub type ReadyAlone<B, F, X = ()> = ReadyRouted<B, F, Unlinked, X>;

impl<B: Prepare, F: LoadRouted<B>, L: Requesting<B>, X> ReadyRouted<B, F, L, X> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut RoutedEngine<B, F, L> {
        self.routing.engine()
    }

    /// What it read of its text files.
    pub const fn text(&self) -> &X {
        &self.text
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
    /// and the close's, then the recording's. A run whose error is of another kind, such as a chat run's, finishes with `Ok(())` and
    /// returns its own error first.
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

impl<B, F, L, X> ReadyRouted<B, F, L, X>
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

impl<'a, B, F, T, X> Kind<'a, B, F, T, X> for Routed
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    X: TextFiles<F>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyAlone<B, F, X::Text>;

    fn alone(backend: B, model: Modeled<'a, F, T>, text: X) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        model.folder.read_by::<F>()?;
        let mut prepared = F::prepare(&model.folder, &settings)?;
        let text = text.read(model.folder.dir)?;
        let made = prepare::<B, F>(backend, &settings)?;
        let host = host::<B, F, T, Unlinked>(&mut prepared, &settings, made, None)?;
        let placement = parts::alone(&host.catalog);
        let disks = host.store.reader();
        parts::holds(&placement, 0, |key| disks.has(key))?;
        let stays = load::<B, F, T>(&host, &prepared, (&placement, 0), &settings)?;
        let guesses = guesser::<B, F, T>(&host, &prepared, (&placement, 0), &settings, stays)?;
        let parts = (placement, BTreeMap::new(), guesses.clone());
        let agrees = |ends: &[u32]| X::agrees(&text, ends);
        let (routing, tables) = engine::<B, F, T, Unlinked>(
            &host,
            &prepared,
            (model.folder.dir, agrees),
            parts,
            &settings,
        )?;
        Ok(ReadyRouted {
            routing,
            guesses,
            counts: None,
            tables,
            text,
            host,
        })
    }
}

impl<'a, B, F, T, L, C, X> Build<B, Modeled<'a, F, T>, X> for RoutingOver<C>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requesting<B>,
    X: TextFiles<F>,
    C: FnOnce(&Arc<B>, &LinkSettings) -> Result<L>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyRouted<B, F, L, X::Text>;

    fn build(self, backend: B, model: Modeled<'a, F, T>, text: X) -> Result<Self::Ready> {
        let settings = settings_of(&model)?;
        let made = prepare::<B, F>(backend, &settings)?;
        // After the backend, whose memory the link's small channel may use; before the folder is read, so that a folder that fails
        // lets the other rank go.
        let link = Arc::new((self.0)(&made.0, F::link(&settings))?);
        let built = routing::<B, F, T, L, X>(&model.folder, &settings, made, &link, text);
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
fn routing<'a, B, F, T, L, X>(
    folder: &Folder<'a, T>,
    settings: &F::Settings,
    made: (Arc<B>, B::Hold),
    link: &Arc<L>,
    text: X,
) -> Result<ReadyRouted<B, F, L, X::Text>>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    T: TensorSource + 'a,
    L: Requesting<B>,
    X: TextFiles<F>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
{
    folder.read_by::<F>()?;
    let prepared = &mut F::prepare(folder, settings)?;
    let text = text.read(folder.dir)?;
    let host = host::<B, F, T, L>(prepared, settings, made, Some(&**link))?;
    let disks = host.store.reader();
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = F::placement(settings).helper_share;
    let owner = |key: ExpertKey| u16::from(!disks.has(key) || parts::in_share(key, share));
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), owner);
    let stays = load::<B, F, T>(&host, prepared, (&placement, 0), settings)?;
    let guesses = guesser::<B, F, T>(&host, prepared, (&placement, 0), settings, stays)?;
    let links = BTreeMap::from([(1, Arc::clone(link))]);
    let agrees = |ends: &[u32]| X::agrees(&text, ends);
    let (routing, tables) = engine::<B, F, T, L>(
        &host,
        prepared,
        (folder.dir, agrees),
        (placement, links, guesses.clone()),
        settings,
    )?;
    Ok(ReadyRouted {
        routing,
        guesses,
        counts: link.counts(),
        tables,
        text,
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

/// The model and the engine of the rank that routes, of the model in `dir`, over `links` to the others, by `placement`, guessing
/// with `guesses`, once `agrees` passes the engine's end ids; and its tables.
#[expect(
    clippy::type_complexity,
    reason = "the routing rank, as its parts make it"
)]
fn engine<'a, B, F, T, L>(
    host: &Host<B, F::Experts>,
    prepared: &F::Prepared<'a, T>,
    (dir, agrees): (&Path, impl FnOnce(&[u32]) -> Result<()>),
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
    let engine_settings = parts::engine_settings(F::engine(settings), dir)?;
    agrees(engine_settings.ends_for(model.ends()))?;
    let queue = host.backend.new_queue()?;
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
    model.folder.read_by::<F>()?;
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

impl<'a, Bk, F: Family, T, R: TakesText> Builder<Bk, Modeled<'a, F, T>, R, NoText> {
    /// Text in and out through the family's chat format, read from the model's folder.
    pub fn with_text(self) -> Builder<Bk, Modeled<'a, F, T>, R, FromText>
    where
        F: HasText,
    {
        self.text(FromText(None))
    }

    /// Text in and out through the family's chat format, read from `dir`.
    pub fn with_text_from(
        self,
        dir: impl Into<PathBuf>,
    ) -> Builder<Bk, Modeled<'a, F, T>, R, FromText>
    where
        F: HasText,
    {
        self.text(FromText(Some(dir.into())))
    }

    /// Raw text in and out through the family's tokenizer alone, read from the model's folder with the generation settings that
    /// choose.
    pub fn with_tokenizer(self) -> Builder<Bk, Modeled<'a, F, T>, R, FromTokenizer>
    where
        F: HasTokenizer,
    {
        self.text(FromTokenizer(None))
    }

    /// Raw text in and out through the family's tokenizer alone, read from `dir` with the generation settings that choose.
    pub fn with_tokenizer_from(
        self,
        dir: impl Into<PathBuf>,
    ) -> Builder<Bk, Modeled<'a, F, T>, R, FromTokenizer>
    where
        F: HasTokenizer,
    {
        self.text(FromTokenizer(Some(dir.into())))
    }

    fn text<Y>(self, text: Y) -> Builder<Bk, Modeled<'a, F, T>, R, Y> {
        Builder {
            backend: self.backend,
            model: self.model,
            role: self.role,
            text,
        }
    }
}

impl<B, F, Fmt> ReadyDense<B, F, Chat<Fmt>>
where
    B: Prepare,
    F: LoadDense<B>,
    Fmt: Format,
    DenseEngine<B, F>: TokenEngine,
{
    /// The reply to one user message, `prompt`, with the format's defaults.
    pub fn reply_to(&mut self, prompt: &str) -> rheon_chat::Result<Answer> {
        self.text.reply_to(&mut self.engine, prompt)
    }

    /// Runs `request`, giving each event to `events` as it is released.
    pub fn run(
        &mut self,
        request: &Request,
        events: impl FnMut(Event),
    ) -> rheon_chat::Result<Report> {
        self.text.run(&mut self.engine, request, events)
    }
}

impl<B, F> ReadyDense<B, F, Raw>
where
    B: Prepare,
    F: LoadDense<B>,
    DenseEngine<B, F>: TokenEngine,
{
    /// Continues `text`, choosing as `choosing` asks and the checkpoint's defaults say otherwise, until an end token or
    /// `max_tokens` ids.
    pub fn complete(
        &mut self,
        text: &str,
        choosing: &Choosing,
        max_tokens: Option<usize>,
    ) -> rheon_chat::Result<Completion> {
        self.text
            .complete(&mut self.engine, text, choosing, max_tokens)
    }
}

impl<B, F, L, Fmt> ReadyRouted<B, F, L, Chat<Fmt>>
where
    B: Prepare,
    F: LoadRouted<B>,
    L: Requesting<B>,
    Fmt: Format,
    RoutedEngine<B, F, L>: TokenEngine,
{
    /// The reply to one user message, `prompt`, with the format's defaults.
    pub fn reply_to(&mut self, prompt: &str) -> rheon_chat::Result<Answer> {
        self.text.reply_to(self.routing.engine(), prompt)
    }

    /// Runs `request`, giving each event to `events` as it is released.
    pub fn run(
        &mut self,
        request: &Request,
        events: impl FnMut(Event),
    ) -> rheon_chat::Result<Report> {
        self.text.run(self.routing.engine(), request, events)
    }
}

impl<B, F, L> ReadyRouted<B, F, L, Raw>
where
    B: Prepare,
    F: LoadRouted<B>,
    L: Requesting<B>,
    RoutedEngine<B, F, L>: TokenEngine,
{
    /// Continues `text`, choosing as `choosing` asks and the checkpoint's defaults say otherwise, until an end token or
    /// `max_tokens` ids.
    pub fn complete(
        &mut self,
        text: &str,
        choosing: &Choosing,
        max_tokens: Option<usize>,
    ) -> rheon_chat::Result<Completion> {
        self.text
            .complete(self.routing.engine(), text, choosing, max_tokens)
    }
}

/// A built engine, ready: what every role that builds one has, so that a caller runs each alike.
pub trait Ready {
    /// Its engine.
    type Engine: Timing;
    /// What it read of its text files.
    type Text;

    /// The engine.
    fn engine(&mut self) -> &mut Self::Engine;

    /// What it read of its text files.
    fn text(&self) -> &Self::Text;

    /// The engine, and what it read of its text files, together.
    fn parts(&mut self) -> (&mut Self::Engine, &Self::Text);

    /// What it has done so far, for a report: its store's reads and room, its exchanges' marks and landings, its tables' reads, its
    /// guesses.
    fn report(&mut self) -> Result<Value>;

    /// Ends it after a run that came to `outcome`, as its `finish` does; with what its link counted once it ended.
    fn finish<R>(self, outcome: Result<R>) -> Result<(R, Value)>;

    /// Its store's recording, if it records: for marking where decoding starts.
    fn recording(&self) -> Option<Arc<Recording>> {
        None
    }
}

/// What n-gram tables read from disk did: gathers, rows found in memory and read, bytes read, and the milliseconds that finishing
/// gathers waited for reads.
fn table_report(reads: RowReads) -> Value {
    json!({"gathers": reads.gathers, "hits": reads.hits, "misses": reads.misses, "bytes": reads.bytes,
        "waited_ms": reads.waited.as_secs_f64() * 1e3})
}

impl<B, F, X> Ready for ReadyDense<B, F, X>
where
    B: Prepare,
    F: LoadDense<B>,
    DenseEngine<B, F>: Timing,
{
    type Engine = DenseEngine<B, F>;
    type Text = X;

    fn engine(&mut self) -> &mut DenseEngine<B, F> {
        &mut self.engine
    }

    fn text(&self) -> &X {
        &self.text
    }

    fn parts(&mut self) -> (&mut DenseEngine<B, F>, &X) {
        (&mut self.engine, &self.text)
    }

    fn report(&mut self) -> Result<Value> {
        Ok(json!({"tables": table_report(self.tables.reads())}))
    }

    fn finish<R>(self, outcome: Result<R>) -> Result<(R, Value)> {
        Self::finish(self, outcome).map(|outcome| (outcome, Value::Null))
    }
}

impl<B, F, L, X> Ready for ReadyRouted<B, F, L, X>
where
    B: RoutedBackend<F::Experts>,
    F: LoadRouted<B>,
    L: Requesting<B>,
    <RoutedModel<B, F> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, F> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <F::Experts as Experts>::By: RunsExperts<B, F::Experts>,
    Slot: ChoosingOn<B>,
    RoutedEngine<B, F, L>: Timing,
{
    type Engine = RoutedEngine<B, F, L>;
    type Text = X;

    fn engine(&mut self) -> &mut RoutedEngine<B, F, L> {
        self.routing.engine()
    }

    fn text(&self) -> &X {
        &self.text
    }

    fn parts(&mut self) -> (&mut RoutedEngine<B, F, L>, &X) {
        (self.routing.engine(), &self.text)
    }

    fn report(&mut self) -> Result<Value> {
        let marks = self.marks();
        Ok(json!({
            "read_bytes": self.read(), "reads": self.reads(), "room": self.room(),
            "marks_count_us": marks.means(), "layers_asked_ready_late": marks.layers(),
            "landings_per_decode_and_check": self.landings()?, "tables": table_report(self.table_reads()),
            "guessed_new": self.guessed(), "accuracy": self.accuracy(),
        }))
    }

    fn finish<R>(mut self, outcome: Result<R>) -> Result<(R, Value)> {
        let (counts, policy) = self.exchanges();
        let outcome = Self::finish(self, outcome)?;
        // Once the link has ended, so that parts not taken back are counted.
        let mut exchanges = counts.map_or(Value::Null, |counts| L::report(&counts));
        if let Value::Object(fields) = &mut exchanges {
            fields.insert("copied_by_policy".into(), policy.into());
        } else {
            exchanges = json!({"copied_by_policy": policy});
        }
        Ok((outcome, json!({"exchanges": exchanges})))
    }

    fn recording(&self) -> Option<Arc<Recording>> {
        self.host.store.recording().cloned()
    }
}

/// The CPU needs nothing prepared.
#[cfg(feature = "backend-cpu")]
impl Prepare for rheon_backend_cpu::Backend {
    type Hold = ();

    fn prepare(self, _: &HostSettings, _: usize) -> Result<(Arc<Self>, ())> {
        Ok((Arc::new(self), ()))
    }
}

/// CUDA keeps the freed memory that the settings name.
#[cfg(feature = "backend-cuda")]
impl Prepare for rheon_backend_cuda::Backend {
    type Hold = ();

    fn prepare(self, _: &HostSettings, keep_freed: usize) -> Result<(Arc<Self>, ())> {
        self.keep_freed(keep_freed);
        Ok((Arc::new(self), ()))
    }
}

/// A link to a rank in the same process: replies are copied.
impl<B: Backend> Requesting<B> for inproc::Requester {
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
impl<B: Backend> ServingLink<B> for inproc::Server {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn close(self) -> Result<()> {
        Ok(())
    }
}
