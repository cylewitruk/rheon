//! The builder: [`Engine::for_model`] starts one for a model, whose steps collect its tensors, a backend, settings, text files, its config
//! if not its folder's (`with_config`, `override_config`) and a rank's role among several; `build` (or `serve_experts`, for a rank that serves) does the work, in the order it must happen. A model
//! is a type that implements the contracts in [`family`] and [`text`], in a crate of its family; [`detect`] tells which of a list of
//! them a folder is; the ranks it puts together are in [`ranks`](crate::ranks). [`Engine::composed`] starts one for a model composed
//! in code, with routed experts or without and without text, from tensors with or without a folder, alone or, with routed experts,
//! over ranks ([`composed`]). On Unix.
//!
//! With `M` a model, from its family's crate:
//!
//! ```ignore
//! let mut ready = rheon::Engine::for_model::<M>()
//!     .with_tensors(Tensors::new(&dir, &tensors).stored_as::<Affine>())
//!     .using_backend(metal::Backend::new()?)
//!     .with_settings(Layers::new().toml(TUNING).file(&host).settings()?)
//!     .build()?;
//! ```
//!
//! `stored_as` names the format that the folder's tensors are in, whose numbers its files say ([`tensors`]).
//!
//! Without settings, each part has its defaults ([`sections`]), but for what has none: the room of a routed model's store. A step
//! that's missing is named, whatever the backend:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, family::Tensors, safetensors::Checkpoint, testing::MadeUp};
//! # fn no_backend(tensors: Tensors<'_, Checkpoint<Vec<u8>>>) {
//! let ready = Engine::for_model::<MadeUp>().with_tensors(tensors.stored_as::<Dense>()).build();
//! # }
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::Prepare, layers::base::{BestTokens, ChooseTokens}, testing::{MadeUp, Ops}};
//! # fn no_tensors(backend: impl Prepare + Ops + BestTokens + ChooseTokens) {
//! let ready = Engine::for_model::<MadeUp>().using_backend(backend).build();
//! # }
//! ```
//!
//! What an engine is made of is chosen by what makes each part: its store of experts and its guesser on any rank ([`store`],
//! [`guesser`]), and on the rank that routes, its links to the others and who runs which expert ([`link`], [`placement`]). What isn't
//! chosen is the builder's own; the numbers of each are its section of the settings:
//!
//! ```ignore
//! let ready = rheon::Engine::for_model::<M>()
//!     .with_tensors(tensors.stored_as::<Affine>())
//!     .using_backend(backend)
//!     .with_experts(|experts| {
//!         experts
//!             .cached_in(OnDemand::keeping(Faded))
//!             .without_guesses()
//!     })
//!     .routing_over(link, |ranks| ranks.placed_by(HelperShare))
//!     .with_settings(settings)
//!     .build()?;
//! ```
//!
//! Over a list of links of one type, the ranks that they lead to are numbered in its order, from 1:
//!
//! ```ignore
//!     .routing_over([first, second, third], |ranks| ranks)
//! ```
//!
//! A dense model has no experts to choose for, nor other ranks to route to:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, testing::MadeUp};
//! let builder = Engine::for_model::<MadeUp>().with_experts(|experts| experts.without_guesses());
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, testing::MadeUp, transport::inproc::Requester};
//! # fn dense(link: Requester) {
//! let builder = Engine::for_model::<MadeUp>().routing_over(link, |ranks| ranks);
//! # }
//! ```
//!
//! A model without a chat format takes raw text only (`with_tokenizer`):
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, testing::MadeUp};
//! let builder = Engine::for_model::<MadeUp>().with_text();
//! ```
//!
//! A rank that serves experts reads no text files, in either order:
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, testing::MadeUpRouted, transport::inproc::Server};
//! # fn serving(link: Server) {
//! let builder = Engine::for_model::<MadeUpRouted>().with_text().serving_over(link);
//! # }
//! ```
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, testing::MadeUpRouted, transport::inproc::Server};
//! # fn serving(link: Server) {
//! let builder = Engine::for_model::<MadeUpRouted>().serving_over(link).with_text();
//! # }
//! ```
//!
//! It is told who runs which expert, and says nothing of it:
//!
//! ```compile_fail,E0061
//! # use rheon::{Engine, builder::placement::HelperShare, testing::MadeUpRouted, transport::inproc::Server};
//! # fn serving(link: Server) {
//! let builder = Engine::for_model::<MadeUpRouted>()
//!     .serving_over(link, |ranks| ranks.placed_by(HelperShare));
//! # }
//! ```
//!
//! And a rank that serves experts builds no engine:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, builder::Prepare, family::Tensors, safetensors::Checkpoint};
//! # use rheon::{testing::{MadeUpRouted, RoutedOps}, transport::inproc::Server};
//! # fn serving<B: Prepare + RoutedOps>(backend: B, tensors: Tensors<'_, Checkpoint<Vec<u8>>>, link: Server) {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .using_backend(backend)
//!     .serving_over(link)
//!     .build();
//! # }
//! ```

pub mod composed;
#[cfg(feature = "deepseek4")]
pub mod deepseek4;
pub mod detect;
pub mod family;
pub mod guesser;
pub mod link;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub mod metal;
pub mod parts;
pub mod placement;
pub mod release;
pub mod sections;
pub mod store;
pub mod tensors;
pub mod text;

use std::{
    collections::BTreeMap,
    iter,
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon_chat::{Choosing, Completion, Event, Format, Report, Request};
use rheon_core::{
    Architecture, Backend, Drive, Error, ExpertCatalog, ExpertKey, ExpertLayout, ExpertStore,
    Experts, FromFiles, Layered, Listed, Numbers, ReadBack, Result, SequenceState, TensorSource,
    ir::{Scored, StepShape},
};
use rheon_decoder::spec::{Choices, ExpertsChoice, RoutedKind, Spec};
use rheon_experts::Recording;
use rheon_experts_ssd::{Reads as SourceReads, RowReads};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnDevice, Reads},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{self as parallel, FromCatalog, Has, Marks, Placement, Told};
use rheon_predict::Accuracy;
use rheon_sample::TokenEngine;
use rheon_settings::{self as settings, Settings};
use rheon_transport::Requests;
use serde_json::{Map, Value, json};

use crate::{
    ranks::{Routing, Split, give_up, routing_on, serving},
    timed::Timing,
};
use composed::ComposedChoices;
use family::{
    ConfigOf, DiskTables, ExpertSource, Form, FromFolder, LoadDense, LoadRouted, Loaded, Model,
    Opened, OptionsOf, Tables, Tensors,
};
use guesser::{GuessFor, Lookahead, MakeGuesser, NoGuesses};
use link::MakeLink;
pub use link::{MakeLinks, MakeRequesting, MakeServing, Requesting, ServingLink, Unlinked};
use parts::Ending;
use placement::{AssignExperts, Held, HelperShare};
use sections::{DenseSettings, EngineSettings, RoutedSettings, Validation};
pub use store::Store;
use store::{BySource, ExpertFiles, Faded, Made, MakeStore, OnDemand, Saved};
use tensors::{Chosen, ConfigSource, Dir};
use text::{Answer, Chat, FromText, FromTokenizer, HasText, HasTokenizer, Raw};

/// The engine a builder makes: [`Engine::for_model`] for a family's model, [`Engine::composed`] for one composed in code.
pub struct Engine;

impl Engine {
    /// A builder of an engine for the model `M`, with no step taken: its config is its folder's unless given.
    pub fn for_model<M: Model>() -> Builder<OfFamily<M>, Unset, Unset, Alone> {
        Self::building(OfFamily(ConfigSource::Read), OnDemand::default())
    }

    /// A builder of an engine for the model that `spec` describes, with no step taken. Its experts, if it has them, are read from the
    /// tensors it is given unless told otherwise.
    pub fn composed<C: Choices>(
        spec: Spec<C>,
    ) -> Builder<Spec<C>, Unset, Unset, Alone, NoText, ComposedChoices> {
        Self::building(spec, OnDemand::keeping(Faded).reading(store::Given))
    }

    fn building<M, S>(
        model: M,
        store: S,
    ) -> Builder<M, Unset, Unset, Alone, NoText, ExpertChoices<S>> {
        Builder {
            model,
            tensors: Unset,
            backend: Unset,
            role: Alone,
            text: NoText,
            experts: ExpertChoices {
                store,
                guesser: Lookahead,
            },
            settings: Settings::default(),
        }
    }
}

/// A family's model `M`, and where its config comes from: its folder's `config.json`, or code. What [`Engine::for_model`] builds.
pub struct OfFamily<M: Model>(ConfigSource<ConfigOf<M>>);

/// A builder for the model `M` ([`OfFamily`] or a [`Spec`]), with its tensors `T`, its backend `Bk`, its rank's role `R`, its text files
/// `X` and what is chosen about its experts, `E`, each collected but not yet used. A dense model has no use for the last.
pub struct Builder<M, T, Bk, R, X = NoText, E = ExpertChoices> {
    model: M,
    tensors: T,
    backend: Bk,
    role: R,
    text: X,
    experts: E,
    settings: Settings,
}

/// What is chosen about a model's experts, on any rank ([`Builder::with_experts`]): `S` makes their store, and `G` the guesser.
pub struct ExpertChoices<S = OnDemand, G = Lookahead> {
    store: S,
    guesser: G,
}

impl<S, G> ExpertChoices<S, G> {
    /// Holds the rank's experts in the store that `store` makes ([`MakeStore`]).
    pub fn cached_in<N>(self, store: N) -> ExpertChoices<N, G> {
        ExpertChoices {
            store,
            guesser: self.guesser,
        }
    }

    /// Guesses which experts later layers will ask for with what `guesser` makes ([`MakeGuesser`]).
    pub fn guessed_by<N>(self, guesser: N) -> ExpertChoices<S, N> {
        ExpertChoices {
            store: self.store,
            guesser,
        }
    }

    /// Guesses no experts.
    pub fn without_guesses(self) -> ExpertChoices<S, NoGuesses> {
        self.guessed_by(NoGuesses)
    }
}

/// What only the rank that routes chooses ([`Builder::routing_over`]): `P` assigns experts to ranks.
pub struct RankChoices<P = HelperShare> {
    placed: P,
}

impl<P> RankChoices<P> {
    /// Each expert runs on the rank that `strategy` says ([`AssignExperts`]).
    pub fn placed_by<N>(self, strategy: N) -> RankChoices<N> {
        RankChoices { placed: strategy }
    }
}

/// A step not taken yet.
pub struct Unset;

/// A backend given.
pub struct Backed<B>(B);

/// One rank alone.
pub struct Alone;

/// A role whose rank reads text files: one alone, or the one that routes.
pub trait TakesText {}

impl TakesText for Alone {}

impl<L, P> TakesText for RoutingOver<L, P> {}

/// The rank that routes, over the links that each `L` makes, each expert run where `P` says.
pub struct RoutingOver<L, P> {
    links: Vec<L>,
    placed: P,
}

/// A rank that serves experts to the rank that routes, over the link that `L` makes.
pub struct ServingOver<L>(L);

/// No text files: the engine takes ids.
pub struct NoText;

/// What a builder reads of model `M`'s text files once its config is chosen, and holds the engine's end ids to once the model is
/// loaded.
pub trait TextFiles<M: Model> {
    /// What it reads.
    type Text;

    /// Reads it, from the model's folder `model` unless it names another, its end tokens as `config` says.
    fn read(self, model: &Path, config: &Chosen<ConfigOf<M>>) -> Result<Self::Text>;

    /// Fails unless `text` agrees with `ends`, the engine's end ids: the settings' if given, else the model's.
    fn agrees(text: &Self::Text, ends: &[u32]) -> Result<()>;
}

impl<M: Model> TextFiles<M> for NoText {
    type Text = ();

    fn read(self, _: &Path, _: &Chosen<ConfigOf<M>>) -> Result<()> {
        Ok(())
    }

    fn agrees((): &(), _: &[u32]) -> Result<()> {
        Ok(())
    }
}

/// The steps a builder may lack.
pub mod step {
    /// A model's tensors: `with_tensors`.
    pub struct Tensors;
    /// A backend: `using_backend`.
    pub struct Backend;
}

/// What a builder's state holds once the step `S` is taken.
#[diagnostic::on_unimplemented(
    message = "this builder has no {S} step yet",
    label = "taken before every step it needs",
    note = "call `with_tensors(…)` and `using_backend(…)` before `build`"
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

impl<T, F, D> Given<step::Tensors> for Tensors<'_, T, F, D> {
    type Value = Self;

    fn given(self) -> Self {
        self
    }
}

impl<M, Bk, R, X, E> Builder<M, Unset, Bk, R, X, E> {
    /// Reads the model from `tensors`, which say the format they are stored in ([`Tensors::stored_as`]): a family's of its folder
    /// ([`Tensors::new`]), a composed model's of a folder or without one ([`Tensors::of`]).
    pub fn with_tensors<T: Listed, F: Form, D: Dir>(
        self,
        tensors: Tensors<'_, T, F, D>,
    ) -> Builder<M, Tensors<'_, T, F, D>, Bk, R, X, E> {
        Builder {
            model: self.model,
            tensors,
            backend: self.backend,
            role: self.role,
            text: self.text,
            experts: self.experts,
            settings: self.settings,
        }
    }
}

impl<M, T, R, X, E> Builder<M, T, Unset, R, X, E> {
    /// Runs everything on `backend`, which its settings prepare once they are read.
    pub fn using_backend<B: Prepare>(self, backend: B) -> Builder<M, T, Backed<B>, R, X, E> {
        Builder {
            model: self.model,
            tensors: self.tensors,
            backend: Backed(backend),
            role: self.role,
            text: self.text,
            experts: self.experts,
            settings: self.settings,
        }
    }
}

/// A kind of model that routes to experts: one with a store of them, and other ranks to run them on.
#[diagnostic::on_unimplemented(
    message = "a dense model has no experts to choose for, nor other ranks to run them on",
    label = "the model's kind is `{Self}`",
    note = "a dense model is built without `with_experts`, `routing_over` and `serving_over`"
)]
pub trait HasExperts {}

impl HasExperts for Routed {}

impl HasExperts for RoutedKind {}

impl<M: Model, T, Bk, R, X, E> Builder<OfFamily<M>, T, Bk, R, X, E> {
    /// Runs the model of `config`, which its folder's `config.json`, if it has one, must read as: else the build fails, and
    /// `override_config` takes it. Its tensors are held to it as they are read, as to a config read.
    #[must_use]
    pub fn with_config(self, config: ConfigOf<M>) -> Self {
        self.configured(ConfigSource::Given(config))
    }

    /// Runs the model of `config`, whatever its folder's `config.json` says, which still says how its weights are quantized. Its
    /// tensors are held to it as they are read, as to a config read.
    #[must_use]
    pub fn override_config(self, config: ConfigOf<M>) -> Self {
        self.configured(ConfigSource::Overridden(config))
    }

    fn configured(self, source: ConfigSource<ConfigOf<M>>) -> Self {
        Self {
            model: OfFamily(source),
            ..self
        }
    }
}

impl<M: Model, T, Bk, R, X> Builder<OfFamily<M>, T, Bk, R, X> {
    /// Chooses what holds the model's experts on this rank and what guesses them: `choose` is given the builder's own choices.
    pub fn with_experts<S, G>(
        self,
        choose: impl FnOnce(ExpertChoices) -> ExpertChoices<S, G>,
    ) -> Builder<OfFamily<M>, T, Bk, R, X, ExpertChoices<S, G>>
    where
        M::Kind: HasExperts,
    {
        Builder {
            model: self.model,
            tensors: self.tensors,
            backend: self.backend,
            role: self.role,
            text: self.text,
            experts: choose(self.experts),
            settings: self.settings,
        }
    }
}

/// What a builder builds: a family's model ([`OfFamily`]) or one composed in code ([`Spec`]), of its kind, dense or with routed experts.
pub trait Kinded {
    /// Its kind.
    type Kind;
}

impl<M: Model> Kinded for OfFamily<M> {
    type Kind = M::Kind;
}

impl<C: Choices> Kinded for Spec<C> {
    type Kind = <C::Experts as ExpertsChoice>::Kind;
}

impl<M: Kinded, T, Bk, X, E> Builder<M, T, Bk, Alone, X, E> {
    /// This rank routes, over a link to each rank that serves experts: `links` is what makes one once the backend is prepared
    /// ([`MakeRequesting`]), or an array or a [`Vec`] of such, whose ranks are numbered in its order from 1. `choose` says what only this
    /// rank does, given the builder's own choices.
    pub fn routing_over<L: MakeLinks, P>(
        self,
        links: L,
        choose: impl FnOnce(RankChoices) -> RankChoices<P>,
    ) -> Builder<M, T, Bk, RoutingOver<L::Each, P>, X, E>
    where
        M::Kind: HasExperts,
    {
        let RankChoices { placed } = choose(RankChoices {
            placed: HelperShare,
        });
        Builder {
            model: self.model,
            tensors: self.tensors,
            backend: self.backend,
            role: RoutingOver {
                links: links.each(),
                placed,
            },
            text: self.text,
            experts: self.experts,
            settings: self.settings,
        }
    }
}

impl<M: Kinded, T, Bk, E> Builder<M, T, Bk, Alone, NoText, E> {
    /// This rank serves experts to the rank that routes, over the link that `link` makes once the backend is prepared
    /// ([`MakeServing`]).
    pub fn serving_over<L>(self, link: L) -> Builder<M, T, Bk, ServingOver<L>, NoText, E>
    where
        M::Kind: HasExperts,
    {
        Builder {
            model: self.model,
            tensors: self.tensors,
            backend: self.backend,
            role: ServingOver(link),
            text: self.text,
            experts: self.experts,
            settings: self.settings,
        }
    }
}

impl<M, T, Bk, R, X, E> Builder<M, T, Bk, R, X, E> {
    /// Each part reads its own of `settings`, and has its defaults for what they don't give.
    #[must_use]
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.settings = settings;
        self
    }

    /// Builds the engine: each part reads its settings; chooses the config, read or given, and checks the one that runs, then prepares
    /// the folder; reads the text files; prepares the backend; for a model with routed experts, makes the catalog and opens what they are
    /// read from, places them, makes the store for those this rank runs, loading first and keeping what its settings say, and makes the
    /// guesser; loads the model, and checks that the engine's end ids are the chat format's; makes the engine. A dense model's folder is
    /// opened once the backend is prepared, so its text files are read first. The rank that routes prepares the backend and links to the others first, then
    /// reads its folder, agrees with each, hears which experts each has and takes the descriptions of those it lacks, and once its
    /// engine is made tells each its number and the placement; any failure once it is linked lets every other rank go. A model
    /// composed in code is built as [`composed`] says.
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

impl<M, T, Bk, R, X, E> Builds<R::Ready> for Builder<M, T, Bk, R, X, E>
where
    T: Given<step::Tensors>,
    Bk: Given<step::Backend>,
    R: Build<Bk::Value, M, T::Value, X, E>,
{
    fn build(self) -> Result<R::Ready> {
        let (backend, tensors) = (self.backend.given(), self.tensors.given());
        let (settings, text, experts) = (self.settings, self.text, self.experts);
        (self.role).build(self.model, backend, tensors, settings, text, experts)
    }
}

impl<M, T, F, B, L, S, G>
    Builder<OfFamily<M>, Tensors<'_, T, F>, Backed<B>, ServingOver<L>, NoText, ExpertChoices<S, G>>
where
    M: family::Told<F::Quant>,
    T: Listed,
    F: Form,
    B: Prepare,
{
    /// Serves this rank's experts to the rank that routes until it stops: everything this rank knows of its own first, then the link;
    /// once it is told its number and the placement, it makes its store for the experts that gives it, and runs them; it closes the link at the end.
    pub fn serve_experts(self) -> Result<Served>
    where
        L: MakeServing<B>,
        S: MakeStore<B, M::Experts, T>,
        G: MakeGuesser<B, S::Store, M, F::Quant>,
        B: ExpertBackend<M::Experts>,
        <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    {
        let ServingOver(link) = self.role;
        let (tensors, mut settings) = (self.tensors, self.settings);
        let settings =
            RoutedSettings::<B, M, (S::Settings, G::Settings, L::Settings)>::read(&mut settings)?;
        let (stored, guessing, linking) = &settings.parts;
        tensors.read_by::<M>()?;
        let OfFamily(config) = self.model;
        let folder = Folder::<M, F::Quant, T>::serving(&tensors, config, &settings.options)?;
        let made = self.backend.0.prepare(&settings.backend)?;
        let parts = (stored, guessing, linking);
        let agreement = (&folder, settings.build.validation);
        serve(&folder.source, agreement, made, parts, link, self.experts)
    }
}

/// A backend the builder prepares, once its settings are read: what it keeps while it runs, such as a hold that keeps it awake.
pub trait Prepare: Backend + Sized {
    /// What it keeps, finished where the engine ends.
    type Hold: Hold;
    /// Its settings.
    type Settings;

    /// Reads them, for a model with routed experts if `experts`.
    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings>;

    /// Prepares it as `settings` say.
    fn prepare(self, settings: &Self::Settings) -> Result<(Arc<Self>, Self::Hold)>;
}

/// What a backend keeps while an engine runs on it, from its [preparation](Prepare): ended with the engine, saying how it went.
pub trait Hold {
    /// Ends it: fails if what it did while held did, as a hold that keeps a device awake fails if a launch did.
    fn finish(self) -> Result<()>;

    /// Ends it after a run that came to `outcome`: the run's failure first, then its own.
    fn after<R>(self, outcome: Result<R>) -> Result<R>
    where
        Self: Sized,
    {
        let held = self.finish();
        let outcome = outcome?;
        held.map(|()| outcome)
    }
}

/// Nothing kept.
impl Hold for () {
    fn finish(self) -> Result<()> {
        Ok(())
    }
}

/// Kept if asked for.
impl<H: Hold> Hold for Option<H> {
    fn finish(self) -> Result<()> {
        self.map_or(Ok(()), H::finish)
    }
}

/// What a backend must do to run routed experts `X` for another rank: read their layout, combine their outputs and read them back. What
/// runs the experts themselves is their runner's bound (`X::By: RunsExperts`).
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't serve the experts `{X}`",
    note = "a backend that serves experts reads their layout (`Reads`), combines their outputs (`MoeCombine`) and reads them back (`ReadBack`)"
)]
pub trait ExpertBackend<X: Experts>:
    Prepare + ReadBack + MoeCombine + Reads<ExpertLayout<X>>
{
}

impl<B, X> ExpertBackend<X> for B
where
    X: Experts,
    B: Prepare + ReadBack + MoeCombine + Reads<ExpertLayout<X>>,
{
}

/// What a backend must do to run a model with routed experts `X`: run them, and choose tokens.
pub trait RoutedBackend<X: Experts>: ExpertBackend<X> + BestTokens {}

impl<B: ExpertBackend<X> + BestTokens, X: Experts> RoutedBackend<X> for B {}

/// A role a builder builds an engine for, on backend `B` for the model `M` of the tensors `T`.
#[diagnostic::on_unimplemented(
    message = "a builder whose rank is `{Self}` doesn't build an engine of this model on this backend",
    note = "a rank that serves experts ends with `serve_experts()`; `routing_over` needs a model with routed experts; a family's model reads its folder (`Tensors::new`); the model must load on the backend"
)]
pub trait Build<B, M, T, X, E> {
    /// What it builds.
    type Ready;

    /// Builds `model`, each part reading its `settings`, the text files as `text` says, and the parts of `experts` as chosen.
    fn build(
        self,
        model: M,
        backend: B,
        tensors: T,
        settings: Settings,
        text: X,
        experts: E,
    ) -> Result<Self::Ready>;
}

/// Whether a model is dense or routes to experts: how it builds alone, of tensors `T` stored as `F` says, reading its text files as `X`
/// says, with what `E` chooses about its experts.
pub trait Kind<'a, B, M: Model, T, F, X, E> {
    /// What it builds alone.
    type Ready;

    /// Builds it, of the config `config` selects.
    fn alone(
        config: ConfigSource<ConfigOf<M>>,
        backend: B,
        tensors: Tensors<'a, T, F>,
        settings: Settings,
        text: X,
        experts: E,
    ) -> Result<Self::Ready>;
}

/// A dense model.
pub struct Dense;

/// A model with routed experts.
pub struct Routed;

impl<'a, B, M, T, F, X, E> Build<B, OfFamily<M>, Tensors<'a, T, F>, X, E> for Alone
where
    M: Model,
    M::Kind: Kind<'a, B, M, T, F, X, E>,
{
    type Ready = <M::Kind as Kind<'a, B, M, T, F, X, E>>::Ready;

    fn build(
        self,
        OfFamily(config): OfFamily<M>,
        backend: B,
        tensors: Tensors<'a, T, F>,
        settings: Settings,
        text: X,
        experts: E,
    ) -> Result<Self::Ready> {
        M::Kind::alone(config, backend, tensors, settings, text, experts)
    }
}

/// Where the engine chooses: on the device if its settings say so.
pub type Slot = Option<OnDevice>;

/// A dense model, on its backend.
type DenseModel<B, M, Q> = <M as LoadDense<B, Q>>::Model;

/// The engine of model `A` alone on backend `B`, without experts.
pub type EngineOn<B, A> = rheon_sched_single::Engine<B, A, (), <B as Backend>::Queue, (), Slot>;

/// The engine of a dense model alone, its matrices stored in format `Q`.
pub type DenseEngine<B, M, Q> = EngineOn<B, DenseModel<B, M, Q>>;

/// The engine of model `A` alone on backend `B`, without experts, ready, with what it read of its text files.
pub struct ReadyOn<B: Prepare, A: Drive<B>, X = ()> {
    engine: EngineOn<B, A>,
    tables: Tables,
    text: X,
    hold: B::Hold,
}

/// A dense model's engine, ready, with what it read of its text files.
pub type ReadyDense<B, M, Q, X = ()> = ReadyOn<B, DenseModel<B, M, Q>, X>;

impl<B, A, X> ReadyOn<B, A, X>
where
    B: Prepare + BestTokens + ReadBack,
    A: Drive<B>,
    A::State: SequenceState,
    <A::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    /// The engine of `loaded` on `backend`, kept as `hold`, its tables those `tables` opened, with `settings`, choosing on the device if
    /// `on_device`; with `text`.
    fn new(
        (backend, hold): (Arc<B>, B::Hold),
        (loaded, tables): (Loaded<B, A>, &DiskTables),
        (settings, on_device): (rheon_sched_single::Settings, bool),
        text: X,
    ) -> Result<Self> {
        let Loaded {
            model,
            config,
            state,
        } = loaded;

        let queue = backend.new_queue()?;
        let engine = rheon_sched_single::Engine::new(
            backend,
            model,
            config,
            state,
            queue,
            (),
            settings,
            (),
        )?;
        Ok(Self {
            engine: engine.choosing(on_device.then_some(OnDevice)),
            tables: tables.tables().clone(),
            text,
            hold,
        })
    }
}

impl<'a, B, M, T, F, X, E> Kind<'a, B, M, T, F, X, E> for Dense
where
    B: Prepare + BestTokens + ReadBack,
    M: LoadDense<B, F::Quant>,
    T: Listed,
    F: Form,
    X: TextFiles<M>,
    <DenseModel<B, M, F::Quant> as Architecture<B>>::State: SequenceState,
    <<DenseModel<B, M, F::Quant> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyDense<B, M, F::Quant, X::Text>;

    fn alone(
        config: ConfigSource<ConfigOf<M>>,
        backend: B,
        tensors: Tensors<'a, T, F>,
        mut settings: Settings,
        text: X,
        _: E,
    ) -> Result<Self::Ready> {
        let settings = DenseSettings::<B, M>::read(&mut settings)?;
        let options = &settings.options;
        tensors.read_by::<M>()?;
        let chosen = tensors.chosen::<M>(config, options)?;
        let text = text.read(tensors.dir, &chosen)?;
        let tables = sections::opener(settings.tables.as_ref(), Some(tensors.dir))?;
        let (backend, hold) = backend.prepare(&settings.backend)?;

        let ending = chosen.ending(tensors.dir);
        let Chosen {
            running, document, ..
        } = chosen;
        let opened = Opened::of::<M>(&tensors, (&running, &document), options, false)?;
        let loaded = M::load(Arc::clone(&backend), &opened, running, options, &tables)?;
        let model_ends = loaded.model.ends();
        let engine_settings = parts::engine_settings(&settings.engine, ending, model_ends)?;
        X::agrees(&text, engine_settings.ends_for(model_ends))?;
        let on_device = settings.engine.choose_on_device;
        let loaded = (loaded, &tables);
        ReadyOn::new((backend, hold), loaded, (engine_settings, on_device), text)
    }
}

impl<B: Prepare, A: Drive<B>, X> ReadyOn<B, A, X> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut EngineOn<B, A> {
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

    /// Ends it after a run that came to `outcome`, then what its backend kept: the run's failure first, then the hold's.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        let Self { engine, hold, .. } = self;
        drop(engine);
        hold.after(outcome)
    }
}

/// The store that `S` makes of model `M`'s experts, its matrices stored in format `Q` among tensors `T`, on backend `B`.
type StoreOf<B, M, Q, T, S> = <S as MakeStore<B, <M as ExpertSource<Q>>::Experts, T>>::Store;

/// The guesser that `G` makes over that store, if there is something to guess: shared by the engine and whoever reports of it.
type GuesserOf<B, M, Q, T, S, G> =
    Option<Arc<<G as MakeGuesser<B, StoreOf<B, M, Q, T, S>, M, Q>>::Guesses>>;

/// A model with routed experts, its matrices stored in format `Q` among tensors `T`, on its backend, over the store that `S` makes.
pub type RoutedModel<B, M, Q, T, S = OnDemand> =
    <M as LoadRouted<B, Q>>::Model<StoreOf<B, M, Q, T, S>>;

/// The engine of the rank that routes, of tensors `T`, over link `L`, its store made by `S` and its guesser by `G`.
pub type RoutedEngine<B, M, Q, T, L, S = OnDemand, G = Lookahead> = Split<
    B,
    RoutedModel<B, M, Q, T, S>,
    L,
    StoreOf<B, M, Q, T, S>,
    GuesserOf<B, M, Q, T, S, G>,
    <L as Requesting<B>>::Exchange,
    Slot,
>;

/// The routing rank over link `L`, as the builder makes it.
type RoutingRank<B, M, Q, T, L, S, G> = Routing<
    B,
    RoutedModel<B, M, Q, T, S>,
    L,
    StoreOf<B, M, Q, T, S>,
    GuesserOf<B, M, Q, T, S, G>,
    <L as Requesting<B>>::Exchange,
    Slot,
>;

/// What a rank keeps while it runs: the backend, what the backend keeps, the catalog, and its store `S`.
struct Host<B: Prepare, X: Experts, S> {
    backend: Arc<B>,
    hold: B::Hold,
    catalog: Arc<ExpertCatalog<X>>,
    /// Last, so that if its recording isn't saved before, it saves what the rest let go of.
    made: Made<S>,
}

/// What each link `L` that counts its exchanges counts, by the rank it leads to.
type Counts<B, L> = BTreeMap<u16, Arc<<L as Requesting<B>>::Counts>>;

/// The rank that routes, of tensors `T`, over links `L` (none, alone), ready, its store made by `S` and its guesser by `G`, with what it
/// read of its text files.
pub struct ReadyRouted<B, M, Q, T, L, X = (), S = OnDemand, G = Lookahead>
where
    B: Prepare,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
{
    routing: RoutingRank<B, M, Q, T, L, S, G>,
    guesses: GuesserOf<B, M, Q, T, S, G>,
    counts: Counts<B, L>,
    tables: Tables,
    text: X,
    host: Host<B, M::Experts, S::Store>,
}

/// A rank alone, ready.
pub type ReadyAlone<B, M, Q, T, X = (), S = OnDemand, G = Lookahead> =
    ReadyRouted<B, M, Q, T, Unlinked, X, S, G>;

impl<B, M, Q, T, L, X, S, G> ReadyRouted<B, M, Q, T, L, X, S, G>
where
    B: Prepare,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
{
    /// The engine.
    pub const fn engine(&mut self) -> &mut RoutedEngine<B, M, Q, T, L, S, G> {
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

    /// How many experts it guessed, and how many of them weren't loaded yet, once its guesser has taken in what it was told; none if
    /// it doesn't guess.
    pub fn guessed(&self) -> Option<[u64; 2]> {
        self.guesses.as_deref().map(G::counts)
    }

    /// What its guesser measured, if `guesses.measure` is set.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_deref()).map_or_else(Accuracy::new, G::accuracy)
    }

    /// This rank's store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        S::room(&self.host.made.store)
    }

    /// Bytes this rank's store read from each source, in the order of `store.sources`.
    pub fn read(&self) -> Vec<u64> {
        S::read(&self.host.made.store).bytes
    }

    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub fn reads(&self) -> Vec<SourceReads> {
        S::read(&self.host.made.store).reads
    }

    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        let saved = self.host.made.saved.as_ref();
        saved.map(Saved::recording).cloned()
    }

    /// Ends it after a run that came to `outcome`: tells every other rank that no more requests come, closes each link once the engine has
    /// let go of it, lets go of the guesser, saves the store's recording, if it records, and ends what its backend kept. The run's
    /// failure first, then the stop's and the close's, then the recording's, then the hold's. A run whose error is of another kind,
    /// such as a chat run's, finishes with `Ok(())` and returns its own error first.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        let Self {
            routing,
            guesses,
            host,
            ..
        } = self;
        let Host {
            backend,
            hold,
            catalog,
            made,
        } = host;
        let finished = routing.finish(outcome, L::close);
        drop(guesses);
        let saved = made.save();

        // What the backend kept ends last, once the engine and the store are let go of.
        drop((backend, catalog, made));
        hold.after(finished.and_then(|outcome| saved.map(|()| outcome)))
    }
}

impl<B, M, Q, T, L, X, S, G> ReadyRouted<B, M, Q, T, L, X, S, G>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    /// How its exchanges went, as each link that counts them does, by the rank it leads to; and those copied as another's of a layer
    /// landed.
    pub fn exchanges(&mut self) -> (BTreeMap<u16, Arc<L::Counts>>, u64) {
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

impl<'a, B, M, T, F, X, S, G> Kind<'a, B, M, T, F, X, ExpertChoices<S, G>> for Routed
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, F::Quant> + FromFolder<F::Quant>,
    T: Listed + 'a,
    F: Form,
    X: TextFiles<M>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, F::Quant>,
    <RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint:
        Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyAlone<B, M, F::Quant, T, X::Text, S, G>;

    fn alone(
        config: ConfigSource<ConfigOf<M>>,
        backend: B,
        tensors: Tensors<'a, T, F>,
        mut settings: Settings,
        text: X,
        experts: ExpertChoices<S, G>,
    ) -> Result<Self::Ready> {
        let settings = RoutedSettings::<B, M, (S::Settings, G::Settings)>::read(&mut settings)?;
        tensors.read_by::<M>()?;
        let tables = sections::opener(settings.tables.as_ref(), Some(tensors.dir))?;
        let folder = Folder::<M, F::Quant, T>::of(&tensors, config, &settings.options)?;
        let text = text.read(tensors.dir, &folder.chosen)?;
        let made = backend.prepare(&settings.backend)?;
        let text = (
            folder.chosen.ending(tensors.dir),
            text,
            X::agrees as fn(&_, &[u32]) -> Result<()>,
        );
        rank_alone(
            &folder.source,
            made,
            experts,
            (&settings.parts, (&settings.engine, &tables)),
            text,
        )
    }
}

/// A rank alone, of the tensors of `source`, on the backend `made` prepared, its store and its guesser made as `experts` say, of the
/// settings of each, the engine's beside them and what opens its tables; its text `text`, which `agrees` holds the engine's end ids,
/// read as `ending` says, to.
#[expect(clippy::type_complexity, reason = "a rank alone, as its parts make it")]
fn rank_alone<'a, B, M, Q, T, X, S, G>(
    source: &Source<'a, M, Q, T>,
    (backend, hold): (Arc<B>, B::Hold),
    experts: ExpertChoices<S, G>,
    ((stored, guessing), settings): (&(S::Settings, G::Settings), (&EngineSettings, &DiskTables)),
    (ending, text, agrees): (Ending<'_>, X, fn(&X, &[u32]) -> Result<()>),
) -> Result<ReadyAlone<B, M, Q, T, X, S, G>>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    T: TensorSource + 'a,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    let catalog = Arc::new(source.own()?);
    catalog.whole()?;
    let opened = source.open::<B, _>(&catalog, experts.store, stored)?;
    let placement = parts::alone(&catalog);
    let runs = (&placement, 0);
    let made = source.store::<B, S>((&backend, &catalog), opened, runs, stored)?;
    let guesses = source.guesser::<B, _, _>(&made, experts.guesser, runs, guessing)?;
    let host = Host {
        backend,
        hold,
        catalog,
        made,
    };
    let parts = (placement, BTreeMap::new(), guesses.clone());
    let (routing, tables) = engine::<B, M, _, T, Unlinked, S, G>(
        &host,
        &source.prepared,
        (ending, |ends: &[u32]| agrees(&text, ends)),
        parts,
        settings,
    )?;
    Ok(ReadyRouted {
        routing,
        guesses,
        counts: BTreeMap::new(),
        tables,
        text,
        host,
    })
}

impl<'a, B, M, T, F, L, P, X, S, G> Build<B, OfFamily<M>, Tensors<'a, T, F>, X, ExpertChoices<S, G>>
    for RoutingOver<L, P>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, F::Quant> + family::Told<F::Quant>,
    T: Listed + 'a,
    F: Form,
    L: MakeRequesting<B>,
    P: AssignExperts,
    X: TextFiles<M>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, F::Quant>,
    <RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint:
        Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyRouted<B, M, F::Quant, T, L::Link, X::Text, S, G>;

    fn build(
        self,
        OfFamily(config): OfFamily<M>,
        backend: B,
        tensors: Tensors<'a, T, F>,
        mut settings: Settings,
        text: X,
        experts: ExpertChoices<S, G>,
    ) -> Result<Self::Ready> {
        some_links(&self.links)?;
        let settings = RoutingSettings::<B, M, F::Quant, T, S, G, L, P>::read(&mut settings)?;
        let (stored, guessing, linking, placing) = &settings.parts;
        let tables = sections::opener(settings.tables.as_ref(), Some(tensors.dir))?;
        let made = backend.prepare(&settings.backend)?;
        over_links(made, self.links, linking, |made, links| {
            tensors.read_by::<M>()?;
            let folder = Folder::<M, F::Quant, T>::of(&tensors, config, &settings.options)?;
            let text = text.read(tensors.dir, &folder.chosen)?;
            let text = (
                folder.chosen.ending(tensors.dir),
                text,
                X::agrees as fn(&_, &[u32]) -> Result<()>,
            );
            let parts = ((stored, guessing, placing), (&settings.engine, &tables));
            let choices = (experts, self.placed);
            let (source, agreement) = (&folder.source, (&folder, settings.build.validation));
            routing::<B, M, F::Quant, T, L, P, _, S, G>(
                source, agreement, parts, made, links, text, choices,
            )
        })
    }
}

/// Fails for a rank that routes over no links.
fn some_links<L>(links: &[L]) -> Result<()> {
    if links.is_empty() {
        return Err(Error::InvalidConfig(
            "`routing_over` was given no link: a rank that runs alone leaves that step out".into(),
        ));
    }
    Ok(())
}

/// What `built` makes over a link to each rank that `links` lead to, made on the backend `made` prepared with `settings`, the ranks
/// numbered in their order from 1. Once one is linked, a failure lets every rank linked go.
fn over_links<B: Prepare, L: MakeRequesting<B>, R>(
    made: (Arc<B>, B::Hold),
    links: Vec<L>,
    settings: &L::Settings,
    built: impl FnOnce((Arc<B>, B::Hold), &BTreeMap<u16, Arc<L::Link>>) -> Result<R>,
) -> Result<R> {
    // After the backend, whose memory a link's small channel may use; before the model is read, so that a model that fails lets the
    // other ranks go, as a link that fails lets go those linked before it.
    let mut linked = BTreeMap::new();
    let all = (1..).zip(links).try_for_each(|(rank, link)| {
        let link = link.requesting(&made.0, settings);
        let link = link.map_err(|error| parallel::of_rank(rank, error))?;
        linked.insert(rank, Arc::new(link));
        Ok(())
    });
    match all.and_then(|()| built(made, &linked)) {
        Ok(ready) => Ok(ready),
        Err(error) => give_up(linked.into_values(), L::Link::close, error),
    }
}

/// What the build of the rank that routes reads of the settings: for what makes its store, its guesser and its link, and for what
/// assigns experts.
type RoutingSettings<B, M, Q, T, S, G, L, P> = RoutedSettings<
    B,
    M,
    (
        <S as MakeStore<B, <M as ExpertSource<Q>>::Experts, T>>::Settings,
        <G as MakeGuesser<B, StoreOf<B, M, Q, T, S>, M, Q>>::Settings,
        <L as MakeLink>::Settings,
        <P as AssignExperts>::Settings,
    ),
>;

/// The catalog of every expert, and what each other rank has of them, by number.
type Merged<X> = (ExpertCatalog<X>, BTreeMap<u16, Has>);

/// The tensors of a model with routed experts, read once: what the model prepared of them.
struct Source<'a, M: ExpertSource<Q>, Q: FromFiles, T: TensorSource + 'a> {
    prepared: M::Prepared<'a, T>,
}

impl<'a, M: ExpertSource<Q>, Q: FromFiles, T: TensorSource + 'a> Source<'a, M, Q, T> {
    /// The arithmetic that its experts' format carries, which ranks must share.
    fn arithmetic(&self) -> Numbers {
        M::opened(&self.prepared).experts.format.arithmetic()
    }

    /// The catalog of the experts that it describes itself, with gaps for the others.
    fn own(&self) -> Result<ExpertCatalog<M::Experts>> {
        M::catalog(&self.prepared, &M::opened(&self.prepared).experts.tensors)
    }

    /// Fails unless the expert `key` of `source`, which another rank has, is stored as this rank's config, or its call, says, naming the
    /// matrix and both sides.
    fn agrees(&self, source: &impl TensorSource, key: ExpertKey) -> Result<()> {
        let experts = &M::opened(&self.prepared).experts;
        let layer = experts.names.iter().find(|names| names.layer == key.layer);
        let matrices = layer.and_then(|names| {
            let matrices = names.experts.get(usize::from(key.expert))?;
            Some(matrices.iter().zip(&names.shapes))
        });
        for (name, &[_, cols]) in matrices.into_iter().flatten() {
            if Q::held(source, name).is_none() {
                return Err(Error::InvalidConfig(format!(
                    "{name} isn't stored as {}",
                    Q::NAME
                )));
            }
            experts.said.expert_agrees(source, name, Some(cols))?;
        }
        Ok(())
    }

    /// The catalog of every expert, for the rank that routes: it agrees with the ranks that `links` lead to that they run the same
    /// model, as `agreement` tells them at the level `validation` says, hears what each has, and takes from them the descriptions of those
    /// it lacks, one rank after another, the first that fails ending it. And what each of them has.
    fn merged<L: Requests>(
        &self,
        (agreement, validation): (&impl Agreement, Validation),
        links: &BTreeMap<u16, L>,
    ) -> Result<Merged<M::Experts>> {
        let own = self.own()?;
        let quantized = parallel::quantized(&own)?;
        let agreed = match validation {
            Validation::Strict => {
                let (shared, arithmetic) = (agreement.shared(), self.arithmetic());
                parts::agreement(&agreement.told()?, &shared, &arithmetic, &quantized)
            }
            Validation::Trust => parts::trusting(),
        };
        let mut others = BTreeMap::new();
        for (&rank, link) in links {
            let has = parallel::agree(link, &agreed).and_then(|()| parallel::has(link));
            others.insert(rank, has.map_err(|error| parallel::of_rank(rank, error))?);
        }
        // Ranks that trust each other may describe an expert otherwise: the first that has it describes it, held to this rank's format.
        if validation == Validation::Strict {
            parallel::peers_agree(&others)?;
        }
        let experts = &M::opened(&self.prepared).experts;
        let (described, by) = parallel::described(links, &quantized, &others, &experts.names)?;
        let merged = if described.is_empty() {
            own
        } else {
            // Named as this rank names them, and so called by its settings.
            let all = Layered(&experts.tensors, described);
            for (key, rank) in by {
                self.agrees(&all, key).map_err(|error| {
                    Error::InvalidConfig(format!(
                        "layer {}'s expert {}, as rank {rank} describes it: {error}",
                        key.layer, key.expert
                    ))
                })?;
            }
            M::catalog(&self.prepared, &all)?
        };
        merged.whole()?;
        Ok((merged, others))
    }

    /// Opens what the experts of `catalog` are read from, for the store that `make` makes.
    fn open<B: Backend, S: MakeStore<B, M::Experts, T>>(
        &self,
        catalog: &Arc<ExpertCatalog<M::Experts>>,
        make: S,
        settings: &S::Settings,
    ) -> Result<S::Opened> {
        let experts = &M::opened(&self.prepared).experts;
        let files = ExpertFiles {
            catalog: Arc::clone(catalog),
            dir: experts.dir,
            ways: &experts.ways,
            view: &experts.tensors,
        };
        make.open(files, settings)
    }

    /// Makes the store of the experts that `rank` runs by `placement`, of what was `opened`: fails unless it holds each of them, and the
    /// backend reads those that the model runs.
    fn store<B: Backend + Reads<ExpertLayout<M::Experts>>, S: MakeStore<B, M::Experts, T>>(
        &self,
        (backend, catalog): (&Arc<B>, &ExpertCatalog<M::Experts>),
        opened: S::Opened,
        (placement, rank): (&Placement, u16),
        settings: &S::Settings,
    ) -> Result<Made<S::Store>> {
        parts::holds(placement, rank, |key| S::has(&opened, key))?;
        let owned: Vec<ExpertKey> = placement.keys_of(rank).collect();
        let runs = owned.iter().copied();
        let runs = runs.filter(|&key| M::runs(&self.prepared, key));
        parts::reads(&**backend, catalog, runs, M::arithmetic(&self.prepared))?;
        S::make(opened, backend, &owned, settings)
    }

    /// What `guesser` makes over the store `made`, of the experts that `rank` runs by `placement`.
    fn guesser<B: Backend, S: ExpertStore<B> + 'static, G: MakeGuesser<B, S, M, Q>>(
        &self,
        made: &Made<S>,
        guesser: G,
        (placement, rank): (&Placement, u16),
        settings: &G::Settings,
    ) -> Result<Option<Arc<G::Guesses>>> {
        let wanted = GuessFor {
            store: &made.store,
            placement,
            rank,
            stays: made.stays,
            top: M::top(&self.prepared),
        };
        let made = guesser.guesser(&wanted, &self.prepared, settings)?;
        Ok(made.map(Arc::new))
    }
}

/// What ranks of a model with routed experts must share beside their experts' arithmetic and how those are quantized, as the rank that
/// routes tells it and a rank that serves checks it: a family's model, as it tells it ([`family::Told`]), and what it shares beside
/// it; or a spec composed in code, as ranks compare it.
trait Agreement {
    /// The model, as the rank that routes tells it. Fails where it has nothing to tell.
    fn told(&self) -> Result<Value>;

    /// An object of the settings both read alike, by name.
    fn shared(&self) -> Value;

    /// Fails unless `theirs`, the model's settings as the rank that routes told them, are this rank's own, naming what differs.
    fn agrees(&self, theirs: &Value) -> Result<()>;
}

/// A folder of a family's model with routed experts, read once: its config as chosen, the options it was prepared as, and what the
/// model prepared of its tensors.
struct Folder<'a, M: FromFolder<Q>, Q: FromFiles, T: TensorSource + 'a> {
    chosen: Chosen<ConfigOf<M>>,
    options: OptionsOf<M>,
    source: Source<'a, M, Q, T>,
}

impl<'a, M: FromFolder<Q>, Q: FromFiles, T: Listed + 'a> Folder<'a, M, Q, T> {
    /// That of `tensors`, of the config `config` selects, prepared as `options` say, to run the model: alone, or routing to other ranks.
    fn of(
        tensors: &Tensors<'a, T, impl Form<Quant = Q>>,
        config: ConfigSource<ConfigOf<M>>,
        options: &OptionsOf<M>,
    ) -> Result<Self> {
        Self::read(tensors, (config, options), M::prepare)
    }

    /// The same, to serve its experts ([`FromFolder::prepare_serving`]).
    fn serving(
        tensors: &Tensors<'a, T, impl Form<Quant = Q>>,
        config: ConfigSource<ConfigOf<M>>,
        options: &OptionsOf<M>,
    ) -> Result<Self> {
        Self::read(tensors, (config, options), M::prepare_serving)
    }

    /// That of `tensors`, of the config `config` selects, chosen and checked before any tensor is opened, prepared by `prepare` as
    /// `options` say.
    fn read(
        tensors: &Tensors<'a, T, impl Form<Quant = Q>>,
        (config, options): (ConfigSource<ConfigOf<M>>, &OptionsOf<M>),
        prepare: impl FnOnce(
            Opened<'a, T, Q>,
            (ConfigOf<M>, &Value),
            &OptionsOf<M>,
        ) -> Result<M::Prepared<'a, T>>,
    ) -> Result<Self> {
        let chosen = tensors.chosen::<M>(config, options)?;
        let Chosen {
            running, document, ..
        } = &chosen;
        let opened = Opened::of::<M>(tensors, (running, document), options, true)?;
        let prepared = prepare(opened, (running.clone(), document), options)?;
        Ok(Self {
            chosen,
            options: options.clone(),
            source: Source { prepared },
        })
    }
}

/// The model, as its family tells it, and what it shares beside it, its options among it.
impl<'a, M: family::Told<Q>, Q: FromFiles, T: TensorSource + 'a> Agreement for Folder<'a, M, Q, T> {
    fn told(&self) -> Result<Value> {
        M::told(&self.source.prepared, (&self.chosen, &self.options))
    }

    fn shared(&self) -> Value {
        M::shared(&self.source.prepared)
    }

    fn agrees(&self, theirs: &Value) -> Result<()> {
        M::agrees(&self.source.prepared, &self.chosen, theirs)
    }
}

/// The rank that routes, of the tensors of `source`, over `links` to the others by number, once connected, that agree with it on what
/// `agreement` tells them, at the level `validation` says; each expert run where `placed` says, its store and guesser made as `experts`
/// say, of the settings of each, the placement's and the engine's beside them and what opens its tables; on the backend `made` prepared.
/// Its text `text`, which `agrees` holds the engine's end ids, read as `ending` says, to.
#[expect(
    clippy::type_complexity,
    reason = "the rank that routes, as its parts make it"
)]
fn routing<'a, B, M, Q, T, L, P, X, S, G>(
    source: &Source<'a, M, Q, T>,
    agreement: (&impl Agreement, Validation),
    ((stored, guessing, placing), settings): (
        (&S::Settings, &G::Settings, &P::Settings),
        (&EngineSettings, &DiskTables),
    ),
    (backend, hold): (Arc<B>, B::Hold),
    links: &BTreeMap<u16, Arc<L::Link>>,
    (ending, text, agrees): (Ending<'_>, X, fn(&X, &[u32]) -> Result<()>),
    (experts, placed): (ExpertChoices<S, G>, P),
) -> Result<ReadyRouted<B, M, Q, T, L::Link, X, S, G>>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    T: TensorSource + 'a,
    L: MakeRequesting<B>,
    P: AssignExperts,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    let (catalog, others) = source.merged(agreement, links)?;
    let catalog = Arc::new(catalog);
    let opened = source.open::<B, _>(&catalog, experts.store, stored)?;
    // What each rank holds, this one's first.
    let here = catalog.keys().filter(|&key| S::has(&opened, key));
    let ranks: Vec<Held> = iter::once(here.collect())
        .chain(others.values().map(|has| has.held().collect()))
        .collect();
    let owners = placed.assign(&catalog, &ranks, placing)?;
    let placement = placement::placed(&catalog, owners, &ranks)?;
    let runs = (&placement, 0);
    let made = source.store::<B, S>((&backend, &catalog), opened, runs, stored)?;
    let guesses = source.guesser::<B, _, _>(&made, experts.guesser, runs, guessing)?;
    let host = Host {
        backend,
        hold,
        catalog,
        made,
    };
    let (routing, tables) = engine::<B, M, _, T, L::Link, S, G>(
        &host,
        &source.prepared,
        (ending, |ends: &[u32]| agrees(&text, ends)),
        (placement, links.clone(), guesses.clone()),
        settings,
    )?;
    Ok(ReadyRouted {
        routing,
        guesses,
        counts: (links.iter())
            .filter_map(|(&rank, link)| Some((rank, link.counts()?)))
            .collect(),
        tables,
        text,
        host,
    })
}

/// The model and the engine of the rank that routes, its end tokens read as `ending` says, over `links` to the others, by `placement`,
/// guessing with `guesses`, once `agrees` passes the engine's end ids, its tables opened by `tables`; and what they read.
#[expect(
    clippy::type_complexity,
    reason = "the routing rank, as its parts make it"
)]
fn engine<'a, B, M, Q, T, L, S, G>(
    host: &Host<B, M::Experts, S::Store>,
    prepared: &M::Prepared<'a, T>,
    (ending, agrees): (Ending<'_>, impl FnOnce(&[u32]) -> Result<()>),
    (placement, links, guesses): (
        Placement,
        BTreeMap<u16, Arc<L>>,
        GuesserOf<B, M, Q, T, S, G>,
    ),
    (settings, tables): (&EngineSettings, &DiskTables),
) -> Result<(RoutingRank<B, M, Q, T, L, S, G>, Tables)>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    T: TensorSource + 'a,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    let store = &host.made.store;
    let parts = (Arc::clone(&host.catalog), Arc::clone(store));
    let Loaded {
        model,
        config,
        state,
    } = M::load(Arc::clone(&host.backend), prepared, parts, tables)?;
    let engine_settings = parts::engine_settings(settings, ending, model.ends())?;
    agrees(engine_settings.ends_for(model.ends()))?;
    let queue = host.backend.new_queue()?;
    let slot = settings.choose_on_device.then_some(OnDevice);
    let parts = (placement, links, Arc::clone(store), guesses);
    let routing = routing_on(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        parts,
        engine_settings,
        slot,
    )?;
    Ok((routing, tables.tables().clone()))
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

/// Runs a rank that serves until the rank that routes stops, as [`serve_on`] does, on the backend `made` prepared, then ends what it kept:
/// the serving's failure first, then the hold's.
fn serve<'a, B, M, Q, T, L, S, G>(
    source: &Source<'a, M, Q, T>,
    agreement: (&impl Agreement, Validation),
    (backend, hold): (Arc<B>, B::Hold),
    settings: (&S::Settings, &G::Settings, &L::Settings),
    link: L,
    experts: ExpertChoices<S, G>,
) -> Result<Served>
where
    B: ExpertBackend<M::Experts>,
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource + 'a,
    L: MakeServing<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
{
    let served = serve_on(source, agreement, &backend, settings, link, experts);
    drop(backend);
    hold.after(served)
}

/// Runs a rank that serves until the rank that routes stops, of the tensors of `source`, which agree with that rank's as `agreement`
/// checks at the level `validation` says, on `backend`: everything this rank knows of its own first, then the link that `link` makes
/// with the settings of each; it makes its store and its guesser as `experts` say once it is told its number and the placement, runs the
/// experts that gives it, and closes the link at the end.
fn serve_on<'a, B, M, Q, T, L, S, G>(
    source: &Source<'a, M, Q, T>,
    (agreement, validation): (&impl Agreement, Validation),
    backend: &Arc<B>,
    (stored, guessing, linking): (&S::Settings, &G::Settings, &L::Settings),
    link: L,
    experts: ExpertChoices<S, G>,
) -> Result<Served>
where
    B: ExpertBackend<M::Experts>,
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource + 'a,
    L: MakeServing<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
{
    let catalog = Arc::new(source.own()?);
    let opened = source.open::<B, _>(&catalog, experts.store, stored)?;
    let has = Has::of(&catalog, |key| S::has(&opened, key))?;
    let quantized = parallel::quantized(&catalog)?;
    let queue = backend.new_queue()?;
    let link = link.serving(backend, linking)?;
    let marks = Marks::default();
    let (shared, arithmetic) = (agreement.shared(), source.arithmetic());
    let agree = |theirs: &[u8]| match validation {
        Validation::Strict => parts::check(
            theirs,
            |told| agreement.agrees(told),
            &shared,
            &arithmetic,
            &quantized,
        ),
        Validation::Trust => parts::trusts(theirs),
    };
    let answers = FromCatalog {
        catalog: &*catalog,
        has: &has,
        agree,
        ready: |_: &Told| Ok(()),
    };
    // Its store and its guesser, once it hears which experts it runs.
    let mut kept = None;
    let make = |told: &Told| {
        let runs = (&told.placement, told.rank);
        let made = source.store::<B, S>((backend, &catalog), opened, runs, stored)?;
        let guesses = source.guesser::<B, _, _>(&made, experts.guesser, runs, guessing)?;
        let store = Arc::clone(&made.store);
        kept = Some(made);
        Ok((store, guesses))
    };
    let served = serving::<<L::Link as ServingLink<B>>::Reads, _, _, _, _, _>(
        &link,
        (&**backend, &queue),
        &catalog,
        answers,
        make,
        Some(&marks),
    );
    let in_place = link.in_place();
    let closed = link.close();
    let (answered, guesses) = served?;
    closed?;
    let counts = guesses.as_deref().map(G::counts);
    drop(guesses);
    let Made { store, saved, .. } = kept.ok_or_else(|| Error::InvalidConfig("no store".into()))?;
    saved.as_ref().map_or(Ok(()), Saved::save)?;
    let BySource { bytes, reads } = S::read(&store);
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        guessed: counts,
        read: bytes,
        reads,
        in_place,
        room: S::room(&store),
    })
}

impl<M: Model, T, Bk, R: TakesText, E> Builder<OfFamily<M>, T, Bk, R, NoText, E> {
    /// Text in and out through the model's chat format, read from its folder.
    pub fn with_text(self) -> Builder<OfFamily<M>, T, Bk, R, FromText, E>
    where
        M: HasText,
    {
        self.text(FromText(None))
    }

    /// Text in and out through the model's chat format, read from `dir`.
    pub fn with_text_from(
        self,
        dir: impl Into<PathBuf>,
    ) -> Builder<OfFamily<M>, T, Bk, R, FromText, E>
    where
        M: HasText,
    {
        self.text(FromText(Some(dir.into())))
    }

    /// Raw text in and out through the model's tokenizer alone, read from its folder with the generation settings that choose.
    pub fn with_tokenizer(self) -> Builder<OfFamily<M>, T, Bk, R, FromTokenizer, E>
    where
        M: HasTokenizer,
    {
        self.text(FromTokenizer(None))
    }

    /// Raw text in and out through the model's tokenizer alone, read from `dir` with the generation settings that choose.
    pub fn with_tokenizer_from(
        self,
        dir: impl Into<PathBuf>,
    ) -> Builder<OfFamily<M>, T, Bk, R, FromTokenizer, E>
    where
        M: HasTokenizer,
    {
        self.text(FromTokenizer(Some(dir.into())))
    }

    fn text<Y>(self, text: Y) -> Builder<OfFamily<M>, T, Bk, R, Y, E> {
        Builder {
            model: self.model,
            tensors: self.tensors,
            backend: self.backend,
            role: self.role,
            text,
            experts: self.experts,
            settings: self.settings,
        }
    }
}

impl<B, A, Fmt> ReadyOn<B, A, Chat<Fmt>>
where
    B: Prepare,
    A: Drive<B>,
    Fmt: Format,
    EngineOn<B, A>: TokenEngine,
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

impl<B, A> ReadyOn<B, A, Raw>
where
    B: Prepare,
    A: Drive<B>,
    EngineOn<B, A>: TokenEngine,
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

impl<B, M, Q, T, L, Fmt, S, G> ReadyRouted<B, M, Q, T, L, Chat<Fmt>, S, G>
where
    B: Prepare,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    Fmt: Format,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    RoutedEngine<B, M, Q, T, L, S, G>: TokenEngine,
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

impl<B, M, Q, T, L, S, G> ReadyRouted<B, M, Q, T, L, Raw, S, G>
where
    B: Prepare,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    RoutedEngine<B, M, Q, T, L, S, G>: TokenEngine,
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

    /// Ends it after a run that came to `outcome`, as its `finish` does; with what its links counted once they ended: one link's counts
    /// beside the pass's own, several links' under `ranks`, by the rank each leads to.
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

impl<B, A, X> Ready for ReadyOn<B, A, X>
where
    B: Prepare,
    A: Drive<B>,
    EngineOn<B, A>: Timing,
{
    type Engine = EngineOn<B, A>;
    type Text = X;

    fn engine(&mut self) -> &mut EngineOn<B, A> {
        &mut self.engine
    }

    fn text(&self) -> &X {
        &self.text
    }

    fn parts(&mut self) -> (&mut EngineOn<B, A>, &X) {
        (&mut self.engine, &self.text)
    }

    fn report(&mut self) -> Result<Value> {
        Ok(json!({"tables": table_report(self.tables.reads())}))
    }

    fn finish<R>(self, outcome: Result<R>) -> Result<(R, Value)> {
        Self::finish(self, outcome).map(|outcome| (outcome, Value::Null))
    }
}

impl<B, M, Q, T, L, X, S, G> Ready for ReadyRouted<B, M, Q, T, L, X, S, G>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    L: Requesting<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
    RoutedEngine<B, M, Q, T, L, S, G>: Timing,
{
    type Engine = RoutedEngine<B, M, Q, T, L, S, G>;
    type Text = X;

    fn engine(&mut self) -> &mut RoutedEngine<B, M, Q, T, L, S, G> {
        self.routing.engine()
    }

    fn text(&self) -> &X {
        &self.text
    }

    fn parts(&mut self) -> (&mut RoutedEngine<B, M, Q, T, L, S, G>, &X) {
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
        // Once the links have ended, so that parts not taken back are counted.
        let mut reports: Vec<_> = (counts.iter())
            .map(|(rank, counts)| (rank.to_string(), L::report(counts)))
            .collect();
        let mut exchanges = match (reports.len(), reports.pop()) {
            (1, Some((_, Value::Object(only)))) => only,
            (2.., last) => {
                reports.extend(last);
                let ranks = reports.into_iter().collect::<Map<_, _>>();
                Map::from_iter([("ranks".into(), ranks.into())])
            }
            _ => Map::new(),
        };
        exchanges.insert("copied_by_policy".into(), policy.into());
        Ok((outcome, json!({"exchanges": exchanges})))
    }

    fn recording(&self) -> Option<Arc<Recording>> {
        Self::recording(self)
    }
}

/// The CPU needs nothing prepared.
#[cfg(feature = "backend-cpu")]
impl Prepare for rheon_backend_cpu::Backend {
    type Hold = ();
    type Settings = sections::BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        sections::BackendSettings::read(settings, experts)
    }

    fn prepare(self, _: &Self::Settings) -> Result<(Arc<Self>, ())> {
        Ok((Arc::new(self), ()))
    }
}

/// CUDA keeps the freed memory that the settings name.
#[cfg(feature = "backend-cuda")]
impl Prepare for rheon_backend_cuda::Backend {
    type Hold = ();
    type Settings = sections::BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        sections::BackendSettings::read(settings, experts)
    }

    fn prepare(self, settings: &Self::Settings) -> Result<(Arc<Self>, ())> {
        self.keep_freed(settings.keep_freed()?);
        Ok((Arc::new(self), ()))
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, cell::Cell};

    use super::*;

    /// A hold that fails with its reason when finished, if it has one, and marks that it was.
    struct Failing<'a>(Option<&'static str>, &'a Cell<bool>);

    impl Hold for Failing<'_> {
        fn finish(self) -> Result<()> {
            self.1.set(true);
            self.0.map_or(Ok(()), |why| Err(Error::Backend(why.into())))
        }
    }

    #[test]
    fn a_hold_ends_after_the_run_and_the_runs_failure_comes_first() {
        let finished = Cell::new(false);

        // A hold that ends well leaves the run's outcome alone.
        assert_matches!(Failing(None, &finished).after(Ok(7)), Ok(7));
        assert_matches!(().after(Ok(7)), Ok(7));
        assert_matches!(None::<Failing<'_>>.after(Ok(7)), Ok(7));

        // One that fails fails a run that didn't, with its reason.
        let failed = Some(Failing(Some("a launch failed"), &finished)).after(Ok(7));
        assert_matches!(failed, Err(Error::Backend(why)) if why == "a launch failed");

        // A run that failed says its own failure, and the hold is finished all the same.
        finished.set(false);
        let run = Err(Error::InvalidConfig("the run".into()));
        let failed: Result<()> = Failing(Some("a launch failed"), &finished).after(run);
        assert_matches!(failed, Err(Error::InvalidConfig(why)) if why == "the run");
        assert!(finished.get());
    }
}
