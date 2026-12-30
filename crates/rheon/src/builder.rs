//! The builder: [`Engine::for_model`] starts one for a model, whose steps collect its tensors, the device it runs on, how it runs, its text files, its config
//! if not its folder's (`with_config`, `override_config`), and its family's options (`with_options`); `build` does the work, in the order it must happen. A host that serves a model's
//! experts to another is a [`Worker`] ([`worker`]). A model
//! is a type that implements the contracts in [`family`] and [`text`], in a crate of its family; [`detect`] tells which of a list of
//! them a folder is; the ranks it puts together are in [`ranks`](crate::ranks). [`Engine::composed`] starts one for a model composed
//! in code, with routed experts or without and without text, from tensors with or without a folder, alone or, with routed experts,
//! over ranks ([`composed`]). On Unix.
//!
//! With `M` a model, from its family's crate:
//!
//! ```ignore
//! let desk = Host::local("desk");
//! let gpu = desk.device(Metal::new()).host_memory();
//!
//! let mut ready = rheon::Engine::for_model::<M>()
//!     .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
//!     .on(&gpu)
//!     .with_picks_on_device()
//!     .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(40))))
//!     .build()?;
//! ```
//!
//! `stored_as` names the format that the folder's tensors are in, whose numbers its files say ([`tensors`]).
//!
//! `on` takes a device as its host [describes](crate::cluster) it, and opens it when the engine is built. Its driver has to open devices
//! ([`Opens`]), as rheon's own do where the feature of their backend is on. One that only names what drives a device doesn't:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, testing::MadeUp};
//! use rheon::cluster::{Driver, Host};
//!
//! struct Unknown;
//!
//! impl Driver for Unknown {
//!     const NAME: &'static str = "unknown";
//! }
//!
//! let npu = Host::local("desk").device(Unknown).host_memory();
//! let builder = Engine::for_model::<MadeUp>().on(&npu);
//! ```
//!
//! Nor does a device do that hasn't said whose memory it works in, or that another host has, which says itself what it is:
//!
//! ```compile_fail,E0308
//! # use rheon::{Engine, cluster::Host, cpu::Cpu, testing::MadeUp};
//! let cores = Host::local("desk").device(Cpu);
//! let builder = Engine::for_model::<MadeUp>().on(&cores);
//! ```
//!
//! ```compile_fail,E0308
//! # use rheon::{Engine, cluster::Host, testing::MadeUp};
//! let builder = Engine::for_model::<MadeUp>().on(&Host::remote("tower").device("gpu"));
//! ```
//!
//! What it isn't told has its default. A step that's missing is named, whatever the device:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, family::Tensors, safetensors::Checkpoint, testing::MadeUp};
//! # fn no_device(tensors: Tensors<Checkpoint<Vec<u8>>>) {
//! let ready = Engine::for_model::<MadeUp>().with_tensors(tensors.stored_as::<Dense>()).build();
//! # }
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::Opens, cluster::{Device, InMemory}, layers::base::{BestTokens, ChooseTokens}, testing::{MadeUp, Ops}};
//! # fn no_tensors(gpu: &Device<impl Opens<Backend: Ops + BestTokens + ChooseTokens>, InMemory>) {
//! let ready = Engine::for_model::<MadeUp>().on(gpu).build();
//! # }
//! ```
//!
//! What an engine is made of is chosen by what makes each part: its store of experts and its guesser on any rank ([`store`],
//! [`guesser`]), and on the rank that runs the model, what provides the experts that its own device doesn't run ([`provider`]), such as
//! links to other ranks and who runs which expert ([`link`], [`placement`]). Each is tuned by its own methods. The store has to be chosen, as
//! nobody else knows what room there is; what isn't chosen beside it is the builder's own: nothing is guessed, and the model's device runs
//! every expert.
//!
//! ```ignore
//! let ready = rheon::Engine::for_model::<M>()
//!     .with_tensors(tensors.stored_as::<Affine>())
//!     .on(gpu)
//!     .with_experts(|experts| {
//!         experts
//!             .cached_in(EqualSlots::with_room(gib(40)).loaded_by(OnDemand::new().with_preload()))
//!             .guessed_by(Lookahead::ahead([8, 6, 4, 2]))
//!             .provided_by(LinkedExperts::over(link).placed_by(HelperShare::of(0.5)))
//!     })
//!     .with_prompt_chunk(1024)
//!     .build()?;
//! ```
//!
//! Over a list of links of one type, the ranks that they lead to are numbered in its order, from 1:
//!
//! ```ignore
//!     .provided_by(LinkedExperts::over([first, second, third]))
//! ```
//!
//! Over a routed set, a rank's links share its set: `rheon-transport-jaccl`'s `RoutedRdma::peers` gives one for each of its logical
//! peers, in the order the ranks are numbered:
//!
//! ```ignore
//!     .provided_by(LinkedExperts::over(RoutedRdma::peers(Routed::from_env()?)))
//! ```
//!
//! A rank that runs is finished with what its run came to (`finish`): a failure aborts its links first, so that a set of links it shares
//! with other ranks lets them go at once.
//!
//! A dense model has no experts to choose for, nor other ranks to route to:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::guesser::NoGuesses, testing::MadeUp};
//! let builder = Engine::for_model::<MadeUp>().with_experts(|experts| experts.guessed_by(NoGuesses));
//! ```
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::LinkedExperts, testing::MadeUp, transport::inproc::Requester};
//! # fn dense(link: Requester) {
//! let builder = Engine::for_model::<MadeUp>()
//!     .with_experts(|experts| experts.provided_by(LinkedExperts::over(link)));
//! # }
//! ```
//!
//! What provides experts is an [`ExpertProvider`], which a bare link isn't:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, builder::Opens, cluster::{Device, InMemory}, family::Tensors, safetensors::Checkpoint};
//! # use rheon::{builder::store::EqualSlots, cluster::gib, layers::base::{BestTokens, ChooseTokens}};
//! # use rheon::{testing::{MadeUpRouted, RoutedOps}, transport::inproc::Requester};
//! # fn bare<D>(gpu: &Device<D, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>, link: Requester)
//! # where
//! #     D: Opens<Backend: RoutedOps + BestTokens + ChooseTokens>,
//! # {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(gpu)
//!     .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))).provided_by(link))
//!     .build();
//! # }
//! ```
//!
//! A model without a chat format takes raw text only (`with_tokenizer`):
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, testing::MadeUp};
//! let builder = Engine::for_model::<MadeUp>().with_text();
//! ```

mod choices;
pub use choices::{EngineChoices, OnDisk, Tables, Validation};
pub mod composed;
pub mod detect;
mod ending;
mod error;
pub use error::{BuildError, BuildResult, ModelError, StoreError, TextError};
pub mod family;
pub mod guesser;
pub mod joined;
pub mod link;
pub mod local;
pub mod network;
pub mod parts;
pub mod placement;
pub mod pool;
pub mod provider;
pub mod release;
pub mod remote;
pub mod store;
pub mod tensors;
pub mod text;
pub mod worker;

use std::{
    collections::BTreeMap,
    iter, mem,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, UNIX_EPOCH},
};

use rheon_chat::{Choosing, Completion, Event, Format, Report, Request};
use rheon_cluster::{Device, DeviceId, DeviceRef, InMemory, join::Listen};
use rheon_core::{
    Architecture, Backend, Drive, Error, ExpertCatalog, ExpertKey, ExpertLayout, ExpertStore,
    Experts, FromFiles, Layered, Listed, Numbers, ReadBack, Result, SequenceState, TensorSource,
    ir::{Scored, StepShape},
};
use rheon_decoder::spec::{Choices, ExpertsChoice, RoutedKind, Spec};
use rheon_devices::Devices;
pub use rheon_devices::{
    DevicesError, GpuChoice, GpuChoiceError, GpuError, GpuInfo, GpuKind, GpuUuid, GpuUuidError,
    Hold, Opens, Purpose, VisitDevices, Works,
};
use rheon_experts::Recording;
use rheon_experts_ssd::{Reads as SourceReads, RowReads};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnDevice, Reads},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{
    self as parallel, Has, LastAnswers, Marks, Placement, Provides, Quantized,
};
use rheon_predict::Accuracy;
use rheon_sample::TokenEngine;
use rheon_transport::Requests;
use serde_json::{Value, json};

use crate::{
    ranks::{RankError, Routing, SHUTDOWN, Split, routing_on},
    timed::Timing,
};
use family::{
    ConfigOf, DiskTables, ExpertSource, Form, FromFolder, LoadDense, LoadRouted, Loaded, Loading,
    Model, Opened, OpenedTables, OptionsOf, Tensors,
};
use guesser::{GuessFor, MakeGuesser, NoGuesses};
use joined::{Alone, ConnectedBy, HasLinks, Joined, LinksTo, NoLinks, Reaches, Waits};
pub use link::{MakeLinks, MakeRequesting, MakeServing, Requesting, ServingLink, Unlinked};
pub use local::LocalExperts;
use network::{Connects, Limited};
use parts::{Ending, ExpertError};
use placement::{Offer, PlacementError};
pub use pool::ExpertPool;
use provider::{
    Asks, JoinedExperts, OwnDevice, OwnExperts, Reports, Room, SharedExperts, Start, StoredExperts,
};
pub use provider::{ExpertProvider, LinkedExperts};
pub use store::Store;
use store::{EqualSlots, ExpertFiles, Made, MakeStore, NoStore, Saved};
use tensors::{Chosen, ConfigSource, Dir};
use text::{Answer, Chat, FromText, FromTokenizer, HasText, HasTokenizer, Raw};
pub use worker::{Served, ServedExperts, Service, Worker};

/// The engine a builder makes: [`Engine::for_model`] for a family's model, [`Engine::composed`] for one composed in code.
pub struct Engine;

impl Engine {
    /// A builder of an engine for the model `M`, with no step taken: its config is its folder's unless given.
    pub fn for_model<M: Model>() -> Builder<OfFamily<M>, Unset, Unset> {
        Self::building(OfFamily {
            config: ConfigSource::Read,
            options: OptionsOf::<M>::default(),
        })
    }

    /// A builder of an engine for the model that `spec` describes, with no step taken. A store of its experts, if it has them, reads the tensors
    /// that the builder is given with [`Given`](store::Given), and the files of their folder, if they have one, otherwise.
    pub fn composed<C: Choices>(spec: Spec<C>) -> Builder<Spec<C>, Unset, Unset> {
        Self::building(spec)
    }

    fn building<M>(model: M) -> Builder<M, Unset, Unset> {
        Builder {
            model,
            tensors: Unset,
            device: Unset,
            text: NoText,
            experts: ExpertChoices {
                store: NoStore,
                guesser: NoGuesses,
                provider: OwnDevice,
                reaches: Alone,
            },
            engine: EngineChoices::default(),
        }
    }
}

/// A family's model `M`, where its config comes from, its folder's `config.json` or code, and the options of its family that it runs with.
/// What [`Engine::for_model`] builds.
pub struct OfFamily<M: Model> {
    config: ConfigSource<ConfigOf<M>>,
    options: OptionsOf<M>,
}

/// A builder for the model `M` ([`OfFamily`] or a [`Spec`]), with its tensors `T`, its device `V`, its text files `X` and what is chosen
/// about its experts, `E`, each collected but not yet used. A dense model has no use for the last.
pub struct Builder<M, T, V, X = NoText, E = ExpertChoices> {
    model: M,
    tensors: T,
    device: V,
    text: X,
    experts: E,
    engine: EngineChoices,
}

/// What is chosen about a model's experts, on any rank ([`Builder::with_experts`]): `S` makes their store, which has to be chosen, and `G`
/// the guesser: by default there is none. On the rank that runs the model `P` provides those that its own device doesn't run: by default
/// it runs all.
///
/// `C` says how other hosts are reached: not at all unless the builder is told ([`Builder::joined_at`]).
pub struct ExpertChoices<S = NoStore, G = NoGuesses, P = OwnDevice, C = Alone> {
    store: S,
    guesser: G,
    provider: P,
    reaches: C,
}

impl<S, G, P, C> ExpertChoices<S, G, P, C> {
    /// Holds the rank's experts in the store that `store` makes ([`MakeStore`]).
    pub fn cached_in<N>(self, store: N) -> ExpertChoices<N, G, P, C> {
        ExpertChoices {
            store,
            guesser: self.guesser,
            provider: self.provider,
            reaches: self.reaches,
        }
    }

    /// Guesses which experts later layers will ask for with what `guesser` makes ([`MakeGuesser`]).
    pub fn guessed_by<N>(self, guesser: N) -> ExpertChoices<S, N, P, C> {
        ExpertChoices {
            store: self.store,
            guesser,
            provider: self.provider,
            reaches: self.reaches,
        }
    }

    /// Has the experts provided by `provider` ([`ExpertProvider`]), such as [`LinkedExperts`](provider::LinkedExperts), but for the part
    /// that it leaves to the model's own device.
    pub fn provided_by<N>(self, provider: N) -> ExpertChoices<S, G, N, C> {
        ExpertChoices {
            store: self.store,
            guesser: self.guesser,
            provider,
            reaches: self.reaches,
        }
    }
}

/// A step not taken yet.
pub struct Unset;

/// The device that the model runs on, or on a rank that serves experts, those.
pub struct On<D>(DeviceRef<D>);

/// No text files: the engine takes ids.
pub struct NoText;

/// What a builder reads of model `M`'s text files once its config is chosen, and holds the engine's end ids to once the model is
/// loaded.
pub trait TextFiles<M: Model> {
    /// What it reads.
    type Text;

    /// Reads it, from the model's folder `model` unless it names another, its end tokens as `config` says.
    fn read(self, model: &Path, config: &Chosen<ConfigOf<M>>) -> BuildResult<Self::Text>;

    /// Fails unless `text` agrees with `ends`, the engine's end ids: the settings' if given, else the model's.
    fn agrees(text: &Self::Text, ends: &[u32]) -> BuildResult<()>;
}

impl<M: Model> TextFiles<M> for NoText {
    type Text = ();

    fn read(self, _: &Path, _: &Chosen<ConfigOf<M>>) -> BuildResult<()> {
        Ok(())
    }

    fn agrees((): &(), _: &[u32]) -> BuildResult<()> {
        Ok(())
    }
}

/// The steps a builder may lack.
pub mod step {
    /// A model's tensors: `with_tensors`.
    pub struct Tensors;
    /// A device: `on`.
    pub struct Device;
}

/// What a builder's state holds once the step `S` is taken.
#[diagnostic::on_unimplemented(
    message = "this builder has no {S} step yet",
    label = "taken before every step it needs",
    note = "call `with_tensors(…)` and `on(…)` before `build`"
)]
pub trait Given<S> {
    /// What the step gave.
    type Value;

    /// It.
    fn given(self) -> Self::Value;
}

impl<D> Given<step::Device> for On<D> {
    type Value = DeviceRef<D>;

    fn given(self) -> DeviceRef<D> {
        self.0
    }
}

impl<T, F, D> Given<step::Tensors> for Tensors<T, F, D> {
    type Value = Self;

    fn given(self) -> Self {
        self
    }
}

impl<M, V, X, E> Builder<M, Unset, V, X, E> {
    /// Reads the model from `tensors`, which say the format they are stored in ([`Tensors::stored_as`]): a family's of its folder
    /// ([`Tensors::new`]), a composed model's of a folder or without one ([`Tensors::of`]).
    pub fn with_tensors<T: Listed, F: Form, D: Dir>(
        self,
        tensors: Tensors<T, F, D>,
    ) -> Builder<M, Tensors<T, F, D>, V, X, E> {
        Builder {
            model: self.model,
            tensors,
            device: self.device,
            text: self.text,
            experts: self.experts,
            engine: self.engine,
        }
    }
}

impl<M, T, X, E> Builder<M, T, Unset, X, E> {
    /// Runs the model on `device`, a device of this host, but for the experts that a provider has run elsewhere
    /// ([`provided_by`](ExpertChoices::provided_by)); or, on a rank that serves experts, runs those. It is opened as the engine is built, tuned as
    /// its driver was told to.
    pub fn on<D: Opens>(self, device: &Device<D, InMemory>) -> Builder<M, T, On<D>, X, E> {
        Builder {
            model: self.model,
            tensors: self.tensors,
            device: On(device.reference()),
            text: self.text,
            experts: self.experts,
            engine: self.engine,
        }
    }
}

/// A kind of model that routes to experts: one with a store of them, and other ranks to run them on.
#[diagnostic::on_unimplemented(
    message = "a dense model has no experts to choose for, nor other ranks to run them on",
    label = "the model's kind is `{Self}`",
    note = "a dense model is built without `with_experts`"
)]
pub trait HasExperts {}

impl HasExperts for Routed {}

impl HasExperts for RoutedKind {}

impl<M: Model, T, V, X, E> Builder<OfFamily<M>, T, V, X, E> {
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

    fn configured(mut self, source: ConfigSource<ConfigOf<M>>) -> Self {
        self.model.config = source;
        self
    }

    /// Runs the model with the options of its family that `choose` gives, of those chosen so far, at first the family's defaults.
    #[must_use]
    pub fn with_options(mut self, choose: impl FnOnce(OptionsOf<M>) -> OptionsOf<M>) -> Self {
        self.model.options = choose(self.model.options);
        self
    }
}

impl<M: Kinded, T, V, X, S, G, P, C> Builder<M, T, V, X, ExpertChoices<S, G, P, C>> {
    /// Chooses what holds the model's experts on this rank, what guesses them, and on the rank that runs the model what provides the others:
    /// `choose` is given what is chosen so far, at first the builder's own choices.
    pub fn with_experts<S2, G2, P2>(
        self,
        choose: impl FnOnce(ExpertChoices<S, G, P, C>) -> ExpertChoices<S2, G2, P2, C>,
    ) -> Builder<M, T, V, X, ExpertChoices<S2, G2, P2, C>>
    where
        M::Kind: HasExperts,
    {
        Builder {
            model: self.model,
            tensors: self.tensors,
            device: self.device,
            text: self.text,
            experts: choose(self.experts),
            engine: self.engine,
        }
    }
}

/// A [`Builder`] whose engine reaches other hosts as `C` says, whatever else is chosen about its experts.
pub type BuilderReaching<M, T, V, X, S, G, P, C> = Builder<M, T, V, X, ExpertChoices<S, G, P, C>>;

impl<M: Kinded, T, V, X, S, G, P> Builder<M, T, V, X, ExpertChoices<S, G, P>> {
    /// Connects networks of the kinds `kinds` to other hosts, the preferred first: a transport's, such as `JacclRouted`, or a tuple of them
    /// ([`Connects`](network::Connects)). Where those hosts join comes next ([`joined_at`](Builder::joined_at)).
    pub fn connecting<K: Connects>(
        self,
        kinds: K,
    ) -> BuilderReaching<M, T, V, X, S, G, P, ConnectedBy<K>>
    where
        M::Kind: HasExperts,
    {
        self.reaching(|_| ConnectedBy(kinds))
    }
}

impl<M, T, V, X, S, G, P, K> Builder<M, T, V, X, ExpertChoices<S, G, P, ConnectedBy<K>>> {
    /// Has other hosts join this one as the engine is built, `listen` saying where: those that its ports lead to, and those whose devices are
    /// asked for experts, each running a [`Worker`]. See [`joined`].
    pub fn joined_at(self, listen: Listen) -> BuilderReaching<M, T, V, X, S, G, P, Joined<K>> {
        self.reaching(|ConnectedBy(kinds)| Joined {
            kinds,
            listen,
            waits: Waits::default(),
        })
    }
}

impl<M, T, V, X, S, G, P, K> Builder<M, T, V, X, ExpertChoices<S, G, P, Joined<K>>> {
    /// Fails unless every host has joined within `limit`; 5 minutes unless told otherwise, and a century at the most.
    #[must_use]
    pub const fn with_join_limit(mut self, limit: Duration) -> Self {
        self.experts.reaches.waits.join = limit;
        self
    }

    /// Fails unless this host's networks are connected within `limit`, once every host has joined; 5 minutes unless told otherwise, and a century at
    /// the most.
    #[must_use]
    pub const fn with_connect_limit(mut self, limit: Duration) -> Self {
        self.experts.reaches.waits.connect = limit;
        self
    }
}

impl<M, T, V, X, S, G, P, C> Builder<M, T, V, X, ExpertChoices<S, G, P, C>> {
    fn reaching<N>(self, reaches: impl FnOnce(C) -> N) -> BuilderReaching<M, T, V, X, S, G, P, N> {
        let experts = self.experts;
        Builder {
            model: self.model,
            tensors: self.tensors,
            device: self.device,
            text: self.text,
            experts: ExpertChoices {
                store: experts.store,
                guesser: experts.guesser,
                provider: experts.provider,
                reaches: reaches(experts.reaches),
            },
            engine: self.engine,
        }
    }
}

/// What a builder builds: a family's model ([`OfFamily`]) or one composed in code ([`Spec`]), of its kind, dense or with routed experts.
pub trait Kinded {
    /// Its kind.
    type Kind;
    /// Whether its type may have parts that read tables.
    const TABLES: bool;
}

impl<M: Model> Kinded for OfFamily<M> {
    type Kind = M::Kind;
    const TABLES: bool = M::TABLES;
}

impl<C: Choices> Kinded for Spec<C> {
    type Kind = <C::Experts as ExpertsChoice>::Kind;
    const TABLES: bool = family::has_tables::<C>();
}

impl<M, T, V, X, E> Builder<M, T, V, X, E> {
    /// Reads at most `tokens` of a prompt in one step; 512 unless told otherwise.
    #[must_use]
    pub const fn with_prompt_chunk(mut self, tokens: usize) -> Self {
        self.engine.prompt_chunk = tokens;
        self
    }

    /// Has the device pick each row's best token, rather than the host of its scores.
    #[must_use]
    pub const fn with_picks_on_device(mut self) -> Self {
        self.engine.picks_on_device = true;
        self
    }

    /// Has the host pick each row's best token of its scores, as unless told otherwise.
    #[must_use]
    pub const fn without_picks_on_device(mut self) -> Self {
        self.engine.picks_on_device = false;
        self
    }

    /// Has the device choose sampled and penalized picks, where it can, rather than the host.
    #[must_use]
    pub const fn with_choices_on_device(mut self) -> Self {
        self.engine.choices_on_device = true;
        self
    }

    /// Has the host choose sampled and penalized picks, as unless told otherwise.
    #[must_use]
    pub const fn without_choices_on_device(mut self) -> Self {
        self.engine.choices_on_device = false;
        self
    }

    /// Reads the tables of the model's parts, such as n-grams', where `tables` says ([`Tables`]). Unless told, their rows are read from the files
    /// of the model's folder, and where there is none, the tables whole into memory.
    ///
    /// A model whose type has none doesn't compile:
    ///
    /// ```compile_fail,E0080
    /// # use rheon::{Engine, builder::Tables, testing::MadeUp};
    /// let builder = Engine::for_model::<MadeUp>().with_tables(Tables::in_memory());
    /// ```
    #[must_use]
    pub fn with_tables(mut self, tables: impl Into<Tables>) -> Self
    where
        M: Kinded,
    {
        const { assert!(M::TABLES, "no part of this model reads tables") };
        self.engine.tables = Some(tables.into());
        self
    }

    /// Compares nothing of the model with the ranks that run its experts: whoever runs them answers for it. Each of them has to be told so too
    /// ([`ServedExperts::without_model_agreement`]).
    #[must_use]
    pub const fn without_model_agreement(mut self) -> Self
    where
        M: Kinded<Kind: HasExperts>,
    {
        self.engine.validation = Validation::Trust;
        self
    }

    /// Agrees on the model with the ranks that run its experts, as unless told otherwise.
    #[must_use]
    pub const fn with_model_agreement(mut self) -> Self
    where
        M: Kinded<Kind: HasExperts>,
    {
        self.engine.validation = Validation::Strict;
        self
    }

    /// Builds the engine. A dense model's config, read or given, is chosen and checked, its text files are
    /// read, the backend is prepared, and its folder is opened and loaded. A model with routed experts prepares the backend first and
    /// starts what provides its experts; then its config is chosen and checked, its folder prepared and its text files read; the
    /// provider says what its targets hold, and every expert is placed; the store is made for those this rank runs, loading first and
    /// keeping what it is told to, and the guesser; the model is loaded, its end ids checked to be the chat format's, and its engine
    /// made, after which the provider's targets are told the placement. Any failure once the provider has started lets whoever waits for
    /// it go. A model composed in code is built as [`composed`] says.
    pub fn build<Ready>(self) -> BuildResult<Ready>
    where
        Self: Builds<Ready>,
    {
        Builds::build(self)
    }
}

/// A builder that builds a `Ready`, once it has every step it needs.
pub trait Builds<Ready> {
    /// Builds it.
    fn build(self) -> BuildResult<Ready>;
}

impl<M, T, V, X, E> Builds<M::Ready> for Builder<M, T, V, X, E>
where
    T: Given<step::Tensors>,
    V: Given<step::Device>,
    M: Build<V::Value, T::Value, X, E>,
{
    fn build(self) -> BuildResult<M::Ready> {
        let (device, tensors) = (self.device.given(), self.tensors.given());
        (self.model).build(device, tensors, self.engine, self.text, self.experts)
    }
}

/// What a backend must do to run routed experts `X` for another rank: read their layout, combine their outputs and read them back. What
/// runs the experts themselves is their runner's bound (`X::By: RunsExperts`).
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't serve the experts `{X}`",
    note = "a backend that serves experts reads their layout (`Reads`), combines their outputs (`MoeCombine`) and reads them back (`ReadBack`)"
)]
pub trait ExpertBackend<X: Experts>: ReadBack + MoeCombine + Reads<ExpertLayout<X>> {}

impl<B, X> ExpertBackend<X> for B
where
    X: Experts,
    B: ReadBack + MoeCombine + Reads<ExpertLayout<X>>,
{
}

/// What a backend must do to run a model with routed experts `X`: run them, and choose tokens.
pub trait RoutedBackend<X: Experts>: ExpertBackend<X> + BestTokens {}

impl<B: ExpertBackend<X> + BestTokens, X: Experts> RoutedBackend<X> for B {}

/// A model that a builder builds an engine of, on the device that `D` stands for ([`DeviceRef`]), of the tensors `T`.
#[diagnostic::on_unimplemented(
    message = "no engine of `{Self}` is built on this device as it was asked",
    note = "a provider of experts (`provided_by`) needs a model with routed experts, and links one that ranks can compare; a family's model reads its folder (`Tensors::new`); the model must load on the device's backend"
)]
pub trait Build<D, T, X, E> {
    /// What it builds.
    type Ready;

    /// Builds it, run as `engine` says, the text files as `text` says, and the parts of `experts` as chosen.
    fn build(
        self,
        device: D,
        tensors: T,
        engine: EngineChoices,
        text: X,
        experts: E,
    ) -> BuildResult<Self::Ready>;
}

/// Whether a model is dense or routes to experts: how the rank that runs it builds, of tensors `T` stored as `F` says, reading its text files as `X`
/// says, with what `E` chooses about its experts.
pub trait Kind<D, M: Model, T, F, X, E> {
    /// What it builds.
    type Ready;

    /// Builds it, run as `engine` says.
    fn built(
        model: OfFamily<M>,
        device: DeviceRef<D>,
        tensors: Tensors<T, F>,
        engine: EngineChoices,
        text: X,
        experts: E,
    ) -> BuildResult<Self::Ready>;
}

/// A dense model.
pub struct Dense;

/// A model with routed experts.
pub struct Routed;

impl<D, M, T, F, X, E> Build<DeviceRef<D>, Tensors<T, F>, X, E> for OfFamily<M>
where
    M: Model,
    M::Kind: Kind<D, M, T, F, X, E>,
{
    type Ready = <M::Kind as Kind<D, M, T, F, X, E>>::Ready;

    fn build(
        self,
        device: DeviceRef<D>,
        tensors: Tensors<T, F>,
        engine: EngineChoices,
        text: X,
        experts: E,
    ) -> BuildResult<Self::Ready> {
        M::Kind::built(self, device, tensors, engine, text, experts)
    }
}

/// Where the engine chooses: on the device if it is told to.
pub type Slot = Option<OnDevice>;

/// A dense model, on its backend.
type DenseModel<B, M, Q> = <M as LoadDense<B, Q>>::Model;

/// The engine of model `A` alone on backend `B`, without experts.
pub type EngineOn<B, A> = rheon_sched_single::Engine<B, A, (), <B as Backend>::Queue, (), Slot>;

/// The engine of a dense model alone, its matrices stored in format `Q`.
pub type DenseEngine<B, M, Q> = EngineOn<B, DenseModel<B, M, Q>>;

/// The engine of model `A` alone on backend `B`, without experts, ready, with what it read of its text files.
pub struct ReadyOn<B: Backend, A: Drive<B>, X = ()> {
    engine: EngineOn<B, A>,
    tables: OpenedTables,
    text: X,
    devices: Devices,
}

/// A dense model's engine, ready, with what it read of its text files.
pub type ReadyDense<B, M, Q, X = ()> = ReadyOn<B, DenseModel<B, M, Q>, X>;

impl<B, A, X> ReadyOn<B, A, X>
where
    B: BestTokens + ReadBack,
    A: Drive<B>,
    A::State: SequenceState,
    <A::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    /// The engine of `loaded` on `backend`, kept open by `devices`, its tables those `tables` opened, with `settings`, choosing on the device if
    /// `on_device`; with `text`.
    fn new(
        (backend, devices): (Arc<B>, Devices),
        (loaded, tables): (Loaded<B, A>, &DiskTables),
        (settings, on_device): (rheon_sched_single::Settings, bool),
        text: X,
    ) -> BuildResult<Self> {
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
            devices,
        })
    }
}

impl<D, B, M, T, F, X, E> Kind<D, M, T, F, X, E> for Dense
where
    D: Opens<Backend = B>,
    B: BestTokens + ReadBack,
    M: LoadDense<B, F::Quant>,
    T: Listed,
    F: Form,
    X: TextFiles<M>,
    <DenseModel<B, M, F::Quant> as Architecture<B>>::State: SequenceState,
    <<DenseModel<B, M, F::Quant> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyDense<B, M, F::Quant, X::Text>;

    fn built(
        OfFamily { config, options }: OfFamily<M>,
        device: DeviceRef<D>,
        tensors: Tensors<T, F>,
        engine: EngineChoices,
        text: X,
        _: E,
    ) -> BuildResult<Self::Ready> {
        tensors.read_by::<M>()?;
        let chosen = tensors.chosen::<M>(config, &options)?;
        let text = text.read(&tensors.dir, &chosen)?;
        let tables = choices::opener(engine.tables, M::TABLES, Some(&tensors.dir))?;
        let (backend, mut devices) = opened(&device, Purpose::Model)?;

        let ending = chosen.ending(&tensors.dir);
        let Chosen {
            running, document, ..
        } = chosen;
        let opened = Opened::of::<M>(&tensors, (&running, &document), &options, false)?;
        let mut with = Loading {
            tables: &tables,
            devices: &mut devices,
        };
        let loaded = M::load(Arc::clone(&backend), &opened, running, &options, &mut with)?;
        let model_ends = loaded.model.ends();
        let engine_settings =
            parts::engine_settings(&engine, ending, model_ends).map_err(ModelError::from)?;
        X::agrees(&text, engine_settings.ends_for(model_ends))?;
        ReadyOn::new(
            (backend, devices),
            (loaded, &tables),
            (engine_settings, engine.choices_on_device),
            text,
        )
    }
}

impl<B: Backend, A: Drive<B>, X> ReadyOn<B, A, X> {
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
        let Self {
            devices, engine, ..
        } = self;
        drop(engine);
        devices.after(outcome)
    }
}

/// The store that `S` makes of model `M`'s experts, its matrices stored in format `Q` among tensors `T`, on backend `B`.
type StoreOf<B, M, Q, T, S> = <S as MakeStore<B, <M as ExpertSource<Q>>::Experts, T>>::Store;

/// The guesser that `G` makes over that store, if there is something to guess: shared by the engine and whoever reports of it.
type GuesserOf<B, M, Q, T, S, G> =
    Option<Arc<<G as MakeGuesser<B, StoreOf<B, M, Q, T, S>, M, Q>>::Guesses>>;

/// A model with routed experts, its matrices stored in format `Q` among tensors `T`, on its backend, over the store that `S` makes.
pub type RoutedModel<B, M, Q, T, S = EqualSlots> =
    <M as LoadRouted<B, Q>>::Model<StoreOf<B, M, Q, T, S>>;

/// The engine of the rank that runs the model, of tensors `T`, the experts that aren't its own provided by `R`, its store made by `S` and its
/// guesser by `G`.
pub type RoutedEngine<B, M, Q, T, R, S = EqualSlots, G = NoGuesses> = Split<
    B,
    RoutedModel<B, M, Q, T, S>,
    R,
    StoreOf<B, M, Q, T, S>,
    GuesserOf<B, M, Q, T, S, G>,
    Slot,
>;

/// The rank that runs the model, as the builder makes it.
type RoutingRank<B, M, Q, T, R, S, G> = Routing<
    B,
    RoutedModel<B, M, Q, T, S>,
    R,
    StoreOf<B, M, Q, T, S>,
    GuesserOf<B, M, Q, T, S, G>,
    Slot,
>;

/// What a rank keeps while it runs: the backend, the catalog, and its store `S`.
struct Host<B: Backend, X: Experts, S> {
    backend: Arc<B>,
    catalog: Arc<ExpertCatalog<X>>,
    /// Last, so that if its recording isn't saved before, it saves what the rest let go of.
    made: Made<S>,
}

/// The rank that runs the model, of tensors `T`, ready, the experts that aren't its own provided by `R` (none, alone), its store made by
/// `S` and its guesser by `G`, with what it read of its text files.
pub struct ReadyRouted<B, M, Q, T, R, X = (), S = EqualSlots, G = NoGuesses>
where
    B: Backend,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
{
    routing: RoutingRank<B, M, Q, T, R, S, G>,
    guesses: GuesserOf<B, M, Q, T, S, G>,
    tables: OpenedTables,
    text: X,
    host: Host<B, M::Experts, S::Store>,
    /// Last, as all of the others work on them.
    devices: Devices,
}

/// A rank alone, ready.
pub type ReadyAlone<B, M, Q, T, X = (), S = EqualSlots, G = NoGuesses> =
    ReadyRouted<B, M, Q, T, (), X, S, G>;

impl<B, M, Q, T, R, X, S, G> ReadyRouted<B, M, Q, T, R, X, S, G>
where
    B: Backend,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
{
    /// The engine.
    pub const fn engine(&mut self) -> &mut RoutedEngine<B, M, Q, T, R, S, G> {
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

    /// What its guesser measured, if it was told to.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_deref()).map_or_else(Accuracy::new, G::accuracy)
    }

    /// This rank's store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        S::room(&self.host.made.store)
    }

    /// Whether this rank's store holds its experts for good.
    pub const fn stays(&self) -> bool {
        self.host.made.stays
    }

    /// Bytes this rank's store read from each source, in the order that its reader was told them.
    pub fn read(&self) -> Vec<u64> {
        S::read(&self.host.made.store).bytes
    }

    /// The store's reads from each source, by how, in the same order.
    pub fn reads(&self) -> Vec<SourceReads> {
        S::read(&self.host.made.store).reads
    }

    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        let saved = self.host.made.saved.as_ref();
        saved.map(Saved::recording).cloned()
    }

    /// What its provider counts of its work, which goes on as it does.
    pub fn counts(&self) -> R::Counts {
        self.routing.provider().counts()
    }

    /// Ends it after a run that came to `outcome`: has its provider let go of whoever waits for it first if the run failed, tells it that
    /// no more requests come, ends it once the engine has let go of it, lets go of the guesser, saves the store's recording, if it
    /// records, and ends what its backend kept. The run's failure first, then the provider's, then the recording's, then the
    /// hold's. Callers with another error type can pass a typed abort signal as `outcome` and return their own error first.
    /// The command line does this to keep local file and request details off the links.
    pub fn finish<O>(self, outcome: Result<O>) -> Result<O> {
        // Unwinding drops what is bound last first: the devices end after all that works on them.
        let Self {
            devices,
            host,
            guesses,
            routing,
            ..
        } = self;
        let Host {
            backend,
            catalog,
            made,
        } = host;
        let finished = routing.finish(outcome);
        drop(guesses);
        let saved = made.save().map_err(Error::backend);

        // What the backend kept ends last, once the engine and the store are let go of.
        drop((backend, catalog, made));
        devices.after(finished.and_then(|outcome| saved.map(|()| outcome)))
    }
}

impl<B, M, Q, T, R, X, S, G> ReadyRouted<B, M, Q, T, R, X, S, G>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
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

impl<D, B, M, T, F, X, S, G, P, C> Kind<D, M, T, F, X, ExpertChoices<S, G, P, C>> for Routed
where
    D: Opens<Backend = B>,
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, F::Quant> + FromFolder<F::Quant>,
    T: Listed,
    F: Form,
    C: Reaches<B>,
    C::Provider<P>: ExpertProvider<B, RankFiles<M, F::Quant, T, OfFolder<M>, C::Links>>,
    X: TextFiles<M>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, F::Quant>,
    <RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, F::Quant, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint:
        Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    type Ready =
        ReadyRouted<
            B,
            M,
            F::Quant,
            T,
            <C::Provider<P> as ExpertProvider<
                B,
                RankFiles<M, F::Quant, T, OfFolder<M>, C::Links>,
            >>::Running,
            X::Text,
            S,
            G,
        >;

    fn built(
        OfFamily { config, options }: OfFamily<M>,
        device: DeviceRef<D>,
        tensors: Tensors<T, F>,
        engine: EngineChoices,
        text: X,
        experts: ExpertChoices<S, G, P, C>,
    ) -> BuildResult<Self::Ready> {
        let ExpertChoices {
            store,
            guesser,
            provider,
            reaches,
        } = experts;
        let provider = reaches.around(provider);
        provider.check()?;
        let tables = choices::opener(engine.tables, M::TABLES, Some(&tensors.dir))?;
        let made = opened(&device, Purpose::Experts)?;
        let steps = (device.id(), engine.prompt_chunk);
        with_provider(steps, made, provider, |made, stage| {
            tensors.read_by::<M>()?;
            let own = RankFiles::of(&tensors, (config, &options), engine.validation)?;
            let own = own.with_links(C::Links::default());
            let chosen = &own.said.chosen;
            let text = text.read(&tensors.dir, chosen)?;
            let text = (
                chosen.ending(&tensors.dir),
                text,
                X::agrees as fn(&_, &[u32]) -> BuildResult<()>,
            );
            let parts = (device.id(), &engine, &tables);
            let chosen = (store, guesser);
            routing::<B, M, F::Quant, T, _, _, C::Provider<P>, _, S, G>(
                &own, parts, made, stage, text, chosen,
            )
        })
    }
}

/// The backend of `device`, opened for `purpose`, and what has it open: the devices of this start, which end last.
fn opened<D: Opens>(device: &DeviceRef<D>, purpose: Purpose) -> Result<(Arc<D::Backend>, Devices)> {
    let mut devices = Devices::new();
    let backend = devices.open(device, purpose)?;
    Ok((backend, devices))
}

/// How far a provider has come: started, `S`, or at work, `R`.
enum Stage<S, R> {
    Started(S),
    Running(Arc<R>),
    /// Between the two, or ended.
    Gone,
}

impl<S, R> Stage<S, R> {
    /// What was started, which isn't at work yet.
    fn started(&mut self) -> Result<&mut S> {
        match self {
            Self::Started(started) => Ok(started),
            Self::Running(_) | Self::Gone => Err(Error::contract(RankError::Repeated)),
        }
    }

    /// Sets what was started to work with `run`.
    fn run(&mut self, run: impl FnOnce(S) -> BuildResult<R>) -> BuildResult<Arc<R>> {
        match mem::replace(self, Self::Gone) {
            Self::Started(started) => {
                let running = Arc::new(run(started)?);
                *self = Self::Running(Arc::clone(&running));
                Ok(running)
            }
            Self::Running(_) | Self::Gone => Err(Error::contract(RankError::Repeated).into()),
        }
    }
}

/// What `built` makes over `provider`, started on the backend that `made` prepared of `device`, for steps of `rows` rows at most. If it fails, the
/// provider is given up, however far it has come, and then the devices are let go of, unless `built` took them.
fn with_provider<B, E, P, Ready>(
    (device, rows): (&DeviceId, usize),
    (backend, mut devices): (Arc<B>, Devices),
    provider: P,
    built: impl FnOnce((Arc<B>, &mut Devices), &mut Stage<P::Started, P::Running>) -> BuildResult<Ready>,
) -> BuildResult<Ready>
where
    B: Backend,
    E: OwnExperts,
    P: ExpertProvider<B, E>,
{
    // After the backend, whose memory a link's small channel may use; before the model is read, so that a model that fails lets the
    // other ranks go.
    let mut start = Start::new((device, &backend), &mut devices, rows);
    let mut stage = Stage::Started(provider.start(&mut start)?);
    built((backend, &mut devices), &mut stage).inspect_err(|error| {
        let why = error.to_string();
        match stage {
            Stage::Started(started) => P::give_up(started, &why),
            Stage::Running(running) => parallel::give_up(running, &why, SHUTDOWN),
            Stage::Gone => {}
        }
    })
}

/// The files of a rank of a model with routed experts, read once: `W` is what they, or code, say of the model beside its tensors.
///
/// `N` is what it has of links to other hosts, which join only once the files are read.
pub struct RankFiles<M: ExpertSource<Q>, Q: FromFiles, T: TensorSource, W, N = NoLinks> {
    source: Source<M, Q, T>,
    said: W,
    links: N,
    /// How this rank is held to the others, if there are any.
    validation: Validation,
}

impl<M, Q, T, W> RankFiles<M, Q, T, W>
where
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
{
    /// The same, with `links`.
    fn with_links<N>(self, links: N) -> RankFiles<M, Q, T, W, N> {
        RankFiles {
            source: self.source,
            said: self.said,
            links,
            validation: self.validation,
        }
    }
}

impl<M, Q, T, W, L> HasLinks<L> for RankFiles<M, Q, T, W, LinksTo<L>>
where
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
{
    fn links(&self) -> &LinksTo<L> {
        &self.links
    }
}

impl<B, M, Q, T, W, L> JoinedExperts<B> for RankFiles<M, Q, T, W, LinksTo<L>>
where
    B: Backend,
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
    L: Requesting<B>,
    Self: Agreement,
{
    type Link = L;

    fn link(&self, asked: &Asks) -> Result<Limited<L>> {
        self.links.take(asked)
    }
}

impl<M, Q, T, W, N> OwnExperts for RankFiles<M, Q, T, W, N>
where
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
{
    type Experts = M::Experts;

    fn catalog(&self) -> Result<ExpertCatalog<M::Experts>> {
        self.source.own()
    }

    fn tensors(&self) -> &impl TensorSource {
        &M::opened(&self.source.prepared).experts.tensors
    }

    /// Ranks that trust each other may describe one otherwise: the first says how it is.
    fn agree(&self) -> bool {
        self.validation == Validation::Strict
    }
}

impl<M, Q, T, W, N> StoredExperts for RankFiles<M, Q, T, W, N>
where
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
{
    type Tensors = T;
    type Model = M;
    type Format = Q;

    fn top(&self) -> usize {
        M::top(&self.source.prepared)
    }

    fn runs(&self, key: ExpertKey) -> bool {
        M::runs(&self.source.prepared, key)
    }

    fn open<B: Backend, S: MakeStore<B, M::Experts, T>>(
        &self,
        catalog: &Arc<ExpertCatalog<M::Experts>>,
        make: S,
    ) -> Result<S::Opened> {
        self.source.open::<B, S>(catalog, make)
    }

    fn offer<B, S>(
        &self,
        (backend, catalog): (&B, &ExpertCatalog<M::Experts>),
        opened: &S::Opened,
    ) -> BuildResult<Offer>
    where
        B: ExpertBackend<M::Experts>,
        S: MakeStore<B, M::Experts, T>,
        <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    {
        let holds: Vec<ExpertKey> = catalog.keys().filter(|&key| S::has(opened, key)).collect();
        let runs: Vec<ExpertKey> = (holds.iter().copied())
            .filter(|&key| self.runs(key))
            .collect();
        let arithmetic = M::arithmetic(&self.source.prepared);
        Ok(Offer {
            refused: parts::refused(backend, catalog, &runs, arithmetic)?,
            slots: S::slots(opened)?,
            ..Offer::holding(holds)
        })
    }

    fn store<B, S>(
        &self,
        on: (&Arc<B>, &ExpertCatalog<M::Experts>),
        opened: S::Opened,
        runs: (&Placement, u16),
    ) -> BuildResult<Made<S::Store>>
    where
        B: ExpertBackend<M::Experts>,
        S: MakeStore<B, M::Experts, T>,
        <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    {
        self.source.store::<B, S>(on, opened, runs)
    }

    fn guesser<B, S, G>(
        &self,
        made: &Made<S>,
        guesser: G,
        runs: (&Placement, u16),
    ) -> Result<Option<Arc<G::Guesses>>>
    where
        B: Backend,
        S: ExpertStore<B> + 'static,
        G: MakeGuesser<B, S, M, Q>,
    {
        self.source.guesser::<B, S, G>(made, guesser, runs)
    }
}

impl<M, Q, T, W, N> SharedExperts for RankFiles<M, Q, T, W, N>
where
    M: ExpertSource<Q>,
    Q: FromFiles,
    T: TensorSource,
    Self: Agreement,
{
    fn agreement(&self) -> BuildResult<Vec<u8>> {
        Ok(match self.validation {
            Validation::Strict => {
                let quantized = parallel::quantized(&self.source.own()?)?;
                let (shared, arithmetic) = (self.shared(), self.source.arithmetic());
                parts::agreement(&self.told()?, &shared, &arithmetic, &quantized)
            }
            Validation::Trust => parts::trusting(),
        })
    }

    fn agreed<L: Requests>(&self, links: &BTreeMap<u16, L>) -> BuildResult<Merged<M::Experts>> {
        let agreement = self.agreement()?;
        self.source.merged((&agreement, self.validation), links)
    }

    fn check(&self, theirs: &[u8], quantized: &Quantized) -> Result<()> {
        match self.validation {
            Validation::Strict => parts::check(
                theirs,
                |told| self.agrees(told),
                &self.shared(),
                &self.source.arithmetic(),
                quantized,
            ),
            Validation::Trust => parts::trusts(theirs),
        }
    }
}

/// The catalog of every expert, and what each other rank has of them, by number.
pub type Merged<X> = (ExpertCatalog<X>, BTreeMap<u16, Has>);

/// The tensors of a model with routed experts, read once: what the model prepared of them.
struct Source<M: ExpertSource<Q>, Q: FromFiles, T: TensorSource> {
    prepared: M::Prepared<T>,
}

impl<M: ExpertSource<Q>, Q: FromFiles, T: TensorSource> Source<M, Q, T> {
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
                return Err(Error::request(ExpertError::Format {
                    name: name.to_owned(),
                    expected: Q::NAME,
                }));
            }
            experts.said.expert_agrees(source, name, Some(cols))?;
        }
        Ok(())
    }

    /// The catalog of every expert, for the rank that routes: it agrees with the ranks that `links` lead to that they run the same
    /// model, by what is `agreed` at the level `validation` says, hears what each has, and takes from them the descriptions of those
    /// it lacks, one rank after another, the first that fails ending it. And what each of them has.
    fn merged<L: Requests>(
        &self,
        (agreed, validation): (&[u8], Validation),
        links: &BTreeMap<u16, L>,
    ) -> BuildResult<Merged<M::Experts>> {
        let own = self.own()?;
        let quantized = parallel::quantized(&own)?;
        let mut others = BTreeMap::new();
        for (&rank, link) in links {
            parallel::agree(link, agreed)
                .map_err(|error| parallel::of_rank(usize::from(rank), "agree on model", error))?;
            let has = parallel::has(link)
                .map_err(|error| parallel::of_rank(usize::from(rank), "list experts", error))?;
            others.insert(rank, has);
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
            // Named as this rank names them.
            let all = Layered(&experts.tensors, described);
            for (key, rank) in by {
                self.agrees(&all, key).map_err(|source| {
                    let error = Error::request(ExpertError::Description { key, source });
                    BuildError::Rank(parallel::of_rank(
                        usize::from(rank),
                        "describe expert",
                        error,
                    ))
                })?;
            }
            M::catalog(&self.prepared, &all)?
        };
        Ok((merged, others))
    }

    /// Opens what the experts of `catalog` are read from, for the store that `make` makes.
    fn open<B: Backend, S: MakeStore<B, M::Experts, T>>(
        &self,
        catalog: &Arc<ExpertCatalog<M::Experts>>,
        make: S,
    ) -> Result<S::Opened> {
        let experts = &M::opened(&self.prepared).experts;
        let files = ExpertFiles {
            catalog: Arc::clone(catalog),
            dir: experts.dir.as_deref(),
            ways: &experts.ways,
            view: &experts.tensors,
        };
        make.open(files)
    }

    /// Makes the store of the experts that `rank` runs by `placement`, of what was `opened`: fails unless it holds each of them, the
    /// backend reads those that the model runs, and their way of running runs them.
    fn store<B, S>(
        &self,
        (backend, catalog): (&Arc<B>, &ExpertCatalog<M::Experts>),
        opened: S::Opened,
        (placement, rank): (&Placement, u16),
    ) -> BuildResult<Made<S::Store>>
    where
        B: ExpertBackend<M::Experts>,
        S: MakeStore<B, M::Experts, T>,
        <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    {
        parts::holds(placement, rank, |key| S::has(&opened, key)).map_err(PlacementError::from)?;
        let owned: Vec<ExpertKey> = placement.keys_of(rank).collect();
        let runs: Vec<ExpertKey> = (owned.iter().copied())
            .filter(|&key| M::runs(&self.prepared, key))
            .collect();
        let arithmetic = M::arithmetic(&self.prepared);
        parts::reads(&**backend, catalog, runs.iter().copied(), arithmetic)?;
        parts::runs::<B, M::Experts>(catalog, &runs)?;
        S::make(opened, backend, &owned).map_err(Into::into)
    }

    /// What `guesser` makes over the store `made`, of the experts that `rank` runs by `placement`.
    fn guesser<B: Backend, S: ExpertStore<B> + 'static, G: MakeGuesser<B, S, M, Q>>(
        &self,
        made: &Made<S>,
        guesser: G,
        (placement, rank): (&Placement, u16),
    ) -> Result<Option<Arc<G::Guesses>>> {
        let wanted = GuessFor {
            store: &made.store,
            placement,
            rank,
            stays: made.stays,
            top: M::top(&self.prepared),
        };
        let made = guesser.guesser(&wanted, &self.prepared)?;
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

/// What a folder says of a family's model: its config as chosen, and the options it was prepared as.
pub struct OfFolder<M: Model> {
    chosen: Chosen<ConfigOf<M>>,
    options: OptionsOf<M>,
}

impl<M: FromFolder<Q>, Q: FromFiles, T: Listed> RankFiles<M, Q, T, OfFolder<M>> {
    /// Those of `tensors`, of the config that `said` selects, prepared as its options say, to run the model, held to the others as `level`
    /// says.
    fn of(
        tensors: &Tensors<T, impl Form<Quant = Q>>,
        said: (ConfigSource<ConfigOf<M>>, &OptionsOf<M>),
        level: Validation,
    ) -> BuildResult<Self> {
        Self::read(tensors, said, level, M::prepare)
    }

    /// The same, to serve its experts ([`FromFolder::prepare_serving`]).
    fn serving(
        tensors: &Tensors<T, impl Form<Quant = Q>>,
        said: (ConfigSource<ConfigOf<M>>, &OptionsOf<M>),
        level: Validation,
    ) -> BuildResult<Self> {
        Self::read(tensors, said, level, M::prepare_serving)
    }

    /// Those of `tensors`, of the config `config` selects, chosen and checked before any tensor is opened, prepared by `prepare` as
    /// `options` say.
    fn read(
        tensors: &Tensors<T, impl Form<Quant = Q>>,
        (config, options): (ConfigSource<ConfigOf<M>>, &OptionsOf<M>),
        level: Validation,
        prepare: impl FnOnce(
            Opened<T, Q>,
            (ConfigOf<M>, &Value),
            &OptionsOf<M>,
        ) -> Result<M::Prepared<T>>,
    ) -> BuildResult<Self> {
        let chosen = tensors.chosen::<M>(config, options)?;
        let Chosen {
            running, document, ..
        } = &chosen;
        let opened = Opened::of::<M>(tensors, (running, document), options, true)?;
        let prepared = prepare(opened, (running.clone(), document), options)?;
        Ok(Self {
            source: Source { prepared },
            said: OfFolder {
                chosen,
                options: options.clone(),
            },
            links: NoLinks,
            validation: level,
        })
    }
}

/// The model, as its family tells it, and what it shares beside it, its options among it.
impl<M, Q, T, N> Agreement for RankFiles<M, Q, T, OfFolder<M>, N>
where
    M: family::Told<Q>,
    Q: FromFiles,
    T: TensorSource,
{
    fn told(&self) -> Result<Value> {
        let OfFolder { chosen, options } = &self.said;
        M::told(&self.source.prepared, (chosen, options))
    }

    fn shared(&self) -> Value {
        M::shared(&self.source.prepared)
    }

    fn agrees(&self, theirs: &Value) -> Result<()> {
        M::agrees(&self.source.prepared, &self.said.chosen, theirs)
    }
}

/// The rank that runs the model of the experts `own` over the provider that has come as far as `stage` says; its store and guesser made
/// by `makes`, its engine run as `choices` say, and its tables opened by `tables`; on the backend `made` prepared of `device`. Its text `text`, which `agrees` holds the engine's end ids, read as `ending` says, to.
#[expect(
    clippy::type_complexity,
    reason = "the rank that runs the model, as its parts make it"
)]
fn routing<B, M, Q, T, W, N, P, X, S, G>(
    own: &RankFiles<M, Q, T, W, N>,
    (device, choices, tables): (&DeviceId, &EngineChoices, &DiskTables),
    (backend, devices): (Arc<B>, &mut Devices),
    stage: &mut Stage<P::Started, P::Running>,
    (ending, text, agrees): (Ending<'_>, X, fn(&X, &[u32]) -> BuildResult<()>),
    makes: (S, G),
) -> BuildResult<ReadyRouted<B, M, Q, T, P::Running, X, S, G>>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    T: TensorSource,
    P: ExpertProvider<B, RankFiles<M, Q, T, W, N>>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
{
    let source = &own.source;
    let mut with = Loading { tables, devices };
    // Before a store takes its room, and reads what it loads first.
    M::devices(&source.prepared, &mut with)?;

    let catalog = P::describe(stage.started()?, own)?;
    catalog.whole()?;
    let catalog = Arc::new(catalog);
    let others = P::offers(stage.started()?, own, &catalog)?;
    let opened = source.open::<B, _>(&catalog, makes.0)?;

    // What each target could run, this rank's own part first.
    let here = if P::asks_own(stage.started()?) {
        own.offer::<B, S>((&backend, &catalog), &opened)?
    } else {
        Offer::holding(catalog.keys().filter(|&key| S::has(&opened, key)))
    };
    let offers: Vec<Offer> = iter::once(here).chain(others).collect();
    let owners = P::assign(stage.started()?, &catalog, &offers)?;
    let placement = placement::placed(&catalog, owners, offers.len())?;
    P::can_run(stage.started()?, &offers, &placement, |key| own.runs(key))?;

    // Before any store takes its room.
    let owned: Vec<ExpertKey> = placement.keys_of(0).collect();
    let size = S::size(&opened, &owned)?;
    let mut rooms = vec![Room::of_store(device, size, S::records(&opened))];
    rooms.extend(P::rooms(stage.started()?, own, &catalog, &placement)?);
    provider::fit(&rooms, P::keeps(stage.started()?))?;

    let runs = (&placement, 0);
    let made = source.store::<B, S>((&backend, &catalog), opened, runs)?;
    let guesses = source.guesser::<B, _, _>(&made, makes.1, runs)?;
    let provider = stage.run(|started| P::run(started, own, &backend, &catalog, &placement))?;
    let host = Host {
        backend,
        catalog,
        made,
    };
    let routing = engine::<B, M, _, T, P::Running, S, G>(
        &host,
        &source.prepared,
        (ending, |ends: &[u32]| agrees(&text, ends)),
        (placement, provider, guesses.clone()),
        (choices, &mut with),
    )?;
    Ok(ReadyRouted {
        routing,
        guesses,
        tables: tables.tables().clone(),
        text,
        host,
        devices: mem::take(devices),
    })
}

/// The model and the engine of the rank that runs it, its end tokens read as `ending` says, over `provider`, by `placement`,
/// guessing with `guesses`, once `agrees` passes the engine's end ids, its tables and devices opened by `with`.
#[expect(
    clippy::type_complexity,
    reason = "the routing rank, as its parts make it"
)]
fn engine<B, M, Q, T, R, S, G>(
    host: &Host<B, M::Experts, S::Store>,
    prepared: &M::Prepared<T>,
    (ending, agrees): (Ending<'_>, impl FnOnce(&[u32]) -> BuildResult<()>),
    (placement, provider, guesses): (Placement, Arc<R>, GuesserOf<B, M, Q, T, S, G>),
    (choices, with): (&EngineChoices, &mut Loading<'_>),
) -> BuildResult<RoutingRank<B, M, Q, T, R, S, G>>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    T: TensorSource,
    R: Provides<B>,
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
    } = M::load(Arc::clone(&host.backend), prepared, parts, with)?;
    let engine_settings =
        parts::engine_settings(choices, ending, model.ends()).map_err(ModelError::from)?;
    agrees(engine_settings.ends_for(model.ends()))?;
    let queue = host.backend.new_queue()?;
    let slot = choices.choices_on_device.then_some(OnDevice);
    let parts = (placement, provider, Arc::clone(store), guesses);
    let routing = routing_on(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        parts,
        engine_settings,
        slot,
    )?;
    Ok(routing)
}

impl<M: Model, T, V, E> Builder<OfFamily<M>, T, V, NoText, E> {
    /// Text in and out through the model's chat format, read from its folder.
    pub fn with_text(self) -> Builder<OfFamily<M>, T, V, FromText, E>
    where
        M: HasText,
    {
        self.text(FromText(None))
    }

    /// Text in and out through the model's chat format, read from `dir`.
    pub fn with_text_from(self, dir: impl Into<PathBuf>) -> Builder<OfFamily<M>, T, V, FromText, E>
    where
        M: HasText,
    {
        self.text(FromText(Some(dir.into())))
    }

    /// Raw text in and out through the model's tokenizer alone, read from its folder with the generation settings that choose.
    pub fn with_tokenizer(self) -> Builder<OfFamily<M>, T, V, FromTokenizer, E>
    where
        M: HasTokenizer,
    {
        self.text(FromTokenizer(None))
    }

    /// Raw text in and out through the model's tokenizer alone, read from `dir` with the generation settings that choose.
    pub fn with_tokenizer_from(
        self,
        dir: impl Into<PathBuf>,
    ) -> Builder<OfFamily<M>, T, V, FromTokenizer, E>
    where
        M: HasTokenizer,
    {
        self.text(FromTokenizer(Some(dir.into())))
    }

    fn text<Y>(self, text: Y) -> Builder<OfFamily<M>, T, V, Y, E> {
        Builder {
            model: self.model,
            tensors: self.tensors,
            device: self.device,
            text,
            experts: self.experts,
            engine: self.engine,
        }
    }
}

impl<B, A, Fmt> ReadyOn<B, A, Chat<Fmt>>
where
    B: Backend,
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
    B: Backend,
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

impl<B, M, Q, T, R, Fmt, S, G> ReadyRouted<B, M, Q, T, R, Chat<Fmt>, S, G>
where
    B: Backend,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    Fmt: Format,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    RoutedEngine<B, M, Q, T, R, S, G>: TokenEngine,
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

impl<B, M, Q, T, R, S, G> ReadyRouted<B, M, Q, T, R, Raw, S, G>
where
    B: Backend,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    RoutedEngine<B, M, Q, T, R, S, G>: TokenEngine,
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
    /// Abort and stop waiting peers without consuming the engine. Local ranks have none.
    fn release_peers(&mut self, _cause: &Error) {}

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

    /// What it has done so far, for a report: its store's reads and room, its exchanges' marks, last answers and landings, how often each
    /// expert was picked, its tables' reads, its guesses.
    fn report(&mut self) -> Result<Value>;

    /// What its provider reports of its exchanges so far, as it does once it has [ended](Self::finish).
    fn exchanges(&self) -> Value {
        Value::Null
    }

    /// Ends it after a run that came to `outcome`, as its `finish` does; with what its provider reports of its exchanges once it has
    /// ended.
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
    B: Backend,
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

impl<B, M, Q, T, R, X, S, G> Ready for ReadyRouted<B, M, Q, T, R, X, S, G>
where
    B: RoutedBackend<M::Experts>,
    M: LoadRouted<B, Q>,
    Q: FromFiles,
    R: Reports<B>,
    S: MakeStore<B, M::Experts, T>,
    G: MakeGuesser<B, S::Store, M, Q>,
    <RoutedModel<B, M, Q, T, S> as Architecture<B>>::State: SequenceState,
    <<RoutedModel<B, M, Q, T, S> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
    Slot: ChoosingOn<B>,
    RoutedEngine<B, M, Q, T, R, S, G>: Timing,
{
    type Engine = RoutedEngine<B, M, Q, T, R, S, G>;
    type Text = X;

    fn engine(&mut self) -> &mut RoutedEngine<B, M, Q, T, R, S, G> {
        self.routing.engine()
    }

    fn text(&self) -> &X {
        &self.text
    }

    fn parts(&mut self) -> (&mut RoutedEngine<B, M, Q, T, R, S, G>, &X) {
        (self.routing.engine(), &self.text)
    }

    fn report(&mut self) -> Result<Value> {
        let marks = self.marks();
        let LastAnswers { kept, dropped } = marks.answers();
        let answers: Vec<_> = (kept.iter())
            .map(|a| {
                (
                    a.step, a.layer, a.peer, a.rows, a.request, a.reply, a.landed, a.nanos, a.at,
                )
            })
            .collect();
        let began = (marks.began().duration_since(UNIX_EPOCH)).map_or(0.0, |d| d.as_secs_f64());
        Ok(json!({
            "read_bytes": self.read(), "reads": self.reads(), "room": self.room(), "stays": self.stays(),
            "marks_count_us": marks.means(), "layers_asked_ready_late": marks.layers(),
            "answers_step_layer_peer_rows_request_reply_landed_ns_at": answers, "answers_dropped": dropped,
            "marks_began_unix_s": began, "picks_layer_expert_count": marks.picks(),
            "landings_per_decode_and_check": self.landings()?, "tables": table_report(self.table_reads()),
            "guessed_new": self.guessed(), "accuracy": self.accuracy(),
        }))
    }

    fn release_peers(&mut self, cause: &Error) {
        self.routing.release_peers(cause);
    }

    fn exchanges(&self) -> Value {
        R::report(&self.counts()).into()
    }

    fn finish<O>(self, outcome: Result<O>) -> Result<(O, Value)> {
        let counts = self.counts();
        let outcome = Self::finish(self, outcome)?;
        // Once the provider has ended, so that parts not taken back are counted.
        Ok((outcome, json!({"exchanges": R::report(&counts)})))
    }

    fn recording(&self) -> Option<Arc<Recording>> {
        Self::recording(self)
    }
}

#[cfg(all(test, feature = "backend-cpu"))]
mod tests {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use rheon_backend_cpu::Backend;
    use rheon_core::{Dense, Set, TensorFile};
    use rheon_layers::moe::{ByParts, Swiglu};

    use super::*;
    use crate::testing::device_of;
    use provider::Targets;

    /// What has ended, in order.
    #[derive(Clone, Default)]
    struct Ended(Arc<Mutex<Vec<&'static str>>>);

    impl Ended {
        fn tell(&self, what: &'static str) {
            self.all().push(what);
        }

        fn all(&self) -> MutexGuard<'_, Vec<&'static str>> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    /// Kept by a device.
    struct Kept(Ended);

    impl Hold for Kept {
        fn finish(self) -> Result<()> {
            self.0.tell("device");
            Ok(())
        }
    }

    /// Files that nothing reads.
    struct NoFiles(TensorFile);

    impl OwnExperts for NoFiles {
        type Experts = Set<Swiglu, Dense, ByParts>;

        fn catalog(&self) -> Result<ExpertCatalog<Self::Experts>> {
            Err(Error::Abandoned)
        }

        fn tensors(&self) -> &impl TensorSource {
            &self.0
        }
    }

    /// Provides nothing, and tells when it is given up.
    struct Telling(Ended);

    impl ExpertProvider<Backend, NoFiles> for Telling {
        type Started = Ended;
        type Running = ();

        fn targets(&self, _: &DeviceId, _: usize) -> Targets {
            Targets::default()
        }

        fn start(self, _: &mut Start<'_, Backend>) -> BuildResult<Ended> {
            Ok(self.0)
        }

        fn offers(
            _: &mut Ended,
            _: &NoFiles,
            _: &Arc<ExpertCatalog<<NoFiles as OwnExperts>::Experts>>,
        ) -> BuildResult<Vec<Offer>> {
            Ok(Vec::new())
        }

        fn assign(
            _: &mut Ended,
            _: &ExpertCatalog<<NoFiles as OwnExperts>::Experts>,
            _: &[Offer],
        ) -> Result<placement::Owners> {
            Err(Error::Abandoned)
        }

        fn run(
            _: Ended,
            _: &NoFiles,
            _: &Arc<Backend>,
            _: &Arc<ExpertCatalog<<NoFiles as OwnExperts>::Experts>>,
            _: &Placement,
        ) -> BuildResult<()> {
            Ok(())
        }

        fn give_up(started: Ended, _: &str) {
            started.tell("provider");
        }
    }

    fn id() -> DeviceId {
        device_of(Backend::new()).reference().id().clone()
    }

    /// The backend of a device, and what has it open and tells `ended` when it ends.
    fn on_device(ended: &Ended) -> (Arc<Backend>, Devices) {
        let mut devices = Devices::new();
        let device = device_of(Backend::new());
        drop(devices.keeping(&device.reference(), Kept(ended.clone())));
        (Arc::new(Backend::new()), devices)
    }

    /// A build that fails lets its provider go before what its devices keep ends, as the provider may still work there.
    #[test]
    fn devices_end_after_the_provider_of_a_build_that_fails() {
        let ended = Ended::default();
        let provider = Telling(ended.clone());
        let built = with_provider(
            (&id(), 1),
            on_device(&ended),
            provider,
            |_, _| -> BuildResult<()> { Err(Error::Abandoned.into()) },
        );
        assert!(built.is_err());
        assert_eq!(*ended.all(), ["provider", "device"]);
    }

    /// One that succeeds has them, and nothing has ended.
    #[test]
    fn an_engine_that_is_built_takes_its_devices() {
        let ended = Ended::default();
        let provider = Telling(ended.clone());
        let taken = with_provider(
            (&id(), 1),
            on_device(&ended),
            provider,
            |(_, devices), _| Ok(mem::take(devices)),
        );
        let taken = taken.unwrap();
        assert!(ended.all().is_empty());
        taken.after(Ok(())).unwrap();
        assert_eq!(*ended.all(), ["device"]);
    }
}
