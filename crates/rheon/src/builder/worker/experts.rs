//! A model's experts, served from a device.

use std::{cell::RefCell, sync::Arc};

use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Listed, Result};
use rheon_decoder::spec::{Choices, Spec};
use rheon_devices::Purpose;
use rheon_experts_ssd::Reads as SourceReads;
use rheon_layers::moe::RunsExperts;
use rheon_parallel_expert::{
    self as parallel, Acknowledged, Answers, ExpertTensors, FromCatalog, Has, Marks, Quantized,
    Told,
};
use serde_json::{Value, json};

use super::{Service, ServiceDevice};
use crate::{
    builder::{
        BuildResult, ConfigSource, ExpertBackend, HasExperts, NoGuesses, OfFolder, RankFiles,
        ServingLink, StoreError,
        choices::Validation,
        composed::SpecFiles,
        error,
        family::{self, ConfigOf, Form, Model, OptionsOf, Tensors},
        guesser::MakeGuesser,
        provider::{self, OwnExperts, Room, SharedExperts, StoredExperts},
        remote::EXPERTS,
        store::{BySource, Made, MakeStore, NoStore},
    },
    ranks,
};

/// A model's experts, for a [`Worker`](super::Worker) to serve: `O` is what opens the model's files. Which of them it runs it is told by the
/// host that runs the model. They come from the store that `S` makes, which it has to be [told](Self::cached_in), guessed by what `G` makes.
///
/// Without a store they aren't a service:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, builder::{ServedExperts, Worker}, cluster::{Device, InMemory}, cpu::Cpu, family::Tensors};
/// # use rheon::{safetensors::Checkpoint, testing::MadeUpRouted, transport::inproc::Server};
/// # fn storeless(cores: &Device<Cpu, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>, link: Server) {
/// let experts = ServedExperts::of_model::<MadeUpRouted>(tensors.stored_as::<Dense>());
/// let served = Worker::on(&cores.host()).serving(cores, experts).run_over(link);
/// # }
/// ```
pub struct ServedExperts<O, S = NoStore, G = NoGuesses> {
    model: O,
    store: S,
    guesser: G,
    /// How its files are held to the other host's.
    validation: Validation,
}

/// The files of a family's model `M`, which its folder's `config.json` describes unless told otherwise, run with its family's options.
pub struct ModelFiles<M: Model, T, F> {
    config: ConfigSource<ConfigOf<M>>,
    options: OptionsOf<M>,
    tensors: Tensors<T, F>,
}

impl<T, F> ServedExperts<Tensors<T, F>> {
    /// Of the family's model `M`, among `tensors`, which say the format they are stored in ([`Tensors::stored_as`]).
    pub fn of_model<M: Model>(tensors: Tensors<T, F>) -> ServedExperts<ModelFiles<M, T, F>>
    where
        M::Kind: HasExperts,
    {
        ServedExperts {
            model: ModelFiles {
                config: ConfigSource::Read,
                options: OptionsOf::<M>::default(),
                tensors,
            },
            store: NoStore,
            guesser: NoGuesses,
            validation: Validation::Strict,
        }
    }
}

impl<C: Choices, T, F, D> ServedExperts<SpecFiles<C, T, F, D>> {
    /// Of the model that `spec` describes, among `tensors`. A store reads those with [`Given`](crate::builder::store::Given), and the files of
    /// their folder, if they have one, otherwise.
    pub const fn of_spec(spec: Spec<C>, tensors: Tensors<T, F, D>) -> Self {
        Self {
            model: SpecFiles::new(spec, tensors),
            store: NoStore,
            guesser: NoGuesses,
            validation: Validation::Strict,
        }
    }
}

impl<M: Model, T, F, S, G> ServedExperts<ModelFiles<M, T, F>, S, G> {
    /// Of the model of `config`, which its folder's `config.json`, if it has one, must read as: else it fails, and `override_config` takes
    /// it.
    #[must_use]
    pub fn with_config(mut self, config: ConfigOf<M>) -> Self {
        self.model.config = ConfigSource::Given(config);
        self
    }

    /// Of the model of `config`, whatever its folder's `config.json` says, which still says how its weights are quantized.
    #[must_use]
    pub fn override_config(mut self, config: ConfigOf<M>) -> Self {
        self.model.config = ConfigSource::Overridden(config);
        self
    }

    /// Of the model with the options of its family that `choose` gives, of those chosen so far, at first the family's defaults.
    #[must_use]
    pub fn with_options(mut self, choose: impl FnOnce(OptionsOf<M>) -> OptionsOf<M>) -> Self {
        self.model.options = choose(self.model.options);
        self
    }
}

impl<O, S, G> ServedExperts<O, S, G> {
    /// Holds them in the store that `store` makes ([`MakeStore`]).
    pub fn cached_in<N>(self, store: N) -> ServedExperts<O, N, G> {
        ServedExperts {
            model: self.model,
            store,
            guesser: self.guesser,
            validation: self.validation,
        }
    }

    /// Guesses which of them later layers will ask for with what `guesser` makes ([`MakeGuesser`]).
    pub fn guessed_by<N>(self, guesser: N) -> ServedExperts<O, S, N> {
        ServedExperts {
            model: self.model,
            store: self.store,
            guesser,
            validation: self.validation,
        }
    }

    /// Compares nothing of the model with the host that runs it: whoever runs them answers for it. That host has to be told so too
    /// ([`Builder::without_model_agreement`](crate::builder::Builder::without_model_agreement)).
    #[must_use]
    pub const fn without_model_agreement(mut self) -> Self {
        self.validation = Validation::Trust;
        self
    }

    /// Agrees on the model with the host that runs it, as unless told otherwise.
    #[must_use]
    pub const fn with_model_agreement(mut self) -> Self {
        self.validation = Validation::Strict;
        self
    }
}

/// A model whose experts can be served: what opens its files.
#[diagnostic::on_unimplemented(
    message = "the experts of `{Self}` can't be served",
    note = "a family's model has routed experts and tells ranks apart (`rheon::family::Told`); a model composed in code is of choices that are each compared (`ComparedChoices`)"
)]
pub trait ServedModel {
    /// Its files, opened.
    type Files: StoredExperts + SharedExperts;

    /// Opens its files, which are held to those of the host that runs the model as `level` says.
    fn open(self, level: Validation) -> BuildResult<Self::Files>;
}

impl<M, T, F> ServedModel for ModelFiles<M, T, F>
where
    M: family::Told<F::Quant>,
    T: Listed,
    F: Form,
{
    type Files = RankFiles<M, F::Quant, T, OfFolder<M>>;

    fn open(self, level: Validation) -> BuildResult<Self::Files> {
        self.tensors.read_by::<M>()?;
        RankFiles::serving(&self.tensors, (self.config, &self.options), level)
    }
}

/// Experts that are ready to be served: their files `E`, and what makes the store and the guesser, `S` and `G`, each time that they are.
pub struct ReadyExperts<E: OwnExperts, S, G> {
    files: E,
    catalog: Arc<ExpertCatalog<E::Experts>>,
    /// What the files describe, as hosts compare it.
    quantized: Quantized,
    store: S,
    guesser: G,
}

/// Experts that are served, on a backend whose queues are `Q`: what `S` opened to read them from, `O`, and once the host is told which it runs, its
/// store `S`.
pub struct ServingExperts<O, S, U, Q> {
    /// What the store reads from holds of them.
    has: Has,
    /// Until the store is made.
    opened: RefCell<Option<O>>,
    queue: Q,
    marks: Marks,
    /// Once it is told which experts it runs.
    made: Option<Made<S>>,
    answered: Option<Answered<U>>,
}

/// How serving went.
struct Answered<U> {
    requests: usize,
    /// They hold what they guessed until they go.
    guesses: Option<Arc<U>>,
    in_place: u64,
    link: Value,
}

/// What a worker did that served experts.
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
    /// Whether the store held the experts for good.
    pub stays: bool,
    /// Bytes read from each source, in the order that the reader was told them.
    pub read: Vec<u64>,
    /// The store's reads from each source, by how, in the same order.
    pub reads: Vec<SourceReads>,
    /// Requests read where they landed.
    pub in_place: u64,
    /// The store's room: its slots, and bytes of each.
    pub room: [usize; 2],
    /// What its link reported of itself.
    pub link: Value,
}

impl Served {
    /// It, for a report.
    pub fn report(&self) -> Value {
        json!({
            "served": self.answered, "marks_count_us": self.marks, "layers_asked_ready_late": self.layers,
            "guessed_new": self.guessed, "read_bytes": self.read, "reads": self.reads, "requests_in_place": self.in_place,
            "room": self.room, "stays": self.stays, "link": self.link,
        })
    }
}

/// A step taken before the one that it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
enum OrderError {
    /// The store was made already.
    #[error("the experts to serve were told twice")]
    Told,
}

impl<B, O, S, G, E> Service<B> for ServedExperts<O, S, G>
where
    B: ExpertBackend<E::Experts>,
    O: ServedModel<Files = E>,
    E: StoredExperts + SharedExperts,
    S: MakeStore<B, E::Experts, E::Tensors> + Clone,
    G: MakeGuesser<B, S::Store, E::Model, E::Format> + Clone,
    <E::Experts as Experts>::By: RunsExperts<B, E::Experts>,
{
    const NAME: &'static str = EXPERTS;
    const PURPOSE: Purpose = Purpose::Experts;

    type Ready = ReadyExperts<E, S, G>;
    type Serving = ServingExperts<S::Opened, S::Store, G::Guesses, B::Queue>;
    type Did = Served;

    /// Opens the model's files, and what its store will read from, to see that it can.
    fn prepare(self) -> BuildResult<Self::Ready> {
        let files = self.model.open(self.validation)?;
        let catalog = Arc::new(files.catalog()?);
        drop(files.open::<B, S>(&catalog, self.store.clone())?);
        Ok(ReadyExperts {
            quantized: parallel::quantized(&catalog)?,
            files,
            catalog,
            store: self.store,
            guesser: self.guesser,
        })
    }

    fn begin(ready: &Self::Ready, on: &ServiceDevice<'_, B>) -> BuildResult<Self::Serving> {
        let (files, catalog) = (&ready.files, &ready.catalog);
        let opened = files.open::<B, S>(catalog, ready.store.clone())?;
        Ok(ServingExperts {
            has: Has::of(catalog, |key| S::has(&opened, key))?,
            opened: RefCell::new(Some(opened)),
            queue: on.backend.new_queue()?,
            marks: Marks::default(),
            made: None,
            answered: None,
        })
    }

    /// Answers the host that runs the model, makes the store of the experts that it is told to run, and runs them.
    fn serve<L: ServingLink<B>>(
        ready: &Self::Ready,
        serving: &mut Self::Serving,
        on: &ServiceDevice<'_, B>,
        link: &L,
    ) -> BuildResult<()> {
        let ReadyExperts {
            files,
            catalog,
            quantized,
            guesser,
            ..
        } = ready;
        let ServingExperts {
            has,
            opened,
            queue,
            marks,
            made: kept,
            answered,
        } = serving;
        let opened = &*opened;

        let offer = || {
            let opened = opened.borrow();
            let opened = opened.as_ref();
            let opened = opened.ok_or_else(|| Error::contract(OrderError::Told))?;
            let offer = files.offer::<B, S>((on.backend, catalog), opened);
            Ok(has
                .clone()
                .offering(&offer.map_err(error::serving_failure)?))
        };
        let answers = Offering {
            answers: FromCatalog {
                catalog: &**catalog,
                has,
                agree: |theirs: &[u8]| files.check(theirs, quantized),
                ready: |_: &Told| Ok(()),
            },
            offer,
        };

        // Its store and its guesser, once it hears which experts it runs.
        let make = |told: &Told| {
            let taken = opened.borrow_mut().take();
            let opened = taken.ok_or_else(|| Error::contract(OrderError::Told))?;
            let runs = (&told.placement, told.rank);
            // Before the store takes its room.
            let owned: Vec<ExpertKey> = told.placement.keys_of(told.rank).collect();
            let size = S::size(&opened, &owned)?;
            let room = Room::of_store(on.id, size, S::records(&opened));
            match on.rows {
                Some(rows) => {
                    let most = provider::exchanged(files, catalog, owned, rows)?;
                    let room = Room {
                        rows: most.rows,
                        copies: most.both,
                        ..room
                    };
                    provider::fit(&[room], on.networks)?;
                }
                None => provider::fit_own(&[room])?,
            }

            let made = files
                .store::<B, S>((on.backend, catalog), opened, runs)
                .map_err(error::serving_failure)?;
            // Kept from now on, so that what it records is saved whatever comes next.
            let made = kept.insert(made);
            let guessing = files.guesser(made, guesser.clone(), runs)?;
            Ok((Arc::clone(&made.store), guessing))
        };
        let (requests, guesses) = ranks::serving::<L::Reads, _, _, _, _, _>(
            link,
            (&**on.backend, queue),
            catalog,
            answers,
            make,
            Some(marks),
        )?;
        *answered = Some(Answered {
            requests,
            guesses,
            in_place: link.in_place(),
            link: link.report(),
        });
        Ok(())
    }

    /// Saves what the store recorded, once the guesser has let go of what it guessed.
    fn finish(serving: Self::Serving) -> BuildResult<Served> {
        let ServingExperts {
            marks,
            made,
            answered,
            ..
        } = serving;
        let answered = answered.map(|answered| {
            let guessed = answered.guesses.as_deref().map(G::counts);
            (answered.requests, guessed, answered.in_place, answered.link)
        });
        made.as_ref().map_or(Ok(()), Made::save)?;

        let (answered, guessed, in_place, link) = answered.ok_or(StoreError::Missing)?;
        let Made { store, stays, .. } = made.ok_or(StoreError::Missing)?;
        let BySource { bytes, reads } = S::read(&store);
        Ok(Served {
            answered,
            marks: marks.means(),
            layers: marks.layers(),
            guessed,
            stays,
            read: bytes,
            reads,
            in_place,
            room: S::room(&store),
            link,
        })
    }

    fn report(did: &Served) -> Value {
        did.report()
    }
}

/// `answers`, which also says what `offer` gives of what the host could run.
struct Offering<A, F> {
    answers: A,
    offer: F,
}

impl<A: Answers, F: Fn() -> Result<Has>> Answers for Offering<A, F> {
    fn agree(&self, agreed: &[u8]) -> Result<()> {
        self.answers.agree(agreed)
    }

    fn has(&self) -> Result<Has> {
        self.answers.has()
    }

    fn offer(&self) -> Result<Has> {
        (self.offer)()
    }

    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Vec<ExpertTensors>> {
        self.answers.ask(layer, experts)
    }

    fn ready(&mut self, told: &Told) -> Result<Acknowledged> {
        self.answers.ready(told)
    }
}
