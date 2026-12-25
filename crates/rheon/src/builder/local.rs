//! Experts that another device of the host runs, for the builder's [`provided_by`](super::ExpertChoices::provided_by) and its pools:
//! [`LocalExperts`], or the device itself, with the defaults.
//!
//! The device has a backend, a queue, a store and a guesser of its own, on a thread that answers what the step asks. Rows are copied to it
//! and back through the host's memory, and the model's batch waits for them.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
    time::Instant,
};

use rheon_core::{
    Backend, Error, Expert as _, ExpertCatalog, ExpertKey, Experts, ReadBack, RecordArithmetic,
    Result, WeightArithmetic, error::Cause, prepare::Prepare,
};
use rheon_devices::Opens;
use rheon_layers::moe::RunsExperts;
use rheon_parallel_expert::{
    self as parallel, Acknowledged, Linked, Marks, Never, Offer, Placement, Provides, Share,
    SplitError, StillUsed, Told, packed_len,
};
use rheon_settings::{self as settings, Sections as _, Settings};
use rheon_topology::{Device, DeviceId, DeviceRef, InMemory};
use rheon_transport::{
    TransportError,
    inproc::{self, Requester},
};
use serde_json::{Map, Value, json};

use super::{
    BuildResult, ExpertBackend,
    guesser::{Lookahead, MakeGuesser, NoGuesses},
    placement::{AssignExperts as _, HelperShare, Owners},
    provider::{ExpertProvider, Names, ProviderError, Reports, Room, Start, StoredExperts, called},
    sections::PlacementSettings,
    store::{MakeStore, OnDemand},
};
use crate::ranks::acknowledged;

/// The one target, as the provider numbers it.
const BESIDE: u16 = 1;

/// Experts that a device of the host runs, over the store that `S` makes there and guessed by what `G` makes. Of the device that the model
/// runs on, they are the model's own part, for a [pool](super::ExpertPool) that has it: nothing more is made for them.
pub struct LocalExperts<D, S = OnDemand, G = Lookahead> {
    device: DeviceRef<D>,
    store: S,
    guesser: G,
    /// Whether what makes its store or its guesser was chosen.
    chosen: bool,
}

impl<D: Opens> LocalExperts<D> {
    /// On `device`, over the store and the guesser that a builder takes unless told otherwise.
    pub fn on(device: &Device<D, InMemory>) -> Self {
        Self {
            device: device.reference(),
            store: OnDemand::default(),
            guesser: Lookahead,
            chosen: false,
        }
    }
}

impl<D, S, G> LocalExperts<D, S, G> {
    /// Holds them in the store that `store` makes on the device ([`MakeStore`]).
    pub fn cached_in<N>(self, store: N) -> LocalExperts<D, N, G> {
        LocalExperts {
            device: self.device,
            store,
            guesser: self.guesser,
            chosen: true,
        }
    }

    /// Guesses which of them later layers will ask for with what `guesser` makes ([`MakeGuesser`]).
    pub fn guessed_by<N>(self, guesser: N) -> LocalExperts<D, S, N> {
        LocalExperts {
            device: self.device,
            store: self.store,
            guesser,
            chosen: true,
        }
    }

    /// Guesses none.
    pub fn without_guesses(self) -> LocalExperts<D, S, NoGuesses> {
        self.guessed_by(NoGuesses)
    }
}

/// What [`LocalExperts`] on a device beside the model's read of the settings, the device's own over the host's: its backend's, `B`, its
/// store's, `S`, and its guesser's, `G`; and who runs which expert, if nothing else says it.
pub struct LocalSettings<B, S, G> {
    /// None for the model's device, which the builder reads them for.
    device: Option<(B, S, G)>,
    placement: PlacementSettings,
}

/// [`LocalExperts`], started: `O` is what their store opened.
pub struct LocalStarted<B, S, G, O> {
    /// None for the model's device.
    beside: Option<Beside<B, S, G, O>>,
}

/// A device beside the model's.
struct Beside<B, S, G, O> {
    device: DeviceId,
    backend: Arc<B>,
    /// Whether a pool started it, whose rule goes by all that it could run.
    pooled: bool,
    /// Until it has opened what it reads.
    store: Option<S>,
    guesser: G,
    opened: Option<O>,
}

impl<B, S, G, O> Beside<B, S, G, O> {
    /// What its store opened.
    fn opened(&self) -> Result<&O> {
        let opened = self.opened.as_ref();
        opened.ok_or_else(|| Error::contract(LocalError::Unopened))
    }
}

/// A provider's steps, taken in another order than the builder's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LocalError {
    /// The targets weren't asked for first.
    #[error("a device's experts are placed before it said which it has")]
    Unopened,
    /// The targets were asked for again.
    #[error("a device's experts are opened twice")]
    Reopened,
}

impl<B, E, D, S, G> ExpertProvider<B, E> for LocalExperts<D, S, G>
where
    B: Backend + ReadBack,
    E: StoredExperts,
    D: Opens<Backend: ExpertBackend<E::Experts>>,
    S: MakeStore<D::Backend, E::Experts, E::Tensors>,
    G: MakeGuesser<D::Backend, S::Store, E::Model, E::Format>,
    <E::Experts as Experts>::By: RunsExperts<D::Backend, E::Experts>,
{
    type Settings = LocalSettings<<D::Backend as Prepare>::Settings, S::Settings, G::Settings>;
    type Started = LocalStarted<D::Backend, S, G, S::Opened>;
    type Running = LocalRunning<B>;

    fn names(&self, device: &DeviceId, _: usize) -> Names {
        let own = self.device.id();
        let beside = (own != device).then(|| called(own));
        Names {
            own: beside.is_none(),
            others: beside.into_iter().collect(),
        }
    }

    fn settings(
        &self,
        settings: &mut Settings,
        device: &DeviceId,
    ) -> settings::Result<Self::Settings> {
        let own = self.device.id();
        let read = |settings: &mut Settings| {
            Ok((
                <D::Backend as Prepare>::settings(settings, true)?,
                S::Settings::read(settings)?,
                G::Settings::read(settings)?,
            ))
        };
        let beside = own != device;
        let device = beside.then(|| settings.over("devices", &own.name(), read));
        Ok(LocalSettings {
            device: device.transpose()?,
            placement: PlacementSettings::read(settings)?,
        })
    }

    fn start(self, on: &mut Start<'_, B>, settings: &Self::Settings) -> BuildResult<Self::Started> {
        let id = self.device.id();
        let own = on.take(id).map_err(Error::request)?;
        let beside = match &settings.device {
            Some((backend, ..)) if !own => {
                let backend = on.devices.open(&self.device, backend)?;
                // Its thread, or a read that its store issued, may still be there when the engine has gone.
                on.devices.outlast(id);
                Some(Beside {
                    device: id.clone(),
                    backend,
                    pooled: on.is_pooled(),
                    store: Some(self.store),
                    guesser: self.guesser,
                    opened: None,
                })
            }
            _ if self.chosen => {
                return Err(Error::request(ProviderError::Chosen(called(id))).into());
            }
            _ => None,
        };
        Ok(LocalStarted { beside })
    }

    /// Opens what it reads the experts of `catalog` from.
    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        settings: &Self::Settings,
    ) -> BuildResult<Vec<Offer>> {
        let (Some(beside), Some((_, stored, _))) = (&mut started.beside, &settings.device) else {
            return Ok(Vec::new());
        };
        let store = beside.store.take();
        let store = store.ok_or_else(|| Error::contract(LocalError::Reopened))?;
        let opened = own.open::<D::Backend, S>(catalog, store, stored)?;
        let offer = if beside.pooled {
            own.offer::<D::Backend, S>((&beside.backend, catalog), &opened, stored)?
        } else {
            Offer::holding(catalog.keys().filter(|&key| S::has(&opened, key)))
        };
        beside.opened = Some(opened);
        Ok(vec![offer])
    }

    /// As [`HelperShare`] does, which a pool's rule takes the place of.
    fn assign(
        _: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
        settings: &Self::Settings,
    ) -> Result<Owners> {
        HelperShare.assign(catalog, offers, &settings.placement)
    }

    /// Its store, and the rows of the step that asks the most of it, of the experts that the model runs: every pick of every row one of
    /// its experts, and a choice said for each product's weights. A request and its reply are each in the host's memory twice for a
    /// moment, as they are written and sent.
    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
        (settings, rows): (&Self::Settings, usize),
    ) -> Result<Vec<Room>> {
        let (Some(beside), Some((_, stored, _))) = (&started.beside, &settings.device) else {
            return Ok(Vec::new());
        };
        let owned: Vec<ExpertKey> = placement.keys_of(BESIDE).collect();
        let size = S::size(beside.opened()?, &owned, stored)?;
        let mut room = Room::of_store(&beside.device, size, S::records(stored));
        let runs: Vec<ExpertKey> = owned.into_iter().filter(|&key| own.runs(key)).collect();
        for asked in runs.chunk_by(|a, b| a.layer == b.layer) {
            let params = catalog.layer(asked[0].layer)?.params();
            let activations = <E::Experts as Experts>::Kind::activations(params);
            let products = <E::Experts as Experts>::Kind::shapes(params).len();
            let arithmetic = RecordArithmetic::from(vec![WeightArithmetic::Rounded; products]);

            // A row may pick an expert twice.
            let picks = rows.saturating_mul(own.top());
            let there = activations.rows(rows).try_byte_len()?;
            let back = activations.rows(picks).try_byte_len()?;
            let request = packed_len(&arithmetic, picks, there).unwrap_or(usize::MAX);
            room.rows = room.rows.max(there.saturating_add(back));
            room.copies = (room.copies).max(request.saturating_add(back).saturating_mul(2));
            room.results = room.results.max(back);
        }
        Ok(vec![room])
    }

    /// Makes its store, which loads what it loads first, and its guesser, and has a thread serve them.
    fn run(
        started: Self::Started,
        own: &E,
        _: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
        settings: &Self::Settings,
    ) -> BuildResult<LocalRunning<B>> {
        let (Some(beside), Some((_, stored, guessing))) = (started.beside, &settings.device) else {
            return Ok(LocalRunning::Own);
        };
        let Beside {
            device,
            backend,
            guesser,
            opened,
            ..
        } = beside;
        let opened = opened.ok_or_else(|| Error::contract(LocalError::Unopened))?;
        let runs = (placement, BESIDE);
        let made = own.store::<D::Backend, S>((&backend, catalog), opened, runs, stored)?;
        let guesses = own.guesser::<D::Backend, _, G>(&made, guesser, runs, guessing)?;
        let told = Told {
            rank: BESIDE,
            placement: placement.clone(),
        };
        let acknowledged = acknowledged(&guesses, catalog, &told)?;

        let queue = backend.new_queue()?;
        let (requester, server) = inproc::link();
        let (ended, waits) = mpsc::channel();
        let (catalog, did) = (Arc::clone(catalog), Did::default());
        let tells = did.clone();
        thread::spawn(move || {
            let marks = Marks::default();
            let parts = (Some(&marks), &guesses);
            let on = (&*backend, &queue);
            let answered = parallel::serve_with(&server, on, &catalog, &*made.store, parts);
            let read = S::read(&made.store);
            tells.tell(json!({
                "answered": answered.as_ref().ok(), "marks_count_us": marks.means(),
                "layers_asked_ready_late": marks.layers(), "room": S::room(&made.store),
                "read_bytes": read.bytes, "reads": read.reads,
                "guessed_new": guesses.as_deref().map(G::counts),
            }));

            // The guesser holds what it guessed until it goes.
            drop(guesses);
            let saved = made.save().map_err(Error::backend);
            drop((queue, made, backend));
            // Nobody hears of it if the engine is gone.
            drop(ended.send(answered.and(saved)));
        });
        Ok(LocalRunning::Beside(Served {
            asked: Linked::new(BTreeMap::from([(BESIDE, requester)])),
            acknowledged,
            ended: Mutex::new(waits),
            did: (called(&device), did),
        }))
    }

    fn give_up(_: Self::Started, _: &str) {}
}

/// With the defaults of [`LocalExperts`].
impl<B, E, D> ExpertProvider<B, E> for &Device<D, InMemory>
where
    B: Backend + ReadBack,
    E: StoredExperts,
    D: Opens,
    LocalExperts<D>: ExpertProvider<B, E>,
{
    type Settings = <LocalExperts<D> as ExpertProvider<B, E>>::Settings;
    type Started = <LocalExperts<D> as ExpertProvider<B, E>>::Started;
    type Running = <LocalExperts<D> as ExpertProvider<B, E>>::Running;

    fn names(&self, device: &DeviceId, first: usize) -> Names {
        LocalExperts::on(self).names(device, first)
    }

    fn settings(
        &self,
        settings: &mut Settings,
        device: &DeviceId,
    ) -> settings::Result<Self::Settings> {
        LocalExperts::on(self).settings(settings, device)
    }

    fn start(self, on: &mut Start<'_, B>, settings: &Self::Settings) -> BuildResult<Self::Started> {
        LocalExperts::on(self).start(on, settings)
    }

    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        settings: &Self::Settings,
    ) -> BuildResult<Vec<Offer>> {
        LocalExperts::<D>::offers(started, own, catalog, settings)
    }

    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
        settings: &Self::Settings,
    ) -> Result<Owners> {
        <LocalExperts<D> as ExpertProvider<B, E>>::assign(started, catalog, offers, settings)
    }

    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
        settings: (&Self::Settings, usize),
    ) -> Result<Vec<Room>> {
        LocalExperts::<D>::rooms(started, own, catalog, placement, settings)
    }

    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
        settings: &Self::Settings,
    ) -> BuildResult<Self::Running> {
        LocalExperts::<D>::run(started, own, backend, catalog, placement, settings)
    }

    fn give_up(started: Self::Started, why: &str) {
        <LocalExperts<D> as ExpertProvider<B, E>>::give_up(started, why);
    }
}

/// [`LocalExperts`], at work for a model on backend `B`.
pub enum LocalRunning<B: Backend> {
    /// On the model's device, which runs them itself.
    Own,
    /// On another, whose thread serves them.
    Beside(Served<B>),
}

/// A device whose thread serves experts.
pub struct Served<B: Backend> {
    asked: Linked<B, Requester>,
    acknowledged: Acknowledged,
    /// How the thread ended.
    ended: Mutex<mpsc::Receiver<Result<()>>>,
    did: (String, Did),
}

/// What a device's thread says that it did, once it has ended.
#[derive(Clone, Default)]
pub struct Did(Arc<Mutex<Value>>);

impl Did {
    fn tell(&self, did: Value) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = did;
    }

    fn told(&self) -> Value {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl<B: Backend + ReadBack> Provides<B> for LocalRunning<B> {
    type Underway<'a> = <Linked<B, Requester> as Provides<B>>::Underway<'a>;
    type Landed = Never;

    /// It was told when it was made.
    fn placed(&self, _: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        Ok(match self {
            Self::Own => BTreeMap::new(),
            Self::Beside(served) => BTreeMap::from([(BESIDE, served.acknowledged.clone())]),
        })
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        match self {
            Self::Own => Err(Error::contract(SplitError::Target {
                target: share.target,
            })),
            Self::Beside(served) => served.asked.send(share, rows),
        }
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        match self {
            Self::Own => Ok(()),
            Self::Beside(served) => served.asked.stop(until),
        }
    }

    fn abort(&self, why: &str) {
        if let Self::Beside(served) = self {
            served.asked.abort(why);
        }
    }

    /// Ends what asks the thread, then waits for the thread, both by `until`; the first failure.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        let Self::Beside(served) = self else {
            return Ok(());
        };
        let closed = served.asked.finish(until);
        let ended = (served.ended.into_inner()).unwrap_or_else(PoisonError::into_inner);
        let ended = match until {
            Some(until) => ended.recv_timeout(until.saturating_duration_since(Instant::now())),
            None => ended.recv().map_err(Into::into),
        };
        closed.and(ended.unwrap_or_else(|error| {
            Err(match error {
                mpsc::RecvTimeoutError::Timeout => {
                    Error::Transport(TransportError::DeadlineLost(Cause::new(StillUsed)))
                }
                mpsc::RecvTimeoutError::Disconnected => Error::WorkerLost,
            })
        }))
    }
}

/// What the device did, by its name.
impl<B: Backend + ReadBack> Reports<B> for LocalRunning<B> {
    type Counts = Option<(String, Did)>;

    fn counts(&self) -> Self::Counts {
        match self {
            Self::Own => None,
            Self::Beside(served) => Some(served.did.clone()),
        }
    }

    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let told = counts.iter().map(|(name, did)| (name.clone(), did.told()));
        told.collect()
    }
}
