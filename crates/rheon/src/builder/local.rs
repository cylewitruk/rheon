//! Experts that another device of the host runs, for the builder's [`provided_by`](super::ExpertChoices::provided_by) and its pools:
//! [`LocalExperts`].
//!
//! The device has a backend, a queue, a store and a guesser of its own, on a thread that answers what the step asks. Rows are copied to it
//! and back through the host's memory, and the model's batch waits for them.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
    time::Instant,
};

use rheon_cluster::{Device, DeviceId, DeviceRef, InMemory};
use rheon_core::{
    Backend, Error, ExpertCatalog, ExpertKey, Experts, ReadBack, Result, error::Cause,
};
use rheon_devices::{Opens, Purpose};
use rheon_layers::moe::RunsExperts;
use rheon_parallel_expert::{
    self as parallel, Acknowledged, Linked, Marks, Never, Offer, Placement, Provides, Share,
    StillUsed, Told,
};
use rheon_transport::{
    TransportError,
    inproc::{self, Requester},
};
use serde_json::{Map, Value, json};

use super::{
    BuildResult, ExpertBackend,
    guesser::{MakeGuesser, NoGuesses},
    placement::{HelperShare, Owners, Who},
    provider::{self, ExpertProvider, ProviderError, Reports, Room, Start, StoredExperts, Targets},
    store::{MakeStore, NoStore},
};
use crate::ranks::acknowledged;

/// The one target, as the provider numbers it.
const BESIDE: u16 = 1;

/// Experts that a device of the host runs beside the model's, over the store that `S` makes there and guessed by what `G` makes.
///
/// It needs a store of its own, as the model's device does:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, Engine, builder::{ExpertPool, LocalExperts, provider::OwnDevice, store::EqualSlots}, cluster::{Device, InMemory}};
/// # use rheon::{cluster::gib, cpu::Cpu, family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};
/// # fn storeless(cores: &Device<Cpu, InMemory>, card: &Device<Cpu, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>) {
/// let ready = Engine::for_model::<MadeUpRouted>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(cores)
///     .with_experts(|experts| {
///         experts
///             .cached_in(EqualSlots::with_room(gib(1)))
///             .provided_by(ExpertPool::over(OwnDevice).and(LocalExperts::on(card)))
///     })
///     .build();
/// # }
/// ```
///
/// So the device itself isn't one that provides experts:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, Engine, builder::{ExpertPool, provider::OwnDevice, store::EqualSlots}, cluster::{Device, InMemory}};
/// # use rheon::{cluster::gib, cpu::Cpu, family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};
/// # fn bare(cores: &Device<Cpu, InMemory>, card: &Device<Cpu, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>) {
/// let ready = Engine::for_model::<MadeUpRouted>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(cores)
///     .with_experts(|experts| {
///         experts
///             .cached_in(EqualSlots::with_room(gib(1)))
///             .provided_by(ExpertPool::over(OwnDevice).and(card))
///     })
///     .build();
/// # }
/// ```
pub struct LocalExperts<D, S = NoStore, G = NoGuesses> {
    device: DeviceRef<D>,
    store: S,
    guesser: G,
}

impl<D: Opens> LocalExperts<D> {
    /// On `device`, once it is told what [keeps](Self::cached_in) them. It guesses none.
    pub fn on(device: &Device<D, InMemory>) -> Self {
        Self {
            device: device.reference(),
            store: NoStore,
            guesser: NoGuesses,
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
        }
    }

    /// Guesses which of them later layers will ask for with what `guesser` makes ([`MakeGuesser`]).
    pub fn guessed_by<N>(self, guesser: N) -> LocalExperts<D, S, N> {
        LocalExperts {
            device: self.device,
            store: self.store,
            guesser,
        }
    }
}

/// [`LocalExperts`], started: `O` is what their store opened.
pub struct LocalStarted<B, S, G, O> {
    device: DeviceId,
    backend: Arc<B>,
    /// Rows of the longest step.
    rows: usize,
    who: Vec<Option<Who>>,
    /// Whether a pool started it, whose rule goes by all that it could run.
    pooled: bool,
    /// Until it has opened what it reads.
    store: Option<S>,
    guesser: G,
    opened: Option<O>,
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
    type Started = LocalStarted<D::Backend, S, G, S::Opened>;
    type Running = LocalRunning<B>;

    fn targets(&self, _: &DeviceId, _: usize) -> Targets {
        Targets {
            own: false,
            others: vec![self.device.id().clone().into()],
        }
    }

    /// Fails on the model's device, whose store is the builder's.
    fn start(self, on: &mut Start<'_, B>) -> BuildResult<Self::Started> {
        let id = self.device.id();
        if on.take(id).map_err(Error::request)? {
            return Err(Error::request(ProviderError::Own(id.to_string())).into());
        }
        let who = ExpertProvider::<B, E>::targets(&self, on.device, 1).beside(on.device);
        let backend = on.devices.open(&self.device, Purpose::Experts)?;
        // Its thread, or a read that its store issued, may still be there when the engine has gone.
        on.devices.outlast(id);
        Ok(LocalStarted {
            device: id.clone(),
            backend,
            rows: on.rows,
            who,
            pooled: on.is_pooled(),
            store: Some(self.store),
            guesser: self.guesser,
            opened: None,
        })
    }

    /// Opens what it reads the experts of `catalog` from.
    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>> {
        let store = started.store.take();
        let store = store.ok_or_else(|| Error::contract(LocalError::Reopened))?;
        let opened = own.open::<D::Backend, S>(catalog, store)?;
        let offer = if started.pooled {
            own.offer::<D::Backend, S>((&started.backend, catalog), &opened)?
        } else {
            Offer::holding(catalog.keys().filter(|&key| S::has(&opened, key)))
        };
        started.opened = Some(opened);
        Ok(vec![offer])
    }

    /// As [`HelperShare`] does by default, which gives it what the model's device lacks. A pool's rule takes its place.
    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
    ) -> Result<Owners> {
        provider::assigned(HelperShare::default(), catalog, (&started.who, offers))
    }

    /// Its store, and the rows of the step that asks the most of it. A request and its reply are each in the host's memory twice for a moment,
    /// as they are written and sent.
    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
    ) -> Result<Vec<Room>> {
        let opened = started.opened.as_ref();
        let opened = opened.ok_or_else(|| Error::contract(LocalError::Unopened))?;
        let owned: Vec<ExpertKey> = placement.keys_of(BESIDE).collect();
        let size = S::size(opened, &owned)?;
        let most = provider::exchanged(own, catalog, owned, started.rows)?;
        Ok(vec![Room {
            rows: most.rows,
            copies: most.both.saturating_mul(2),
            results: most.reply,
            ..Room::of_store(&started.device, size, S::records(opened))
        }])
    }

    /// Makes its store, which loads what it loads first, and its guesser, and has a thread serve them.
    fn run(
        started: Self::Started,
        own: &E,
        _: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
    ) -> BuildResult<LocalRunning<B>> {
        let LocalStarted {
            device,
            backend,
            guesser,
            opened,
            ..
        } = started;
        let opened = opened.ok_or_else(|| Error::contract(LocalError::Unopened))?;
        let runs = (placement, BESIDE);
        let made = own.store::<D::Backend, S>((&backend, catalog), opened, runs)?;
        let guesses = own.guesser::<D::Backend, _, G>(&made, guesser, runs)?;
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
                "stays": made.stays, "read_bytes": read.bytes, "reads": read.reads,
                "guessed_new": guesses.as_deref().map(G::counts),
            }));

            // The guesser holds what it guessed until it goes.
            drop(guesses);
            let saved = made.save().map_err(Error::backend);
            drop((queue, made, backend));
            // Nobody hears of it if the engine is gone.
            drop(ended.send(answered.and(saved)));
        });
        Ok(LocalRunning {
            asked: Linked::new(BTreeMap::from([(BESIDE, requester)])),
            acknowledged,
            ended: Mutex::new(waits),
            did: (device.to_string(), did),
        })
    }

    fn give_up(_: Self::Started, _: &str) {}
}

/// [`LocalExperts`], at work for a model on backend `B`: a device whose thread serves them.
pub struct LocalRunning<B: Backend> {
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
        Ok(BTreeMap::from([(BESIDE, self.acknowledged.clone())]))
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        self.asked.send(share, rows)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.asked.stop(until)
    }

    fn abort(&self, why: &str) {
        self.asked.abort(why);
    }

    /// Ends what asks the thread, then waits for the thread, both by `until`; the first failure.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        let closed = self.asked.finish(until);
        let ended = (self.ended.into_inner()).unwrap_or_else(PoisonError::into_inner);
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
    type Counts = (String, Did);

    fn counts(&self) -> Self::Counts {
        self.did.clone()
    }

    fn report((name, did): &Self::Counts) -> Map<String, Value> {
        Map::from_iter([(name.clone(), did.told())])
    }
}
