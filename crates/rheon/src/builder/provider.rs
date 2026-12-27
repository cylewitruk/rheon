//! What provides a model's experts, for the builder's [`provided_by`](super::ExpertChoices::provided_by): an [`ExpertProvider`]. Unless
//! told otherwise the model's own device runs them all ([`OwnDevice`]); with [`LinkedExperts`] other ranks run some.
//!
//! The model's device keeps a part of its own whatever provides the rest: its experts come from the store that
//! [`cached_in`](super::ExpertChoices::cached_in) chose, guessed by what [`guessed_by`](super::ExpertChoices::guessed_by) did.

use std::{
    collections::BTreeMap,
    iter, mem,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use rheon_cluster::{
    DeviceId, Gib, RemoteDevice,
    description::{Host, Memory},
};
use rheon_core::{
    Backend, Error, Expert as _, ExpertCatalog, ExpertKey, ExpertStore, Experts, FromFiles,
    ReadBack, RecordArithmetic, Result, TensorSource, WeightArithmetic,
};
use rheon_devices::Devices;
use rheon_layers::moe::RunsExperts;
use rheon_parallel_expert::{
    self as parallel, CannotRun, Exchange, Linked, Offer, Placement, Provides, Quantized,
    packed_len,
};
use rheon_transport::Requests;
use serde_json::{Map, Value};

use super::{
    BuildError, BuildResult, ExpertBackend, Merged,
    family::ExpertSource,
    guesser::MakeGuesser,
    link::{MakeLink, MakeLinks, MakeRequesting, Requesting},
    network::Limited,
    placement::{AssignExperts, HelperShare, Owners, PlacementError, Target, Who},
    store::{Made, MakeStore},
};
use crate::ranks::{RankError, SHUTDOWN};

/// A model's experts, as the files of the rank that runs the model have them.
pub trait OwnExperts {
    /// The experts.
    type Experts: Experts;

    /// The catalog of those that the files describe, with gaps for the others.
    fn catalog(&self) -> Result<ExpertCatalog<Self::Experts>>;

    /// Their tensors, by the names that the catalog has.
    fn tensors(&self) -> &impl TensorSource;

    /// Whether two who describe an expert that these files lack have to say the same of it. By default they do.
    fn agree(&self) -> bool {
        true
    }
}

/// Experts of which a store and a guesser can be made on any device of the host, as the files of the rank that runs the model have them.
pub trait StoredExperts: OwnExperts {
    /// The tensors that the files hold.
    type Tensors;
    /// The model.
    type Model: ExpertSource<Self::Format, Experts = Self::Experts>;
    /// How its matrices are stored.
    type Format: FromFiles;

    /// Experts that a row picks.
    fn top(&self) -> usize;

    /// Whether the model runs the expert `key`: one that is only described, as of a layer that guesses where the model doesn't, is never
    /// asked for.
    fn runs(&self, key: ExpertKey) -> bool;

    /// Opens what the experts of `catalog` are read from, for the store that `make` makes.
    fn open<B: Backend, S: MakeStore<B, Self::Experts, Self::Tensors>>(
        &self,
        catalog: &Arc<ExpertCatalog<Self::Experts>>,
        make: S,
    ) -> Result<S::Opened>;

    /// What a target on `backend` could run of the experts of `catalog`, over the store that `S` makes of what was `opened`: those that it
    /// holds, which of them the model runs and the backend can't, and its slots.
    fn offer<B, S>(
        &self,
        on: (&B, &ExpertCatalog<Self::Experts>),
        opened: &S::Opened,
    ) -> BuildResult<Offer>
    where
        B: ExpertBackend<Self::Experts>,
        S: MakeStore<B, Self::Experts, Self::Tensors>,
        <Self::Experts as Experts>::By: RunsExperts<B, Self::Experts>;

    /// Makes the store of the experts that target `runs.1` runs by placement `runs.0`, on a backend, of what was `opened`: fails unless it
    /// holds each of them and the backend reads and runs them.
    fn store<B, S>(
        &self,
        on: (&Arc<B>, &ExpertCatalog<Self::Experts>),
        opened: S::Opened,
        runs: (&Placement, u16),
    ) -> BuildResult<Made<S::Store>>
    where
        B: ExpertBackend<Self::Experts>,
        S: MakeStore<B, Self::Experts, Self::Tensors>,
        <Self::Experts as Experts>::By: RunsExperts<B, Self::Experts>;

    /// What `guesser` makes over the store `made`, of the experts that target `runs.1` runs by placement `runs.0`, if there is something to
    /// guess.
    fn guesser<B, S, G>(
        &self,
        made: &Made<S>,
        guesser: G,
        runs: (&Placement, u16),
    ) -> Result<Option<Arc<G::Guesses>>>
    where
        B: Backend,
        S: ExpertStore<B> + 'static,
        G: MakeGuesser<B, S, Self::Model, Self::Format>;
}

/// Experts whose model ranks can compare, so that several may run one model.
#[diagnostic::on_unimplemented(
    message = "ranks of this model can't tell each other which model they run",
    note = "a family's model implements `rheon::family::Told`; a model composed in code is of choices that are each compared (`ComparedChoices`)"
)]
pub trait SharedExperts: OwnExperts {
    /// What the rank that runs the model tells the others that both have to share.
    fn agreement(&self) -> BuildResult<Vec<u8>>;

    /// The catalog of every expert, those that these files lack described by the ranks that `links` lead to, by number, and what each of
    /// them has. Each has to run the same model: what differs is named.
    fn agreed<L: Requests>(&self, links: &BTreeMap<u16, L>) -> BuildResult<Merged<Self::Experts>>;

    /// Fails unless `theirs`, what the rank that runs the model says that both have to share, is what these files say too, their experts being
    /// `quantized` so. What differs is named.
    fn check(&self, theirs: &[u8], quantized: &Quantized) -> Result<()>;
}

/// What a provider asks of another host: a service, by its [name](super::Service::NAME), on one of that host's devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asks {
    /// The device.
    pub device: RemoteDevice,
    /// The service.
    pub service: &'static str,
}

/// Experts of an engine that other hosts have joined, with a link to each device that its provider [asks](ExpertProvider::asks).
#[diagnostic::on_unimplemented(
    message = "another host's device is asked over a network, and this engine is connected to none",
    note = "the builder needs `connecting(…)`, the kinds of network that this host connects, and `joined_at(…)`, where other hosts join it"
)]
pub trait JoinedExperts<B: Backend>: SharedExperts + StoredExperts {
    /// A link to another host.
    type Link: Requesting<B>;

    /// The link to who does what is `asked`, once.
    fn link(&self, asked: &Asks) -> Result<Limited<Self::Link>>;
}

/// What makes the provider of a model's experts, `E`, to backend `B`.
///
/// It is made in steps, as the builder comes to know what each needs. Its *targets* are what experts can be given to, numbered from 1:
/// target 0 is the model's own device, which is always there. If the builder fails between two steps, it gives the provider up; a step that fails
/// ends what the ones before it started.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't provide this model's experts on the backend `{B}`",
    label = "chosen with `provided_by`",
    note = "what provides experts implements `rheon::builder::provider::ExpertProvider`, as `LinkedExperts` does for a model that ranks can compare"
)]
pub trait ExpertProvider<B: Backend, E: OwnExperts>: Sized {
    /// It, started, before it is known who runs which expert.
    type Started;
    /// It, at work.
    type Running: Reports<B>;

    /// Fails if it can't work whatever the model is: asked before anything is read or made. By default it can.
    fn check(&self) -> BuildResult<()> {
        Ok(())
    }

    /// What it asks of other hosts, which have to have joined the engine with it. By default nothing.
    fn asks(&self) -> Vec<Asks> {
        Vec::new()
    }

    /// Who its targets are, the model running on `device`, and the first of its others being target `first` of them all: asked before it is
    /// [started](Self::start).
    fn targets(&self, device: &DeviceId, first: usize) -> Targets;

    /// Starts it, once the backend that the model runs on is prepared, and before the model's files are read: so that files that can't be
    /// read let whoever waits elsewhere go.
    fn start(self, on: &mut Start<'_, B>) -> BuildResult<Self::Started>;

    /// The catalog of every expert that it knows of, `own` being what this rank's files say of them: an expert that only another target's files
    /// describe is described by those. By default this rank's own.
    fn describe(started: &mut Self::Started, own: &E) -> BuildResult<ExpertCatalog<E::Experts>> {
        let _ = started;
        Ok(own.catalog()?)
    }

    /// Whether the model's own device is asked for all that it could run of what it holds: its backend, and its slots. By default, only for
    /// what it holds.
    fn asks_own(started: &Self::Started) -> bool {
        let _ = started;
        false
    }

    /// What each of its targets could run of `catalog`, every expert that anybody described, target 1 first.
    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>>;

    /// Assigns every expert of `catalog` to one of the targets that `offers` lists, the model's own device first.
    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
    ) -> Result<Owners>;

    /// Fails if `placement` can't run by what `offers` say, `runs` saying which experts the model runs ([`can_run`](parallel::can_run)). By
    /// default the target is named by its number.
    fn can_run(
        started: &Self::Started,
        offers: &[Offer],
        placement: &Placement,
        runs: impl Fn(ExpertKey) -> bool,
    ) -> BuildResult<()> {
        let _ = started;
        let ran = parallel::can_run(offers, placement, runs);
        ran.map_err(|error| PlacementError::from(error).into())
    }

    /// What it will take of the host's memory, each expert run where `placement` says, for steps as long as it was
    /// [told](Start::rows): asked before any store is made, the model's device's too. By default nothing that it knows of.
    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
    ) -> Result<Vec<Room>> {
        let _ = (started, own, catalog, placement);
        Ok(Vec::new())
    }

    /// Bytes of the host's memory that it keeps beside its targets' [rooms](Self::rooms), such as networks'. By default none that it knows of.
    fn keeps(started: &Self::Started) -> u64 {
        let _ = started;
        0
    }

    /// Sets it to work for `backend`, each expert of `catalog` run where `placement` says, `own` being what this rank's files say of them. It
    /// is told once more when the model's engine is made ([`Provides::placed`]).
    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
    ) -> BuildResult<Self::Running>;

    /// Ends it for `why`, before it ran: whoever waits for it elsewhere is let go of at once.
    fn give_up(started: Self::Started, why: &str);
}

/// What a provider is started with.
pub struct Start<'a, B> {
    /// The backend that the model runs on.
    pub backend: &'a Arc<B>,
    /// Its device.
    pub device: &'a DeviceId,
    /// The devices that are open, which others can be opened beside.
    pub devices: &'a mut Devices,
    /// Rows of the longest step.
    pub rows: usize,
    /// Those that run experts of their own so far, each once.
    taken: Vec<DeviceId>,
    pooled: bool,
}

impl<'a, B> Start<'a, B> {
    /// For a model on `backend`, which `device` opened, beside `devices`, whose steps are of `rows` rows at most.
    pub const fn new(
        (device, backend): (&'a DeviceId, &'a Arc<B>),
        devices: &'a mut Devices,
        rows: usize,
    ) -> Self {
        Self {
            backend,
            device,
            devices,
            rows,
            taken: Vec::new(),
            pooled: false,
        }
    }

    /// Takes `device` for a target, and says whether it is the one the model runs on. Fails if it is one already.
    pub fn take(&mut self, device: &DeviceId) -> Result<bool, ProviderError> {
        if self.taken.contains(device) {
            return Err(ProviderError::Twice(device.to_string()));
        }
        self.taken.push(device.clone());
        Ok(device == self.device)
    }

    /// Whether the model's device was taken.
    pub fn takes_own(&self) -> bool {
        self.taken.contains(self.device)
    }

    /// Whether a pool starts what is started now.
    pub const fn is_pooled(&self) -> bool {
        self.pooled
    }

    /// Says that a pool starts what is started from now on. Fails if one does already.
    pub const fn pool(&mut self) -> Result<(), ProviderError> {
        if self.pooled {
            return Err(ProviderError::Pooled);
        }
        self.pooled = true;
        Ok(())
    }
}

/// Who a provider's targets are.
#[derive(Clone, Debug, Default)]
pub struct Targets {
    /// Whether the model's device is one.
    pub own: bool,
    /// The others, in the order that the provider gives them.
    pub others: Vec<Who>,
}

impl Targets {
    /// All of them, by number: the model's device, `own`, first, which is nobody where it is none of them.
    pub fn numbered(self, own: &DeviceId) -> Vec<Option<Who>> {
        let own = self.own.then(|| own.clone().into());
        iter::once(own)
            .chain(self.others.into_iter().map(Some))
            .collect()
    }

    /// The same, of a provider alone, beside which the model's device `own` always takes part.
    pub fn beside(self, own: &DeviceId) -> Vec<Option<Who>> {
        Self { own: true, ..self }.numbered(own)
    }
}

/// What assigns the experts of `catalog`, `placed`, is asked for: an owner of each, one of those that are `who`, each of which could run what
/// `offers` lists.
pub fn assigned<'a, X: Experts>(
    placed: impl AssignExperts,
    catalog: &ExpertCatalog<X>,
    (who, offers): (&'a [Option<Who>], impl IntoIterator<Item = &'a Offer>),
) -> Result<Owners> {
    let targets = who.iter().map(Option::as_ref).zip(offers);
    let targets: Vec<_> = targets.map(|(who, offer)| Target { who, offer }).collect();
    placed.assign(catalog, &targets)
}

/// What a device takes for experts, at most, in steps as long as the engine's chunks. Of what another host's device runs, it is what this
/// host takes, and the model's device.
#[derive(Clone, Debug)]
pub struct Room {
    /// What the device that runs them is called, by its host and itself.
    pub called: String,
    /// The device.
    pub device: DeviceId,
    /// Bytes of its store, in the memory that the device works in.
    pub store: usize,
    /// Bytes of the rows that it is sent and those that it makes, in the same memory.
    pub rows: usize,
    /// Bytes of these in the host's memory on their way there and back.
    pub copies: usize,
    /// Bytes of what it makes in the memory that the model's device works in.
    pub results: usize,
    /// The file that its store records in, if it does.
    pub records: Option<PathBuf>,
}

impl Room {
    /// Of `device`, whose store has `slots` slots of `size` bytes, and which is sent nothing.
    pub fn of_store(device: &DeviceId, [slots, size]: [usize; 2], records: Option<&Path>) -> Self {
        Self {
            called: device.to_string(),
            device: device.clone(),
            store: slots.saturating_mul(size),
            rows: 0,
            copies: 0,
            results: 0,
            records: records.map(Path::to_path_buf),
        }
    }
}

/// What a step asks of a device at most, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exchanged {
    /// A request, of a layer's picks and its rows.
    pub request: usize,
    /// Its reply.
    pub reply: usize,
    /// Both together.
    pub both: usize,
    /// The rows that the device is sent and those that it makes.
    pub rows: usize,
}

/// What a step of `rows` rows asks at most of a device that runs `keys` of `catalog`, in order, of the model that `own` is of: every pick
/// of every row one of its experts, and a choice said for each product's weights.
pub fn exchanged<E: StoredExperts>(
    own: &E,
    catalog: &ExpertCatalog<E::Experts>,
    keys: impl IntoIterator<Item = ExpertKey>,
    rows: usize,
) -> Result<Exchanged> {
    let mut most = Exchanged::default();
    let runs: Vec<ExpertKey> = keys.into_iter().filter(|&key| own.runs(key)).collect();
    for asked in runs.chunk_by(|a, b| a.layer == b.layer) {
        let params = catalog.layer(asked[0].layer)?.params();
        let activations = <E::Experts as Experts>::Kind::activations(params);
        let products = <E::Experts as Experts>::Kind::shapes(params).len();
        let arithmetic = RecordArithmetic::from(vec![WeightArithmetic::Rounded; products]);

        // A row may pick an expert twice.
        let picks = rows.saturating_mul(own.top());
        let there = activations.rows(rows).try_byte_len()?;
        let reply = activations.rows(picks).try_byte_len()?;
        let request = packed_len(&arithmetic, picks, there).unwrap_or(usize::MAX);
        most = Exchanged {
            request: most.request.max(request),
            reply: most.reply.max(reply),
            both: most.both.max(request.saturating_add(reply)),
            rows: most.rows.max(there.saturating_add(reply)),
        };
    }
    Ok(most)
}

/// Fails if `networks` bytes, which a host's networks keep, are more than `host` says that may be used of its memory.
pub fn fit_networks(host: &Host, networks: u64) -> Result<()> {
    Taken(Vec::new()).in_host(host, networks)
}

/// Fails if `rooms`, of devices of one host, the model's first, can't be together with the `networks` bytes that the host's networks keep: if
/// two record in one file, or if they are more than a memory's size as it is said: the host's, of what is in it and what is copied through
/// it, or a device's own, of what is in that. One that isn't said holds them to nothing.
pub fn fit(rooms: &[Room], networks: u64) -> Result<()> {
    let Some(first) = rooms.first() else {
        return Ok(());
    };
    for (at, room) in rooms.iter().enumerate() {
        let Some(path) = &room.records else {
            continue;
        };
        if let Some(other) = rooms[..at]
            .iter()
            .find(|other| other.records.as_ref() == Some(path))
        {
            return Err(Error::request(ProviderError::Recorded {
                path: path.clone(),
                one: other.called.clone(),
                other: room.called.clone(),
            }));
        }
    }

    let host = first.device.described().map_err(Error::request)?;
    let within = |device: &DeviceId| {
        let device = host.devices.get(&device.name());
        device.is_some_and(|device| device.memory == Memory::Host)
    };
    taken(rooms, within, |room| room.copies).in_host(&host, networks)?;
    fit_own(rooms)
}

/// Fails if `rooms`, of devices of one host, the model's first, are more than a device says that it may use of memory of its own.
pub fn fit_own(rooms: &[Room]) -> Result<()> {
    for device in rooms.iter().map(|room| &room.device) {
        let host = device.described().map_err(Error::request)?;
        let described = host.devices.get(&device.name());
        let Some(Memory::Own(Some(has))) = described.map(|device| device.memory) else {
            continue;
        };
        let has = has.bytes();
        let taken = taken(rooms, |other| other == device, |_| 0);
        taken.within(has).map_err(|(needs, of)| {
            Error::request(ProviderError::OwnMemory {
                device: device.to_string(),
                has,
                needs,
                of,
            })
        })?;
    }
    Ok(())
}

/// Bytes that each device's room takes in one memory, by what the device is called.
struct Taken(Vec<(String, u64)>);

/// What `rooms`, the model's device's first, take in the memory that the devices `within` it work in, through which `copies` of each go.
fn taken(
    rooms: &[Room],
    within: impl Fn(&DeviceId) -> bool,
    copies: impl Fn(&Room) -> usize,
) -> Taken {
    let results = rooms.first().is_some_and(|model| within(&model.device));
    let taken = rooms.iter().map(|room| {
        let own = [room.store, room.rows].map(|bytes| if within(&room.device) { bytes } else { 0 });
        let there = [copies(room), if results { room.results } else { 0 }];
        let bytes = own.into_iter().chain(there).fold(0, usize::saturating_add);
        (room.called.clone(), bytes as u64)
    });
    Taken(taken.collect())
}

impl Taken {
    /// Fails if it and the `networks` bytes that networks keep are more than `host` says that may be used of its memory.
    fn in_host(mut self, host: &Host, networks: u64) -> Result<()> {
        let Some(has) = host.memory_gib.map(Gib::bytes) else {
            return Ok(());
        };
        self.0.push(("networks".into(), networks));
        self.within(has).map_err(|(needs, of)| {
            Error::request(ProviderError::Memory {
                host: host.name.clone(),
                has,
                needs,
                of,
            })
        })
    }

    /// Fails if it is more than `has` in all: with how much it is, and what takes how much.
    fn within(&self, has: u64) -> Result<(), (u64, String)> {
        let bytes = self.0.iter().map(|(_, bytes)| *bytes);
        let needs = bytes.fold(0, u64::saturating_add);
        if needs <= has {
            return Ok(());
        }
        let of = (self.0.iter())
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(device, bytes)| format!("{device} {bytes}"));
        Err((needs, of.collect::<Vec<_>>().join(", ")))
    }
}

/// Providers that can't work together as they were chosen.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProviderError {
    /// A device is a target already.
    #[error("device {0} is given twice to run experts")]
    Twice(String),
    /// The model's own device is one already.
    #[error(
        "device {0} runs the model: give `OwnDevice`, whose store and guesser are chosen beside `provided_by`"
    )]
    Own(String),
    /// The experts were assigned already.
    #[error("a pool's experts are assigned twice")]
    Assigned,
    /// Pools don't nest.
    #[error("a pool in a pool: name its devices in the outer one")]
    Pooled,
    /// Two targets have one name.
    #[error("two of a pool's targets are called {0}")]
    Named(String),
    /// Two stores record in one file.
    #[error(
        "the stores of {one} and {other} would both record in {path:?}: give each a file of its own"
    )]
    Recorded {
        /// The file.
        path: PathBuf,
        /// A device.
        one: String,
        /// Another.
        other: String,
    },
    /// A provider gives other targets than it named.
    #[error("a provider of {named} targets by name gives {given}")]
    Targets {
        /// Named.
        named: usize,
        /// Given.
        given: usize,
    },
    /// A target can't run what it is given.
    #[error("{target}: {source}")]
    CannotRun {
        /// What the target is called.
        target: String,
        /// What it can't run, and why.
        source: CannotRun,
    },
    /// What a device takes of its own memory is more than it may use.
    #[error(
        "device {device} may use {has} bytes of its own memory, and {needs} are taken for experts: {of}"
    )]
    OwnMemory {
        /// The device.
        device: String,
        /// Bytes that it may use.
        has: u64,
        /// Bytes taken.
        needs: u64,
        /// The part of each device that has something there.
        of: String,
    },
    /// What devices take together is more than their host may use.
    #[error("host {host} may use {has} bytes, and {needs} are taken for experts: {of}")]
    Memory {
        /// The host.
        host: String,
        /// Bytes that it may use.
        has: u64,
        /// Bytes taken.
        needs: u64,
        /// Each device's part.
        of: String,
    },
}

/// The model's own device, over the store and the guesser that are chosen beside [`provided_by`](super::ExpertChoices::provided_by). Alone
/// it runs every expert; in a [pool](super::ExpertPool) it is what lets the model's device take part.
#[derive(Clone, Copy, Debug, Default)]
pub struct OwnDevice;

impl<B: Backend, E: OwnExperts> ExpertProvider<B, E> for OwnDevice {
    type Started = ();
    type Running = ();

    fn targets(&self, _: &DeviceId, _: usize) -> Targets {
        Targets {
            own: true,
            others: Vec::new(),
        }
    }

    fn start(self, on: &mut Start<'_, B>) -> BuildResult<()> {
        on.take(on.device).map_err(Error::request)?;
        Ok(())
    }

    fn offers((): &mut (), _: &E, _: &Arc<ExpertCatalog<E::Experts>>) -> BuildResult<Vec<Offer>> {
        Ok(Vec::new())
    }

    fn assign((): &mut (), catalog: &ExpertCatalog<E::Experts>, _: &[Offer]) -> Result<Owners> {
        let layers = catalog.layers();
        Ok(layers
            .map(|(layer, experts)| (layer, vec![0; experts.count()]))
            .collect())
    }

    fn run(
        (): (),
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
    ) -> BuildResult<()> {
        Ok(())
    }

    fn give_up((): (), _: &str) {}
}

/// A provider at work, and what a report says of it.
pub trait Reports<B: Backend>: Provides<B> {
    /// What it counts, which outlives it.
    type Counts;

    /// Its counts, which go on as it does.
    fn counts(&self) -> Self::Counts;

    /// `counts`, for a report, once it has ended. What it says of a device of another host is an object under that device's name, to which what
    /// that host reports itself is added as `served`.
    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let _ = counts;
        Map::new()
    }

    /// The same, for one provider among others: by default as alone.
    fn report_among(counts: &Self::Counts) -> Map<String, Value> {
        Self::report(counts)
    }
}

/// Nobody asked: none was copied. Among others it has nothing to say.
impl<B: Backend> Reports<B> for () {
    type Counts = ();

    fn counts(&self) {}

    fn report((): &()) -> Map<String, Value> {
        link_report([], 0)
    }

    fn report_among((): &()) -> Map<String, Value> {
        Map::new()
    }
}

/// Experts that other ranks run, asked over links: target `n` is the rank that link `n` leads to, counted from 1. `L` makes a link, and
/// `P` assigns experts to ranks.
pub struct LinkedExperts<L, P = HelperShare> {
    links: Vec<L>,
    placed: P,
}

impl<L: MakeLink> LinkedExperts<L> {
    /// Over a link to each rank that serves experts: `links` is what makes one once the backend is prepared ([`MakeRequesting`]), or an
    /// array or a [`Vec`] of such, whose ranks are numbered in its order.
    pub fn over(links: impl MakeLinks<Each = L>) -> Self {
        Self {
            links: links.each(),
            placed: HelperShare::default(),
        }
    }
}

impl<L, P> LinkedExperts<L, P> {
    /// Each expert runs on the rank that `strategy` says ([`AssignExperts`]).
    pub fn placed_by<N>(self, strategy: N) -> LinkedExperts<L, N> {
        LinkedExperts {
            links: self.links,
            placed: strategy,
        }
    }
}

/// The experts of ranks over links `L`, at work.
pub type LinkedTo<B, L> = Linked<B, L, <L as Requesting<B>>::Exchange>;

/// Ranks that are linked.
pub struct LinkedRanks<B: Backend, L: Requesting<B>, P> {
    provider: LinkedTo<B, L>,
    /// Until it has assigned the experts.
    placed: Option<P>,
    who: Vec<Option<Who>>,
    /// What each rank said that it has.
    offers: Vec<Offer>,
}

impl<B, E, L, P> ExpertProvider<B, E> for LinkedExperts<L, P>
where
    B: Backend + ReadBack,
    E: SharedExperts,
    L: MakeRequesting<B>,
    P: AssignExperts,
{
    type Started = LinkedRanks<B, L::Link, P>;
    type Running = LinkedTo<B, L::Link>;

    fn check(&self) -> BuildResult<()> {
        if self.links.is_empty() {
            return Err(BuildError::NoLinks);
        }
        Ok(())
    }

    fn targets(&self, _: &DeviceId, first: usize) -> Targets {
        let ranks = (0..=u16::MAX).skip(first).take(self.links.len());
        Targets {
            own: false,
            others: ranks.map(Who::Rank).collect(),
        }
    }

    /// Connects every link. If one fails, those linked before it are let go of.
    fn start(self, on: &mut Start<'_, B>) -> BuildResult<Self::Started> {
        let targets = ExpertProvider::<B, E>::targets(&self, on.device, 1);
        let backend = on.backend;
        let mut linked = BTreeMap::new();
        for (rank, link) in (1..).zip(self.links) {
            match link.requesting(backend) {
                Ok(link) => drop(linked.insert(rank, link)),
                Err(error) => {
                    let error = parallel::of_rank(usize::from(rank), "connect", error);
                    give_up(over::<B, L::Link>(linked), &error.to_string());
                    return Err(error.into());
                }
            }
        }
        Ok(LinkedRanks {
            provider: over(linked),
            placed: Some(self.placed),
            who: targets.beside(on.device),
            offers: Vec::new(),
        })
    }

    /// Agrees with each rank that it runs the same model, and hears what it has.
    fn describe(started: &mut Self::Started, own: &E) -> BuildResult<ExpertCatalog<E::Experts>> {
        let (catalog, others) = own.agreed(&started.provider.links())?;
        let offers = others.values().map(|has| Offer::holding(has.held()));
        started.offers = offers.collect();
        Ok(catalog)
    }

    fn offers(
        started: &mut Self::Started,
        _: &E,
        _: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>> {
        Ok(mem::take(&mut started.offers))
    }

    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
    ) -> Result<Owners> {
        let placed = started.placed.take();
        let placed = placed.ok_or_else(|| Error::contract(RankError::Repeated))?;
        assigned(placed, catalog, (&started.who, offers))
    }

    /// The ranks are told once the engine is made: until then a failure lets them go before they load anything.
    fn run(
        started: Self::Started,
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
    ) -> BuildResult<Self::Running> {
        Ok(started.provider)
    }

    fn give_up(started: Self::Started, why: &str) {
        give_up(started.provider, why);
    }
}

/// The provider over `links`, by the number of the rank that each leads to.
fn over<B: Backend, L: Requesting<B>>(links: BTreeMap<u16, L>) -> LinkedTo<B, L> {
    Linked::exchanging(links).closing(L::close)
}

/// Lets every rank of `provider` go for `why`, and closes its links.
fn give_up<B: Backend, P: Provides<B>>(provider: P, why: &str) {
    parallel::give_up(Arc::new(provider), why, SHUTDOWN);
}

/// How exchanges with other ranks went.
pub struct LinkCounts<C> {
    /// What each link that counts its exchanges counts, by the rank it leads to.
    pub ranks: BTreeMap<u16, Arc<C>>,
    /// Exchanges that could have landed, but were copied as another rank's of the same layer landed.
    pub copied_by_policy: Arc<AtomicU64>,
}

impl<B, L, M> Reports<B> for Linked<B, L, M>
where
    B: Backend + ReadBack,
    L: Requesting<B>,
    M: Exchange<B, L>,
{
    type Counts = LinkCounts<L::Counts>;

    fn counts(&self) -> LinkCounts<L::Counts> {
        let ranks = self.links().into_iter();
        LinkCounts {
            ranks: ranks
                .filter_map(|(rank, link)| Some((rank, link.counts()?)))
                .collect(),
            copied_by_policy: self.copied_by_policy(),
        }
    }

    /// One link's counts beside the pass's own, several links' under `ranks`, by the rank each leads to.
    fn report(counts: &LinkCounts<L::Counts>) -> Map<String, Value> {
        let ranks =
            (counts.ranks.iter()).map(|(rank, counts)| (rank.to_string(), L::report(counts)));
        link_report(ranks, counts.copied_by_policy.load(Ordering::Relaxed))
    }
}

/// A report of exchanges: what `ranks` say of each rank's, and how many were `copied` as another rank's landed.
fn link_report(
    ranks: impl IntoIterator<Item = (String, Value)>,
    copied: u64,
) -> Map<String, Value> {
    let mut ranks: Vec<_> = ranks.into_iter().collect();
    let mut report = match (ranks.len(), ranks.pop()) {
        (1, Some((_, Value::Object(only)))) => only,
        (2.., last) => {
            ranks.extend(last);
            let ranks: Map<_, _> = ranks.into_iter().collect();
            Map::from_iter([("ranks".to_owned(), ranks.into())])
        }
        _ => Map::new(),
    };
    report.insert("copied_by_policy".into(), copied.into());
    report
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_cluster::{Device, Host, InMemory, Local, testing::MadeUp};
    use rheon_testing::cause;

    use super::*;

    const GIB: usize = 1 << 30;

    /// Of a device of `host` that works in its memory, or has its own.
    fn room(host: &Host<Local>, name: &str, own: bool, [store, rows, copies]: [usize; 3]) -> Room {
        let device = host.device(name).driven_by(MadeUp(0));
        let device = if own {
            device.own_memory()
        } else {
            device.host_memory()
        };
        Room {
            rows,
            copies,
            results: 500,
            ..Room::of_store(device.reference().id(), [1, store], None)
        }
    }

    /// What is in the host's memory counts, of every device there, and what is copied through it to one that has its own.
    #[test]
    fn devices_take_as_much_as_their_host_may_use_and_no_more() {
        for (more, fits) in [(0, true), (1, false)] {
            let host = Host::local("desk").memory_gib(3);
            let rooms = [
                room(&host, "gpu", false, [GIB, 0, 0]),
                room(&host, "cores", false, [GIB, 1000, 1000]),
                room(&host, "card", true, [8 * GIB, 1000, GIB - 3500 + more]),
            ];
            let fitted = fit(&rooms, 0);
            assert_eq!(fitted.is_ok(), fits);
            if let Err(error) = fitted {
                let ProviderError::Memory { has, needs, of, .. } = cause(&error) else {
                    panic!("{error}");
                };
                assert_eq!((*has, *needs), (3 << 30, (3 << 30) + 1));
                assert!(of.starts_with("desk.gpu 1073742324, desk.cores "), "{of}");
            }
        }
    }

    /// What networks keep is in the host's memory, beside what devices take, and alone.
    #[test]
    fn networks_count_in_their_hosts_memory() {
        let host = Host::local("desk").memory_gib(2);
        let rooms = [room(&host, "gpu", false, [GIB, 0, 500])];
        let left = (GIB - 1000) as u64;
        fit(&rooms, left).unwrap();
        let error = fit(&rooms, left + 1).unwrap_err();
        let ProviderError::Memory { needs, of, .. } = cause(&error) else {
            panic!("{error}");
        };
        assert_eq!(*needs, (2 << 30) + 1);
        assert!(of.ends_with(&format!("networks {}", left + 1)), "{of}");

        let host = host.description().unwrap();
        fit_networks(&host, 2 << 30).unwrap();
        fit_networks(&host, (2 << 30) + 1).unwrap_err();
    }

    /// A device's own memory has its store and its rows, and for the model's, what the others make for it. What is copied through the host's
    /// isn't there.
    #[test]
    fn a_device_takes_as_much_of_its_own_memory_as_it_may_and_no_more() {
        let host = Host::local("desk");
        let [gpu, card] =
            ["gpu", "card"].map(|name| host.device(name).driven_by(MadeUp(0)).own_memory_gib(1));
        let of = |device: &Device<MadeUp, InMemory>, [store, rows]: [usize; 2]| Room {
            rows,
            results: 500,
            copies: GIB,
            ..Room::of_store(device.reference().id(), [1, store], None)
        };
        for (more, fits) in [(0, true), (1, false)] {
            let rooms = [
                of(&gpu, [GIB - 1000, 0]),
                of(&card, [GIB - 100 + more, 100]),
            ];
            let error = match fit(&rooms, 0) {
                Ok(()) => {
                    assert!(fits);
                    continue;
                }
                Err(error) => error,
            };
            assert_eq!(
                cause::<ProviderError>(&error),
                &ProviderError::OwnMemory {
                    device: "desk.card".into(),
                    has: 1 << 30,
                    needs: (1 << 30) + 1,
                    of: "desk.card 1073741825".into(),
                }
            );
            assert!(!fits);
        }

        let error = fit(&[of(&gpu, [GIB - 999, 0]), of(&card, [1, 1])], 0).unwrap_err();
        assert_matches!(
            cause(&error),
            ProviderError::OwnMemory { device, of, .. }
                if device == "desk.gpu" && of == "desk.gpu 1073741325, desk.card 500"
        );
    }

    /// Two stores don't record in one file, whatever the host says of its memory.
    #[test]
    fn stores_record_in_files_of_their_own() {
        let host = Host::local("desk");
        let recording = |name, path: &str| Room {
            records: Some(path.into()),
            ..room(&host, name, false, [1; 3])
        };
        fit(&[recording("gpu", "a"), recording("cores", "b")], 0).unwrap();
        let error = fit(&[recording("arc", "a"), recording("card", "a")], 0).unwrap_err();
        assert_matches!(
            cause(&error),
            ProviderError::Recorded { one, other, .. } if one == "desk.arc" && other == "desk.card"
        );
    }

    /// A host that doesn't say what it may use holds its devices to nothing.
    #[test]
    fn a_host_may_leave_its_memory_unsaid() {
        let host = Host::local("desk");
        fit(&[room(&host, "gpu", false, [usize::MAX, 1, 1])], 0).unwrap();
        fit(&[], 0).unwrap();
    }
}
