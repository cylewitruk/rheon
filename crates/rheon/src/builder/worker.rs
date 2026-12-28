//! A host that works for another: a [`Worker`] has a [`Service`] on one of its devices, over a link to whoever asks it. [`ServedExperts`] is
//! rheon's own: a model's experts, run for the host that runs the model.
//!
//! ```ignore
//! let shelf = Host::local("shelf").memory_gib(40);
//! let gpu = shelf.device("gpu").driven_by(Metal::new()).host_memory();
//!
//! let experts = ServedExperts::of_model::<M>(tensors.stored_as::<Affine>()).cached_in(EqualSlots::with_room(gib(30)));
//! let served = Worker::on(&shelf)
//!     .serving(&gpu, experts)
//!     .run_over(link)?;
//! ```
//!
//! A worker joins the host that leads instead, which says what networks they connect. Its part in one start of that host's engine is a
//! *session*, from when the engine is built until it finishes or fails. A worker that is [started](Worker::start) goes from one session to the
//! next, so that whoever leads can be started again, on a thread of its own:
//!
//! ```ignore
//! let shelf = Host::local("shelf").memory_gib(40);
//! shelf.port("left").offers(Rdma::device("rdma_en5")).leads_to(&Host::remote("desk"));
//!
//! let worker = Worker::on(&shelf)
//!     .connecting(JacclRouted::new())
//!     .serving(&gpu, experts)
//!     .on_session_ended(|ended| match ended {
//!         SessionEnded::Served(did) => println!("{} requests", did.answered),
//!         SessionEnded::Unasked => println!("nothing was asked of it"),
//!         SessionEnded::Refused(why) | SessionEnded::Lost(why) => eprintln!("{why}"),
//!     })
//!     .start(Join::to("192.168.1.10:7000"))?;
//! worker.wait()?;
//! ```
//!
//! A host may have several services, on devices of whatever kinds, given one after another. They share the host's link to whoever asks, and each
//! that is asked serves on a thread of its own. What a session gives then is a list, of what each did ([`ServiceDid`]):
//!
//! ```ignore
//! let tower = Host::local("tower").memory_gib(24);
//! let nvidia = tower.device("nvidia").driven_by(Cuda::ordinal(0)).own_memory_gib(7);
//! let arc = tower.device("arc").driven_by(Vulkan::ordinal(0)).host_memory();
//!
//! let worker = Worker::on(&tower)
//!     .connecting(JacclRouted::new())
//!     .serving(&nvidia, experts(6))
//!     .serving(&arc, experts(16))
//!     .on_session_ended(|ended| {
//!         if let SessionEnded::Served(did) = ended {
//!             did.iter().for_each(|did| println!("{}: {}", did.name, did.report));
//!         }
//!     })
//!     .start(Join::to("192.168.1.10:7000"))?;
//! ```
//!
//! It runs until its handle [stops](WorkerHandle::stop) it, or goes. [`run_once`](Worker::run_once) takes part in one session, on the caller's
//! thread, and gives what the service did. A worker without a service passes on what others say, and needs no device.
//!
//! What a worker is asked it is told by whoever asks: which experts it runs, and by which number it is known. It has no text, and says
//! nothing of who runs what.
//!
//! The device is one that a driver opens and whose memory is said, as an engine's. Another host's isn't:
//!
//! ```compile_fail,E0308
//! # use rheon::{builder::Worker, cluster::Host};
//! # fn serving<S>(experts: S) {
//! let shelf = Host::local("shelf");
//! let worker = Worker::on(&shelf).serving(&Host::remote("tower").device("gpu"), experts);
//! # }
//! ```
//!
//! Each of several services needs networks that its own device's backend can use, as it may be the only one that is asked:
//!
//! ```compile_fail,E0277
//! # use rheon::{builder::{Opens, Service, ServingLink, Worker, network::ConnectsOn}, cluster::{Device, InMemory, join::Join}};
//! # use rheon::cpu::{Backend, Cpu};
//! # fn unconnected<K, D: Opens, S>(kinds: K, cores: &Device<Cpu, InMemory>, gpu: &Device<D, InMemory>, services: (S, S), join: Join)
//! # where
//! #     K: ConnectsOn<Backend, Link: ServingLink<Backend> + Sync>,
//! #     S: Service<Backend, Ready: Sync> + Service<D::Backend, Ready: Sync>,
//! # {
//! let worker = Worker::on(&cores.host()).connecting(kinds);
//! let did = worker.serving(cores, services.0).serving(gpu, services.1).run_once(join);
//! # }
//! ```
//!
//! And each has to run what it serves:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, builder::{Opens, ServedExperts, ServingLink, Worker, network::ConnectsOn, store::EqualSlots}, testing::MadeUpRouted};
//! # use rheon::{cluster::{Device, InMemory, join::Join}, cpu::{Backend, Cpu}, family::Tensors, safetensors::Checkpoint};
//! # fn unable<K, D: Opens>(kinds: K, cores: &Device<Cpu, InMemory>, gpu: &Device<D, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>, join: Join)
//! # where
//! #     K: ConnectsOn<Backend, Link: ServingLink<Backend> + Sync> + ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>,
//! # {
//! # let tensors = tensors.stored_as::<Dense>();
//! let experts = || ServedExperts::of_model::<MadeUpRouted>(tensors.clone()).cached_in(EqualSlots::with_slots(8));
//! let worker = Worker::on(&cores.host()).connecting(kinds);
//! let did = worker.serving(cores, experts()).serving(gpu, experts()).run_once(join);
//! # }
//! ```
//!
//! A dense model has no experts to serve:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, builder::ServedExperts, family::Tensors, safetensors::Checkpoint, testing::MadeUp};
//! # fn dense(tensors: Tensors<Checkpoint<Vec<u8>>>) {
//! let experts = ServedExperts::of_model::<MadeUp>(tensors.stored_as::<Dense>());
//! # }
//! ```

mod experts;
mod joining;
mod sessions;
mod several;

use std::{
    fmt,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use rheon_cluster::{Device, DeviceId, DeviceRef, Host, InMemory, Local, join::Join};
use rheon_core::{Backend, Error, Result};
use rheon_devices::{Hold as _, Opens, Purpose};
use serde_json::Value;

use self::{
    joining::Part,
    sessions::{Checked, Passes, Ready, Works, started},
    several::Several,
};
use super::{
    BuildError, BuildResult,
    joined::Waits,
    link::{MakeServing, ServingLink},
    network::{Connects, ConnectsOn},
    opened,
    provider::{self, Room},
};
use crate::ranks::SHUTDOWN;

pub use experts::{ModelFiles, ReadyExperts, Served, ServedExperts, ServedModel, ServingExperts};
pub use sessions::{HearsEnds, SessionEnded, Unheard, WorkerHandle};
pub use several::{ServeOver, ServiceDid, Services};

/// What a worker does on a device for another host.
///
/// It is done in steps. All that it knows of itself comes first, and is kept for as long as the worker goes on, so that a file that can't be
/// read fails before anybody waits for it. Each time that it is asked, it [begins](Self::begin) what it has for that alone once there is a
/// link, serves over that, and lets go again ([`finish`](Self::finish)).
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a service on a device of the backend `{B}`",
    label = "given to `Worker::serving`",
    note = "`ServedExperts` is one, of a model with routed experts that ranks can compare, on a backend that runs them (`ExpertBackend`)"
)]
pub trait Service<B: Backend>: Sized {
    /// What a leader asks for it by.
    const NAME: &'static str;

    /// What the device is opened for.
    const PURPOSE: Purpose = Purpose::Model;

    /// What it keeps from one time that it is asked to the next. It holds nothing of the device.
    type Ready;
    /// What it has while it is asked: all that works on the device.
    type Serving;
    /// What it did. It holds nothing of the device: its backend ends before this is given.
    type Did;

    /// Reads all that it needs to know of itself. Asked once.
    fn prepare(self) -> BuildResult<Self::Ready>;

    /// Gets ready to serve, but for what only whoever asks can tell, who waits meanwhile. If it fails, that is what they hear.
    fn begin(ready: &Self::Ready, on: &ServiceDevice<'_, B>) -> BuildResult<Self::Serving>;

    /// Serves over `link` until whoever asks stops. If it fails, the link is aborted, so that nobody waits for it.
    fn serve<L: ServingLink<B>>(
        ready: &Self::Ready,
        serving: &mut Self::Serving,
        on: &ServiceDevice<'_, B>,
        link: &L,
    ) -> BuildResult<()>;

    /// Lets go of what it began, once the link has closed, and says what it did. It is asked also if serving failed, which is then told rather
    /// than its own failure.
    fn finish(serving: Self::Serving) -> BuildResult<Self::Did>;

    /// What it `did`, for the report of the engine that asked for it, which hears it as a session ends in order. By default nothing.
    fn report(did: &Self::Did) -> Value {
        let _ = did;
        Value::Null
    }
}

/// The device that a service works on.
pub struct ServiceDevice<'a, B> {
    /// Its backend, prepared.
    pub backend: &'a Arc<B>,
    /// Which it is, and how its host describes it.
    pub id: &'a DeviceId,
    /// Rows of the longest step that it is asked for, if that is known: once it serves in a start that a leader began.
    pub rows: Option<usize>,
    held: &'a Held,
}

/// What is taken of a host's memory for services.
#[derive(Debug, Default)]
struct Held {
    /// Bytes that the host's networks keep, as far as that is known.
    networks: u64,
    /// By the services that serve at the same time, so far.
    rooms: Mutex<Vec<Room>>,
}

impl Held {
    /// Nothing yet, beside the `networks` bytes that the host's networks keep.
    fn beside(networks: u64) -> Self {
        Self {
            networks,
            ..Self::default()
        }
    }
}

impl<B> ServiceDevice<'_, B> {
    /// Says that the service is about to take `room` on this device and its host, for as long as it serves. Fails if that is more than there
    /// is, beside what the host's networks keep and what its other services have said, or if two record in one file. Of the host's memory it is
    /// known only in a start that a leader began.
    pub fn holds(&self, room: Room) -> Result<()> {
        let mut rooms = (self.held.rooms.lock()).unwrap_or_else(PoisonError::into_inner);
        rooms.push(room);
        let fits = match self.rows {
            Some(_) => provider::fit(&rooms, self.held.networks),
            None => provider::fit_own(&rooms),
        };
        if fits.is_err() {
            // It isn't taken, and the service may ask for less.
            rooms.pop();
        }
        fits
    }
}

/// A host that works for others, with what it does, `S`, the kinds of network that it connects, `K`, and what hears how each of its sessions
/// ended, `E`.
pub struct Worker<S = Idle, K = Unconnected, E = Unheard> {
    host: Host<Local>,
    serves: S,
    kinds: K,
    /// Within which its networks have to be connected.
    connect: Duration,
    ended: E,
}

/// No kind of network yet.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unconnected;

/// Nothing to do yet.
pub struct Idle;

/// The service `S` on the device that `D` drives.
pub struct Serves<D, S> {
    device: DeviceRef<D>,
    service: S,
}

impl<D: Opens, S> Serves<D, S> {
    /// `service` on `device`, for a [list](Worker::serving_each) of them.
    pub fn on(device: &Device<D, InMemory>, service: S) -> Self {
        Self {
            device: device.reference(),
            service,
        }
    }
}

/// The services `A`, and `C` after them.
pub struct Beside<A, C>(A, C);

/// What a worker serves, to which more can be added.
pub trait Adds {
    /// It, with `T` after it.
    type With<T>;

    /// Adds `more` after it.
    fn with<T>(self, more: T) -> Self::With<T>;
}

impl Adds for Idle {
    type With<T> = T;

    fn with<T>(self, more: T) -> T {
        more
    }
}

impl<D, S> Adds for Serves<D, S> {
    type With<T> = Beside<Self, T>;

    fn with<T>(self, more: T) -> Beside<Self, T> {
        Beside(self, more)
    }
}

impl<A, C> Adds for Beside<A, C> {
    type With<T> = Beside<Self, T>;

    fn with<T>(self, more: T) -> Beside<Self, T> {
        Beside(self, more)
    }
}

/// What a worker can't do.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WorkerError {
    /// The device is another host's, though that may have the same name.
    #[error("device {device} isn't one of the host {host} that the worker is on")]
    Host {
        /// The device, by its host's name and its own.
        device: String,
        /// The worker's host.
        host: String,
    },
    /// Networks that couldn't be let go of. Something may still be at work in each for as long as the process lives.
    #[error("can't let go of {}, so this worker can't go on: its program is to be started again", .0.join(", "))]
    Held(Vec<String>),
    /// Whoever asks couldn't tell two services apart.
    #[error("device {device} is given {service} to serve twice")]
    Twice {
        /// The device.
        device: String,
        /// The service's name.
        service: &'static str,
    },
    /// The leader asks for one service twice.
    #[error("the leader asks for {service} on device {device} twice")]
    Again {
        /// What it calls the device.
        device: String,
        /// The service's name.
        service: String,
    },
    /// The leader asks for what this worker didn't say that it gives.
    #[error("the leader asks for {service} on device {device}, which this worker doesn't serve")]
    Unknown {
        /// What it calls the device.
        device: String,
        /// The service's name.
        service: String,
    },
}

/// What one of several services of a worker failed with.
#[derive(Debug, thiserror::Error)]
#[error("{}: {source}", Self::called(.device, .service))]
pub struct ServiceError {
    /// The device that it is on.
    pub device: String,
    /// Its name.
    pub service: &'static str,
    /// Why it failed.
    pub source: BuildError,
}

impl ServiceError {
    /// What a service is called where it fails.
    fn called(device: &impl fmt::Display, service: &str) -> String {
        format!("device {device}: {service}")
    }
}

impl Worker {
    /// On `host`, the one that this program runs on.
    pub fn on(host: &Host<Local>) -> Self {
        Self {
            host: host.clone(),
            serves: Idle,
            kinds: Unconnected,
            connect: Waits::default().connect,
            ended: Unheard,
        }
    }
}

impl<W: Adds, K> Worker<W, K> {
    /// With `service` on `device`, one of the host's, which is opened for as long as something is asked of it. Said again, the worker has both:
    /// another device, of whatever kind, or another service on the same one.
    pub fn serving<D: Opens, S>(
        self,
        device: &Device<D, InMemory>,
        service: S,
    ) -> Worker<W::With<Serves<D, S>>, K> {
        Worker {
            host: self.host,
            serves: self.serves.with(Serves::on(device, service)),
            kinds: self.kinds,
            connect: self.connect,
            ended: self.ended,
        }
    }

    /// With each of `services`, beside those that it has: for a program that learns only as it runs how many there are. There may be none.
    pub fn serving_each<D, S>(
        self,
        services: Vec<Serves<D, S>>,
    ) -> Worker<Beside<W, Vec<Serves<D, S>>>, K> {
        Worker {
            host: self.host,
            serves: Beside(self.serves, services),
            kinds: self.kinds,
            connect: self.connect,
            ended: self.ended,
        }
    }
}

impl<S, E> Worker<S, Unconnected, E> {
    /// Connects networks of the kinds `kinds` to other hosts, the preferred first: a transport's, such as `JacclRouted`, or a tuple of them
    /// ([`Connects`]).
    pub fn connecting<K: Connects>(self, kinds: K) -> Worker<S, K, E> {
        Worker {
            host: self.host,
            serves: self.serves,
            kinds,
            connect: self.connect,
            ended: self.ended,
        }
    }
}

impl<S, K: Connects, E> Worker<S, K, E> {
    /// Loses a session unless this host's networks are connected within `limit`, once it has begun; 5 minutes unless told otherwise, and
    /// a century at the most.
    #[must_use]
    pub const fn with_connect_limit(mut self, limit: Duration) -> Self {
        self.connect = limit;
        self
    }
}

impl<S, K, E> Worker<S, K, E> {
    fn heard_by<F>(self, ended: F) -> Worker<S, K, F> {
        Worker {
            host: self.host,
            serves: self.serves,
            kinds: self.kinds,
            connect: self.connect,
            ended,
        }
    }
}

impl<D: Opens, S> Worker<Serves<D, S>> {
    /// Serves over the link that `link` makes ([`MakeServing`]) until whoever asks stops, and says what the service did. The device is opened
    /// and the service gets ready first, then the link is made. Of several failures the service's own is told.
    // `Did` is a parameter so that the compiler explains a service that doesn't fit in `Service`'s words.
    pub fn run_over<L, Did>(self, link: L) -> BuildResult<Did>
    where
        S: Service<D::Backend, Did = Did>,
        L: MakeServing<D::Backend>,
    {
        let Serves { device, service } = self.serves;
        let id = device.id();
        check_own(&self.host, id)?;

        let (prepared, mut devices) = opened(&device, S::PURPOSE)?;
        // A read that a store issued may still be there when the service has gone.
        devices.outlast(id);
        // Let go of before them, also if serving panics.
        let backend = prepared;
        let did = served::<_, S, L>(&backend, id, service, link);
        drop(backend);
        let ended = devices.finish();
        let did = did?;
        ended?;
        Ok(did)
    }
}

/// What `service` did on `backend`, that of the device `id`, over the link that `link` makes.
fn served<B: Backend, S: Service<B>, L: MakeServing<B>>(
    backend: &Arc<B>,
    id: &DeviceId,
    service: S,
    link: L,
) -> BuildResult<S::Did> {
    let held = Held::default();
    let on = ServiceDevice {
        backend,
        id,
        rows: None,
        held: &held,
    };
    let ready = service.prepare()?;
    let link = link.serving(backend)?;
    serve::<B, S, _>(&ready, &on, link, |_| ())
}

/// How something that serves ended otherwise than in order.
#[derive(Clone, Copy)]
enum Fault<'a> {
    Failed(&'a BuildError),
    Panicked,
}

/// Tells a fault to `F`: also that its thread panicked, as this goes.
struct Tells<F: FnMut(Fault<'_>)>(F);

impl<F: FnMut(Fault<'_>)> Drop for Tells<F> {
    fn drop(&mut self) {
        if thread::panicking() {
            (self.0)(Fault::Panicked);
        }
    }
}

/// What the service that is `ready` did over `link` on `on`, once it has closed that and let go. If it fails or panics, `tells` hears so before the
/// link is aborted or goes.
fn serve<B: Backend, S: Service<B>, L: ServingLink<B>>(
    ready: &S::Ready,
    on: &ServiceDevice<'_, B>,
    link: L,
    tells: impl FnMut(Fault<'_>),
) -> BuildResult<S::Did> {
    let tells = Tells(tells);
    let (mut begun, failed) = match S::begin(ready, on) {
        Ok(serving) => (Some(serving), None),
        Err(error) => (None, Some(error)),
    };
    // It goes before what was begun, also if serving panics, so that nobody waits while that lets go; and what tells of that before either.
    let link = link;
    let mut tells = tells;
    let served = match &mut begun {
        Some(serving) => S::serve(ready, serving, on, &link),
        None => failed.map_or(Ok(()), Err),
    };
    if let Err(error) = &served {
        (tells.0)(Fault::Failed(error));
        link.abort(&error.to_string());
    }
    let closed = link.close(Some(Instant::now() + SHUTDOWN));

    let did = begun.map(S::finish);
    served?;
    closed?;
    did.unwrap_or_else(|| unreachable!("it served"))
}

/// Fails unless the device `id` is one of `host`'s own.
fn check_own(host: &Host<Local>, id: &DeviceId) -> BuildResult<()> {
    if host.has(id) {
        return Ok(());
    }
    let device = format!("{}.{}", id.host(), id.name());
    let host = host.name();
    Err(Error::request(WorkerError::Host { device, host }).into())
}

impl<K: Connects> Worker<Idle, K> {
    /// Joins the leader by `join`, passes on what other hosts say over the networks that it is told, and returns once the leader has ended the
    /// start. It waits for the leader for as long as it takes.
    #[expect(clippy::needless_pass_by_value, reason = "a step's value")]
    pub fn run_once(self, join: Join) -> BuildResult<()> {
        let (host, Unheard) = self.checked()?;
        host.once(&join)?;
        Ok(())
    }
}

impl<K: Connects, E> Worker<Idle, K, E> {
    /// Tells `ended` how each session of a worker that was [started](Self::start) ended, on the worker's thread, which goes on once that
    /// returns. So it mustn't wait for its own worker.
    pub fn on_session_ended<F>(self, ended: F) -> Worker<Idle, K, F>
    where
        F: FnMut(SessionEnded<()>) + Send + 'static,
    {
        self.heard_by(ended)
    }

    /// Goes from one session to the next on a thread of its own, passing on what other hosts say, as one [with a service](Self::serving) does.
    pub fn start(self, join: Join) -> BuildResult<WorkerHandle>
    where
        E: HearsEnds<()> + Send + 'static,
    {
        started(join, move || self.checked())
    }

    /// Itself once all that is its own is read, and what hears of its sessions.
    fn checked(self) -> Checked<Passes, K, E> {
        let part = Part::of(&self.host, self.kinds, self.connect)?;
        let works = Passes;
        Ok((Ready { part, works }, self.ended))
    }
}

impl<D: Opens, S, K> Worker<Serves<D, S>, K> {
    /// Takes part in one session: joins the leader by `join`, connects the networks that it is told, serves until the leader has ended the
    /// start, and says what the service did: none if nothing was asked of it, which its host may still have been needed for. That the device
    /// opens, and what the service reads of itself, is seen first; then it waits for the leader for as long as it takes. If the session is
    /// lost, it says for what first.
    #[expect(clippy::needless_pass_by_value, reason = "a step's value")]
    pub fn run_once<Did>(self, join: Join) -> BuildResult<Option<Did>>
    where
        S: Service<D::Backend, Did = Did>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend>>,
    {
        let (host, Unheard) = self.checked()?;
        host.once(&join)
    }
}

impl<D: Opens, S, K, E> Worker<Serves<D, S>, K, E> {
    /// Tells `ended` how each session of a worker that was [started](Self::start) ended, on the worker's thread, which goes on once that
    /// returns. So it mustn't wait for its own worker. Without it a session that fails is followed by the next, and nobody hears.
    pub fn on_session_ended<F>(self, ended: F) -> Worker<Serves<D, S>, K, F>
    where
        S: Service<D::Backend>,
        F: FnMut(SessionEnded<S::Did>) + Send + 'static,
    {
        self.heard_by(ended)
    }

    /// Goes from one session with the leader that it finds by `join` to the next, on a thread of its own, until it is stopped by the handle that
    /// this gives, or can't go on. A session is its part in one start of a leader's engine, from when that is built until it finishes or
    /// fails, whatever number of prompts it answers.
    ///
    /// This returns once what is wrong on this host alone is ruled out: its device, which is opened for that, and what the
    /// service reads of itself. Between sessions it holds no device and no network: the device is opened anew for each that asks something of
    /// it, so its driver has to open it more than once. It goes on after any that is lost, whoever's failure
    /// that was, and ends only if a network or its device can't be let go of.
    pub fn start<Did>(self, join: Join) -> BuildResult<WorkerHandle>
    where
        S: Service<D::Backend, Did = Did> + Send + 'static,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend>>,
        E: HearsEnds<Did> + Send + 'static,
    {
        started(join, move || self.checked())
    }

    /// Itself once all that is its own is read, and what hears of its sessions.
    fn checked(self) -> Checked<Works<D, S>, K, E>
    where
        S: Service<D::Backend>,
        K: Connects,
    {
        let Serves { device, service } = self.serves;
        let id = device.id();
        check_own(&self.host, id)?;
        let part = Part::of(&self.host, self.kinds, self.connect)?;

        let (backend, devices) = opened(&device, S::PURPOSE)?;
        drop(backend);
        devices.finish()?;
        let works = Works {
            ready: service.prepare()?,
            device,
        };
        Ok((Ready { part, works }, self.ended))
    }
}

impl<A, C, K> Worker<Beside<A, C>, K> {
    /// Takes part in one session, as one with a single service does, and says what each service that was asked did, in the order in which they
    /// were given: none if nothing was asked of any.
    #[expect(clippy::needless_pass_by_value, reason = "a step's value")]
    pub fn run_once(self, join: Join) -> BuildResult<Option<Vec<ServiceDid>>>
    where
        Beside<A, C>: Services<Ready: ServeOver<K>>,
        K: Connects,
    {
        let (host, Unheard) = self.checked()?;
        host.once(&join)
    }
}

impl<A, C, K, E> Worker<Beside<A, C>, K, E> {
    /// Tells `ended` how each session of a worker that was [started](Self::start) ended, as one with a single service does, with what each service
    /// that was asked did, in the order in which they were given.
    pub fn on_session_ended<F>(self, ended: F) -> Worker<Beside<A, C>, K, F>
    where
        F: FnMut(SessionEnded<Vec<ServiceDid>>) + Send + 'static,
    {
        self.heard_by(ended)
    }

    /// Goes from one session to the next on a thread of its own, as one with a single service does.
    ///
    /// In each, those services that the leader asks have their devices opened, and serve at the same time. If one fails, the session is lost for
    /// all of them, for what that one says, by its device and its name.
    pub fn start(self, join: Join) -> BuildResult<WorkerHandle>
    where
        Beside<A, C>: Services<Ready: ServeOver<K>> + Send + 'static,
        K: Connects,
        E: HearsEnds<Vec<ServiceDid>> + Send + 'static,
    {
        started(join, move || self.checked())
    }

    /// Itself once all that is its own is read, and what hears of its sessions.
    fn checked<W>(self) -> Checked<Several<W>, K, E>
    where
        Beside<A, C>: Services<Ready = W>,
        W: ServeOver<K>,
        K: Connects,
    {
        let part = Part::of(&self.host, self.kinds, self.connect)?;
        let works = Several::checked(self.serves, &self.host)?;
        Ok((Ready { part, works }, self.ended))
    }
}

#[cfg(all(test, feature = "backend-cpu"))]
mod tests {
    use std::{assert_matches, path::Path};

    use rheon_backend_cpu::{Backend as Cpus, Cpu};
    use rheon_testing::cause;

    use super::{super::provider::ProviderError, *};

    /// With what the networks keep: to the byte, whoever says it last. And no two record in one file.
    #[test]
    fn services_hold_their_hosts_memory_together() {
        let tower = Host::local("tower").memory_gib(1);
        let device = |name: &str| tower.device(name).driven_by(Cpu).host_memory().reference();
        let (one, two) = (device("one"), device("two"));
        let backend = Arc::new(Cpus::new());
        let half = 1 << 29;
        let room = |id: &DeviceId, bytes| Room::of_store(id, [1, bytes], None);

        for over in [0, 1] {
            let held = Held::beside(1024);
            let on = [&one, &two].map(|device| ServiceDevice {
                backend: &backend,
                id: device.id(),
                rows: Some(1),
                held: &held,
            });
            on[0].holds(room(on[0].id, half)).unwrap();
            let last = on[1].holds(room(on[1].id, half - 1024 + over));
            if over == 0 {
                last.unwrap();
                continue;
            }
            let refused = last.unwrap_err();
            assert_matches!(cause(&refused), ProviderError::Memory { needs, of, .. }
                if *needs == (1 << 30) + 1 && of.contains("tower.one ") && of.contains("tower.two "));
            // It isn't taken: less may be.
            on[1].holds(room(on[1].id, half - 1024)).unwrap();
        }

        let held = Held::default();
        let on = |id| ServiceDevice {
            backend: &backend,
            id,
            rows: Some(1),
            held: &held,
        };
        let records = |id| Room::of_store(id, [1, 1], Some(Path::new("uses")));
        on(one.id()).holds(records(one.id())).unwrap();
        let refused = on(two.id()).holds(records(two.id())).unwrap_err();
        assert_matches!(cause(&refused), ProviderError::Recorded { .. });
    }
}
