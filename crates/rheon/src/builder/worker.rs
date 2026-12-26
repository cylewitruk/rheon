//! A host that works for another: a [`Worker`] has a [`Service`] on one of its devices, over a link to whoever asks it. [`ServedExperts`] is
//! rheon's own: a model's experts, run for the host that runs the model.
//!
//! ```ignore
//! let shelf = Host::local("shelf").memory_gib(40);
//! let gpu = shelf.device("gpu").driven_by(Metal).host_memory();
//!
//! let experts = ServedExperts::of_model::<M>(tensors.stored_as::<Affine>()).without_guesses();
//! let served = Worker::on(&shelf)
//!     .serving(&gpu, experts)
//!     .with_settings(settings)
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
//!     .connecting(JacclRouted)
//!     .serving(&gpu, experts)
//!     .with_settings(settings)
//!     .on_session_ended(|ended| match ended {
//!         SessionEnded::Served(did) => println!("{} requests", did.answered),
//!         SessionEnded::Unasked => println!("nothing was asked of it"),
//!         SessionEnded::Refused(why) | SessionEnded::Lost(why) => eprintln!("{why}"),
//!     })
//!     .start(Join::to("192.168.1.10:7000"))?;
//! worker.wait()?;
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

use std::{sync::Arc, time::Instant};

use rheon_cluster::{Device, DeviceId, DeviceRef, Host, InMemory, Local, join::Join};
use rheon_core::{
    Error,
    prepare::{Hold as _, Prepare},
};
use rheon_devices::Opens;
use rheon_settings::{Sections as _, Settings};

use self::{
    joining::Part,
    sessions::{Checked, Passes, Ready, Works, started},
};
use super::{
    BuildError, BuildResult,
    link::{MakeServing, ServingLink},
    network::{Connects, ConnectsOn},
    opened, sections,
};
use crate::{migrate, ranks::SHUTDOWN};

pub use experts::{
    ModelFiles, ReadyExperts, Served, ServedExperts, ServedModel, ServedSettings, ServingExperts,
};
pub use sessions::{HearsEnds, SessionEnded, Unheard, WorkerHandle};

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
pub trait Service<B: Prepare>: Sized {
    /// What a leader asks for it by.
    const NAME: &'static str;

    /// Whether the device is prepared to run experts, beside whose store it keeps freed memory.
    const EXPERTS: bool = false;

    /// What it reads of the settings.
    type Settings;
    /// What it keeps from one time that it is asked to the next. It holds nothing of the device.
    type Ready;
    /// What it has while it is asked: all that works on the device.
    type Serving;
    /// What it did. It holds nothing of the device: its backend ends before this is given.
    type Did;

    /// Reads its settings: those that `device` has of its own, at `devices.{its name}`, over the host's
    /// ([`Settings::over`](rheon_settings::Settings::over)) where they are the device's to say.
    fn settings(&self, settings: &mut Settings, device: &DeviceId) -> BuildResult<Self::Settings>;

    /// Reads all that it needs to know of itself. Asked once.
    fn prepare(self, settings: &Self::Settings) -> BuildResult<Self::Ready>;

    /// Gets ready to serve, but for what only whoever asks can tell, who waits meanwhile. If it fails, that is what they hear.
    fn begin(
        ready: &Self::Ready,
        on: &ServiceDevice<'_, B>,
        settings: &Self::Settings,
    ) -> BuildResult<Self::Serving>;

    /// Serves over `link` until whoever asks stops. If it fails, the link is aborted, so that nobody waits for it.
    fn serve<L: ServingLink<B>>(
        ready: &Self::Ready,
        serving: &mut Self::Serving,
        on: &ServiceDevice<'_, B>,
        link: &L,
        settings: &Self::Settings,
    ) -> BuildResult<()>;

    /// Lets go of what it began, once the link has closed, and says what it did. It is asked also if serving failed, which is then told rather
    /// than its own failure.
    fn finish(serving: Self::Serving) -> BuildResult<Self::Did>;
}

/// The device that a service works on.
pub struct ServiceDevice<'a, B> {
    /// Its backend, prepared.
    pub backend: &'a Arc<B>,
    /// Which it is, and how its host describes it.
    pub id: &'a DeviceId,
    /// Rows of the longest step that it is asked for, if that is known: once it serves in a start that a leader began.
    pub rows: Option<usize>,
    /// Bytes of its host's memory that the host's networks keep, as far as that is known.
    pub networks: u64,
}

/// A host that works for others, with what it does, `S`, the kinds of network that it connects, `K`, and what hears how each of its sessions
/// ended, `E`.
pub struct Worker<S = Idle, K = Unconnected, E = Unheard> {
    host: Host<Local>,
    serves: S,
    kinds: K,
    settings: Settings,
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
}

impl Worker {
    /// On `host`, the one that this program runs on.
    pub fn on(host: &Host<Local>) -> Self {
        Self {
            host: host.clone(),
            serves: Idle,
            kinds: Unconnected,
            settings: Settings::default(),
            ended: Unheard,
        }
    }
}

impl<K> Worker<Idle, K> {
    /// With `service` on `device`, one of the host's, which is opened for as long as something is asked of it.
    pub fn serving<D: Opens, S>(
        self,
        device: &Device<D, InMemory>,
        service: S,
    ) -> Worker<Serves<D, S>, K> {
        Worker {
            host: self.host,
            serves: Serves {
                device: device.reference(),
                service,
            },
            kinds: self.kinds,
            settings: self.settings,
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
            settings: self.settings,
            ended: self.ended,
        }
    }
}

impl<S, K, E> Worker<S, K, E> {
    /// Each part reads its own of `settings`, and has its defaults for what they don't give.
    #[must_use]
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.settings = settings;
        self
    }

    fn heard_by<F>(self, ended: F) -> Worker<S, K, F> {
        Worker {
            host: self.host,
            serves: self.serves,
            kinds: self.kinds,
            settings: self.settings,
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
        let (id, mut settings) = (device.id(), self.settings);
        check_own(&self.host, id)?;
        migrate::check_replaced(&settings)?;
        let own = service.settings(&mut settings, id)?;
        let preparing = sections::of_device::<D::Backend>(&mut settings, id, S::EXPERTS)?;
        let linking = L::Settings::read(&mut settings)?;

        let (prepared, mut devices) = opened(&device, &preparing)?;
        // A read that a store issued may still be there when the service has gone.
        devices.outlast(id);
        // Let go of before them, also if serving panics.
        let backend = prepared;
        let did = served::<_, S, L>(&backend, id, (service, &own), (link, &linking));
        drop(backend);
        let ended = devices.finish();
        let did = did?;
        ended?;
        Ok(did)
    }
}

/// What `service` did on `backend`, that of the device `id`, over the link that `link` makes, each with its settings.
fn served<B: Prepare, S: Service<B>, L: MakeServing<B>>(
    backend: &Arc<B>,
    id: &DeviceId,
    (service, settings): (S, &S::Settings),
    (link, linking): (L, &L::Settings),
) -> BuildResult<S::Did> {
    let on = ServiceDevice {
        backend,
        id,
        rows: None,
        networks: 0,
    };
    let ready = service.prepare(settings)?;
    let link = link.serving(backend, linking)?;
    serve::<B, S, _>(&ready, &on, link, settings, |_| ())
}

/// What the service that is `ready` did over `link` on `on`, once it has closed that and let go. If it fails, `fails` is told first, and the link
/// is aborted before it closes.
fn serve<B: Prepare, S: Service<B>, L: ServingLink<B>>(
    ready: &S::Ready,
    on: &ServiceDevice<'_, B>,
    link: L,
    settings: &S::Settings,
    fails: impl FnOnce(&BuildError),
) -> BuildResult<S::Did> {
    let (mut begun, failed) = match S::begin(ready, on, settings) {
        Ok(serving) => (Some(serving), None),
        Err(error) => (None, Some(error)),
    };
    // It goes before what was begun, also if serving panics, so that nobody waits while that lets go.
    let link = link;
    let served = match &mut begun {
        Some(serving) => S::serve(ready, serving, on, &link, settings),
        None => failed.map_or(Ok(()), Err),
    };
    if let Err(error) = &served {
        fails(error);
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
    fn checked(mut self) -> Checked<Passes, K, E> {
        migrate::check_replaced(&self.settings)?;
        let settings = &mut self.settings;
        let read = (K::Settings::read(settings)?, settings.section()?);
        let part = Part::of(&self.host, self.kinds, read)?;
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
    /// This returns once what is wrong on this host alone is ruled out: its settings, its device, which is opened for that, and what the
    /// service reads of itself. Between sessions it holds no device and no network. It goes on after any that is lost, whoever's failure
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
        let (id, mut settings) = (device.id(), self.settings);
        check_own(&self.host, id)?;
        migrate::check_replaced(&settings)?;
        let own = service.settings(&mut settings, id)?;
        let preparing = sections::of_device::<D::Backend>(&mut settings, id, S::EXPERTS)?;
        let read = (K::Settings::read(&mut settings)?, settings.section()?);
        let part = Part::of(&self.host, self.kinds, read)?;

        let (backend, devices) = opened(&device, &preparing)?;
        drop(backend);
        devices.finish()?;
        let works = Works {
            ready: service.prepare(&own)?,
            settings: own,
            device,
            preparing,
        };
        Ok((Ready { part, works }, self.ended))
    }
}
