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
//! A worker joins the host that leads instead, which says what networks they connect, and takes part in what it starts
//! ([`run_once`](Worker::run_once)):
//!
//! ```ignore
//! let shelf = Host::local("shelf").memory_gib(40);
//! shelf.port("left").offers(Rdma::device("rdma_en5")).leads_to(&Host::remote("desk"));
//!
//! let served = Worker::on(&shelf)
//!     .connecting(JacclRouted)
//!     .serving(&gpu, experts)
//!     .with_settings(settings)
//!     .run_once(Join::to("192.168.1.10:7000"))?;
//! ```
//!
//! One without a service passes on what others say, and needs no device.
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
//! # fn dense(tensors: Tensors<'_, Checkpoint<Vec<u8>>>) {
//! let experts = ServedExperts::of_model::<MadeUp>(tensors.stored_as::<Dense>());
//! # }
//! ```

mod experts;
mod joining;

use std::{sync::Arc, time::Instant};

use rheon_cluster::{Device, DeviceId, DeviceRef, Host, InMemory, Local, join::Join};
use rheon_core::{
    Error,
    prepare::{Hold as _, Prepare},
};
use rheon_devices::{Devices, Opens};
use rheon_settings::{Sections as _, Settings};

use self::joining::{Part, closed, finished};
use super::{
    BuildError, BuildResult,
    ending::{failed, lose},
    joined::told::{self, Says},
    link::{MakeServing, ServingLink},
    network::{Connected, Connects, ConnectsOn, KindError, Linked, NetworkWork},
    opened, sections,
};
use crate::{migrate, ranks::SHUTDOWN};

pub use experts::{ModelFiles, ReadyExperts, Served, ServedExperts, ServedModel, ServedSettings};

/// What a worker does on a device for another host.
///
/// It is made in steps. All that it knows of itself comes first, so that a file that can't be read fails before anybody waits for it. Then
/// it serves over the link that is made. Once that has closed it finishes, however serving went.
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
    /// It, before it serves and while it does.
    type Ready;
    /// What it did. It holds nothing of the device: its backend ends before this is given.
    type Did;

    /// Reads its settings: those that `device` has of its own, at `devices.{its name}`, over the host's
    /// ([`Settings::over`](rheon_settings::Settings::over)) where they are the device's to say.
    fn settings(&self, settings: &mut Settings, device: &DeviceId) -> BuildResult<Self::Settings>;

    /// Gets ready, but for what only whoever asks can tell.
    fn prepare(
        self,
        on: &ServiceDevice<'_, B>,
        settings: &Self::Settings,
    ) -> BuildResult<Self::Ready>;

    /// Serves over `link` until whoever asks stops. If it fails, the link is aborted, so that nobody waits for it.
    fn serve<L: ServingLink<B>>(
        ready: &mut Self::Ready,
        on: &ServiceDevice<'_, B>,
        link: &L,
        settings: &Self::Settings,
    ) -> BuildResult<()>;

    /// Lets go of what it has, once the link has closed, and says what it did. It is asked also if serving failed, or the link couldn't be
    /// made, which is then told rather than its own failure. In a start that asks nothing of it, what is ready is dropped instead.
    fn finish(ready: Self::Ready) -> BuildResult<Self::Did>;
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

/// A host that works for others, with what it does, `S`, and the kinds of network that it connects, `K`.
pub struct Worker<S = Idle, K = Unconnected> {
    host: Host<Local>,
    serves: S,
    kinds: K,
    settings: Settings,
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
}

impl Worker {
    /// On `host`, the one that this program runs on.
    pub fn on(host: &Host<Local>) -> Self {
        Self {
            host: host.clone(),
            serves: Idle,
            kinds: Unconnected,
            settings: Settings::default(),
        }
    }
}

impl<K> Worker<Idle, K> {
    /// With `service` on `device`, one of the host's, which is opened as it runs.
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
        }
    }
}

impl<S> Worker<S> {
    /// Connects networks of the kinds `kinds` to other hosts, the preferred first: a transport's, such as `JacclRouted`, or a tuple of them
    /// ([`Connects`]).
    pub fn connecting<K: Connects>(self, kinds: K) -> Worker<S, K> {
        Worker {
            host: self.host,
            serves: self.serves,
            kinds,
            settings: self.settings,
        }
    }
}

impl<S, K> Worker<S, K> {
    /// Each part reads its own of `settings`, and has its defaults for what they don't give.
    #[must_use]
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.settings = settings;
        self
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
    let mut ready = service.prepare(&on, settings)?;
    // It goes before what is ready, also if serving panics, so that nobody waits while that lets go.
    let link = match link.serving(backend, linking) {
        Ok(link) => link,
        Err(error) => {
            drop(S::finish(ready));
            return Err(error.into());
        }
    };

    let served = serve::<B, S, _>(&mut ready, &on, link, settings, |_| ());
    let did = S::finish(ready);
    served?;
    did
}

/// Has the service that is `ready` on `on` serve over `link`, and closes that. If it fails, `fails` is told first, and the link is aborted before
/// it closes.
fn serve<B: Prepare, S: Service<B>, L: ServingLink<B>>(
    ready: &mut S::Ready,
    on: &ServiceDevice<'_, B>,
    link: L,
    settings: &S::Settings,
    fails: impl FnOnce(&BuildError),
) -> BuildResult<()> {
    let served = S::serve(ready, on, &link, settings);
    if let Err(error) = &served {
        fails(error);
        link.abort(&error.to_string());
    }
    let closed = link.close(Some(Instant::now() + SHUTDOWN));
    served?;
    Ok(closed?)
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
    pub fn run_once(mut self, join: Join) -> BuildResult<()> {
        migrate::check_replaced(&self.settings)?;
        let settings = &mut self.settings;
        let read = (K::Settings::read(settings)?, settings.section()?);

        let part = Part::of(&self.host, self.kinds, read)?;
        let begun = part.join(&join, &Says::default(), Arc::default())?;
        let networks = begun.forward()?;
        finished(closed(networks, None)?, Ok(()))
    }
}

impl<D: Opens, S, K> Worker<Serves<D, S>, K> {
    /// Joins the leader by `join`, connects the networks that it is told, serves until the leader has ended the start, and says what the service
    /// did: none if nothing was asked of it, which its host may still have been needed for. The device is opened and the service gets ready
    /// first; then it waits for the leader for as long as it takes. If the start is lost, it says for what first.
    #[expect(clippy::needless_pass_by_value, reason = "a step's value")]
    pub fn run_once<Did>(self, join: Join) -> BuildResult<Option<Did>>
    where
        S: Service<D::Backend, Did = Did>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend>>,
    {
        let Serves { device, service } = self.serves;
        let (id, mut settings) = (device.id(), self.settings);
        check_own(&self.host, id)?;
        migrate::check_replaced(&settings)?;
        let own = service.settings(&mut settings, id)?;
        let preparing = sections::of_device::<D::Backend>(&mut settings, id, S::EXPERTS)?;
        let read = (K::Settings::read(&mut settings)?, settings.section()?);
        let part = Part::of(&self.host, self.kinds, read)?;

        let mut made = opened(&device, &preparing)?;
        made.1.outlast(id);
        let work = Arc::<NetworkWork>::default();
        made.1.ends(id, Arc::clone(&work));
        started(made, id, (service, &own), (part, &join, work))
    }
}

/// What `service` did, with its `settings`, in the next start that the leader begins, on the device `id`: none if it was asked nothing. The start
/// is finished last, once the device has ended.
fn started<B, S, K>(
    (prepared, devices): (Arc<B>, Devices),
    id: &DeviceId,
    (service, settings): (S, &S::Settings),
    (part, join, work): (Part<K>, &Join, Arc<NetworkWork>),
) -> BuildResult<Option<S::Did>>
where
    B: Prepare,
    S: Service<B>,
    K: ConnectsOn<B, Link: ServingLink<B>>,
{
    // Let go of before the devices, however this ends.
    let backend = prepared;
    let mut on = ServiceDevice {
        backend: &backend,
        id,
        rows: None,
        networks: 0,
    };
    let mut ready = service.prepare(&on, settings)?;
    let says = Says {
        services: vec![told::Serves {
            device: id.name(),
            service: S::NAME.to_owned(),
        }],
    };
    let begun = part.join(join, &says, work)?;
    let (rows, asked) = (begun.rows, begun.is_asked());
    let connected = begun.connect(&backend);
    let Connected {
        networks,
        mut links,
    } = match connected {
        Ok(connected) => connected,
        Err(error) => {
            // What connecting failed with comes before what letting go makes of it.
            if asked {
                drop(S::finish(ready));
            }
            return Err(error);
        }
    };
    (on.rows, on.networks) = (Some(rows), networks.keeps());

    // It is asked by the leader alone, over one link, or nothing is asked of it. Every host hears of a failure before this one lets go of
    // anything.
    let mut own = None;
    let served = match (links.pop(), links.is_empty()) {
        (None, _) => {
            drop(ready);
            Ok(None)
        }
        (
            Some(Linked {
                link, asks: false, ..
            }),
            true,
        ) => {
            let fails = |error: &BuildError| own = Some(lose(&networks, error));
            let served = serve::<B, S, _>(&mut ready, &on, link, settings, fails);
            // Its own failure comes before what letting go makes of it.
            let did = S::finish(ready);
            served.and(did).map(Some)
        }
        (Some(_), _) => {
            drop((links, S::finish(ready)));
            Err(Error::contract(KindError::Talks).into())
        }
    };
    let did = match served {
        Ok(did) => did,
        Err(error) => {
            let own = own.unwrap_or_else(|| lose(&networks, &error));
            return Err(failed(networks, own, error));
        }
    };

    let until = did.is_some().then(|| Instant::now() + SHUTDOWN);
    let start = closed(networks, until)?;
    drop(backend);
    finished(start, devices.finish().map(|()| did).map_err(Into::into))
}
