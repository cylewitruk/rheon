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
//! What a worker is asked it is told by whoever asks: which experts it runs, and by which number it is known. It has no text, and says
//! nothing of who runs what.
//!
//! The device is one that a driver opens and whose memory is said, as an engine's. Another host's isn't:
//!
//! ```compile_fail,E0599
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

use std::{sync::Arc, time::Instant};

use rheon_cluster::{Device, DeviceId, DeviceRef, Host, InMemory, Local};
use rheon_core::{
    Error,
    prepare::{Hold as _, Prepare},
};
use rheon_devices::Opens;
use rheon_settings::{Sections as _, Settings};
use rheon_transport::Serves as _;

use super::{
    BuildResult,
    link::{MakeServing, ServingLink},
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
    /// made, which is then told rather than its own failure.
    fn finish(ready: Self::Ready) -> BuildResult<Self::Did>;
}

/// The device that a service works on.
pub struct ServiceDevice<'a, B> {
    /// Its backend, prepared.
    pub backend: &'a Arc<B>,
    /// Which it is, and how its host describes it.
    pub id: &'a DeviceId,
}

/// A host that works for others, with what it does, `S`.
pub struct Worker<S = Idle> {
    host: Host<Local>,
    serves: S,
    settings: Settings,
}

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
            settings: Settings::default(),
        }
    }

    /// With `service` on `device`, one of the host's, which is opened as it runs.
    pub fn serving<D: Opens, S>(
        self,
        device: &Device<D, InMemory>,
        service: S,
    ) -> Worker<Serves<D, S>> {
        Worker {
            host: self.host,
            serves: Serves {
                device: device.reference(),
                service,
            },
            settings: self.settings,
        }
    }
}

impl<S> Worker<S> {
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
        if !self.host.has(id) {
            let device = format!("{}.{}", id.host(), id.name());
            let host = self.host.name();
            return Err(Error::request(WorkerError::Host { device, host }).into());
        }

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
    let on = ServiceDevice { backend, id };
    let mut ready = service.prepare(&on, settings)?;
    // It goes before what is ready, also if serving panics, so that nobody waits while that lets go.
    let link = match link.serving(backend, linking) {
        Ok(link) => link,
        Err(error) => {
            drop(S::finish(ready));
            return Err(error.into());
        }
    };

    let served = S::serve(&mut ready, &on, &link, settings);
    if let Err(error) = &served {
        link.abort(&error.to_string());
    }
    let closed = link.close(Some(Instant::now() + SHUTDOWN));
    let did = S::finish(ready);
    served?;
    closed?;
    did
}
