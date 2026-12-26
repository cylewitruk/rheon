//! Devices for tests to run a model on.

use std::sync::{Arc, Mutex, PoisonError};

use rheon_cluster::{Device, Driver, Host, InMemory};
use rheon_core::{Backend, Error, Result};
use rheon_devices::{Hold, Opens, Purpose};

use crate::builder::{Worker, worker::Serves};
#[cfg(feature = "backend-cpu")]
use rheon_backend_cpu::Cpu;

/// This host's cores.
#[cfg(feature = "backend-cpu")]
pub fn cores() -> Device<Cpu, InMemory> {
    named("cores", Cpu)
}

/// A device that `driver` drives.
pub fn driven_by<D: Driver>(driver: D) -> Device<D, InMemory> {
    named("gpu", driver)
}

/// A device of this host called `name`.
fn named<D: Driver>(name: &str, driver: D) -> Device<D, InMemory> {
    Host::local("host")
        .device(name)
        .driven_by(driver)
        .host_memory()
}

/// A device that runs on `backend`, which a test made itself, and tuned.
pub fn device_of<B: Backend>(backend: B) -> Device<Given<B>, InMemory> {
    device_keeping(backend, ())
}

/// The same, which keeps `hold` while it is open.
pub fn device_keeping<B: Backend, H: Hold + Send + 'static>(
    backend: B,
    hold: H,
) -> Device<Given<B, H>, InMemory> {
    named("given", Given::new(backend, hold))
}

/// A worker with `service` on `device`, on the host that has it.
pub fn worker<D: Opens, S>(device: &Device<D, InMemory>, service: S) -> Worker<Serves<D, S>> {
    Worker::on(&device.host()).serving(device, service)
}

/// `experts` as `choose` has them: for a test that chooses alike for an engine's and for a worker's.
pub fn chosen<S, N>(experts: S, choose: impl FnOnce(S) -> N) -> N {
    choose(experts)
}

/// Opens a device once, on the backend that it was given, and keeps what it was.
pub struct Given<B, H = ()>(Arc<Mutex<Option<(B, H)>>>);

impl<B, H> Given<B, H> {
    /// Gives `backend`, and `hold` to keep.
    pub fn new(backend: B, hold: H) -> Self {
        Self(Arc::new(Mutex::new(Some((backend, hold)))))
    }
}

impl<B, H> Clone for Given<B, H> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<B, H> Driver for Given<B, H> {
    const NAME: &'static str = "given";
}

impl<B: Backend, H: Hold + Send + 'static> Opens for Given<B, H> {
    type Backend = B;
    type Hold = H;

    /// Fails the second time: a device is opened once.
    fn open(&self, _: Purpose) -> Result<(Arc<B>, H)> {
        let given = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let (backend, hold) = given.ok_or(Error::Abandoned)?;
        Ok((Arc::new(backend), hold))
    }
}

/// Opens a host's cores, and tells what for, each time.
#[cfg(feature = "backend-cpu")]
#[derive(Clone, Default)]
pub struct Telling(Arc<Mutex<Vec<Purpose>>>);

#[cfg(feature = "backend-cpu")]
impl Telling {
    /// What it was opened for so far.
    pub fn told(&self) -> Vec<Purpose> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[cfg(feature = "backend-cpu")]
impl Driver for Telling {
    const NAME: &'static str = "telling";
}

#[cfg(feature = "backend-cpu")]
impl Opens for Telling {
    type Backend = <Cpu as Opens>::Backend;
    type Hold = <Cpu as Opens>::Hold;

    fn open(&self, purpose: Purpose) -> Result<(Arc<Self::Backend>, Self::Hold)> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(purpose);
        Cpu.open(purpose)
    }
}
