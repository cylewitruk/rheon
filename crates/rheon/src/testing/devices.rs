//! Devices for tests to run a model on.

use std::sync::{Arc, Mutex, PoisonError};

use rheon_core::{Error, Result, prepare::Prepare};
use rheon_devices::Opens;
use rheon_topology::{Device, Driver, Host, InMemory};

#[cfg(feature = "backend-cpu")]
use crate::cluster::Cpu;

/// This host's cores.
#[cfg(feature = "backend-cpu")]
pub fn cores() -> Device<Cpu, InMemory> {
    Host::local("host")
        .device("cores")
        .driven_by(Cpu)
        .host_memory()
}

/// A device that runs on `backend`, which a test made itself.
pub fn device_of<B: Prepare>(backend: B) -> Device<Given<B>, InMemory> {
    let driver = Given::new(backend);
    Host::local("host")
        .device("given")
        .driven_by(driver)
        .host_memory()
}

/// Opens a device once, on the backend that it was given.
pub struct Given<B>(Arc<Mutex<Option<B>>>);

impl<B> Given<B> {
    /// Gives `backend`.
    pub fn new(backend: B) -> Self {
        Self(Arc::new(Mutex::new(Some(backend))))
    }
}

impl<B> Clone for Given<B> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<B> Driver for Given<B> {
    const NAME: &'static str = "given";
}

impl<B: Prepare> Opens for Given<B> {
    type Backend = B;

    /// Fails the second time: a device is opened once.
    fn open(&self) -> Result<B> {
        let backend = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        backend.ok_or(Error::Abandoned)
    }
}
