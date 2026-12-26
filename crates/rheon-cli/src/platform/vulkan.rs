//! Vulkan, and the selected hardware adapter, identified by the backend that actually opened it.

use std::sync::{Arc, OnceLock};

use rheon::{
    builder::{Opens, Purpose, Unlinked},
    cluster::{Device, Driver, InMemory},
    vulkan::{Backend, Vulkan},
};
use rheon_tuning::{
    link,
    settings::{Section as _, Settings},
    vulkan::Tuning,
};
use serde_json::{Map, Value, json};

use super::{Platform, this_host};
use crate::{Command, Failure};

/// A driver that tells the command which physical GPU it opened.
#[derive(Clone)]
pub struct Selected {
    /// The device described by the user.
    gpu: Vulkan,
    /// Shared with the report, including when the worker opens the device.
    adapter: Arc<OnceLock<Value>>,
}

impl Driver for Selected {
    const NAME: &'static str = Vulkan::NAME;

    fn options(&self) -> Map<String, Value> {
        self.gpu.options()
    }
}

impl Opens for Selected {
    type Backend = Backend;
    type Hold = <Vulkan as Opens>::Hold;

    fn open(&self, purpose: Purpose) -> rheon::Result<(Arc<Backend>, Self::Hold)> {
        let (backend, hold) = self.gpu.open(purpose)?;
        self.adapter.get_or_init(|| json!(backend.adapter()));
        Ok((backend, hold))
    }
}

impl Platform for Backend {
    type Link = Unlinked;
    type Driver = Selected;

    const ACCEPTS_VULKAN_DEVICE: bool = true;

    fn device(
        command: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Selected, InMemory>, Failure> {
        let index = match command {
            Command::Run(run) => run.vulkan_device,
            _ => None,
        };
        let tuning = settings.section::<Tuning>()?;
        let driver = Selected {
            gpu: tuning.driver(index.unwrap_or_default()),
            adapter: Arc::clone(adapter),
        };
        Ok(this_host().device("gpu").driven_by(driver).host_memory())
    }

    fn freed_kept(driver: &Selected, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, driver.gpu.freed_kept(purpose)))
    }

    fn link(_: &link::Tuning) -> Option<Unlinked> {
        None
    }
}
