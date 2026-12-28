//! Vulkan, and the selected hardware adapter, identified by the backend that actually opened it.

use std::sync::{Arc, OnceLock};

use rheon::{
    builder::{Opens, Purpose, Unlinked},
    cluster::{Device, Driver, InMemory},
    vulkan::{Backend, Vulkan},
};
use rheon_transport_jaccl::builder::OpensRdma;
use serde_json::{Map, Value, json};

use super::{Copied, Platform, copied, ordinal, this_host};
use crate::{
    Command, Failure,
    args::Role,
    hosts::{Beside, Others},
    settings::{Section as _, Settings, link, vulkan::Tuning},
};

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

    fn label(&self) -> String {
        self.gpu.label()
    }

    fn options(&self) -> Map<String, Value> {
        self.gpu.options()
    }
}

impl Opens for Selected {
    type Backend = Backend;
    type Hold = <Vulkan as Opens>::Hold;

    fn open(&self, purpose: Purpose) -> rheon::Result<(Arc<Backend>, Self::Hold)> {
        let (backend, hold) = self.gpu.open(purpose)?;
        self.adapter.get_or_init(|| {
            let mut adapter = json!(backend.adapter());
            if self.gpu.preflight() {
                adapter["sampled_tokens"] = json!("host");
            }
            adapter
        });
        Ok((backend, hold))
    }
}

impl Platform for Backend {
    type Link = Unlinked;
    type Driver = Selected;
    type Kinds<O: OpensRdma> = Copied<O>;

    const ACCEPTS_VULKAN_DEVICE: bool = true;

    fn driver(
        options: &Map<String, Value>,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Selected, Failure> {
        let tuning = settings.section::<Tuning>()?;
        Ok(Selected {
            gpu: tuning.driver(ordinal(options)),
            adapter: Arc::clone(adapter),
        })
    }

    fn kinds<O: OpensRdma>(link: &link::Tuning, opens: O) -> Copied<O> {
        copied(link, opens)
    }

    fn device(
        command: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Selected, InMemory>, Failure> {
        let index = Value::from(command.vulkan_device().unwrap_or_default());
        let options = Map::from_iter([("ordinal".to_owned(), index)]);
        let mut driver = Self::driver(&options, settings, adapter)?;
        if !matches!(command, Command::Run(run) if run.role == Role::Helper) {
            driver.gpu = driver.gpu.inference();
        }
        Ok(this_host().device(driver).named("gpu").host_memory())
    }

    fn freed_kept(driver: &Selected, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, driver.gpu.freed_kept(purpose)))
    }

    fn among(others: &mut Others) -> &mut Vec<Beside<Self>> {
        &mut others.vulkan
    }

    fn link(_: &link::Tuning) -> Option<Unlinked> {
        None
    }
}
