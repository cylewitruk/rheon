//! The selected hardware adapter, identified by the backend that actually opened it.

use std::sync::{Arc, OnceLock};

use rheon::{
    Result,
    builder::{Opens, Unlinked},
    cluster::{Device, Driver, InMemory, Vulkan},
    vulkan::Backend,
};
use serde_json::{Map, Value, json};

use crate::{Command, Platform, Role, this_host};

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

    fn open(&self) -> Result<Backend> {
        let backend = self.gpu.open()?;
        self.adapter.get_or_init(|| {
            let mut adapter = json!(backend.adapter());
            if self.gpu.preflight() {
                adapter["sampled_tokens"] = json!("host");
            }
            adapter
        });
        Ok(backend)
    }
}

impl Platform for Backend {
    type Link = Unlinked;
    type Driver = Selected;

    fn device(command: &Command, adapter: &Arc<OnceLock<Value>>) -> Device<Selected, InMemory> {
        let gpu = Vulkan::ordinal(command.vulkan_device().unwrap_or_default());
        let helper = matches!(command, Command::Run(run) if run.role == Role::Helper);
        let driver = Selected {
            gpu: if helper { gpu } else { gpu.inference() },
            adapter: Arc::clone(adapter),
        };
        this_host().device("gpu").driven_by(driver).host_memory()
    }

    fn link() -> Option<Unlinked> {
        None
    }
}
