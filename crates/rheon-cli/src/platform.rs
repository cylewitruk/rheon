//! The backends that the program runs on: how each links its ranks, and its device, tuned as its section of the settings says. What a
//! section leaves out has its driver's defaults.

use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use rheon::{
    Backend,
    builder::{MakeRequesting, MakeServing, Opens, Purpose, Unlinked},
    cluster::{Device, Host, InMemory, Local},
    cpu::{self, Cpu},
    settings::Settings,
};
use rheon_tuning::link;
use serde_json::Value;

use crate::{Command, Failure, Offered};

#[cfg(all(target_os = "linux", feature = "backend-cuda"))]
pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
pub mod vulkan;

/// The host that the program runs on.
fn this_host() -> Host<Local> {
    Host::local("host")
}

/// A backend the program runs on.
pub trait Platform: Backend {
    /// What makes the link its ranks connect by, at either end.
    type Link: MakeRequesting<Self> + MakeServing<Self> + Send;

    /// What drives the device that it runs on.
    type Driver: Opens<Backend = Self>;

    /// Whether `--vulkan-device` says which of its devices it runs on.
    const ACCEPTS_VULKAN_DEVICE: bool = false;

    /// What the preset of the model `offered` says for this backend, in TOML, over what it says for any.
    fn preset(offered: &Offered) -> Option<&'static str> {
        let _ = offered;
        None
    }

    /// The device, its driver tuned as its section of `settings` says. The physical adapter that is opened is told in `adapter`, where the
    /// backend says one.
    fn device(
        command: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Self::Driver, InMemory>, Failure>;

    /// The section that says how much freed memory a device of `driver` keeps, and how many bytes that is when it is opened for `purpose`; none
    /// for a backend that keeps none.
    fn freed_kept(driver: &Self::Driver, purpose: Purpose) -> Option<(&'static str, usize)> {
        let _ = (driver, purpose);
        None
    }

    /// What makes the link, tuned as `link` says; none for a backend whose ranks run alone.
    fn link(link: &link::Tuning) -> Option<Self::Link>;

    /// The files that a device of `driver` writes itself, by their settings.
    fn writes(driver: &Self::Driver) -> Vec<(&'static str, PathBuf)> {
        let _ = driver;
        Vec::new()
    }
}

impl Platform for cpu::Backend {
    type Link = Unlinked;
    type Driver = Cpu;

    fn device(
        _: &Command,
        _: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Cpu, InMemory>, Failure> {
        Ok(this_host().device("cores").driven_by(Cpu).host_memory())
    }

    fn link(_: &link::Tuning) -> Option<Unlinked> {
        None
    }
}
