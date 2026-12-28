//! The backends that the program runs on: how each links its ranks, and its device, tuned as its section of the settings says. What a
//! section leaves out has its driver's defaults.

use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use rheon::{
    Backend,
    builder::{
        MakeRequesting, MakeServing, Opens, Purpose, Requesting, ServingLink, Unlinked,
        network::ConnectsOn,
    },
    cluster::{Device, Host, InMemory, Local},
    cpu::{self, Cpu},
};
use rheon_transport_jaccl::{JacclPairCopied, JacclRouted, Over, builder::OpensRdma};
use serde_json::{Map, Value};

use crate::{
    Command, Failure, Offered,
    hosts::{Beside, Others},
    settings::{Settings, link},
};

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

/// The kinds of network whose replies a host copies, on any backend, opened as `O` opens them: a routed set first, which any number of hosts can
/// be in.
pub type Copied<O> = (Over<JacclRouted, O>, Over<JacclPairCopied, O>);

/// Those kinds, tuned as `link` says.
pub fn copied<O: OpensRdma>(link: &link::Tuning, opens: O) -> Copied<O> {
    let pair = JacclPairCopied::new().with_slots(link.slots());
    (
        Over::new(link.routed(), opens.clone()),
        Over::new(pair, opens),
    )
}

/// The number that `options` of a device say it has among its driver's: the first unless they say one. A device whose options say something else is
/// refused once it is [driven](Host::driven).
#[cfg(all(
    target_os = "linux",
    any(feature = "backend-cuda", feature = "backend-vulkan")
))]
fn ordinal<N: TryFrom<u64> + Default>(options: &Map<String, Value>) -> N {
    let said = options.get("ordinal").and_then(Value::as_u64);
    said.and_then(|said| said.try_into().ok())
        .unwrap_or_default()
}

/// A backend the program runs on.
pub trait Platform: Backend {
    /// What makes the link its ranks connect by, at either end.
    type Link: MakeRequesting<Self> + MakeServing<Self> + Send;

    /// What drives the device that it runs on.
    type Driver: Opens<Backend = Self> + Sync;

    /// The kinds of network that hosts described in files connect, the preferred first, opened as `O` opens them.
    type Kinds<O: OpensRdma>: ConnectsOn<Self, Link: Requesting<Self> + ServingLink<Self>>;

    /// Whether `--vulkan-device` says which of its devices it runs on.
    const ACCEPTS_VULKAN_DEVICE: bool = false;

    /// What the preset of the model `offered` says for this backend, in TOML, over what it says for any.
    fn preset(offered: &Offered) -> Option<&'static str> {
        let _ = offered;
        None
    }

    /// What drives the device that `options` tell from its others, tuned as its section of `settings` says. The physical adapter that is opened is told
    /// in `adapter`, where the backend says one.
    fn driver(
        options: &Map<String, Value>,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Self::Driver, Failure>;

    /// Its kinds of network, tuned as `link` says.
    fn kinds<O: OpensRdma>(link: &link::Tuning, opens: O) -> Self::Kinds<O>;

    /// The device of a host that no file describes, as `command` chooses it, driven by its [`driver`](Self::driver).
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

    /// Those of `others` that are of this backend.
    fn among(others: &mut Others) -> &mut Vec<Beside<Self>>;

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
    type Kinds<O: OpensRdma> = Copied<O>;

    fn driver(
        _: &Map<String, Value>,
        _: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Cpu, Failure> {
        Ok(Cpu)
    }

    fn kinds<O: OpensRdma>(link: &link::Tuning, opens: O) -> Copied<O> {
        copied(link, opens)
    }

    fn device(
        _: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Cpu, InMemory>, Failure> {
        let cpu = Self::driver(&Map::new(), settings, adapter)?;
        Ok(this_host().device("cores").driven_by(cpu).host_memory())
    }

    fn among(others: &mut Others) -> &mut Vec<Beside<Self>> {
        &mut others.cpu
    }

    fn link(_: &link::Tuning) -> Option<Unlinked> {
        None
    }
}
