//! Hosts in code, each as it describes itself, and what rheon's own backends are called there.
//!
//! What is here says which device is meant and needs nothing that runs it, so a program can describe hosts unlike the one it is built
//! for. Where the feature of its backend is on, a driver opens its device too ([`Opens`](rheon_devices::Opens)). A transport's crate has its own kinds of network and what they find at a port, and any crate can add to all of these.
//!
//! ```
//! use rheon::cluster::{Cuda, Host, Metal, Profile, Topology};
//! # use rheon_topology::testing::{Direct, Wire};
//!
//! // This host: what it has, and what its ports lead to.
//! let desk = Host::local("desk").memory_gib(40);
//! desk.device("gpu").driven_by(Metal).host_memory();
//! desk.port("left").offers(Wire).leads_to(&Host::remote("tower"));
//!
//! // Another, in a program of its own.
//! let tower = Host::local("tower");
//! tower.device("gpu").driven_by(Cuda::ordinal(0)).own_memory_gib(6);
//! tower.port("left").offers(Wire).leads_to(&Host::remote("desk"));
//!
//! // Put together, which finds the cable and the network over it.
//! let hosts = vec![
//!     desk.description()?.connecting::<Direct>(),
//!     tower.description()?.connecting::<Direct>(),
//! ];
//! let resolved = Topology { hosts }.resolve::<Direct>(&Profile::default())?;
//! assert_eq!(resolved.pairs().len(), 1);
//! # Ok::<_, rheon::cluster::Error>(())
//! ```

pub use rheon_topology::*;
use serde_json::{Map as Table, Value as Json};

/// A host's cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu;

impl Driver for Cpu {
    const NAME: &'static str = "cpu";
}

/// The GPU of an Apple silicon host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Metal;

impl Driver for Metal {
    const NAME: &'static str = "metal";
}

/// An NVIDIA GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cuda {
    ordinal: u32,
}

impl Cuda {
    /// The device `ordinal`, as CUDA counts those of a host.
    pub const fn ordinal(ordinal: u32) -> Self {
        Self { ordinal }
    }

    /// Which device it is, as CUDA counts those of a host.
    pub const fn number(&self) -> u32 {
        self.ordinal
    }
}

impl Driver for Cuda {
    const NAME: &'static str = "cuda";

    fn options(&self) -> Table<String, Json> {
        Table::from_iter([("ordinal".to_owned(), self.ordinal.into())])
    }
}

/// A Vulkan hardware GPU, counted before checking its capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vulkan {
    ordinal: usize,
    /// Check forward pipelines when opening this device.
    preflight: bool,
}

impl Vulkan {
    /// The device `ordinal`, as Vulkan counts those of a host.
    pub const fn ordinal(ordinal: usize) -> Self {
        Self {
            ordinal,
            preflight: false,
        }
    }

    /// Check the complete forward pipeline set when the builder opens this GPU.
    #[must_use]
    pub const fn inference(self) -> Self {
        Self {
            preflight: true,
            ..self
        }
    }

    /// Whether opening the device checks the forward pipelines as well as the expert ones.
    pub const fn preflight(&self) -> bool {
        self.preflight
    }

    /// Which device it is, as Vulkan counts those of a host.
    pub const fn number(&self) -> usize {
        self.ordinal
    }
}

impl Driver for Vulkan {
    const NAME: &'static str = "vulkan";

    fn options(&self) -> Table<String, Json> {
        Table::from_iter([("ordinal".to_owned(), self.ordinal.into())])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What each says of itself is what a file would.
    #[test]
    fn drivers_write_what_a_file_says() {
        let tower = Host::local("tower");
        tower.device("cores").driven_by(Cpu).host_memory();
        tower
            .device("card")
            .driven_by(Cuda::ordinal(1))
            .own_memory_gib(6);
        tower
            .device("built-in")
            .driven_by(Cuda::ordinal(0))
            .host_memory();
        tower
            .device("compute")
            .driven_by(Vulkan::ordinal(2).inference())
            .host_memory();
        tower.device("other").driven_by(Metal).host_memory();

        let written = serde_json::to_value(tower.description().unwrap()).unwrap();
        assert_eq!(
            written["devices"],
            json!({
                "cores": { "backend": "cpu", "memory": "host" },
                "card": { "backend": "cuda", "own_memory_gib": 6.0, "ordinal": 1 },
                "built-in": { "backend": "cuda", "memory": "host", "ordinal": 0 },
                "compute": { "backend": "vulkan", "memory": "host", "ordinal": 2 },
                "other": { "backend": "metal", "memory": "host" },
            })
        );
    }
}
