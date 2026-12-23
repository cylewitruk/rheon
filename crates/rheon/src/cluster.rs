//! A cluster in code: hosts and how they are connected, and what rheon's own backends are called in it.
//!
//! What is here says which device is meant and brings nothing that runs it, so a program can describe hosts unlike the one it is built
//! for. A transport's crate has its own kinds of network and what they find at a port, and any crate can add to all of these.
//!
//! ```
//! use rheon::cluster::{Cable, Cluster, Cuda, Host, Metal, Profile};
//! # use rheon_topology::{NetworkKind as _, testing::{Direct, Wire}};
//!
//! // This host in full, and another by what it calls its own.
//! let desk = Host::local("desk").memory_gib(40);
//! desk.device("gpu").driven_by(Metal).host_memory();
//! let left = desk.port("left").offers(Wire);
//! let tower = Host::remote("tower");
//!
//! let to_tower = Cable::between(left, tower.port("left"));
//! let cluster = Cluster::new().network(&Direct.over([&to_tower]));
//!
//! // The other, in a program of its own.
//! let own = Host::local("tower");
//! own.device("gpu").driven_by(Cuda::ordinal(0)).own_memory_gib(6);
//! own.port("left").offers(Wire);
//!
//! let resolved = cluster.resolve([own.description()?], &Profile::default())?;
//! assert_eq!(resolved.pairs().len(), 1);
//! # Ok::<_, rheon::settings::Error>(())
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
}

impl Driver for Cuda {
    const NAME: &'static str = "cuda";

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
        tower.device("other").driven_by(Metal).host_memory();

        let written = serde_json::to_value(tower.description().unwrap()).unwrap();
        assert_eq!(
            written["devices"],
            json!({
                "cores": { "backend": "cpu", "memory": "host" },
                "card": { "backend": "cuda", "own_memory_gib": 6.0, "ordinal": 1 },
                "built-in": { "backend": "cuda", "memory": "host", "ordinal": 0 },
                "other": { "backend": "metal", "memory": "host" },
            })
        );
    }
}
