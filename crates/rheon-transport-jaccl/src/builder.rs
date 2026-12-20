//! The link over Thunderbolt RDMA for rheon's builder, at either end: [`ThunderboltRdma`] makes it, its small channel without copies, on any
//! backend that pins memory and combines replies where they landed.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use rheon::{
    Result,
    builder::{
        MakeRequesting, MakeServing, Requesting, ServingLink, link::MakeLink, parts::failed,
        sections::LinkSettings,
    },
    layers::moe::MoeCombinePlaced,
    parallel_expert::Landing,
};
use serde_json::{Value, json};

use crate::{Config, Counts, Link, RdmaBackend, RdmaLink, Slots, Zero};

/// A link to the other host over Thunderbolt RDMA, its small channel without copies landing in backend `B`'s memory.
pub type RdmaZero<B> = Link<RdmaLink, Zero<B, RdmaLink>>;

/// How long closing a link may take.
const CLOSING: Duration = Duration::from_secs(10);

/// The link's slots, as `settings` say.
const fn slots(settings: &LinkSettings) -> Slots {
    Slots {
        large: settings.large_frames,
        small: settings.small_frames,
    }
}

/// Makes one link over Thunderbolt RDMA, at either end, its small channel without copies landing in the backend's memory.
///
/// A rank reaches one other with it: each of a link's channels, two with the small one, takes a queue pair of the provider's
/// budget for a process.
#[derive(Clone, Debug)]
pub struct ThunderboltRdma(Reaches);

/// How an end of a link reaches the other.
#[derive(Clone, Debug)]
enum Reaches {
    /// As JACCL's environment says.
    Environment,
    /// Through this host's `device`, set up at `routing`, where the routing end listens.
    Direct { device: String, routing: String },
}

impl ThunderboltRdma {
    /// The link that JACCL's environment says: `JACCL_RANK`, `JACCL_IBV_DEVICES` and `JACCL_COORDINATOR`, read when it connects.
    pub const fn from_env() -> Self {
        Self(Reaches::Environment)
    }

    /// The link through `device`, this host's RDMA device that the other is connected to, set up over the network at `routing`, the
    /// routing end's `host:port`, and its next port.
    pub fn direct(device: impl Into<String>, routing: impl Into<String>) -> Self {
        Self(Reaches::Direct {
            device: device.into(),
            routing: routing.into(),
        })
    }

    /// Connects the end that sends requests if `asks`, or the one that serves them.
    fn connect<B: MoeCombinePlaced>(
        self,
        backend: &Arc<B>,
        settings: &LinkSettings,
        asks: bool,
    ) -> Result<RdmaZero<B>> {
        let slots = slots(settings);
        match self.0 {
            Reaches::Environment => Link::connect_zero_copy(slots, asks, backend),
            Reaches::Direct { device, routing } => {
                let config = pair(&device, routing, asks)?;
                let rdma = &mut RdmaBackend::new().map_err(failed)?;
                Link::connect_zero_copy_on(rdma, &config, (slots, asks), backend)
            }
        }
    }
}

/// The two ends of a link, the routing one first, which listens at `routing`: this is that one if it `asks`. Each opens only its own
/// device, so either names its own both ways.
fn pair(device: &str, routing: String, asks: bool) -> Result<Config> {
    let through = || vec![device.to_owned()];
    let devices = vec![vec![vec![], through()], vec![through(), vec![]]];
    let config = Config::new(usize::from(!asks), devices).map_err(failed)?;
    Ok(config.with_coordinator(routing))
}

impl MakeLink for ThunderboltRdma {
    type Settings = LinkSettings;
}

impl<B: MoeCombinePlaced> MakeRequesting<B> for ThunderboltRdma {
    type Link = RdmaZero<B>;

    fn requesting(self, backend: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.connect(backend, settings, true)
    }
}

impl<B: MoeCombinePlaced> MakeServing<B> for ThunderboltRdma {
    type Link = RdmaZero<B>;

    fn serving(self, backend: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.connect(backend, settings, false)
    }
}

impl<B: MoeCombinePlaced> Requesting<B> for RdmaZero<B> {
    type Exchange = Landing;
    type Counts = Counts;

    fn counts(&self) -> Option<Arc<Counts>> {
        Self::counts(self)
    }

    fn report(counts: &Counts) -> Value {
        let n = |count: &AtomicU64| count.load(Ordering::Relaxed);
        json!({"landed": n(&counts.landed), "no_credit": n(&counts.no_credit), "no_part": n(&counts.no_part),
            "moved_to_large": n(&counts.moved), "parts_lost": n(&counts.lost)})
    }

    fn close(self) -> Result<()> {
        Self::close(self, Some(Instant::now() + CLOSING))
    }
}

impl<B: MoeCombinePlaced> ServingLink<B> for RdmaZero<B> {
    type Reads = Landing;

    fn in_place(&self) -> u64 {
        Self::counts(self).map_or(0, |counts| counts.in_place.load(Ordering::Relaxed))
    }

    fn close(self) -> Result<()> {
        Self::close(self, Some(Instant::now() + CLOSING))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direct_link_is_a_pair_whose_ends_each_name_their_own_device() {
        for (asks, rank, device) in [(true, 0, "rdma_en3"), (false, 1, "rdma_en5")] {
            let config = pair(device, "10.0.0.1:4000".into(), asks).unwrap();
            assert_eq!((config.rank(), config.size()), (rank, 2));
            assert!(config.is_valid_mesh());
            assert_eq!(config.device(0, 1), Some(device));
            assert_eq!(config.device(1, 0), Some(device));
            assert_eq!(config.coordinator(), Some("10.0.0.1:4000"));
        }
    }
}
