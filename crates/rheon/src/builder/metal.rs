//! What is Metal's: the backend prepared as the host's settings say (GPU times, the hold that keeps it awake, the memory it keeps), and
//! with `transport-apple-rdma`, the link between hosts over Thunderbolt RDMA.

use std::{sync::Arc, time::Duration};

use rheon_backend_metal::{Awake, Backend};
use rheon_core::{Error, Result};
use rheon_settings::{self as settings, Settings};

use super::{Hold, Prepare, sections::BackendSettings};
#[cfg(feature = "transport-apple-rdma")]
pub use link::{AppleRdma, Link};

impl Prepare for Backend {
    type Hold = Option<Awake>;
    type Settings = BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<BackendSettings> {
        BackendSettings::read(settings, experts)
    }

    fn prepare(self, settings: &BackendSettings) -> Result<(Arc<Self>, Self::Hold)> {
        let host = &settings.host;
        let mut backend = self.with_escaped_decoded_from(host.escaped_decoded_from);
        if let Some(path) = &host.gpu_times {
            backend = backend.with_gpu_times(path)?;
        }
        let backend = Arc::new(backend);
        backend.keep_freed(settings.keep_freed()?);
        let launch = Duration::from_micros(host.awake_launch_us);
        let awake = (host.awake)
            .then(|| backend.keep_awake(launch))
            .transpose()?;
        Ok((backend, awake))
    }
}

/// Keeping the GPU awake ends with the engine: a launch that failed fails it, as the run's times aren't then what was asked for.
impl Hold for Awake {
    fn finish(self) -> Result<()> {
        Self::finish(self).map_err(|e| Error::Backend(format!("the GPU wasn't kept awake: {e}")))
    }
}

/// The link between hosts over Thunderbolt RDMA.
#[cfg(feature = "transport-apple-rdma")]
mod link {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
        time::{Duration, Instant},
    };

    use rheon_backend_metal::Backend;
    use rheon_core::Result;
    use rheon_parallel_expert::Landing;
    use rheon_transport_jaccl::{Config, Counts, RdmaBackend, RdmaLink, Slots, Zero};
    use serde_json::{Value, json};

    use crate::builder::{
        MakeRequesting, MakeServing, Requesting, ServingLink, link::MakeLink, parts::failed,
        sections::LinkSettings,
    };

    /// A link to the other host, its small channel without copies.
    pub type Link = rheon_transport_jaccl::Link<RdmaLink, Zero<Backend, RdmaLink>>;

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
    /// A rank reaches one other with it: each of a link's two channels takes a queue pair, and Apple's RDMA gives a process three.
    #[derive(Clone, Debug)]
    pub struct AppleRdma(Reaches);

    /// How an end of a link reaches the other.
    #[derive(Clone, Debug)]
    enum Reaches {
        /// As JACCL's environment says.
        Environment,
        /// Through this host's `device`, set up at `routing`, where the routing end listens.
        Direct { device: String, routing: String },
    }

    impl AppleRdma {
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
        fn connect(
            self,
            backend: &Arc<Backend>,
            settings: &LinkSettings,
            asks: bool,
        ) -> Result<Link> {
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

    impl MakeLink for AppleRdma {
        type Settings = LinkSettings;
    }

    impl MakeRequesting<Backend> for AppleRdma {
        type Link = Link;

        fn requesting(self, backend: &Arc<Backend>, settings: &LinkSettings) -> Result<Link> {
            self.connect(backend, settings, true)
        }
    }

    impl MakeServing<Backend> for AppleRdma {
        type Link = Link;

        fn serving(self, backend: &Arc<Backend>, settings: &LinkSettings) -> Result<Link> {
            self.connect(backend, settings, false)
        }
    }

    impl Requesting<Backend> for Link {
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

    impl ServingLink<Backend> for Link {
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
}

/// Of a catalog's experts, which ones a rank runs with its weights' choices: those of the paletted affine format.
#[cfg(all(test, feature = "quant-mlx"))]
mod tests {
    use std::assert_matches;

    use rheon_core::{
        DType, Error,
        WeightArithmetic::{Fused, Rounded, Stored},
    };

    use super::*;
    use crate::{builder::parts::reads, testing::paletted as fixture};

    /// Expert 1 of two is paletted: products read it with any weights, decoded where they don't read it in place. Both need activations
    /// of their scales' type, which Metal reads.
    #[test]
    fn a_rank_runs_paletted_experts_with_any_weights_and_fails_for_scales_it_does_not_read() {
        let backend = Backend::new().unwrap();
        let catalog = fixture::experts(DType::BF16);
        let all = || fixture::KEYS;
        reads(
            &backend,
            &catalog,
            all(),
            &fixture::flat(&[Fused, Stored, Rounded]),
        )
        .unwrap();
        // Scales that Metal doesn't read, and scales of another type than the activations.
        for (scales, first) in [(DType::F16, "e0.gate"), (DType::F32, "e0.gate")] {
            let catalog = fixture::experts(scales);
            let got = reads(&backend, &catalog, all(), &fixture::flat(&[Fused]));
            let Err(Error::InvalidConfig(message)) = got else {
                panic!("{got:?}")
            };
            assert!(message.starts_with(first), "{scales:?}: {message}");
            let got = reads(
                &backend,
                &catalog,
                [fixture::KEYS[1]],
                &fixture::flat(&[Fused]),
            );
            assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("Paletted"), "{scales:?}");
        }
    }

    /// Records of five matrices, the second and fourth plain and the others paletted, each with its own weights.
    #[test]
    fn records_of_both_kinds_run_with_their_own_choices() {
        let backend = Backend::new().unwrap();
        let matrices = ["gate", "bias_a", "up", "bias_b", "down"];
        let paletted = |name: &str| !name.contains("bias");
        let catalog = fixture::catalog_of::<fixture::Five>((), &matrices, DType::BF16, &paletted);
        let as_it_runs = fixture::Every(vec![[Fused, Stored, Rounded, Stored, Fused].into()]);
        reads(&backend, &catalog, fixture::KEYS, &as_it_runs).unwrap();
    }
}

/// The launches that keep the GPU awake.
#[cfg(test)]
mod awake {
    use std::time::Duration;

    use rheon_backend_metal::Awake;

    use crate::builder::sections::HostSettings;

    /// The setting's default is the backend's.
    #[test]
    fn launches_take_the_backends_length_unless_set() {
        let launch = Duration::from_micros(HostSettings::default().awake_launch_us);
        assert_eq!(launch, Awake::LAUNCH);
    }
}
