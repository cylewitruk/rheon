//! What is Metal's: the backend prepared as the host's settings say (GPU times, the hold that keeps it awake, the memory it keeps), and
//! with `transport-apple-rdma`, the link between hosts over Thunderbolt RDMA.

use std::sync::Arc;

use rheon_backend_metal::{Awake, Backend};
use rheon_core::Result;

use super::{Prepare, sections::HostSettings};
#[cfg(feature = "transport-apple-rdma")]
pub use link::{Link, connect};

impl Prepare for Backend {
    type Hold = Option<Awake>;

    fn prepare(self, host: &HostSettings, keep_freed: usize) -> Result<(Arc<Self>, Self::Hold)> {
        let mut backend = self.with_escaped_decoded_from(host.escaped_decoded_from);
        if let Some(path) = &host.gpu_times {
            backend = backend.with_gpu_times(path)?;
        }
        let backend = Arc::new(backend);
        backend.keep_freed(keep_freed);
        let awake = host.awake.then(|| backend.keep_awake()).transpose()?;
        Ok((backend, awake))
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
    use rheon_transport_jaccl::{Counts, RdmaLink, Slots, Zero};
    use serde_json::{Value, json};

    use crate::builder::{Requesting, ServingLink, sections::LinkSettings};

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

    /// What makes the link over Thunderbolt RDMA, as JACCL's environment says, its small channel without copies landing in `backend`'s
    /// memory; `asks` says whether this end sends requests: for the builder's `routing` and `serving`.
    pub fn connect(asks: bool) -> impl FnOnce(&Arc<Backend>, &LinkSettings) -> Result<Link> {
        move |backend, settings| Link::connect_zero_copy(slots(settings), asks, backend)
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
