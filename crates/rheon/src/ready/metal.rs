//! What is Metal's: the backend prepared as the host's settings say (GPU times, the hold that keeps it awake, the memory it keeps), and
//! with `ready-metal`, the link between hosts over Thunderbolt RDMA.

use std::sync::Arc;

use rheon_backend_metal::{Awake, Backend};
use rheon_core::Result;

use super::{builder::Prepare, sections::HostSettings};
#[cfg(feature = "ready-metal")]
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
#[cfg(feature = "ready-metal")]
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

    use crate::ready::{
        builder::{Requesting, ServingLink},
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
    use crate::ready::parts::reads;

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

    /// Qwen4's experts run stored, which reads a paletted one decoded: every rank runs them.
    #[cfg(feature = "qwen4")]
    #[test]
    fn a_rank_runs_paletted_qwen4_experts() {
        use rheon_parallel_expert::Placement;

        let backend = Backend::new().unwrap();
        let catalog = fixture::experts(DType::BF16);
        let config: rheon_arch_qwen4::Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        let layers = || [(3, 2)];
        let all = Placement::by_rule(0, layers(), |_| 0);
        reads(&backend, &catalog, all.keys_of(0), &config).unwrap();
        let split = Placement::by_rule(0, layers(), |key| key.expert);
        for rank in [0, 1] {
            reads(&backend, &catalog, split.keys_of(rank), &config).unwrap();
        }
    }
}

/// Experts of a catalog, some paletted, for tests of what a rank runs.
#[cfg(all(test, feature = "quant-mlx"))]
mod fixture {
    use std::collections::BTreeMap;

    use rheon_core::{
        Activations, DType, Expert, ExpertArithmetic, ExpertCatalog, ExpertKey, Experts,
        RecordArithmetic, Set, TensorDesc, TensorSource, TensorView, WeightArithmetic,
    };
    use rheon_layers::{
        ffn::{SwigluArithmetic, SwigluParams},
        moe::{Own, Swiglu},
    };
    use rheon_quant_mlx::{Affine, AffineParams, palette::Palette};

    /// The catalog's experts.
    pub const KEYS: [ExpertKey; 2] = [
        ExpertKey {
            layer: 3,
            expert: 0,
        },
        ExpertKey {
            layer: 3,
            expert: 1,
        },
    ];

    /// Tensors in memory.
    struct Matrices(BTreeMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Matrices {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    /// The same choices for every layer's records.
    pub struct Every(pub Vec<RecordArithmetic>);

    impl<X: Experts> ExpertArithmetic<X> for Every {
        fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
            self.0.clone()
        }
    }

    /// Records each of whose matrices has one of `choices`.
    pub fn flat(choices: &[WeightArithmetic]) -> Every {
        Every(
            choices
                .iter()
                .map(|&c| RecordArithmetic::from([c; 5]))
                .collect(),
        )
    }

    /// An expert of five square matrices, 32 wide, whose activations are `bf16`.
    pub struct Five;

    impl Expert for Five {
        type Params = ();

        fn shapes((): &()) -> Vec<[usize; 2]> {
            vec![[32, 32]; 5]
        }

        fn activations((): &()) -> Activations {
            Activations {
                dtype: DType::BF16,
                width: 32,
            }
        }
    }

    /// Experts 0 and 1 of layer 3, of kind `K` with matrices `matrices`, quantized with scales of type `scales`: those `paletted`
    /// names with palettes.
    pub fn catalog_of<K: Expert>(
        params: K::Params,
        matrices: &[&str],
        scales: DType,
        paletted: &dyn Fn(&str) -> bool,
    ) -> ExpertCatalog<Set<K, Affine, Own>> {
        let mut tensors = BTreeMap::new();
        let names: Vec<Vec<String>> = (0..2)
            .map(|e| matrices.iter().map(|m| format!("e{e}.{m}")).collect())
            .collect();
        for (at, name) in names.iter().flatten().enumerate() {
            let weight = (TensorDesc::new(DType::U32, [32, 4]), vec![0x5a; 512]);
            let groups = TensorDesc::new(scales, [32, 1]);
            let values = |seed: usize| -> Vec<u8> {
                let value = |i: usize| u8::try_from((i * 7 + seed) % 9).unwrap();
                let values = (0..32).map(|i| [value(i), 0x3c].repeat(scales.size_bytes() / 2));
                values.flatten().collect()
            };
            let (scales_, biases) = (values(at), values(at + 1));
            if paletted(name) {
                let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
                let p = Palette::new(&view(&scales_), &view(&biases), weight.1.len()).unwrap();
                let palette = (Palette::palette_desc(scales, p.width), p.palette);
                let indices = (TensorDesc::new(DType::U8, [p.indices.len()]), p.indices);
                tensors.insert(format!("{name}.palette"), palette);
                tensors.insert(format!("{name}.indices"), indices);
            } else {
                tensors.insert(format!("{name}.scales"), (groups.clone(), scales_));
                tensors.insert(format!("{name}.biases"), (groups, biases));
            }
            tensors.insert(format!("{name}.weight"), weight);
        }
        let format = Affine {
            default: Some(AffineParams::new(4, 32).unwrap()),
            overrides: BTreeMap::new(),
        };
        let mut catalog = ExpertCatalog::default();
        let source = Matrices(tensors);
        catalog
            .add(&format, &source, KEYS[0].layer, params, &names)
            .unwrap();
        catalog
    }

    /// Experts 0 and 1 of layer 3, whose activations are `bf16` and whose scales are of type `scales`: expert 1's paletted.
    pub fn experts(scales: DType) -> ExpertCatalog<Set<Swiglu, Affine, Own>> {
        let swiglu = SwigluParams {
            dtype: DType::BF16,
            hidden: 32,
            intermediate: 32,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let names = ["gate", "up", "down"];
        catalog_of::<Swiglu>(swiglu, &names, scales, &|name| name.starts_with("e1"))
    }
}
