//! GLM-5's hyper-connections and feeds described: the norm and mixes each entry names beside it, which the made-up checkpoint holds; a
//! feed's width, clamp and weights by profile; and its gate and up stacked where the checkpoint stores them in one layout. On Metal,
//! at widths where stacking groups a feed's products otherwise, the flag a feed is loaded with gives the bytes of the same feed built
//! by hand with it, and the other flag gives other bytes.

use half::bf16;
use rheon_arch_glm5::{
    Choices, Config, FeedForwardKind,
    spec::{self, feed},
    testing::steps::{self, Format, LAYERS, Made},
};
use rheon_backend_cpu::Backend;
use rheon_core::{DType, Profile, RecordArithmetic, TensorDesc, TensorFile};
use rheon_decoder::{
    Gated, GatedWeights,
    spec::{
        DescribesShortcut as _, FeedChoice as _, GateUp, GatedSpec, HyperSpec, LoadCx, LoadFeed,
        Named as _, tree,
    },
};
use rheon_layers::{
    base::{BiasedLinear, load::Loader},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams},
    residual::{HyperArithmetic, HyperConnections, HyperParams},
};
use rheon_quant_mlx::{Affine, AffineParams};
use rheon_testing::values::{bytes, hashed};

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// GLM-5's prefix of a layer's tensors.
const LAYER: &str = "model.language_model.layers";

#[test]
fn each_entry_names_its_norm_and_its_mixes_beside_it() {
    let c = steps::config(DType::F32);
    let hyper = spec::hyper(&c);
    let beside = |layer: usize, part: &str| hyper.names(Some(&format!("{LAYER}.{layer}.{part}")));

    // Each sublayer's own norm, and its mixes by its word.
    let at = |name: &str| format!("{LAYER}.0.{name}");
    let want = [
        "input_layernorm",
        "hc_attn_fn",
        "hc_attn_base",
        "hc_attn_scale",
    ]
    .map(at);
    assert_eq!(beside(0, "attn"), want);
    let want = [
        "post_attention_layernorm",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
    ];
    assert_eq!(beside(0, "ffn"), want.map(at));

    // The made-up checkpoint holds each of them, a norm as its weight.
    let made = Made::new(DType::F32, Format::Dense);
    let held = &made.tensors().tensors;
    for layer in 0..LAYERS {
        for part in ["attn", "ffn"] {
            let [norm, mixes @ ..] = <[String; 4]>::try_from(beside(layer, part)).unwrap();
            assert!(held.contains_key(&format!("{norm}.weight")), "{norm}");
            for mix in mixes {
                assert!(held.contains_key(&mix), "{mix}");
            }
        }
    }

    // Ranks compare it as the same connections named by pattern; its settings are the model's.
    let plain = HyperSpec::new(c.streams, c.rounds, c.norm_eps, c.mix_eps);
    assert_eq!(
        tree::<HyperConnections>(&hyper),
        tree::<HyperConnections>(&plain)
    );
    let want = HyperParams {
        dtype: c.dtype,
        hidden: c.hidden,
        streams: c.streams,
        norm_eps: c.norm_eps,
        mix_eps: c.mix_eps,
        rounds: c.rounds,
        arithmetic: HyperArithmetic::DEFAULT,
    };
    assert_eq!(hyper.params(c.dtype, c.hidden), want);
}

#[test]
fn each_feed_is_described_with_its_profiles_choices() {
    for profile in PROFILES {
        let c = steps::config(DType::BF16).with_profile(profile);
        let dense = feed(&c, FeedForwardKind::Dense).unwrap();
        let shared = feed(&c, FeedForwardKind::Experts).unwrap();

        // A dense layer's width, and all the shared experts'.
        let widths = [dense.intermediate, shared.intermediate];
        assert_eq!(
            widths,
            [c.intermediate, c.expert_intermediate * c.shared_experts]
        );

        // Clamped as the model is, stacked as laid out, and its products of the weights the profile chooses for a feed.
        let choices = RecordArithmetic::from(Choices::new(&c).swiglu());
        for described in [dense, shared] {
            let want = GatedSpec {
                clamp: c.clamp,
                gate_up: GateUp::AsLaidOut,
                weights: described.weights,
                ..GatedSpec::new(described.intermediate, SwigluArithmetic::DEFAULT)
            };
            assert_eq!(described, want, "{profile:?}");
            assert_eq!(Gated::arithmetic(&described), choices, "{profile:?}");
        }
    }

    // Without shared experts, nothing is beside a layer's experts.
    let mut c = steps::config(DType::F32);
    c.shared_experts = 0;
    assert_eq!(feed(&c, FeedForwardKind::Experts), None);
}

#[test]
fn its_feeds_are_stacked_where_gate_and_up_are_laid_out_alike() {
    // The dense layer of the made-up model in 4 bits, then with its up stored as it is.
    let c = steps::config(DType::BF16);
    let backend = Backend::new();
    for (format, stacked) in [(Format::FourBit, true), (Format::Mixed, false)] {
        let made = Made::new(c.dtype, format);
        let affine = format.affine();
        let (params, _) = loaded(
            &backend,
            &c,
            (&affine, made.tensors()),
            &format!("{LAYER}.0.mlp"),
        );
        let want = SwigluParams {
            stacked,
            ..c.swiglu(c.intermediate)
        };
        assert_eq!(params, want, "{format:?}");
    }

    // Layouts that differ in their bits alone are apart; quantized alike, or both as they are, stacked.
    let c = wide(Profile::Native);
    for (gate, up, stacked) in [
        (Some(4), Some(4), true),
        (Some(4), Some(8), false),
        (Some(4), None, false),
        (None, None, true),
    ] {
        let (file, format) = feed_tensors(&c, [gate, up]);
        let (params, _) = loaded(&backend, &c, (&format, &file), "mlp");
        assert_eq!(params.stacked, stacked, "{gate:?} {up:?}");
    }
}

/// The dense feed of a model of `c`, its tensors under `name` in `source`, stored as `format` says, loaded by its description.
fn loaded<B: FeedForward<Affine> + BiasedLinear<Affine>>(
    backend: &B,
    c: &Config,
    (format, source): (&Affine, &TensorFile),
    name: &str,
) -> (SwigluParams, GatedWeights<B::Matrix, B>) {
    let loader = Loader {
        backend,
        format,
        source,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    let described = feed(c, FeedForwardKind::Dense).unwrap();
    LoadFeed::<_, _, Gated>::load(&described, &mut cx, name).unwrap()
}

/// Widths where stacking groups a dense feed's products otherwise on Metal, in a type whose bytes show it: `f32` rows of 2048, 100
/// between the products.
fn wide(profile: Profile) -> Config {
    let mut c = steps::config(DType::F32).with_profile(profile);
    c.hidden = 2048;
    c.intermediate = 100;
    c
}

/// Made-up values without a pattern, mostly within ±1/2, the same for a name.
fn values(name: &str, count: usize) -> Vec<f32> {
    let seed = name
        .bytes()
        .fold(7, |all: u64, b| all.wrapping_mul(131) + u64::from(b));
    hashed(count, seed).into_iter().map(|v| v / 8.0).collect()
}

/// The tensors of a dense feed of `c` under `mlp`: its gate and up each quantized to the bits given in groups of 64, its scales and
/// biases of the rows' type, or stored as they are, and its down as it is; and the format that says so.
fn feed_tensors(c: &Config, [gate, up]: [Option<u8>; 2]) -> (TensorFile, Affine) {
    let (hidden, inner, dtype) = (c.hidden, c.intermediate, c.dtype);
    let mut file = TensorFile::default();
    let mut format = Affine::default();
    let mut put = |name: &str, shape: [usize; 2], quantized: Option<u8>| {
        let values = values(name, shape[0] * shape[1]);
        let Some(bits) = quantized else {
            let tensor = (TensorDesc::new(dtype, shape), bytes(dtype, &values));
            file.tensors.insert(format!("{name}.weight"), tensor);
            format.overrides.insert(name.into(), None);
            return;
        };
        let params = AffineParams::new(bits, 64).unwrap();
        let q = params.quantize(&values, shape[1]).unwrap();
        let groups = [shape[0], shape[1] / 64];
        let typed = |v: &[bf16]| bytes(dtype, &v.iter().map(|v| v.to_f32()).collect::<Vec<_>>());
        let words = [shape[0], q.weight.len() / shape[0]];
        let packed = q.weight.iter().flat_map(|w| w.to_le_bytes()).collect();
        for (part, tensor) in [
            ("weight", (TensorDesc::new(DType::U32, words), packed)),
            ("scales", (TensorDesc::new(dtype, groups), typed(&q.scales))),
            ("biases", (TensorDesc::new(dtype, groups), typed(&q.biases))),
        ] {
            file.tensors.insert(format!("{name}.{part}"), tensor);
        }
        format.overrides.insert(name.into(), Some(params));
    };
    put("mlp.gate_proj", [inner, hidden], gate);
    put("mlp.up_proj", [inner, hidden], up);
    put("mlp.down_proj", [hidden, inner], None);
    (file, format)
}

/// Where a feed's flag changes how its products are grouped: Metal.
#[cfg(target_os = "macos")]
mod metal {
    use rheon_arch_glm5::{Choices, Config};
    use rheon_backend_metal::Backend;
    use rheon_core::ReadBack;
    use rheon_decoder::GatedWeights;
    use rheon_layers::ffn::{FeedForward, SwigluParams, SwigluWeights};
    use rheon_quant_mlx::Affine;
    use rheon_testing::{
        device::{output, upload_bytes},
        values::bytes,
    };

    use super::{PROFILES, feed_tensors, loaded, values, wide};

    /// The bytes of three rows through a feed of `c` of `params` and `weights`, its products of the weights the profile chooses.
    fn ran<B: FeedForward<Affine> + ReadBack>(
        backend: &B,
        c: &Config,
        params: &SwigluParams,
        weights: &SwigluWeights<B::Matrix>,
    ) -> Vec<u8> {
        let x = upload_bytes(backend, &bytes(c.dtype, &values("x", 3 * c.hidden)));
        let arithmetic = Choices::new(c).swiglu();
        output(backend, &params.rows(3), |batch, out| {
            backend.feed_forward(batch, params, weights, &arithmetic, &x, out)
        })
        .unwrap()
    }

    #[test]
    fn a_feed_stacked_as_laid_out_gives_the_bytes_of_one_built_by_hand() {
        let backend = Backend::new().unwrap();

        // Gate and up as they are, alike; then the gate in 4 bits, apart.
        for (gate, stacked) in [(None, true), (Some(4), false)] {
            for profile in PROFILES {
                let c = wide(profile);
                let (file, format) = feed_tensors(&c, [gate, None]);
                let (params, weights) = loaded(&backend, &c, (&format, &file), "mlp");
                let GatedWeights::Plain(weights) = weights else {
                    panic!("a feed without biases");
                };
                let name = format!("{gate:?}, {profile:?}");
                assert_eq!(params.stacked, stacked, "{name}");

                // The same matrices, built by hand with that flag, then with the other.
                let by_hand = |stacked| SwigluParams {
                    stacked,
                    ..c.swiglu(c.intermediate)
                };
                let got = ran(&backend, &c, &params, &weights);
                assert!(
                    got == ran(&backend, &c, &by_hand(stacked), &weights),
                    "{name}"
                );
                assert!(
                    got != ran(&backend, &c, &by_hand(!stacked), &weights),
                    "{name}"
                );
            }
        }
    }
}
