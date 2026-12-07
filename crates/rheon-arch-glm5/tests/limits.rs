//! Which weights each product of a step uses.

use rheon_arch_glm5::{Choices, Config, ExpertLimits, Parts, Preset, ProductLimits};
use rheon_core::{
    Dense, ExpertArithmetic, Profile, RecordArithmetic,
    WeightArithmetic::{self, Fused, Rounded, Stored},
    ir::StepShape,
};
use rheon_layers_attn::LatentArithmetic;
use rheon_layers_ffn::SwigluWeights;
use rheon_layers_ssm::DeltaArithmetic;

/// Limits like those measured on one GPU.
fn limits() -> ProductLimits {
    ProductLimits {
        forward: vec![(2048, 13), (4096, 15)],
        wide: 13,
        transposed: 4,
        experts: ExpertLimits {
            sorted: 64,
            picks: 16,
            per_expert: 4,
        },
    }
}

fn config(limits: ProductLimits) -> Config {
    let document = r#"{
        "hidden_size": 4096, "num_hidden_layers": 2, "vocab_size": 100, "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"], "mlp_layer_types": ["dense", "sparse"],
        "num_attention_heads": 64, "kv_lora_rank": 512, "qk_nope_head_dim": 256, "v_head_dim": 256,
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
        "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4},
        "n_routed_experts": 288, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
        "intermediate_size": 12288, "n_shared_experts": 1, "routed_scaling_factor": 1.0
    }"#;
    let mut config = serde_json::from_str::<Config>(document).unwrap();
    assert_eq!(config.limits, None);
    config.limits = Some(limits);
    config
}

fn prompt(tokens: usize) -> StepShape {
    StepShape::Prefill { tokens }
}

fn swiglu([gate, up, down]: [WeightArithmetic; 3]) -> SwigluWeights<WeightArithmetic> {
    SwigluWeights { gate, up, down }
}

#[test]
fn forward_limits_depend_on_the_wider_side() {
    let limits = limits();
    for (shape, rows) in [
        ([2048, 2048], 13),
        ([1, 2048], 13),
        ([2049, 64], 15),
        ([64, 2049], 15),
        ([4096, 4096], 15),
        ([4097, 64], 13),
        ([64, 4097], 13),
    ] {
        assert_eq!(limits.forward(rows - 1, shape), Stored, "{shape:?}");
        assert_eq!(limits.forward(rows, shape), Rounded, "{shape:?}");
    }
    assert_eq!(
        [3, 4].map(|rows| limits.transposed(rows)),
        [Stored, Rounded]
    );
}

#[test]
fn expert_limits_all_have_to_be_reached() {
    let limits = limits();
    // Sorted from 64 picks, however few the experts.
    assert_eq!([63, 64].map(|n| limits.experts(n, 4)), [Stored, Rounded]);
    // Four picks for each of 288 experts, rounded down.
    assert_eq!(
        [1151, 1152].map(|n| limits.experts(n, 288)),
        [Stored, Rounded]
    );
    let unsorted = ExpertLimits {
        sorted: 0,
        ..limits.experts
    };
    let limits = ProductLimits {
        experts: unsorted,
        ..limits
    };
    assert_eq!([15, 16].map(|n| limits.experts(n, 1)), [Stored, Rounded]);
}

/// Forward products, whatever the number of rows. Heads' maps have kernels of their own.
#[test]
fn native_products_are_fused() {
    let mut config = config(limits()).with_profile(Profile::Native);
    config.limits = None;
    for shape in [prompt(1), prompt(500), StepShape::Decode { sequences: 2 }] {
        let choices = Choices::new(&config, shape);
        let latent = choices.latent(1536);
        assert_eq!([latent.keys, latent.values, latent.gate], [Stored; 3]);
        let others = [latent.q_a, latent.q_b, latent.kv_a, latent.o];
        assert_eq!(others, [Fused; 4]);
        assert_eq!([latent.query, latent.key, latent.weight], [Fused; 3]);
        let delta = choices.delta(128, 100);
        assert_eq!([delta.q, delta.k, delta.v, delta.o, delta.b], [Fused; 5]);
        assert_eq!([delta.f_a, delta.f_b, delta.g_a, delta.g_b], [Fused; 4]);
        assert_eq!(choices.feed_forward(1), swiglu([Fused; 3]));
        assert_eq!(choices.experts(), swiglu([Fused; 3]));
        assert_eq!(choices.head(), Stored);
    }
}

/// Those that routed experts may use, whatever the step, as the config states them for the model's own experts: each step's choice is
/// one of them.
#[test]
fn every_choice_of_routed_experts_is_known_ahead() {
    type Own = <Preset<Dense> as Parts>::Experts;
    let native = {
        let mut config = config(limits()).with_profile(Profile::Native);
        config.limits = None;
        config
    };
    let replay = config(limits()).with_profile(Profile::Replay);
    let unlimited = {
        let mut config = replay.clone();
        config.limits = None;
        config
    };
    for (config, every) in [
        (&native, &[Fused][..]),
        (&unlimited, &[Stored][..]),
        (&replay, &[Stored, Rounded][..]),
    ] {
        let known = ExpertArithmetic::<Own>::expert_arithmetic(config, 1);
        let every: Vec<RecordArithmetic> = every.iter().map(|&c| [c; 3].into()).collect();
        assert_eq!(known, every, "{:?}", config.profile);
        let shapes = [1, 16, 17, 100, 500, 5000, usize::MAX].map(prompt);
        for shape in shapes.into_iter().chain([
            StepShape::Decode { sequences: 3 },
            StepShape::Verify { draft: 1 },
        ]) {
            let choice = RecordArithmetic::from(Choices::new(config, shape).experts());
            assert!(known.contains(&choice), "{shape:?}: {choice:?}");
        }
    }
}

#[test]
fn every_row_of_a_short_step_keeps_its_own_arithmetic() {
    // Even with limits that round from the first row.
    let config = config(ProductLimits {
        forward: Vec::new(),
        wide: 1,
        transposed: 1,
        experts: ExpertLimits {
            sorted: 0,
            picks: 0,
            per_expert: 0,
        },
    });
    for shape in [
        prompt(1),
        prompt(16),
        StepShape::Decode { sequences: 64 },
        StepShape::Verify { draft: 64 },
    ] {
        let choices = Choices::new(&config, shape);
        assert_eq!(choices.latent(1536), LatentArithmetic::default());
        assert_eq!(choices.delta(128, 128), DeltaArithmetic::default());
        for layer in 0..2 {
            assert_eq!(choices.feed_forward(layer), SwigluWeights::default());
        }
        assert_eq!(choices.experts(), SwigluWeights::default());
        assert_eq!(choices.head(), Stored);
    }
    let long = Choices::new(&config, prompt(17));
    assert_eq!(long.latent(1536).keys, Rounded);
    assert_eq!(long.experts(), swiglu([Rounded; 3]));
}

#[test]
fn a_long_chunk_rounds_everything_but_the_head_and_few_picks() {
    let config = config(limits());
    let choices = Choices::new(&config, prompt(17));
    assert_eq!(
        choices.latent(1536),
        LatentArithmetic {
            profile: Profile::Replay,
            q_a: Rounded,
            q_b: Rounded,
            kv_a: Rounded,
            keys: Rounded,
            values: Rounded,
            o: Rounded,
            query: Rounded,
            key: Rounded,
            weight: Rounded,
            gate: Stored,
        }
    );
    assert_eq!(
        choices.delta(128, 128),
        DeltaArithmetic {
            profile: Profile::Replay,
            q: Rounded,
            k: Rounded,
            v: Rounded,
            f_a: Rounded,
            f_b: Rounded,
            g_a: Rounded,
            g_b: Rounded,
            b: Rounded,
            o: Rounded,
        }
    );
    // A dense layer, then shared experts.
    assert_eq!(choices.feed_forward(0), swiglu([Rounded; 3]));
    assert_eq!(choices.feed_forward(1), swiglu([Rounded; 3]));
    assert_eq!(choices.head(), Stored);
    // Eight picks a row: 1,152 of them from 144 rows.
    for (rows, choice) in [(17, Stored), (143, Stored), (144, Rounded)] {
        let experts = Choices::new(&config, prompt(rows)).experts();
        assert_eq!(experts, swiglu([choice; 3]), "{rows} rows");
        // Shared experts don't wait for them.
        assert_eq!(
            Choices::new(&config, prompt(rows)).feed_forward(1),
            swiglu([Rounded; 3])
        );
    }
    let mut without = config.clone();
    without.limits = None;
    let stored = Choices::new(&without, prompt(500));
    assert_eq!(stored.latent(1536), LatentArithmetic::default());
    assert_eq!(stored.experts(), SwigluWeights::default());
}

/// One product's choice, of a layer's.
type Of<T> = fn(&T) -> WeightArithmetic;

/// Which products round when only forward ones of at most a certain width do: so each uses its own sizes.
#[test]
fn each_product_asks_with_its_own_sizes() {
    let up_to = |widest: usize| {
        config(ProductLimits {
            forward: vec![(widest, 1)],
            wide: usize::MAX,
            transposed: usize::MAX,
            ..limits()
        })
    };
    let (latent, delta) = (
        |widest| Choices::new(&up_to(widest), prompt(17)).latent(1536),
        |widest| Choices::new(&up_to(widest), prompt(17)).delta(128, 100),
    );
    let widths: [(Of<LatentArithmetic>, usize); 8] = [
        (|a| a.q_a, 4096),
        (|a| a.q_b, 64 * 256),
        (|a| a.kv_a, 4096),
        (|a| a.values, 512),
        (|a| a.o, 64 * 256),
        (|a| a.query, 32 * 128),
        (|a| a.key, 4096),
        (|a| a.weight, 4096),
    ];
    for (at, (of, width)) in widths.into_iter().enumerate() {
        assert_eq!(of(&latent(width - 1)), Stored, "latent {at}");
        assert_eq!(of(&latent(width)), Rounded, "latent {at}");
        assert_eq!(latent(usize::MAX).keys, Stored);
    }
    let inputs = 3 * 8192 + 128 + 100 + 64;
    let widths: [(Of<DeltaArithmetic>, usize); 9] = [
        // All inputs, stacked.
        (|a| a.q, inputs),
        (|a| a.k, inputs),
        (|a| a.v, inputs),
        (|a| a.f_a, inputs),
        (|a| a.g_a, inputs),
        (|a| a.b, inputs),
        (|a| a.f_b, 8192),
        (|a| a.g_b, 8192),
        (|a| a.o, 8192),
    ];
    for (at, (of, width)) in widths.into_iter().enumerate() {
        assert_eq!(of(&delta(width - 1)), Stored, "delta {at}");
        assert_eq!(of(&delta(width)), Rounded, "delta {at}");
    }
    // Gate and up are stacked too.
    for (layer, stacked, down) in [(0, 2 * 12288, 12288), (1, 4096, 4096)] {
        let swiglu = |widest| Choices::new(&up_to(widest), prompt(17)).feed_forward(layer);
        assert_eq!(
            [swiglu(stacked - 1), swiglu(stacked)].map(|a| a.gate),
            [Stored, Rounded]
        );
        assert_eq!(
            [swiglu(stacked - 1), swiglu(stacked)].map(|a| a.up),
            [Stored, Rounded]
        );
        assert_eq!(
            [swiglu(down - 1), swiglu(down)].map(|a| a.down),
            [Stored, Rounded]
        );
    }
}

#[test]
fn choices_survive_the_order_of_a_record() {
    for choices in [
        swiglu([Rounded, Stored, Stored]),
        swiglu([Stored, Rounded, Stored]),
        swiglu([Stored, Stored, Rounded]),
    ] {
        let record = RecordArithmetic::from(choices);
        assert_eq!(SwigluWeights::from(&record), choices);
    }
}
