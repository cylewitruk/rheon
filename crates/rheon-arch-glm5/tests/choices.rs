//! Which weights each product uses.

use rheon_arch_glm5::{Choices, Config, HOME, spec};
use rheon_core::{
    Dense, ExpertArithmetic, Profile, RecordArithmetic, Set,
    WeightArithmetic::{self, Fused, Rounded, Stored},
};
use rheon_layers::{
    attn::LatentArithmetic,
    ffn::SwigluWeights,
    moe::{Own, Swiglu},
    ssm::DeltaArithmetic,
};

fn config(profile: Profile) -> Config {
    let document = r#"{
        "hidden_size": 4096, "num_hidden_layers": 2, "vocab_size": 100, "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"], "mlp_layer_types": ["dense", "sparse"],
        "num_attention_heads": 64, "kv_lora_rank": 512, "qk_nope_head_dim": 256, "v_head_dim": 256,
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
        "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4},
        "n_routed_experts": 288, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
        "intermediate_size": 12288, "n_shared_experts": 1, "routed_scaling_factor": 1.0
    }"#;
    serde_json::from_str::<Config>(document)
        .unwrap()
        .with_profile(profile)
}

fn swiglu([gate, up, down]: [WeightArithmetic; 3]) -> SwigluWeights<WeightArithmetic> {
    SwigluWeights { gate, up, down }
}

/// Forward products. Heads' maps have kernels of their own.
#[test]
fn native_products_are_fused() {
    let config = config(Profile::Native);
    let choices = Choices::new(&config);

    let latent = choices.latent();
    assert_eq!([latent.keys, latent.values, latent.gate], [Stored; 3]);
    let others = [latent.q_a, latent.q_b, latent.kv_a, latent.o];
    assert_eq!(others, [Fused; 4]);
    assert_eq!([latent.query, latent.key, latent.weight], [Fused; 3]);

    let delta = choices.delta();
    assert_eq!([delta.q, delta.k, delta.v, delta.o, delta.b], [Fused; 5]);
    assert_eq!([delta.f_a, delta.f_b, delta.g_a, delta.g_b], [Fused; 4]);

    assert_eq!(choices.swiglu(), swiglu([Fused; 3]));
    assert_eq!(choices.join(), Fused);
}

#[test]
fn replays_store_every_product() {
    let config = config(Profile::Replay);
    let choices = Choices::new(&config);

    assert_eq!(choices.latent(), LatentArithmetic::default());
    assert_eq!(choices.delta(), DeltaArithmetic::default());
    assert_eq!(choices.swiglu(), SwigluWeights::default());
    assert_eq!(choices.join(), Stored);
}

/// The one choice routed experts use, as the model's spec states it for its own experts.
#[test]
fn every_choice_of_routed_experts_is_known_ahead() {
    type Routed = Set<Swiglu, Dense, Own>;

    for (profile, choice) in [(Profile::Native, Fused), (Profile::Replay, Stored)] {
        let resolved = spec::spec(&config(profile), HOME)
            .unwrap()
            .resolve()
            .unwrap();
        let known = ExpertArithmetic::<Routed>::expert_arithmetic(&resolved, 1);
        assert_eq!(known, [RecordArithmetic::from([choice; 3])], "{profile:?}");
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
