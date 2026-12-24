//! Reading settings as checkpoints write them.

use std::assert_matches;

use rheon_arch_qwen35::{Config, ConfigError, LayerKind};
use rheon_core::DType;
use serde_json::{Value, json};

/// The text settings of the public Qwen3.5-35B-A3B.
fn text() -> Value {
    json!({
        "attention_bias": false,
        "attn_output_gate": true,
        "dtype": "bfloat16",
        "eos_token_id": 248_044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "mlp_only_layers": [],
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "shared_expert_intermediate_size": 512,
        "vocab_size": 248_320,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25
        }
    })
}

#[test]
fn a_checkpoints_settings_are_read() {
    let document = json!({
        "model_type": "qwen3_5_moe",
        "tie_word_embeddings": false,
        "eos_token_id": [248_046, 248_044],
        "text_config": text(),
    });
    let c = Config::try_from(&document).unwrap();
    assert_eq!(
        serde_json::from_value::<Config>(document.clone()).unwrap(),
        c
    );
    assert_eq!((c.dtype, c.hidden, c.vocab), (DType::BF16, 2048, 248_320));
    let full = c.layers.iter().filter(|&&k| k == LayerKind::Full).count();
    assert_eq!(
        (c.layers.len(), full, c.layers[3]),
        (40, 10, LayerKind::Full)
    );
    assert_eq!(
        (
            c.delta.key_heads,
            c.delta.value_heads,
            c.delta.key_dim,
            c.delta.taps
        ),
        (16, 32, 128, 4)
    );
    assert_eq!(
        (c.attend.heads, c.attend.key_heads, c.attend.key),
        (16, 2, 256)
    );
    assert!((c.attend.scale - 1.0 / 16.0).abs() < f32::EPSILON);
    assert_eq!(c.frequencies.dim, 64);
    assert_eq!((c.experts, c.top, c.inner, c.shared), (256, 8, 512, 512));
    assert_eq!(c.ends, [248_046, 248_044]);
    assert!(!c.tied);
    // Alone, with the text's own end token, and kinds listed.
    let mut alone = text();
    alone["layer_types"] = json!(
        (0..40)
            .map(|l| if l % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>()
    );
    let alone = Config::try_from(&alone).unwrap();
    assert_eq!((alone.layers, alone.ends), (c.layers, vec![248_044]));
}

#[test]
fn what_isnt_built_is_refused() {
    let mut settings = text();
    settings["num_experts_per_tok"] = json!(300);
    assert_matches!(
        Config::try_from(&settings),
        Err(ConfigError::Experts {
            top: 300,
            experts: 256
        })
    );

    for (key, value) in [
        ("mlp_only_layers", json!([0])),
        ("attn_output_gate", json!(false)),
        ("attention_bias", json!(true)),
        ("hidden_act", json!("gelu")),
        ("linear_num_value_heads", json!(24)),
    ] {
        let mut text = text();
        text[key] = value;
        assert_matches!(Config::try_from(&text), Err(_), "{key}");
    }
}

#[test]
fn attention_and_delta_attention_of_rows_of_another_type_are_refused() {
    let config = Config::try_from(&text()).unwrap();
    config.validate().unwrap();

    let mut attention = config.clone();
    attention.attend.dtype = DType::F32;
    assert_matches!(
        attention.validate(),
        Err(ConfigError::Attention { dtype: DType::F32 })
    );

    let mut delta = config;
    delta.delta.dtype = DType::F32;
    assert_matches!(
        delta.validate(),
        Err(ConfigError::Delta {
            dtype: DType::F32,
            ..
        })
    );
}

#[test]
fn what_isnt_said_is_the_authors_default() {
    let mut text = text();
    let map = text.as_object_mut().unwrap();
    map.remove("full_attention_interval");
    map["rope_parameters"]
        .as_object_mut()
        .unwrap()
        .remove("partial_rotary_factor");
    let c = Config::try_from(&text).unwrap();
    assert_eq!(c.frequencies.dim, 64);
    let full: Vec<_> = (0..40)
        .filter(|&l| c.layers[l] == LayerKind::Full)
        .collect();
    assert_eq!(full, (3..40).step_by(4).collect::<Vec<_>>());
}

#[test]
fn a_share_of_a_head_is_cut_down_and_the_old_spelling_is_read() {
    let mut text = text();
    text["rope_parameters"] =
        json!({"type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.3});
    // 256 · 0.3 = 76.8: 76 turn.
    assert_eq!(Config::try_from(&text).unwrap().frequencies.dim, 76);
    text["rope_parameters"]["type"] = json!("yarn");
    assert_matches!(Config::try_from(&text), Err(_));
}

#[test]
fn end_tokens_beside_the_text_win_even_if_none() {
    let nested = |ends: Value| json!({"text_config": text(), "eos_token_id": ends});
    assert_eq!(Config::try_from(&nested(json!([]))).unwrap().ends, [0; 0]);
    assert_eq!(Config::try_from(&nested(json!(5))).unwrap().ends, [5]);
    let without = json!({"text_config": text()});
    assert_eq!(Config::try_from(&without).unwrap().ends, [248_044]);
}

#[test]
fn an_old_scaling_wins_and_theta_has_a_default() {
    let mut text = text();
    text.as_object_mut().unwrap().remove("rope_parameters");
    text["rope_theta"] = json!(500_000.0);
    text["rope_scaling"] = json!({"rope_type": "linear", "factor": 2.0});
    assert_matches!(Config::try_from(&text), Err(_));
    text["rope_scaling"] = json!({"type": "default"});
    let c = Config::try_from(&text).unwrap();
    assert!((c.frequencies.theta - 500_000.0).abs() < f64::EPSILON);
    text.as_object_mut().unwrap().remove("rope_theta");
    let c = Config::try_from(&text).unwrap();
    assert!((c.frequencies.theta - 10_000.0).abs() < f64::EPSILON);
    assert_eq!(c.frequencies.dim, 64);
}

#[test]
fn an_empty_old_scaling_leaves_the_parameters() {
    let mut text = text();
    text["rope_scaling"] = json!({});
    let c = Config::try_from(&text).unwrap();
    assert!((c.frequencies.theta - 10_000_000.0).abs() < f64::EPSILON);
    // One that says anything replaces them.
    text["rope_scaling"] = json!({"factor": 2.0});
    let c = Config::try_from(&text).unwrap();
    assert!((c.frequencies.theta - 10_000.0).abs() < f64::EPSILON);
}
