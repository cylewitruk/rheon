//! Settings of each type: as their checkpoints write them, with settings left out, and refused.

#![recursion_limit = "256"]

use std::assert_matches;

use rheon_arch_qwen4::{Config, ConfigError, FeedKind, LayerKind};
use rheon_core::DType;
use rheon_layers::ssm::OutputGate;
use serde_json::{Value, json};

fn read(document: Value) -> Result<Config, serde_json::Error> {
    serde_json::from_value(document)
}

/// The checkpoint's settings, as far as they decide anything here.
fn checkpoint() -> Value {
    let layers: Vec<&str> = (0..40)
        .map(|l| {
            if (l + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    json!({
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "eos_token_id": 248_044,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": layers,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                                "rope_theta": 10_000_000, "rope_type": "default"},
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid",
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "vocab_size": 248_320,
            "mtp_num_hidden_layers": 1
        }
    })
}

#[test]
fn the_checkpoints_settings_are_read() {
    let c = read(checkpoint()).unwrap();
    assert_eq!(c.dtype, Some(DType::BF16));
    assert_eq!(
        c.layers
            .iter()
            .filter(|&&k| k == LayerKind::Indexed)
            .count(),
        10
    );
    assert_eq!(c.layers[3], LayerKind::Indexed);
    assert_eq!((c.frequencies.dim, c.frequencies.theta), (64, 1e7));
    assert_eq!(
        (
            c.index.unwrap().index.heads,
            c.index.unwrap().index.dim,
            c.index.unwrap().index.topk,
            c.index.unwrap().index.block
        ),
        (4, 128, 2048, 4)
    );
    assert_eq!(c.index.unwrap().rotated, 64);
    assert_eq!(c.delta.gate, OutputGate::Sigmoid);
    assert_eq!((c.streams.streams, c.streams.rank), (4, 256));
    let experts = FeedKind::Experts {
        experts: 256,
        top: 8,
        inner: 512,
        shared: 512,
        normalize: true,
    };
    assert_eq!(c.feed, experts);
    let n = c.ngrams.as_ref().unwrap();
    assert_eq!(
        (n.layers.clone(), n.embed, n.base, n.divisible, n.seed),
        (vec![1], 2048, 10_000_000, 512, 1234)
    );
    assert_eq!(c.ends, [248_044]);
    assert!(!c.tied);
}

#[test]
fn settings_left_out_take_their_types_defaults() {
    let bare = |model_type: &str| json!({"model_type": model_type, "eos_token_id": 1});
    let moe = read(bare("qwen4_moe_text")).unwrap();
    let dense = read(bare("qwen4_text")).unwrap();
    assert_eq!(
        (
            moe.index.unwrap().index.heads,
            dense.index.unwrap().index.heads
        ),
        (4, 16)
    );
    assert_eq!(moe.layers.len(), 40);
    assert_eq!(moe.layers[3], LayerKind::Indexed);
    // The whole head turns, theta 10,000, a SiLU gate; a dtype of the checkpoint's own.
    assert_eq!((moe.frequencies.dim, moe.frequencies.theta), (256, 1e4));
    assert_eq!((moe.delta.gate, moe.dtype), (OutputGate::Silu, None));
    assert_eq!(dense.feed, FeedKind::Dense { inner: 12_288 });
    assert!(matches!(
        moe.feed,
        FeedKind::Experts {
            experts: 512,
            top: 10,
            normalize: true,
            ..
        }
    ));
    assert_eq!((moe.ngrams, dense.ngrams), (None, None));
    // Exp has no index of its own.
    assert!(read(bare("qwen4_exp_text")).is_err());
    let mut exp = checkpoint();
    exp["text_config"]["model_type"] = json!("qwen4_exp_text");
    assert_eq!(read(exp).unwrap(), read(checkpoint()).unwrap());
    let mut kept = checkpoint();
    kept["text_config"]["norm_topk_prob"] = json!(false);
    assert!(matches!(
        read(kept).unwrap().feed,
        FeedKind::Experts {
            normalize: false,
            ..
        }
    ));
}

#[test]
fn settings_that_dont_fit_are_refused() {
    let with = |key: &str, value: Value| {
        let mut document = checkpoint();
        document["text_config"][key] = value;
        read(document)
    };
    assert!(with("hidden_act", json!("gelu")).is_err());
    assert!(with("output_gate_type", json!("tanh")).is_err());
    assert!(with("attention_bias", json!(true)).is_err());
    assert!(with("indexer_kv_heads", json!(2)).is_err());
    // n-grams before an attention layer, or past the last.
    assert!(with("ple_layer_ids", json!([4])).is_err());
    assert!(with("ple_layer_ids", json!([41])).is_err());
    assert!(with("layer_types", json!(vec!["sliding_attention"; 40])).is_err());
    let mut rope = checkpoint();
    rope["text_config"]["rope_parameters"]["rope_type"] = json!("yarn");
    assert!(read(rope).is_err());
    assert!(read(json!({"model_type": "qwen3_5_moe_text"})).is_err());
}

#[test]
fn an_old_rotation_comes_first_and_ends_are_the_text_models() {
    let mut old = checkpoint();
    old["text_config"]["rope_scaling"] = json!({"rope_type": "default", "rope_theta": 500_000});
    assert_eq!(read(old).unwrap().frequencies.theta, 5e5);
    let mut yarn = checkpoint();
    yarn["text_config"]["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
    assert!(read(yarn).is_err());
    // A reply ends at the outer tokens; a history at the text model's.
    let mut ends = checkpoint();
    ends["eos_token_id"] = json!([7, 8]);
    let c = read(ends).unwrap();
    assert_eq!(
        (c.ends.clone(), c.ngrams.unwrap().end),
        (vec![7, 8], 248_044)
    );
    // Exp needs no index without layers that read by one.
    let delta = json!({"model_type": "qwen4_exp_text", "num_hidden_layers": 3, "eos_token_id": 1});
    assert_eq!(read(delta).unwrap().index, None);
}

#[test]
fn a_text_model_that_doesnt_read_is_refused_and_ends_said_empty_stay() {
    let mut bad = checkpoint();
    bad["text_config"]["hidden_size"] = json!("wide");
    assert!(read(bad).is_err());
    for none in [json!([]), Value::Null] {
        let mut document = checkpoint();
        document["eos_token_id"] = none;
        let c = read(document).unwrap();
        assert_eq!((c.ends.clone(), c.ngrams.unwrap().end), (vec![], 248_044));
    }
}

#[test]
fn the_layers_that_guess_are_read_and_checked_only_when_one_runs() {
    let c = read(checkpoint()).unwrap();
    assert_eq!(c.guesses, [Some(LayerKind::Indexed)]);
    assert!(!c.guessing);
    let mut on = c;
    on.guessing = true;
    on.validate().unwrap();
    // The older settings name their kinds; one that isn't indexed is refused only when it runs.
    let mut older = checkpoint();
    older["text_config"]["mtp"] = json!({"layer_types": ["linear_attention"]});
    let mut c = read(older).unwrap();
    assert_eq!(c.guesses, [Some(LayerKind::Delta)]);
    c.guessing = true;
    assert_matches!(c.validate(), Err(ConfigError::DraftKind));
    // Listed kinds come first, and a kind not read is read as none.
    let mut listed = checkpoint();
    listed["text_config"]["mtp_num_hidden_layers"] = json!(2);
    listed["text_config"]["mtp_layer_types"] = json!(["sliding_attention", "full_attention"]);
    let mut c = read(listed).unwrap();
    assert_eq!(c.guesses, [None, Some(LayerKind::Indexed)]);
    c.guessing = true;
    assert_matches!(c.validate(), Err(ConfigError::DraftKind));
    // As many as said: none, whatever is listed.
    let mut zero = checkpoint();
    zero["text_config"]["mtp_num_hidden_layers"] = json!(0);
    zero["text_config"]["mtp_layer_types"] = json!(["full_attention"]);
    let mut c = read(zero).unwrap();
    assert_eq!(c.guesses, []);
    c.guessing = true;
    assert_matches!(c.validate(), Err(ConfigError::MissingDraft));
    // Without any, nothing guesses.
    let mut none = checkpoint();
    none["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("mtp_num_hidden_layers");
    let mut c = read(none).unwrap();
    assert_eq!(c.guesses, []);
    c.guessing = true;
    assert_matches!(c.validate(), Err(ConfigError::MissingDraft));
}
