//! Settings against the model authors' code, and what its spec refuses of settings changed after they were read.

use std::{collections::BTreeSet, fs, path::Path};

use rheon_arch_llama::{Config, ConfigError, spec};
use rheon_core::DType;
use rheon_layers::attn::{Frequencies, Scaling};
use rheon_settings::{Read, Result, strictly};
use serde_json::{Map, Value, json};
use std::assert_matches;

/// Settings that change what the model calculates.
const READ: [&str; 27] = [
    "attention_bias",
    "attention_chunk_size",
    "dtype",
    "eos_token_id",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "intermediate_size",
    "is_causal",
    "layer_types",
    "max_position_embeddings",
    "mlp_bias",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "num_kv_shared_layers",
    "original_max_position_embeddings",
    "partial_rotary_factor",
    "per_layer_config",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "sliding_window",
    "tie_word_embeddings",
    "torch_dtype",
    "vocab_size",
];

/// Settings that don't, with why.
const WITHOUT_EFFECT: [(&str, &str); 23] = [
    ("_commit_hash", "where it came from"),
    ("architectures", "which class reads it"),
    ("attention_dropout", "training"),
    ("attn_implementation", "how it's calculated"),
    ("bos_token_id", "the tokenizer's"),
    ("chunk_size_feed_forward", "how it's calculated"),
    ("experts_implementation", "how it's calculated"),
    ("id2label", "classifiers"),
    ("initializer_range", "training"),
    ("is_encoder_decoder", "other models"),
    ("label2id", "classifiers"),
    ("model_type", "which class reads it"),
    ("name_or_path", "where it came from"),
    ("num_labels", "classifiers"),
    ("number_of_conv_states", "other models"),
    ("output_attentions", "what is returned"),
    ("output_hidden_states", "what is returned"),
    ("pad_token_id", "training, and batches"),
    ("pretraining_tp", "nothing reads it any more"),
    ("problem_type", "classifiers"),
    ("return_dict", "what is returned"),
    ("transformers_version", "where it came from"),
    ("use_cache", "how it's calculated"),
];

/// Settings of rotations that aren't built.
const OTHER_ROTATIONS: [&str; 9] = [
    "attention_factor",
    "beta_fast",
    "beta_slow",
    "long_factor",
    "mrope_section",
    "mscale",
    "mscale_all_dim",
    "short_factor",
    "truncate",
];

fn fixture() -> Value {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/settings.json");
    serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
}

fn read(document: &Value) -> Result<Config> {
    strictly(document).map(|Read { settings, .. }| settings)
}

/// A small model's document, with `more`.
fn with(more: &Value) -> Value {
    let mut document =
        json!({"hidden_size": 64, "num_attention_heads": 4, "intermediate_size": 96});
    let table: &mut Map<_, _> = document.as_object_mut().unwrap();
    table.extend(more.as_object().unwrap().clone());
    document
}

fn refused(more: &Value) -> ConfigError {
    Config::try_from(&with(more)).unwrap_err()
}

fn names<'a>(names: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    names.into_iter().map(String::from).collect()
}

#[test]
fn every_setting_of_the_authors_is_read_or_known_to_have_no_effect() {
    let fixture = fixture();
    let known = fixture["settings"].as_object().unwrap();
    let Read { unread, .. } = strictly::<Config>(&fixture["settings"]).unwrap();
    let without = names(WITHOUT_EFFECT.map(|(name, _)| name));
    assert_eq!(names(unread.iter().map(|n| &**n)), without);
    let all: BTreeSet<_> = names(READ).union(&without).cloned().collect();
    assert_eq!(names(known.keys().map(|n| &**n)), all);
    // What decides about tokens isn't the model's, and nothing here reads it.
    let generation = fixture["generation"].as_array().unwrap();
    let generation = names(generation.iter().map(|n| n.as_str().unwrap()));
    assert!(generation.is_disjoint(&names(READ)));
}

#[test]
fn every_setting_of_a_rotation_is_read_or_another_ones() {
    let fixture = fixture();
    let known: Vec<_> = fixture["rope"].as_array().unwrap().iter().collect();
    let table: Map<_, _> = known
        .iter()
        .map(|name| (name.as_str().unwrap().into(), Value::Null))
        .collect();
    let document = with(&json!({ "rope_parameters": table }));
    let Read { unread, .. } = strictly::<Config>(&document).unwrap();
    let others = OTHER_ROTATIONS.map(|name| format!("rope_parameters.?.{name}"));
    assert_eq!(names(unread.iter().map(|n| &**n)), BTreeSet::from(others));
}

#[test]
fn documents_are_read_as_the_authors_do() {
    let fixture = fixture();
    let (mut smoothed, mut others) = (0, 0);
    for case in fixture["documents"].as_array().unwrap() {
        let (given, expected) = (&case["given"], &case["read"]);
        let config = read(given);
        if !expected["reads_all"].as_bool().unwrap() {
            assert!(config.is_err());
            assert_matches!(Config::try_from(given), Err(ConfigError::Window));
            others += 1;
            continue;
        }
        let config = config.unwrap_or_else(|e| panic!("{given}: {e}"));
        let size = |name: &str| usize::try_from(expected[name].as_u64().unwrap()).unwrap();
        let is = |name: &str| expected[name].as_bool().unwrap();
        let frequencies = frequencies(
            &expected["head_dim"],
            &expected["theta"],
            &expected["llama3"],
        );
        smoothed += usize::from(frequencies.scaling != Scaling::None);
        #[expect(clippy::cast_possible_truncation, reason = "as it's read")]
        let norm_eps = expected["rms_norm_eps"].as_f64().unwrap() as f32;
        let expected = Config {
            dtype: match expected["dtype"].as_str() {
                None => None,
                Some("float32") => Some(DType::F32),
                Some("float16") => Some(DType::F16),
                Some("bfloat16") => Some(DType::BF16),
                Some(other) => panic!("{other}"),
            },
            hidden: size("hidden_size"),
            vocab: size("vocab_size"),
            layers: size("num_hidden_layers"),
            heads: size("num_attention_heads"),
            key_heads: size("num_key_value_heads"),
            head: size("head_dim"),
            intermediate: size("intermediate_size"),
            norm_eps,
            frequencies,
            attention_bias: is("attention_bias"),
            feed_bias: is("mlp_bias"),
            tied: is("tie_word_embeddings"),
            ends: ids(given.get("eos_token_id")),
        };
        assert_eq!(config, expected, "{given}");
    }
    assert!(smoothed > 100);
    assert_eq!(others, 6);
}

fn frequencies(dim: &Value, theta: &Value, llama3: &Value) -> Frequencies {
    let number = |value: &Value| value.as_f64().unwrap();
    Frequencies {
        dim: usize::try_from(dim.as_u64().unwrap()).unwrap(),
        theta: number(theta),
        scaling: match llama3.as_array() {
            None => Scaling::None,
            Some(of) => Scaling::Smoothed {
                factor: number(&of[0]),
                low: number(&of[1]),
                high: number(&of[2]),
                original: usize::try_from(of[3].as_u64().unwrap()).unwrap(),
            },
        },
    }
}

#[test]
fn frequencies_are_the_authors() {
    let fixture = fixture();
    let (mut same, mut all) = (0, 0);
    for table in fixture["tables"].as_array().unwrap() {
        let of = &table["of"];
        let ours = frequencies(&of[0], &of[1], &of[2]).table();
        let theirs = table["frequencies"].as_array().unwrap();
        assert_eq!(ours.len(), theirs.len(), "{of}");
        for (&ours, theirs) in ours.iter().zip(theirs) {
            let theirs = theirs.as_f64().unwrap();
            let off = (f64::from(ours) / theirs - 1.0).abs();
            assert!(off < 5e-7, "{of}: {ours} and {theirs}");
            same += usize::from(off == 0.0);
            all += 1;
        }
    }
    assert!(same * 10 > all * 9, "{same} of {all}");
}

#[test]
fn a_tables_bits_are_these() {
    let scaling = Scaling::Smoothed {
        factor: 8.0,
        low: 1.0,
        high: 4.0,
        original: 8192,
    };
    for (scaling, theta, expected) in [
        (Scaling::None, 1e4, 0xa2ba_d43d_3b76_c197),
        (Scaling::None, 16_777_217.0, 0x9476_378d_a925_cefd),
        (scaling, 5e5, 0x5b81_66a9_7b87_5595),
    ] {
        let frequencies = Frequencies {
            dim: 128,
            theta,
            scaling,
        };
        // FNV-1a.
        let table = frequencies.table();
        let hash = table
            .iter()
            .flat_map(|f| f.to_bits().to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        assert_eq!(hash, expected, "{theta}: {hash:#x}");
    }
}

#[test]
fn what_cant_be_calculated_is_refused() {
    assert_matches!(refused(&json!({ "hidden_act": "gelu" })), ConfigError::Activation { name } if name == "gelu");
    assert_matches!(
        refused(&json!({"per_layer_config":{"0":{"head_dim":8}}})),
        ConfigError::Overrides
    );
    for (key, field, kind) in [
        ("rope_parameters", "rope_type", "yarn"),
        ("rope_scaling", "type", "linear"),
    ] {
        let error = refused(&json!({(key): {(field):kind,"factor":2.0}}));
        assert_matches!(error, ConfigError::RotationKind { kind: actual } if actual == kind);
    }
    assert_matches!(
        refused(&json!({"num_kv_shared_layers":1})),
        ConfigError::SharedKeys
    );
    assert_matches!(refused(&json!({ "dtype": "float64" })), ConfigError::Dtype { dtype } if dtype == "float64");

    let mut scaling = json!({"type":"llama3","factor":2.0,"low_freq_factor":1});
    assert_matches!(
        refused(&json!({"rope_scaling":scaling})),
        ConfigError::RotationField {
            name: "high_freq_factor"
        }
    );
    scaling["high_freq_factor"] = json!(4);

    assert_matches!(
        refused(&json!({"partial_rotary_factor":1.5,"rope_scaling":scaling})),
        ConfigError::PartialRotation { .. }
    );
    scaling["partial_rotary_factor"] = json!(0.5);
    assert_matches!(
        refused(&json!({"rope_scaling":scaling})),
        ConfigError::PartialRotation { .. }
    );
}

#[test]
fn settings_that_dont_fit_each_other_are_refused() {
    for more in [
        json!({"num_key_value_heads": 3}),
        json!({"num_key_value_heads": 0}),
        json!({"num_attention_heads": 0}),
        json!({"hidden_size": 0}),
        json!({"head_dim": 15}),
        json!({"head_dim": 0}),
        json!({"vocab_size": 1_u64 << 60}),
        json!({"head_dim": 1_u64 << 62}),
        json!({"hidden_size": 64.5}),
        json!({"hidden_size": null}),
        json!({"rope_theta": "10000"}),
        json!({"layer_types": ["full_attention"]}),
    ] {
        refused(&more);
    }
    let invalid = with(&json!({"rope_parameters": {"factor": "8"}}));
    assert_matches!(
        read(&invalid),
        Err(rheon_settings::Error::Setting { path, .. })
            if path.starts_with("rope_parameters")
    );
    // Unusual, but all right.
    for more in [
        json!({"head_dim": 10}),
        json!({"hidden_size": 65, "head_dim": 16}),
    ] {
        read(&with(&more)).unwrap();
    }
}

#[test]
fn a_spec_refuses_settings_that_dont_fit_before_it_makes_its_layers() {
    let read = read(&with(&json!({"num_hidden_layers": 2}))).unwrap();
    spec(&read).unwrap();

    // Without layers, sizes are still checked.
    let mut empty = read.clone();
    (empty.layers, empty.vocab) = (0, 0);
    assert!(spec(&empty).is_err());

    // As many layers as the decoder numbers parts for, two a layer, and one more.
    let mut many = read.clone();
    many.layers = 1 << 15;
    assert!(spec(&many).is_ok());
    for layers in [(1 << 15) + 1, usize::MAX] {
        many.layers = layers;
        assert!(spec(&many).is_err(), "{layers}");
    }
}

/// Token ids written as one or a list, as the document has them: the authors' 2 if it hasn't any, none if it says none.
fn ids(value: Option<&Value>) -> Vec<u32> {
    let id = |v: &Value| u32::try_from(v.as_u64().unwrap()).unwrap();
    match value {
        None => vec![2],
        Some(Value::Array(ids)) => ids.iter().map(id).collect(),
        Some(Value::Null) => Vec::new(),
        Some(one) => vec![id(one)],
    }
}

#[test]
fn end_tokens_are_the_authors_unless_the_document_says() {
    let ends = |more: &Value| read(&with(more)).unwrap().ends;
    assert_eq!(ends(&json!({})), [2]);
    assert_eq!(ends(&json!({"eos_token_id": null})), [0; 0]);
    assert_eq!(ends(&json!({"eos_token_id": 7})), [7]);
    assert_eq!(ends(&json!({"eos_token_id": [7, 9]})), [7, 9]);
}
