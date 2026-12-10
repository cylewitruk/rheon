//! A tiny GLM-5's document and made-up weights under the names a checkpoint has, for the tests of every crate that runs one.

#![allow(dead_code, reason = "each test uses a part of it")]

use std::collections::HashMap;

use rheon_core::{DType, TensorDesc, TensorSource, TensorView};

pub const HIDDEN: usize = 8;
pub const VOCAB: usize = 11;
pub const EXPERTS: u16 = 5;

/// Delta attention and a dense layer, then both kinds of attention with experts.
pub fn document() -> String {
    r#"{
        "text_config": {
            "hidden_size": 8, "num_hidden_layers": 3, "vocab_size": 11, "rms_norm_eps": 1e-5,
            "layer_types": ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "num_attention_heads": 2, "q_lora_rank": 3, "kv_lora_rank": 5, "qk_nope_head_dim": 4, "v_head_dim": 3,
            "index_n_heads": 2, "index_head_dim": 3, "index_topk": 4, "index_kpool": 2,
            "linear_attn_config": {"num_heads": 2, "head_dim": 3, "short_conv_kernel_size": 3},
            "n_routed_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": 3, "intermediate_size": 6,
            "n_shared_experts": 2, "routed_scaling_factor": 1.5, "swiglu_limit": 2.0, "hc_mult": 3
        },
        "vision_config": {}
    }"#
    .into()
}

/// Made-up weights under the names a checkpoint has.
#[derive(Clone, Default)]
pub struct Weights(pub HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Weights {
    pub fn add(&mut self, name: &str, shape: &[usize]) {
        let seed: usize = name.bytes().map(usize::from).sum();
        let values = (0..shape.iter().product::<usize>()).map(|i| {
            let v = u16::try_from((seed * 13 + i * 37 + i * i * 7) % 97).unwrap();
            f32::from(v) / 60.0 - 0.8
        });
        let bytes = values.flat_map(f32::to_le_bytes).collect();
        self.0
            .insert(name.into(), (TensorDesc::new(DType::F32, shape), bytes));
    }

    pub fn new() -> Self {
        let mut w = Self::default();
        let p = "model.language_model.";
        w.add(&format!("{p}embed_tokens.weight"), &[VOCAB, HIDDEN]);
        w.add(&format!("{p}norm.weight"), &[HIDDEN]);
        w.add("lm_head.weight", &[VOCAB, HIDDEN]);
        // Layer 3 guesses further ahead: it has no hyper-connections.
        let draft = format!("{p}layers.3");
        for norm in ["enorm", "hnorm", "shared_head.norm"] {
            w.add(&format!("{draft}.{norm}.weight"), &[HIDDEN]);
        }
        w.add(&format!("{draft}.eh_proj.weight"), &[HIDDEN, 2 * HIDDEN]);
        for layer in 0..4 {
            let l = format!("{p}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                w.add(&format!("{l}.{norm}.weight"), &[HIDDEN]);
            }
            for part in ["attn", "ffn"].into_iter().filter(|_| layer < 3) {
                w.add(&format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
                w.add(&format!("{l}.hc_{part}_base"), &[15]);
                w.add(&format!("{l}.hc_{part}_scale"), &[3]);
            }
            let a = format!("{l}.self_attn");
            let parts: &[(&str, &[usize])] = if layer % 2 == 1 {
                &[
                    ("q_a_proj.weight", &[3, HIDDEN]),
                    ("q_a_layernorm.weight", &[3]),
                    ("q_b_proj.weight", &[8, 3]),
                    ("kv_a_proj_with_mqa.weight", &[5, HIDDEN]),
                    ("kv_a_layernorm.weight", &[5]),
                    ("kv_b_proj.weight", &[14, 5]),
                    ("o_proj.weight", &[HIDDEN, 6]),
                    ("indexer.wq_b.weight", &[6, 3]),
                    ("indexer.wk.weight", &[3, HIDDEN]),
                    ("indexer.k_norm.weight", &[3]),
                    ("indexer.k_norm.bias", &[3]),
                    ("indexer.weights_proj.weight", &[2, HIDDEN]),
                    ("indexer.index_kpool_compress_gate", &[3, HIDDEN]),
                    ("indexer.index_kpool_compress_ape", &[2, 3]),
                ]
            } else {
                &[
                    ("q_proj.weight", &[6, HIDDEN]),
                    ("k_proj.weight", &[6, HIDDEN]),
                    ("v_proj.weight", &[6, HIDDEN]),
                    ("f_a_proj.weight", &[2, HIDDEN]),
                    ("f_b_proj.weight", &[6, 2]),
                    ("g_a_proj.weight", &[2, HIDDEN]),
                    ("g_b_proj.weight", &[6, 2]),
                    ("b_proj.weight", &[2, HIDDEN]),
                    ("o_proj.weight", &[HIDDEN, 6]),
                    ("q_conv1d.weight", &[6, 1, 3]),
                    ("k_conv1d.weight", &[6, 1, 3]),
                    ("v_conv1d.weight", &[6, 1, 3]),
                    ("A_log", &[2]),
                    ("dt_bias", &[6]),
                    ("o_norm.weight", &[3]),
                ]
            };
            for (name, shape) in parts {
                w.add(&format!("{a}.{name}"), shape);
            }
            let (mlp, width) = match layer {
                0 => (format!("{l}.mlp"), 6),
                _ => (format!("{l}.mlp.shared_experts"), 6),
            };
            for (proj, shape) in [
                ("gate", [width, HIDDEN]),
                ("up", [width, HIDDEN]),
                ("down", [HIDDEN, width]),
            ] {
                w.add(&format!("{mlp}.{proj}_proj.weight"), &shape);
            }
            if layer > 0 {
                w.add(
                    &format!("{l}.mlp.gate.weight"),
                    &[usize::from(EXPERTS), HIDDEN],
                );
                w.add(
                    &format!("{l}.mlp.gate.e_score_correction_bias"),
                    &[usize::from(EXPERTS)],
                );
                for expert in 0..EXPERTS {
                    let name = format!("{l}.mlp.experts.{expert}");
                    w.add(&format!("{name}.gate_proj.weight"), &[3, HIDDEN]);
                    w.add(&format!("{name}.up_proj.weight"), &[3, HIDDEN]);
                    w.add(&format!("{name}.down_proj.weight"), &[HIDDEN, 3]);
                }
            }
        }
        w
    }
}
