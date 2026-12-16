//! Llama described in code.

use rheon_arch_llama::Config;
use rheon_decoder::spec::{
    AttentionSpec, Composed, GatedSpec, GroupedSpec, HeadSizes, Name, PlainSpec, Spec, TableSpec,
};
use rheon_layers::{ffn::SwigluArithmetic, residual::NormRounding};
use rheon_mixers::Attention;

/// Llama of `config` described in code: its layers' attention and feed, under the names its checkpoints give them.
pub fn spec_of(c: &Config) -> Spec<Composed<Attention>> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "rounded to f32"
    )]
    let scale = (c.head as f64).sqrt().recip() as f32;
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: c.heads,
            key_heads: c.key_heads,
            key: c.head,
            value: c.head,
            scale,
        },
        shift: 0,
        keys: GroupedSpec {
            biased: c.attention_bias,
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: c.frequencies,
    };
    let feed = GatedSpec {
        biased: c.feed_bias,
        ..GatedSpec::new(c.intermediate, SwigluArithmetic::DEFAULT)
    };
    let spec = Spec::new(c.hidden)
        .joins(PlainSpec {
            eps: c.norm_eps,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: c.tied,
        })
        .layers(c.layers, |layer| {
            layer
                .mixer(attention.clone(), "self_attn")
                .after("input_layernorm");
            layer
                .feed(feed.clone(), "mlp")
                .after("post_attention_layernorm");
        })
        .last("norm")
        .within("model")
        .stops(&c.ends);
    match c.dtype {
        Some(dtype) => spec.rows(dtype),
        None => spec,
    }
}
