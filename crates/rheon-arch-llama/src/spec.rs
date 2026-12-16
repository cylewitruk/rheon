//! Llama as a spec: its layers' attention and feed, under the names its checkpoints give them.

use rheon_core::{Error, Result};
use rheon_decoder::{
    Decoder, part_number,
    spec::{
        AttentionSpec, Composed, Described, GatedSpec, GroupedSpec, HeadSizes, Name, PlainSpec,
        Spec, TableSpec,
    },
};
use rheon_layers::{ffn::SwigluArithmetic, residual::NormRounding};
use rheon_mixers::Attention;

use crate::Config;

/// Llama's pieces: attention over every earlier row, a gated feed, plain residuals and table ends.
pub type LlamaChoices = Composed<Attention>;

/// A Llama on backend `B`, its weights in format `Q`, built of its spec ([`rheon_decoder::spec::build`]).
pub type Llama<B, Q> = Decoder<Described<LlamaChoices, Q>, B>;

/// Llama of `config`. Fails for settings that don't make sense together ([`Config::validate`]), or for more layers than the decoder
/// numbers parts for.
pub fn spec(c: &Config) -> Result<Spec<LlamaChoices>> {
    c.validate()?;
    // Two parts a layer, each numbered by the decoder.
    let parts = c.layers.checked_mul(2);
    let parts = parts.ok_or_else(|| Error::InvalidConfig(format!("{} layers", c.layers)))?;
    if let Some(last) = parts.checked_sub(1) {
        part_number(last)?;
    }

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

    // Without a type said, rows are of the one the embedding is stored in.
    Ok(match c.dtype {
        Some(dtype) => spec.rows(dtype),
        None => spec,
    })
}
