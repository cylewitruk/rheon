//! Settings, as a checkpoint's `config.json` has them, alone or under `text_config`.

use rheon_core::{DType, Error, Result};
use rheon_layers::{
    attn::{AttendParams, Frequencies, Scaling},
    ssm::{GatedDeltaParams, OutputGate},
};
use std::collections::BTreeMap;

use serde::{Deserialize, de::IgnoredAny};

/// What reads the past in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated delta attention.
    Delta,
    /// Attention over all earlier rows.
    Full,
}

/// A Qwen3.5 with experts.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Document")]
pub struct Config {
    /// Activation type.
    pub dtype: DType,
    /// Width of a row.
    pub hidden: usize,
    /// Tokens.
    pub vocab: usize,
    /// Each layer's kind.
    pub layers: Vec<LayerKind>,
    /// Sizes of gated delta attention.
    pub delta: GatedDeltaParams,
    /// Sizes of attention over all rows: query heads, key heads, their width, and the scale of scores.
    pub attend: AttendParams,
    /// How a head turns: its first `dim` channels, by these frequencies.
    pub frequencies: Frequencies,
    /// Epsilon of every norm.
    pub norm_eps: f32,
    /// Routed experts of a layer.
    pub experts: usize,
    /// Experts a row picks.
    pub top: usize,
    /// Width inside a routed expert.
    pub inner: usize,
    /// Width inside the shared expert.
    pub shared: usize,
    /// Whether the head is the embedding.
    pub tied: bool,
    /// Tokens that end a reply.
    pub ends: Vec<u32>,
}

impl Config {
    /// Checks that its sizes fit each other.
    pub fn validate(&self) -> Result<()> {
        let refused = |what: String| Err(Error::InvalidConfig(what));
        self.delta.checked()?;
        self.attend.widths()?;
        let sizes = [
            self.hidden,
            self.vocab,
            self.experts,
            self.inner,
            self.shared,
        ];
        if sizes.contains(&0) || self.layers.is_empty() {
            return refused(format!("a model of {self:?}"));
        }
        if self.top == 0 || self.top > self.experts || self.experts > 1 << 16 {
            return refused(format!("{} of {} experts a row", self.top, self.experts));
        }
        let turned = self.frequencies.dim;
        if turned == 0 || !turned.is_multiple_of(2) || turned > self.attend.key {
            return refused(format!(
                "heads of width {} of which {turned} turn",
                self.attend.key
            ));
        }
        if self.delta.hidden != self.hidden || self.delta.dtype != self.dtype {
            return refused(format!("delta attention of {:?}", self.delta));
        }
        if self.attend.dtype != self.dtype {
            return refused(format!("attention of {:?}", self.attend));
        }
        Ok(())
    }
}

/// The document: a model's settings alone, or under `text_config` beside others.
#[derive(Deserialize)]
#[serde(untagged)]
enum Document {
    Nested {
        text_config: Text,
        /// Present, even with none, it is the model's.
        #[serde(default, deserialize_with = "present")]
        eos_token_id: Option<Vec<u32>>,
        tie_word_embeddings: Option<bool>,
    },
    Text(Text),
}

/// The text model's settings.
#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    layer_types: Option<Vec<String>>,
    full_attention_interval: Option<usize>,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_parameters: Option<Rotation>,
    rope_scaling: Option<Rotation>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    rms_norm_eps: f32,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    #[serde(default = "yes")]
    attn_output_gate: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default = "silu")]
    hidden_act: String,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default, deserialize_with = "rheon_core::token_ids")]
    eos_token_id: Vec<u32>,
}

/// How heads turn.
#[derive(Deserialize)]
struct Rotation {
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    #[serde(alias = "type")]
    rope_type: Option<String>,
    /// Whatever else it has.
    #[serde(flatten)]
    #[expect(
        clippy::zero_sized_map_values,
        reason = "only which keys there are counts"
    )]
    rest: BTreeMap<String, IgnoredAny>,
}

impl Rotation {
    /// Whether it says nothing.
    fn is_empty(&self) -> bool {
        let said = [self.rope_theta, self.partial_rotary_factor];
        said.iter().all(Option::is_none) && self.rope_type.is_none() && self.rest.is_empty()
    }
}

/// Token ids that are there, if none.
fn present<'de, D: serde::Deserializer<'de>>(value: D) -> Result<Option<Vec<u32>>, D::Error> {
    rheon_core::token_ids(value).map(Some)
}

const fn yes() -> bool {
    true
}

fn silu() -> String {
    "silu".into()
}

impl TryFrom<Document> for Config {
    type Error = Error;

    fn try_from(document: Document) -> Result<Self> {
        let (text, ends, tied) = match document {
            Document::Nested {
                text_config,
                eos_token_id,
                tie_word_embeddings,
            } => (text_config, eos_token_id, tie_word_embeddings),
            Document::Text(text) => (text, None, None),
        };
        let t = &text;
        if t.hidden_act != "silu" {
            return Err(Error::Unsupported("activations other than SiLU"));
        }
        if !t.mlp_only_layers.is_empty() {
            return Err(Error::Unsupported("layers without experts"));
        }
        if !t.attn_output_gate || t.attention_bias {
            return Err(Error::Unsupported(
                "attention without an output gate, or with biases",
            ));
        }
        let dtype = match t.dtype.as_deref().or(t.torch_dtype.as_deref()) {
            None | Some("bfloat16") => DType::BF16,
            Some("float32") => DType::F32,
            Some("float16") => DType::F16,
            Some(other) => return Err(Error::InvalidConfig(format!("activations of {other}"))),
        };
        // As the authors read it: an old `rope_scaling` in place of the parameters, theta 10,000 if none is given.
        let scaling = t.rope_scaling.as_ref().filter(|r| !r.is_empty());
        let rope = scaling.or(t.rope_parameters.as_ref());
        if rope
            .and_then(|r| r.rope_type.as_deref())
            .is_some_and(|r| r != "default")
        {
            return Err(Error::Unsupported("rotations other than the default"));
        }
        let theta = rope.and_then(|r| r.rope_theta).or(t.rope_theta);
        // The authors' default: a quarter of each head turns.
        let factor = (rope.and_then(|r| r.partial_rotary_factor))
            .or(t.partial_rotary_factor)
            .unwrap_or(0.25);
        let theta = theta.unwrap_or(10_000.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            reason = "a share of a head's width"
        )]
        let turned = (t.head_dim as f64 * factor) as usize;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "rounded to f32"
        )]
        let scale = (t.head_dim as f64).sqrt().recip() as f32;
        let config = Self {
            dtype,
            hidden: t.hidden_size,
            vocab: t.vocab_size,
            layers: layers(t)?,
            delta: GatedDeltaParams {
                dtype,
                hidden: t.hidden_size,
                key_heads: t.linear_num_key_heads,
                value_heads: t.linear_num_value_heads,
                key_dim: t.linear_key_head_dim,
                value_dim: t.linear_value_head_dim,
                taps: t.linear_conv_kernel_dim,
                norm_eps: t.rms_norm_eps,
                gate: OutputGate::Silu,
            },
            attend: AttendParams {
                dtype,
                heads: t.num_attention_heads,
                key_heads: t.num_key_value_heads,
                key: t.head_dim,
                value: t.head_dim,
                scale,
            },
            frequencies: Frequencies {
                dim: turned,
                theta,
                scaling: Scaling::None,
            },
            norm_eps: t.rms_norm_eps,
            experts: t.num_experts,
            top: t.num_experts_per_tok,
            inner: t.moe_intermediate_size,
            shared: t.shared_expert_intermediate_size,
            tied: tied.unwrap_or(t.tie_word_embeddings),
            ends: ends.unwrap_or_else(|| text.eos_token_id.clone()),
        };
        config.validate()?;
        Ok(config)
    }
}

/// Each layer's kind: as listed, or every `full_attention_interval`th (by default, fourth) of all rows.
fn layers(t: &Text) -> Result<Vec<LayerKind>> {
    let kinds = match (&t.layer_types, t.full_attention_interval.unwrap_or(4)) {
        (Some(types), _) => types
            .iter()
            .map(|kind| match kind.as_str() {
                "linear_attention" => Ok(LayerKind::Delta),
                "full_attention" => Ok(LayerKind::Full),
                other => Err(Error::InvalidConfig(format!("a layer of {other}"))),
            })
            .collect::<Result<Vec<_>>>()?,
        (None, every) if every > 0 => (1..=t.num_hidden_layers)
            .map(|at| {
                if at.is_multiple_of(every) {
                    LayerKind::Full
                } else {
                    LayerKind::Delta
                }
            })
            .collect(),
        _ => return Err(Error::InvalidConfig("no kinds of layers".into())),
    };
    if kinds.len() == t.num_hidden_layers {
        Ok(kinds)
    } else {
        Err(Error::InvalidConfig(format!(
            "{} kinds of {} layers",
            kinds.len(),
            t.num_hidden_layers
        )))
    }
}
