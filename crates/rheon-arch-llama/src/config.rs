//! The model's settings, as in a checkpoint's `config.json`.

use std::{collections::BTreeMap, fmt, result};

use rheon_core::DType;
use rheon_layers::attn::{Frequencies, Scaling};
use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, MapAccess, Visitor},
};
use serde_json::{Error as DocumentError, Value};

/// Conversion and validation within this family.
type Result<T> = std::result::Result<T, ConfigError>;

/// Llama checkpoint settings that cannot describe a supported model.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The checkpoint document does not match the family schema.
    #[error("invalid model document: {0}")]
    Document(#[from] DocumentError),

    /// A dimension is zero or a tensor would overflow.
    #[error("sizes {sizes:?}")]
    Dimensions {
        /// Supplied dimensions.
        sizes: [usize; 6],
    },
    /// Key heads do not divide query heads.
    #[error("{heads} query heads that share {key_heads} key heads")]
    Heads {
        /// Number of attention heads.
        heads: usize,
        /// Number of key heads.
        key_heads: usize,
    },
    /// Rotation must cover each head in pairs.
    #[error("heads of width {head} that rotate {turned}")]
    Rotation {
        /// Channels per head.
        head: usize,
        /// Channels to rotate.
        turned: usize,
    },
    /// Unknown activation type.
    #[error("activations of type {dtype}")]
    Dtype {
        /// Activation type in the document.
        dtype: String,
    },
    /// The layer type count differs from the depth.
    #[error("{types} types for {layers} layers")]
    LayerTypes {
        /// Layer types supplied.
        types: usize,
        /// Number of layers.
        layers: usize,
    },
    /// A layer limits its read window.
    #[error("rows that don't read all before them")]
    Window,
    /// A layer shares another layer's keys.
    #[error("layers that share keys")]
    SharedKeys,
    /// The selected rotation lacks a parameter.
    #[error("a rotation without {name}")]
    RotationField {
        /// Name in the input.
        name: &'static str,
    },
    /// Unknown rotation.
    #[error("a rotation of type {kind}, which isn't built")]
    RotationKind {
        /// Value in the document.
        kind: String,
    },
    /// The rotation covers only part of a head.
    #[error("heads that are rotated in part ({share})")]
    PartialRotation {
        /// Fraction of a head to rotate.
        share: f64,
    },
    /// Unsupported activation.
    #[error("activations other than SiLU ({name})")]
    Activation {
        /// Name in the input.
        name: String,
    },
    /// A layer overrides the model settings.
    #[error("layers with settings of their own")]
    Overrides,
    /// Head width cannot be inferred without heads.
    #[error("no heads")]
    NoHeads,
}

/// Settings of one model.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Document")]
pub struct Config {
    /// Activation type, if the document says.
    pub dtype: Option<DType>,
    /// Width of a row.
    pub hidden: usize,
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Layers.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads. Each is shared by as many query heads.
    pub key_heads: usize,
    /// Width of a head, which is rotated by `frequencies`.
    pub head: usize,
    /// Width between the projections of a feed-forward layer.
    pub intermediate: usize,
    /// Epsilon of the norms.
    pub norm_eps: f32,
    /// Frequencies of the rotation.
    pub frequencies: Frequencies,
    /// Whether attention's projections have biases.
    pub attention_bias: bool,
    /// Whether a feed-forward layer's projections have biases.
    pub feed_bias: bool,
    /// Whether the head is the embedding.
    pub tied: bool,
    /// Tokens that end a reply (`eos_token_id`): 2 if the document doesn't say, none if it says none.
    pub ends: Vec<u32>,
}

impl Config {
    /// Checks that the settings make sense together, so that nothing computed from them divides by zero or overflows.
    pub fn validate(&self) -> Result<()> {
        let sizes = [
            self.hidden,
            self.vocab,
            self.heads,
            self.key_heads,
            self.head,
            self.intermediate,
        ];
        let products = [
            [self.vocab, self.hidden],
            [self.intermediate, self.hidden],
            [self.heads, self.head],
            [self.heads.saturating_mul(self.head), self.hidden],
        ];
        // In bytes of the widest type.
        let fits = |product: &[usize; 2]| {
            let bytes = product.iter().try_fold(4_usize, |n, &m| n.checked_mul(m));
            bytes.is_some_and(|bytes| isize::try_from(bytes).is_ok())
        };
        if sizes.contains(&0) || !products.iter().all(fits) {
            return Err(ConfigError::Dimensions { sizes });
        }
        if !self.heads.is_multiple_of(self.key_heads) {
            return Err(ConfigError::Heads {
                heads: self.heads,
                key_heads: self.key_heads,
            });
        }
        if !self.head.is_multiple_of(2) || self.frequencies.dim != self.head {
            return Err(ConfigError::Rotation {
                head: self.head,
                turned: self.frequencies.dim,
            });
        }
        Ok(())
    }
}

/// The document. An optional setting that is there without a value is as if it weren't.
#[derive(Deserialize)]
struct Document {
    #[serde(default = "Document::vocab")]
    vocab_size: usize,
    #[serde(default = "Document::hidden")]
    hidden_size: usize,
    #[serde(default = "Document::intermediate")]
    intermediate_size: usize,
    #[serde(default = "Document::layers")]
    num_hidden_layers: usize,
    #[serde(default = "Document::layers")]
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    #[serde(default = "Document::act")]
    hidden_act: String,
    #[serde(default = "Document::positions")]
    max_position_embeddings: usize,
    #[serde(default = "Document::eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    /// Without it, 2; with no value, none.
    #[serde(
        default = "Document::ends",
        rename = "eos_token_id",
        deserialize_with = "rheon_core::token_ids"
    )]
    ends: Vec<u32>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    rope_scaling: Option<Rotation>,
    rope_parameters: Option<Rotation>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    original_max_position_embeddings: Option<usize>,
    per_layer_config: Option<Overrides>,
    /// Without a value, it isn't.
    #[serde(default = "Document::causal")]
    is_causal: Option<bool>,
    layer_types: Option<Vec<String>>,
    sliding_window: Option<usize>,
    attention_chunk_size: Option<usize>,
    num_kv_shared_layers: Option<usize>,
}

/// Settings of the rotation.
#[derive(Default)]
struct Rotation {
    /// Whether the document has any, with a value or not.
    any: bool,
    rope_type: Option<String>,
    /// How older documents call it.
    r#type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    original_max_position_embeddings: Option<usize>,
}

/// Settings that some layers have of their own. Only whether there are any is read.
#[derive(Deserialize)]
#[serde(transparent)]
#[expect(clippy::zero_sized_map_values, reason = "only names are read")]
struct Overrides(BTreeMap<String, IgnoredAny>);

impl Document {
    /// Types of layers that keep every key, if the layer is one of these. It doesn't write an index.
    const KEEP_ALL: [&str; 5] = [
        "attention",
        "deepseek_sparse_attention",
        "full_attention",
        "indexed_attention",
        "qwen_sparse_attention",
    ];

    const fn vocab() -> usize {
        32000
    }

    fn ends() -> Vec<u32> {
        vec![2]
    }

    const fn hidden() -> usize {
        4096
    }

    const fn intermediate() -> usize {
        11008
    }

    const fn layers() -> usize {
        32
    }

    const fn positions() -> usize {
        2048
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "what a missing setting stands for"
    )]
    const fn causal() -> Option<bool> {
        Some(true)
    }

    const fn eps() -> f32 {
        1e-6
    }

    fn act() -> String {
        "silu".into()
    }

    fn dtype(&self) -> Result<Option<DType>> {
        let Some(name) = self.dtype.as_deref().or(self.torch_dtype.as_deref()) else {
            return Ok(None);
        };
        match name {
            "float32" | "float" => Ok(Some(DType::F32)),
            "float16" | "half" => Ok(Some(DType::F16)),
            "bfloat16" => Ok(Some(DType::BF16)),
            other => Err(ConfigError::Dtype {
                dtype: other.into(),
            }),
        }
    }

    /// Checks that every row reads all rows up to itself. That is in settings that any of the authors' models may have.
    fn check_reads_all(&self) -> Result<()> {
        let all = match &self.layer_types {
            Some(types) if types.len() != self.num_hidden_layers => {
                return Err(ConfigError::LayerTypes {
                    types: types.len(),
                    layers: self.num_hidden_layers,
                });
            }
            Some(types) => types.iter().all(|t| Self::KEEP_ALL.contains(&&**t)),
            None => self.sliding_window.is_none() && self.attention_chunk_size.is_none(),
        };
        if !all || self.is_causal != Some(true) {
            return Err(ConfigError::Window);
        }
        if self.num_kv_shared_layers.is_some_and(|n| n > 0) {
            return Err(ConfigError::SharedKeys);
        }
        Ok(())
    }

    /// The frequencies of heads of width `head`.
    fn frequencies(&self, head: usize) -> Result<Frequencies> {
        // The older spelling goes first, if it says anything.
        let older = self.rope_scaling.as_ref();
        let older = older.filter(|rope| rope.any);
        let none = Rotation::default();
        let rope = older.or(self.rope_parameters.as_ref()).unwrap_or(&none);
        let theta = rope.rope_theta.or(self.rope_theta).unwrap_or(10_000.0);
        let kind = rope.rope_type.as_deref().or(rope.r#type.as_deref());
        let scaling = match kind.unwrap_or("default") {
            "default" => Scaling::None,
            "llama3" => {
                self.check_rotates_all(rope, head)?;
                let given =
                    |name, value: Option<f64>| value.ok_or(ConfigError::RotationField { name });
                // Here the one outside goes first.
                let original = self.original_max_position_embeddings;
                let original = original.or(rope.original_max_position_embeddings);
                Scaling::Smoothed {
                    factor: given("factor", rope.factor)?,
                    low: given("low_freq_factor", rope.low_freq_factor)?,
                    high: given("high_freq_factor", rope.high_freq_factor)?,
                    original: original.unwrap_or(self.max_position_embeddings),
                }
            }
            other => {
                return Err(ConfigError::RotationKind { kind: other.into() });
            }
        };
        Ok(Frequencies {
            dim: head,
            theta,
            scaling,
        })
    }

    /// A share of a head can't be rotated. Plain frequencies are always those of whole heads, whatever the document says.
    fn check_rotates_all(&self, rope: &Rotation, head: usize) -> Result<()> {
        let share = rope.partial_rotary_factor.or(self.partial_rotary_factor);
        #[expect(clippy::cast_precision_loss, reason = "a width")]
        let head = head as f64;
        #[expect(clippy::float_cmp, reason = "whole numbers")]
        if (share.unwrap_or(1.0) * head).trunc() != head {
            return Err(ConfigError::PartialRotation {
                share: share.unwrap_or(1.0),
            });
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for Rotation {
    fn deserialize<D: Deserializer<'de>>(table: D) -> result::Result<Self, D::Error> {
        struct Table;

        impl<'de> Visitor<'de> for Table {
            type Value = Rotation;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("settings of a rotation")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut table: A,
            ) -> result::Result<Rotation, A::Error> {
                let mut r = Rotation::default();
                while let Some(name) = table.next_key::<String>()? {
                    r.any = true;
                    match &*name {
                        "rope_type" => r.rope_type = table.next_value()?,
                        "type" => r.r#type = table.next_value()?,
                        "rope_theta" => r.rope_theta = table.next_value()?,
                        "partial_rotary_factor" => r.partial_rotary_factor = table.next_value()?,
                        "factor" => r.factor = table.next_value()?,
                        "low_freq_factor" => r.low_freq_factor = table.next_value()?,
                        "high_freq_factor" => r.high_freq_factor = table.next_value()?,
                        "original_max_position_embeddings" => {
                            r.original_max_position_embeddings = table.next_value()?;
                        }
                        _ => {
                            table.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(r)
            }
        }

        table.deserialize_map(Table)
    }
}

impl TryFrom<&Value> for Config {
    type Error = ConfigError;

    fn try_from(value: &Value) -> Result<Self> {
        Self::try_from(Document::deserialize(value)?)
    }
}

impl TryFrom<Document> for Config {
    type Error = ConfigError;

    fn try_from(d: Document) -> Result<Self> {
        if !["silu", "swish"].contains(&&*d.hidden_act) {
            return Err(ConfigError::Activation { name: d.hidden_act });
        }
        d.check_reads_all()?;
        if d.per_layer_config.as_ref().is_some_and(|o| !o.0.is_empty()) {
            return Err(ConfigError::Overrides);
        }
        let head = match d.head_dim {
            Some(head) => head,
            None => d
                .hidden_size
                .checked_div(d.num_attention_heads)
                .ok_or(ConfigError::NoHeads)?,
        };
        let config = Self {
            dtype: d.dtype()?,
            hidden: d.hidden_size,
            vocab: d.vocab_size,
            layers: d.num_hidden_layers,
            heads: d.num_attention_heads,
            key_heads: d.num_key_value_heads.unwrap_or(d.num_attention_heads),
            head,
            intermediate: d.intermediate_size,
            norm_eps: d.rms_norm_eps,
            frequencies: d.frequencies(head)?,
            attention_bias: d.attention_bias,
            feed_bias: d.mlp_bias,
            tied: d.tie_word_embeddings,
            ends: d.ends,
        };
        config.validate()?;
        Ok(config)
    }
}
