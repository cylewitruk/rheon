//! The model's configuration, as in a checkpoint's `config.json`.

use rheon_core::{CombineOrder, DType, Error, Profile};
use rheon_layers::{
    attn::{LatentParams, PooledIndex},
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{Normalize, RouterParams},
    ssm::DeltaParams,
};
use serde::{Deserialize, Deserializer};
use serde_json::{Error as DocumentError, Value};

use crate::mixers::{DeltaSpec, LatentSpec};

/// Conversion and validation within this family.
type Result<T> = std::result::Result<T, ConfigError>;

/// GLM-5 checkpoint settings that cannot describe a supported model.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The checkpoint document does not match the family schema.
    #[error("invalid model document: {0}")]
    Document(#[from] DocumentError),
    /// A layer rejected its dimensions or settings.
    #[error("invalid layer settings: {0}")]
    Layer(#[from] Error),

    /// A model or attention dimension is outside the supported range.
    #[error("{what} of sizes {sizes:?}")]
    Sizes {
        /// Component being validated.
        what: &'static str,
        /// Supplied dimensions.
        sizes: Vec<usize>,
    },
    /// The tensor's bytes overflow.
    #[error("{shape:?} is too large")]
    Overflow {
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// Unsupported activation.
    #[error("activations other than SiLU ({name})")]
    Activation {
        /// Name in the input.
        name: String,
    },
    /// Attention requires unbiased weights.
    #[error("attention with biases")]
    Bias,
    /// The head must have separate weights.
    #[error("a head that shares the embeddings")]
    Tied,
    /// The query and key head counts must agree.
    #[error("{keys} key heads that are shared by {queries} query heads")]
    Heads {
        /// Number of key heads.
        keys: usize,
        /// Number of query heads.
        queries: usize,
    },
    /// A latent layer must choose its own blocks.
    #[error("layers that share a choice of blocks (layer {layer})")]
    SharedBlocks {
        /// Layer index.
        layer: usize,
    },
    /// No index type for the layer.
    #[error("layer {layer} has no type of index")]
    MissingIndex {
        /// Layer index.
        layer: usize,
    },
    /// The gate needs a lower bound.
    #[error("decays without a lower bound")]
    Decay,
    /// Draft count exceeds the layer index range.
    #[error("{layers} layers that guess")]
    Drafts {
        /// Number of layers.
        layers: usize,
    },
    /// Grouped routing is unsupported.
    #[error("grouped expert selection ({top} of {groups})")]
    Grouped {
        /// Number of groups.
        groups: usize,
        /// Picks per row.
        top: usize,
    },
    /// Latent attention must skip rotation.
    #[error("latent attention with positions (width {width}, nope {nope})")]
    Positions {
        /// Rotary channels per head.
        width: usize,
        /// Whether the checkpoint disables position encoding.
        nope: bool,
    },
    /// The mixer and feed types do not cover all layers.
    #[error("a layer has no type ({count} of {layers})")]
    MissingKind {
        /// Number of entries.
        count: usize,
        /// Number of layers.
        layers: usize,
    },
    /// Unknown attention type.
    #[error("an attention layer of type {kind}")]
    AttentionKind {
        /// Value in the document.
        kind: String,
    },
    /// Unknown feed type.
    #[error("a feed layer of type {kind}")]
    FeedKind {
        /// Value in the document.
        kind: String,
    },
    /// The router normalization differs from the arithmetic profile.
    #[error("a router that normalizes as {other:?} in profile {profile:?}")]
    Normalize {
        /// Normalization selected by the router.
        other: Normalize,
        /// Selected arithmetic profile.
        profile: Profile,
    },
    /// Layer widths or element types disagree.
    #[error("layers of widths {widths:?} and types {types:?}")]
    Layers {
        /// Layer widths.
        widths: [usize; 3],
        /// Layer element types.
        types: [DType; 3],
    },
    /// Too many shared experts.
    #[error("{count} shared experts")]
    Shared {
        /// Number of entries.
        count: usize,
    },
    /// Invalid expert count.
    #[error("a router choosing {top} of {experts} experts")]
    Router {
        /// Picks per row.
        top: usize,
        /// Available experts.
        experts: usize,
    },
    /// The sublayer indices would overflow.
    #[error("{all} layers")]
    Depth {
        /// Total trunk and draft layers.
        all: usize,
    },
    /// Guessing requires a draft layer.
    #[error("guessing without a layer that guesses")]
    MissingDraft,
}

impl ConfigError {
    /// Retains a layer's execution classification when validating a live component.
    pub fn into_execution(self) -> Error {
        match self {
            Self::Layer(source) => source,
            setting => Error::request(setting),
        }
    }
}

/// The most any one size may be: far above any real one, and low enough that products of a few, and their bytes, fit.
const MOST: usize = 1 << 20;

/// Fails unless each of `sizes`, of `what`, is from 1 to 2²⁰.
pub fn sized(what: &'static str, sizes: &[usize]) -> Result<()> {
    if sizes.iter().any(|&n| n == 0 || n > MOST) {
        return Err(ConfigError::Sizes {
            what,
            sizes: sizes.to_vec(),
        });
    }
    Ok(())
}

/// Fails unless a tensor of `shape`, of 4 bytes an element, has as many bytes as an `isize` counts.
pub fn fits(shape: &[usize]) -> Result<()> {
    let total = shape.iter().try_fold(4_usize, |n, &m| n.checked_mul(m));
    if total.is_none_or(|bytes| isize::try_from(bytes).is_err()) {
        return Err(ConfigError::Overflow {
            shape: shape.to_vec(),
        });
    }
    Ok(())
}

/// A layer's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionKind {
    /// Delta attention.
    Delta,
    /// Latent attention with a pooled index.
    Latent,
}

/// A layer's second sublayer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedForwardKind {
    /// A dense layer.
    Dense,
    /// Routed and shared experts.
    Experts,
}

/// Settings of one model.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Document")]
pub struct Config {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row.
    pub hidden: usize,
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Each layer's attention and feed-forward sublayer.
    pub layers: Vec<(AttentionKind, FeedForwardKind)>,
    /// Layers after these that guess tokens further ahead, which a checkpoint may have. The document doesn't list their kinds:
    /// GLM's have latent attention and experts.
    pub drafts: Vec<(AttentionKind, FeedForwardKind)>,
    /// Whether steps run the first of them, and sequences keep what it needs. [`load`](crate::load) loads it then.
    pub guessing: bool,
    /// Epsilon of the norms.
    pub norm_eps: f32,
    /// Streams of the hyper-connections.
    pub streams: usize,
    /// Epsilon of the mixes.
    pub mix_eps: f32,
    /// Rounds of balancing of the mixes.
    pub rounds: usize,
    /// Limit on the activation's inputs, if any.
    pub clamp: Option<f32>,
    /// Width between the projections of a dense layer.
    pub intermediate: usize,
    /// Width between the projections of an expert.
    pub expert_intermediate: usize,
    /// Whether layers with routed experts have shared ones.
    pub shared_experts: usize,
    /// The router, for layers with experts.
    pub router: RouterParams,
    /// Delta attention.
    pub delta: DeltaParams,
    /// Latent attention.
    pub latent: LatentParams,
    /// Width that latent attention's query goes down to, if the document says. The weights have to agree.
    pub query_rank: Option<usize>,
    /// Where layers round. A checkpoint doesn't say.
    pub profile: Profile,
    /// Tokens that end a reply (`eos_token_id`); none if the document has none.
    pub ends: Vec<u32>,
}

impl Config {
    /// A SwiGLU of the model, `intermediate` wide between its projections, whose gate and up are separate products.
    pub const fn swiglu(&self, intermediate: usize) -> SwigluParams {
        SwigluParams {
            dtype: self.dtype,
            hidden: self.hidden,
            intermediate,
            clamp: self.clamp,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        }
    }

    /// The kinds of `layer`, of the model's own or, after them, of those that guess.
    ///
    /// # Panics
    ///
    /// If there is no such layer.
    pub fn kinds(&self, layer: usize) -> (AttentionKind, FeedForwardKind) {
        match layer.checked_sub(self.layers.len()) {
            Some(draft) => self.drafts[draft],
            None => self.layers[layer],
        }
    }
}

/// The whole document; the text model's part may be nested.
#[derive(Deserialize)]
#[serde(untagged)]
enum Document {
    Nested {
        text_config: Box<Text>,
        /// The whole model has the head, so this goes before the text model's.
        #[serde(default)]
        tie_word_embeddings: bool,
    },
    Flat(Box<Text>),
}

#[expect(clippy::struct_excessive_bools, reason = "the document's own settings")]
#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_nextn_predict_layers: usize,
    layer_types: Vec<String>,
    mlp_layer_types: Vec<String>,
    vocab_size: usize,
    rms_norm_eps: f32,
    #[serde(default = "silu")]
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    kv_lora_rank: usize,
    #[serde(default, deserialize_with = "given")]
    q_lora_rank: Option<usize>,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    #[serde(default)]
    qk_rope_head_dim: usize,
    #[serde(default = "yes")]
    mla_use_nope: bool,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    #[serde(
        default,
        rename = "eos_token_id",
        deserialize_with = "rheon_core::token_ids"
    )]
    ends: Vec<u32>,
    #[serde(default = "sixteen")]
    index_kpool: usize,
    #[serde(default = "yes")]
    index_kpool_always_select_tail: bool,
    #[serde(default)]
    indexer_types: Option<Vec<String>>,
    #[serde(default)]
    index_topk_pattern: Option<Pattern>,
    #[serde(default = "one")]
    index_topk_freq: usize,
    #[serde(default = "two")]
    index_skip_topk_offset: usize,
    #[serde(default = "heads")]
    linear_num_heads: usize,
    #[serde(default = "dim")]
    linear_head_dim: usize,
    #[serde(default = "four")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "bound_of_safe_gates")]
    linear_lower_bound: Option<f32>,
    #[serde(default)]
    linear_attn_config: Option<LinearAttention>,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    intermediate_size: usize,
    #[serde(default = "one")]
    n_shared_experts: usize,
    routed_scaling_factor: f32,
    #[serde(default = "yes")]
    norm_topk_prob: bool,
    #[serde(default = "one")]
    n_group: usize,
    #[serde(default = "one")]
    topk_group: usize,
    #[serde(default = "ten")]
    swiglu_limit: f32,
    #[serde(default = "four")]
    hc_mult: usize,
    #[serde(default = "hc_eps")]
    hc_eps: f32,
    #[serde(default = "twenty")]
    hc_sinkhorn_iters: usize,
}

/// Delta attention's settings, which go before the flat ones.
#[derive(Deserialize)]
struct LinearAttention {
    num_heads: Option<usize>,
    head_dim: Option<usize>,
    short_conv_kernel_size: Option<usize>,
    #[serde(default)]
    gate_lower_bound: LowerBound,
    #[serde(default = "yes")]
    safe_gate: bool,
}

/// Which layers choose blocks, and which share the choice of the one before.
#[derive(Deserialize)]
#[serde(untagged)]
enum Pattern {
    Letters(String),
    Names(Vec<String>),
}

/// A setting that may be missing, or there without a value.
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(from = "Option<f32>")]
enum LowerBound {
    #[default]
    Missing,
    None,
    At(f32),
}

impl From<Option<f32>> for LowerBound {
    fn from(value: Option<f32>) -> Self {
        value.map_or(Self::None, Self::At)
    }
}

/// A setting that may be missing, but not null.
fn given<'de, D: Deserializer<'de>>(value: D) -> std::result::Result<Option<usize>, D::Error> {
    usize::deserialize(value).map(Some)
}

fn silu() -> String {
    "silu".into()
}

const fn yes() -> bool {
    true
}

const fn one() -> usize {
    1
}

const fn four() -> usize {
    4
}

const fn two() -> usize {
    2
}

const fn ten() -> f32 {
    10.0
}

const fn sixteen() -> usize {
    16
}

const fn heads() -> usize {
    64
}

const fn dim() -> usize {
    128
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "what a missing setting stands for"
)]
const fn bound_of_safe_gates() -> Option<f32> {
    Some(-5.0)
}

const fn twenty() -> usize {
    20
}

const fn hc_eps() -> f32 {
    1e-6
}

impl Text {
    /// Checks settings that change the model and aren't built.
    fn check_supported(&self) -> Result<()> {
        if self.hidden_act != "silu" {
            return Err(ConfigError::Activation {
                name: self.hidden_act.clone(),
            });
        }
        if self.attention_bias {
            return Err(ConfigError::Bias);
        }
        if self.tie_word_embeddings {
            return Err(ConfigError::Tied);
        }
        if let Some(keys) = self.num_key_value_heads
            && keys != self.num_attention_heads
        {
            return Err(ConfigError::Heads {
                keys,
                queries: self.num_attention_heads,
            });
        }
        if self.n_group != 1 || self.topk_group != 1 {
            return Err(ConfigError::Grouped {
                groups: self.n_group,
                top: self.topk_group,
            });
        }
        if self.qk_rope_head_dim != 0 || !self.mla_use_nope {
            return Err(ConfigError::Positions {
                width: self.qk_rope_head_dim,
                nope: self.mla_use_nope,
            });
        }
        Ok(())
    }

    /// Checks that every layer with latent attention chooses its own blocks.
    fn check_choosers(&self, layers: &[(AttentionKind, FeedForwardKind)]) -> Result<()> {
        let chooses = |layer: usize| -> Option<bool> {
            match (&self.indexer_types, &self.index_topk_pattern) {
                (Some(types), _) => types.get(layer).map(|t| t == "full"),
                (None, Some(Pattern::Letters(letters))) => {
                    letters.chars().nth(layer).map(|c| c == 'F')
                }
                (None, Some(Pattern::Names(names))) => names.get(layer).map(|t| t == "full"),
                (None, None) => {
                    let after = (layer + 1).saturating_sub(self.index_skip_topk_offset);
                    Some(after.is_multiple_of(self.index_topk_freq.max(1)))
                }
            }
        };
        for (layer, (attention, _)) in layers.iter().enumerate() {
            if *attention == AttentionKind::Latent {
                match chooses(layer) {
                    Some(true) => {}
                    Some(false) => {
                        return Err(ConfigError::SharedBlocks { layer });
                    }
                    None => {
                        return Err(ConfigError::MissingIndex { layer });
                    }
                }
            }
        }
        Ok(())
    }

    fn delta(&self) -> Result<DeltaParams> {
        let nested = self.linear_attn_config.as_ref();
        let size =
            |of: fn(&LinearAttention) -> Option<usize>, flat| nested.and_then(of).unwrap_or(flat);
        let bound = match nested.map_or(LowerBound::Missing, |n| n.gate_lower_bound) {
            LowerBound::Missing => self.linear_lower_bound,
            LowerBound::None => None,
            LowerBound::At(value) => Some(value),
        };
        let safe = nested.is_some_and(|n| n.safe_gate);
        let bound = bound.or_else(|| if safe { bound_of_safe_gates() } else { None });
        Ok(DeltaParams {
            dtype: DType::BF16,
            hidden: self.hidden_size,
            heads: size(|n| n.num_heads, self.linear_num_heads),
            dim: size(|n| n.head_dim, self.linear_head_dim),
            taps: size(|n| n.short_conv_kernel_size, self.linear_conv_kernel_dim),
            bound: bound.ok_or(ConfigError::Decay)?,
            norm_eps: self.rms_norm_eps,
        })
    }
}

impl Text {
    /// The kinds of the layers that guess, which GLM's checkpoints don't list.
    fn drafts(&self) -> Result<Vec<(AttentionKind, FeedForwardKind)>> {
        // Sublayers are numbered in 16 bits, two per layer.
        if self.num_nextn_predict_layers > 1 << 15 {
            return Err(ConfigError::Drafts {
                layers: self.num_nextn_predict_layers,
            });
        }
        let kinds = (AttentionKind::Latent, FeedForwardKind::Experts);
        Ok(vec![kinds; self.num_nextn_predict_layers])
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

    fn try_from(document: Document) -> Result<Self> {
        let t = match document {
            Document::Nested {
                mut text_config,
                tie_word_embeddings,
            } => {
                text_config.tie_word_embeddings = tie_word_embeddings;
                text_config
            }
            Document::Flat(text) => text,
        };
        t.check_supported()?;
        // The lists may go on for draft layers, which aren't part of the backbone.
        let kinds: Vec<_> = t.layer_types.iter().zip(&t.mlp_layer_types).collect();
        let layers = kinds
            .get(..t.num_hidden_layers)
            .ok_or(ConfigError::MissingKind {
                count: kinds.len(),
                layers: t.num_hidden_layers,
            })?
            .iter()
            .map(|(attention, mlp)| {
                let attention = match attention.as_str() {
                    "linear_attention" => AttentionKind::Delta,
                    "indexed_attention" | "full_attention" | "deepseek_sparse_attention" => {
                        AttentionKind::Latent
                    }
                    other => return Err(ConfigError::AttentionKind { kind: other.into() }),
                };
                let mlp = match mlp.as_str() {
                    "dense" => FeedForwardKind::Dense,
                    "sparse" => FeedForwardKind::Experts,
                    other => return Err(ConfigError::FeedKind { kind: other.into() }),
                };
                Ok((attention, mlp))
            })
            .collect::<Result<Vec<_>>>()?;
        t.check_choosers(&layers)?;
        let delta = t.delta()?;
        let dtype = DType::BF16;
        let config = Self {
            dtype,
            hidden: t.hidden_size,
            vocab: t.vocab_size,
            layers,
            drafts: t.drafts()?,
            guessing: false,
            norm_eps: t.rms_norm_eps,
            streams: t.hc_mult,
            mix_eps: t.hc_eps,
            rounds: t.hc_sinkhorn_iters,
            clamp: Some(t.swiglu_limit),
            intermediate: t.intermediate_size,
            expert_intermediate: t.moe_intermediate_size,
            shared_experts: t.n_shared_experts,
            router: RouterParams {
                dtype,
                hidden: t.hidden_size,
                experts: t.n_routed_experts,
                top: t.num_experts_per_tok,
                normalize: if t.norm_topk_prob {
                    Normalize::Several
                } else {
                    Normalize::Never
                },
                scale: t.routed_scaling_factor,
                order: CombineOrder::ExpertId,
            },
            delta,
            latent: LatentParams {
                dtype,
                hidden: t.hidden_size,
                heads: t.num_attention_heads,
                query: t.qk_nope_head_dim,
                value: t.v_head_dim,
                latent: t.kv_lora_rank,
                norm_eps: t.rms_norm_eps,
                index: Some(PooledIndex {
                    heads: t.index_n_heads,
                    dim: t.index_head_dim,
                    topk: t.index_topk,
                    block: t.index_kpool,
                    tail: t.index_kpool_always_select_tail,
                }),
            },
            query_rank: t.q_lora_rank,
            profile: Profile::Replay,
            ends: t.ends.clone(),
        };
        config.validate()?;
        Ok(config)
    }
}

impl Config {
    /// Checks that the settings make sense together, so that nothing computed from them divides by zero or overflows.
    pub fn validate(&self) -> Result<()> {
        let other = match self.profile {
            Profile::Native => Normalize::Several,
            Profile::Replay => Normalize::Always,
        };
        if self.router.normalize == other {
            return Err(ConfigError::Normalize {
                other,
                profile: self.profile,
            });
        }
        let (d, l) = (&self.delta, &self.latent);
        let widths = [self.router.hidden, d.hidden, l.hidden];
        let types = [self.router.dtype, d.dtype, l.dtype];
        if widths != [self.hidden; 3] || types != [self.dtype; 3] {
            return Err(ConfigError::Layers { widths, types });
        }
        let latent = LatentSpec::of(self)?;
        let sizes = [
            self.hidden,
            self.vocab,
            self.streams,
            self.intermediate,
            self.expert_intermediate,
            self.router.experts,
            self.router.top,
        ];
        sized("a model", &sizes)?;
        if self.shared_experts > 1 << 10 {
            return Err(ConfigError::Shared {
                count: self.shared_experts,
            });
        }
        fits(&[2 + self.streams, self.streams, self.streams, self.hidden])?;
        DeltaSpec::of(self).check()?;
        latent.check(self.hidden)?;
        if self.router.top > self.router.experts || self.router.experts > 1 << 16 {
            return Err(ConfigError::Router {
                top: self.router.top,
                experts: self.router.experts,
            });
        }
        // Sublayers are numbered in 16 bits, two per layer.
        let all = self.layers.len().saturating_add(self.drafts.len());
        if all > 1 << 15 {
            return Err(ConfigError::Depth { all });
        }
        if self.guessing && self.drafts.is_empty() {
            return Err(ConfigError::MissingDraft);
        }
        Ok(())
    }

    /// The same model with the roundings of `profile`.
    #[must_use]
    pub fn with_profile(mut self, profile: Profile) -> Self {
        self.profile = profile;
        // The public code divides a single pick by its sum; the engine that runs are replayed from doesn't.
        self.router.normalize = match (self.router.normalize, profile) {
            (Normalize::Never, _) => Normalize::Never,
            (_, Profile::Native) => Normalize::Always,
            (_, Profile::Replay) => Normalize::Several,
        };
        self
    }

    /// The same model with activations of type `dtype`.
    #[must_use]
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self.router.dtype = dtype;
        self.delta.dtype = dtype;
        self.latent.dtype = dtype;
        self
    }
}
