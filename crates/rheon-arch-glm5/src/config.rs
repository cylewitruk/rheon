//! The model's configuration, as in a checkpoint's `config.json`.

use rheon_core::{CombineOrder, DType, Error, Profile, Result};
use rheon_layers_attn::{LatentParams, PooledIndex};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{Normalize, RouterParams};
use rheon_layers_residual::{HyperArithmetic, HyperParams};
use rheon_layers_ssm::DeltaParams;
use serde::{Deserialize, Deserializer};

use crate::ProductLimits;

const NO_TAIL: &str = "an index that leaves out the unfinished block";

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
    /// Whether steps run the first of them, and sequences keep what it needs. [`Glm5::with_drafts`](crate::Glm5::with_drafts)
    /// turns it on.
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
    /// When the weights of a product are rounded first, in replays. A checkpoint doesn't say; without limits they never are.
    pub limits: Option<ProductLimits>,
    /// Tokens that end a reply (`eos_token_id`); none if the document has none.
    pub ends: Vec<u32>,
}

impl Config {
    /// Hyper-connection settings.
    pub const fn hyper(&self) -> HyperParams {
        HyperParams {
            dtype: self.dtype,
            hidden: self.hidden,
            streams: self.streams,
            norm_eps: self.norm_eps,
            mix_eps: self.mix_eps,
            rounds: self.rounds,
            arithmetic: HyperArithmetic::DEFAULT,
        }
    }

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

    /// The feed-forward layer of `layer`: the dense one, or the shared experts.
    pub fn feed_forward(&self, layer: usize) -> SwigluParams {
        self.feed_forward_of(self.kinds(layer).1)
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

    /// The same of a layer of kind `kind`.
    pub fn feed_forward_of(&self, kind: FeedForwardKind) -> SwigluParams {
        self.swiglu(match kind {
            FeedForwardKind::Dense => self.intermediate,
            FeedForwardKind::Experts => self.expert_intermediate * self.shared_experts,
        })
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
        let refused = [
            (self.hidden_act != "silu", "activations other than SiLU"),
            (self.attention_bias, "attention with biases"),
            (
                self.tie_word_embeddings,
                "a head that shares the embeddings",
            ),
            (
                self.num_key_value_heads
                    .is_some_and(|n| n != self.num_attention_heads),
                "key heads that are shared by query heads",
            ),
        ];
        match refused.into_iter().find(|(is, _)| *is) {
            Some((_, what)) => Err(Error::Unsupported(what)),
            None => Ok(()),
        }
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
                        return Err(Error::Unsupported("layers that share a choice of blocks"));
                    }
                    None => {
                        return Err(Error::InvalidConfig(format!(
                            "layer {layer} has no type of index"
                        )));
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
            bound: bound.ok_or(Error::Unsupported("decays without a lower bound"))?,
            norm_eps: self.rms_norm_eps,
        })
    }
}

impl Text {
    /// The kinds of the layers that guess, which GLM's checkpoints don't list.
    fn drafts(&self) -> Result<Vec<(AttentionKind, FeedForwardKind)>> {
        // Sublayers are numbered in 16 bits, two per layer.
        if self.num_nextn_predict_layers > 1 << 15 {
            return Err(Error::InvalidConfig(format!(
                "{} layers that guess",
                self.num_nextn_predict_layers
            )));
        }
        let kinds = (AttentionKind::Latent, FeedForwardKind::Experts);
        Ok(vec![kinds; self.num_nextn_predict_layers])
    }
}

impl TryFrom<Document> for Config {
    type Error = Error;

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
        if t.n_group != 1 || t.topk_group != 1 {
            return Err(Error::Unsupported("grouped expert selection"));
        }
        if t.qk_rope_head_dim != 0 || !t.mla_use_nope {
            return Err(Error::Unsupported("latent attention with positions"));
        }
        // The lists may go on for draft layers, which aren't part of the backbone.
        let kinds: Vec<_> = t.layer_types.iter().zip(&t.mlp_layer_types).collect();
        let layers = kinds
            .get(..t.num_hidden_layers)
            .ok_or_else(|| Error::InvalidConfig("a layer has no type".into()))?
            .iter()
            .map(|(attention, mlp)| {
                let attention = match attention.as_str() {
                    "linear_attention" => AttentionKind::Delta,
                    "indexed_attention" | "full_attention" | "deepseek_sparse_attention" => {
                        AttentionKind::Latent
                    }
                    other => return Err(Error::InvalidConfig(format!("a layer of type {other}"))),
                };
                let mlp = match mlp.as_str() {
                    "dense" => FeedForwardKind::Dense,
                    "sparse" => FeedForwardKind::Experts,
                    other => return Err(Error::InvalidConfig(format!("a layer of type {other}"))),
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
            limits: None,
            ends: t.ends.clone(),
        };
        config.validate()?;
        Ok(config)
    }
}

impl Config {
    /// Checks that the settings make sense together, so that nothing computed from them divides by zero or overflows.
    pub fn validate(&self) -> Result<()> {
        if self.profile == Profile::Native && self.limits.is_some() {
            return Err(Error::InvalidConfig(
                "product limits belong to replays".into(),
            ));
        }
        let other = match self.profile {
            Profile::Native => Normalize::Several,
            Profile::Replay => Normalize::Always,
        };
        if self.router.normalize == other {
            return Err(Error::InvalidConfig(format!(
                "a router that normalizes as {other:?} in profile {:?}",
                self.profile
            )));
        }
        let (d, l) = (&self.delta, &self.latent);
        let widths = [self.router.hidden, d.hidden, l.hidden];
        let types = [self.router.dtype, d.dtype, l.dtype];
        if widths != [self.hidden; 3] || types != [self.dtype; 3] {
            return Err(Error::InvalidConfig(format!(
                "layers of widths {widths:?} and types {types:?}"
            )));
        }
        let Some(index) = l.index else {
            return Err(Error::InvalidConfig(
                "latent attention without an index".into(),
            ));
        };
        if !index.tail {
            return Err(Error::Unsupported(NO_TAIL));
        }
        let sizes = [
            self.hidden,
            self.vocab,
            self.streams,
            self.intermediate,
            self.expert_intermediate,
            self.router.experts,
            self.router.top,
            d.heads,
            d.dim,
            d.taps,
            l.heads,
            l.query,
            l.value,
            l.latent,
            index.heads,
            index.dim,
            index.topk,
            index.block,
        ];
        // Far above any real size, and low enough that the products below and their bytes fit.
        if sizes.iter().any(|&n| n == 0 || n > 1 << 20) || self.shared_experts > 1 << 10 {
            return Err(Error::InvalidConfig(format!("sizes {sizes:?}")));
        }
        let products = [
            vec![2 + self.streams, self.streams, self.streams, self.hidden],
            vec![3, d.taps, d.heads, d.dim],
            vec![d.heads, d.dim, d.dim],
            vec![l.heads, l.query + l.value, l.latent],
            vec![index.heads, index.dim, l.hidden],
            vec![index.block, index.dim],
        ];
        for product in products {
            let total = product.iter().try_fold(4_usize, |n, &m| n.checked_mul(m));
            if total.is_none_or(|bytes| isize::try_from(bytes).is_err()) {
                return Err(Error::InvalidConfig(format!("{product:?} is too large")));
            }
        }
        if !index.topk.is_multiple_of(index.block) {
            return Err(Error::InvalidConfig(format!("an index of {index:?}")));
        }
        if self.router.top > self.router.experts || self.router.experts > 1 << 16 {
            return Err(Error::InvalidConfig(format!(
                "a router of {:?}",
                self.router
            )));
        }
        // Sublayers are numbered in 16 bits, two per layer.
        let all = self.layers.len().saturating_add(self.drafts.len());
        if all > 1 << 15 {
            return Err(Error::InvalidConfig(format!("{all} layers")));
        }
        if self.guessing && self.drafts.is_empty() {
            return Err(Error::InvalidConfig(
                "guessing without a layer that guesses".into(),
            ));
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
