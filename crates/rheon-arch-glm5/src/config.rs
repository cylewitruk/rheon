//! The model's configuration, as in a checkpoint's `config.json`.

use rheon_core::{CombineOrder, DType, Error, Result};
use rheon_layers_attn::{LatentParams, PooledIndex};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::RouterParams;
use rheon_layers_residual::HyperParams;
use rheon_layers_ssm::DeltaParams;
use serde::Deserialize;

use crate::ProductLimits;

/// A layer's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// When the weights of a product are rounded first. A checkpoint doesn't say; without limits they never are.
    pub limits: Option<ProductLimits>,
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
        }
    }

    /// The feed-forward layer of `layer`: the dense one, or the shared experts.
    pub fn feed_forward(&self, layer: usize) -> SwigluParams {
        self.swiglu(match self.layers[layer].1 {
            FeedForwardKind::Dense => self.intermediate,
            FeedForwardKind::Experts => self.expert_intermediate * self.shared_experts,
        })
    }
}

/// The whole document; the text model's part may be nested.
#[derive(Deserialize)]
#[serde(untagged)]
enum Document {
    Nested { text_config: Box<Text> },
    Flat(Box<Text>),
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    mlp_layer_types: Vec<String>,
    vocab_size: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    #[serde(default)]
    qk_rope_head_dim: usize,
    #[serde(default = "yes")]
    mla_use_nope: bool,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    #[serde(default = "four")]
    index_kpool: usize,
    #[serde(default = "yes")]
    index_kpool_always_select_tail: bool,
    #[serde(default)]
    linear_attn_config: LinearAttention,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    intermediate_size: usize,
    #[serde(default)]
    n_shared_experts: Option<usize>,
    routed_scaling_factor: f32,
    #[serde(default = "yes")]
    norm_topk_prob: bool,
    #[serde(default = "one")]
    n_group: usize,
    #[serde(default = "one")]
    topk_group: usize,
    #[serde(default)]
    swiglu_limit: Option<f32>,
    #[serde(default = "four")]
    hc_mult: usize,
    #[serde(default = "hc_eps")]
    hc_eps: f32,
    #[serde(default = "twenty")]
    hc_sinkhorn_iters: usize,
}

#[derive(Deserialize)]
#[serde(default)]
struct LinearAttention {
    num_heads: usize,
    head_dim: usize,
    short_conv_kernel_size: usize,
    gate_lower_bound: f32,
}

impl Default for LinearAttention {
    fn default() -> Self {
        Self {
            num_heads: 64,
            head_dim: 128,
            short_conv_kernel_size: 4,
            gate_lower_bound: -5.0,
        }
    }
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

const fn twenty() -> usize {
    20
}

const fn hc_eps() -> f32 {
    1e-6
}

impl TryFrom<Document> for Config {
    type Error = Error;

    fn try_from(document: Document) -> Result<Self> {
        let t = match document {
            Document::Nested { text_config } => text_config,
            Document::Flat(text) => text,
        };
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
                    _ => AttentionKind::Latent,
                };
                let mlp = match mlp.as_str() {
                    "dense" => FeedForwardKind::Dense,
                    "sparse" => FeedForwardKind::Experts,
                    other => return Err(Error::InvalidConfig(format!("a layer of type {other}"))),
                };
                Ok((attention, mlp))
            })
            .collect::<Result<_>>()?;
        let dtype = DType::BF16;
        let config = Self {
            dtype,
            hidden: t.hidden_size,
            vocab: t.vocab_size,
            layers,
            norm_eps: t.rms_norm_eps,
            streams: t.hc_mult,
            mix_eps: t.hc_eps,
            rounds: t.hc_sinkhorn_iters,
            clamp: t.swiglu_limit.filter(|limit| *limit != 0.0),
            intermediate: t.intermediate_size,
            expert_intermediate: t.moe_intermediate_size,
            shared_experts: t.n_shared_experts.unwrap_or(0),
            router: RouterParams {
                dtype,
                hidden: t.hidden_size,
                experts: t.n_routed_experts,
                top: t.num_experts_per_tok,
                normalize: t.norm_topk_prob,
                scale: t.routed_scaling_factor,
                order: CombineOrder::ExpertId,
            },
            delta: DeltaParams {
                dtype,
                hidden: t.hidden_size,
                heads: t.linear_attn_config.num_heads,
                dim: t.linear_attn_config.head_dim,
                taps: t.linear_attn_config.short_conv_kernel_size,
                bound: t.linear_attn_config.gate_lower_bound,
                norm_eps: t.rms_norm_eps,
            },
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
            limits: None,
        };
        config.validate()?;
        Ok(config)
    }
}

impl Config {
    /// Checks that the settings make sense together, so that nothing computed from them divides by zero or overflows.
    pub fn validate(&self) -> Result<()> {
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
        if self.layers.len() > 1 << 15 {
            return Err(Error::InvalidConfig(format!(
                "{} layers",
                self.layers.len()
            )));
        }
        Ok(())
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
