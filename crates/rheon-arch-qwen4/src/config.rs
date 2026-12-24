//! Settings, as a checkpoint's `config.json` has them, alone or under `text_config`, of `qwen4`, `qwen4_moe` or `qwen4_exp`.

use std::collections::BTreeMap;

use rheon_core::{DType, Error};
use rheon_layers::{
    attn::{AttendParams, Frequencies, PooledIndex, Scaling},
    residual::GatedParams,
    ssm::{GatedDeltaParams, OutputGate},
};
use rheon_mixers::IndexedParams;
use serde::{Deserialize, de::IgnoredAny};
use serde_json::{Error as DocumentError, Value};

/// Conversion and validation within this family.
type Result<T> = std::result::Result<T, ConfigError>;

/// Qwen4 checkpoint settings that cannot describe a supported model.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The checkpoint document does not match the family schema.
    #[error("invalid model document: {0}")]
    Document(#[from] DocumentError),
    /// A layer rejected its dimensions or settings.
    #[error("invalid layer settings: {0}")]
    Layer(#[from] Error),

    /// An indexed layer needs index settings.
    #[error("indexed attention without an index")]
    MissingIndex,
    /// A required dimension is zero.
    #[error("a model of width {hidden}, vocabulary {vocab} and {layers} layers")]
    Dimensions {
        /// Hidden width.
        hidden: usize,
        /// Vocabulary size.
        vocab: usize,
        /// Number of layers.
        layers: usize,
    },
    /// Rotation does not fit the key or index.
    #[error("heads of width {head} and an index of {index:?}, of which {turned} turn")]
    Rotation {
        /// Channels per head.
        head: usize,
        /// Optional index dimension.
        index: Option<usize>,
        /// Channels to rotate.
        turned: usize,
    },
    /// Insufficient streams or zero rank.
    #[error("{streams} streams of rank {rank}")]
    Streams {
        /// Streams per row.
        streams: usize,
        /// Projection rank.
        rank: usize,
    },
    /// Incompatible routing count or widths.
    #[error("{top} of {experts} experts a row, widths {inner} and {shared}")]
    Experts {
        /// Picks per row.
        top: usize,
        /// Available experts.
        experts: usize,
        /// Routed expert width.
        inner: usize,
        /// Shared feed width.
        shared: usize,
    },
    /// The draft layer requires an index.
    #[error("a layer that guesses with an index, without one")]
    DraftIndex,
    /// The draft layer is missing.
    #[error("guessing without a layer that guesses")]
    MissingDraft,
    /// N-gram dimensions or layers are incompatible.
    #[error("n-grams of {settings:?}")]
    Ngrams {
        /// Hash and table settings.
        settings: Box<NGramSettings>,
    },
    /// Unsupported draft layer.
    #[error("a layer that guesses of another kind")]
    DraftKind,
    /// N-grams at the draft layer are unsupported.
    #[error("a layer that guesses with n-grams")]
    DraftNgrams,
    /// Unknown model type.
    #[error("a model of type {kind}")]
    Model {
        /// Value in the document.
        kind: String,
    },
    /// The layer count differs from the number of layer kinds.
    #[error("{types} layer types of {count} layers")]
    LayerCount {
        /// Layer types supplied.
        types: usize,
        /// Number of entries.
        count: usize,
    },
    /// Unknown layer type.
    #[error("a layer of {kind}")]
    Kind {
        /// Value in the document.
        kind: String,
    },
    /// Unsupported activation.
    #[error("activations other than SiLU ({name})")]
    Activation {
        /// Name in the input.
        name: String,
    },
    /// Unknown gate type.
    #[error("an output gate of {kind}")]
    Gate {
        /// Value in the document.
        kind: String,
    },
    /// Unknown activation type.
    #[error("activations of {dtype}")]
    Dtype {
        /// Activation type in the document.
        dtype: String,
    },
    /// Unsupported rotation.
    #[error("rotations other than the default ({kind})")]
    Rope {
        /// Value in the document.
        kind: String,
    },
    /// Unsupported rotation field.
    #[error("rotations with settings other than the default's ({name})")]
    RopeField {
        /// Name in the input.
        name: String,
    },
    /// Incomplete index settings.
    #[error("an index of {fields:?}")]
    Index {
        /// Index heads, key heads, dimension, budget and compression ratio.
        fields: [Option<usize>; 5],
    },
    /// The index must use one key head.
    #[error("an index of {key_heads} key heads")]
    KeyHeads {
        /// Number of key heads.
        key_heads: usize,
    },
    /// N-gram layer outside the model.
    #[error("n-grams before layers {layers:?} of {count}")]
    Tables {
        /// Configured layer indices.
        layers: Vec<usize>,
        /// Number of entries.
        count: usize,
    },
    /// N-grams require an end token.
    #[error("n-grams without an end token of the text model")]
    MissingEnd,
    /// The checkpoint lacks a model type.
    #[error("a model of no type")]
    MissingType,
    /// Attention biases are unsupported.
    #[error("attention with biases")]
    Bias,
}

/// What a layer reads the past with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated delta attention.
    Delta,
    /// Attention over the rows an index picks.
    Indexed,
}

/// What a layer does after it reads the past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedKind {
    /// `top` of `experts` routed experts, `inner` wide inside, and a shared one `shared` wide, scaled by its gate; the routed ones'
    /// weights divided by their sum if `normalize`.
    Experts {
        /// Routed experts.
        experts: usize,
        /// Those a row picks.
        top: usize,
        /// Width inside one.
        inner: usize,
        /// Width inside the shared one.
        shared: usize,
        /// Whether the picks' weights are divided by their sum.
        normalize: bool,
    },
    /// A dense feed-forward layer, `inner` wide inside.
    Dense {
        /// Width inside.
        inner: usize,
    },
}

/// Settings of the n-gram embeddings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NGramSettings {
    /// The layers they come before, zero-based.
    pub layers: Vec<usize>,
    /// Width of a row's embedding.
    pub embed: usize,
    /// The longest n-gram.
    pub n: usize,
    /// Tables of each n-gram length.
    pub tables: usize,
    /// Rows of the first table at least.
    pub base: u64,
    /// What each layer's rows are padded to a multiple of.
    pub divisible: u64,
    /// The seed of the multipliers.
    pub seed: u64,
    /// Taps of the convolution.
    pub taps: usize,
    /// The token that ends a history: the text model's first end token.
    pub end: u32,
}

/// A Qwen4's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Activation type, if the settings say. Otherwise the embedding's.
    pub dtype: Option<DType>,
    /// Width of a stream.
    pub hidden: usize,
    /// Tokens.
    pub vocab: usize,
    /// What each layer reads the past with.
    pub layers: Vec<LayerKind>,
    /// Delta layers, but for their type.
    pub delta: GatedDeltaParams,
    /// Attention's heads, but for their type.
    pub attend: AttendParams,
    /// The rotation's.
    pub frequencies: Frequencies,
    /// The index's, if the settings have one; layers of indexed attention need it.
    pub index: Option<IndexedParams>,
    /// The streams, but for their type.
    pub streams: GatedParams,
    /// What a layer does after.
    pub feed: FeedKind,
    /// The n-gram embeddings, if there are any.
    pub ngrams: Option<NGramSettings>,
    /// Epsilon of the norms.
    pub norm_eps: f32,
    /// Whether the head is the embedding.
    pub tied: bool,
    /// Tokens that end a reply.
    pub ends: Vec<u32>,
    /// What each layer that guesses the token after the next reads the past with, as the checkpoint has them; none for a kind not read.
    pub guesses: Vec<Option<LayerKind>>,
    /// Whether the first layer that guesses runs. Off unless asked for.
    pub guessing: bool,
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

impl Config {
    /// These settings, with activations of type `dtype` where the settings don't say.
    #[must_use]
    pub fn typed(&self, dtype: DType) -> Self {
        let t = self.dtype.unwrap_or(dtype);
        let mut c = self.clone();
        c.dtype = Some(t);
        c.delta.dtype = t;
        c.attend.dtype = t;
        c.streams.dtype = t;
        c
    }

    /// Checks that the settings fit each other.
    pub fn validate(&self) -> Result<()> {
        self.delta.checked()?;
        self.attend.widths()?;
        let indexed = self.layers.contains(&LayerKind::Indexed);
        let index = match &self.index {
            Some(index) => {
                index.index.check()?;
                Some(index.index.dim)
            }
            None if indexed => return Err(ConfigError::MissingIndex),
            None => None,
        };
        if [self.hidden, self.vocab].contains(&0) || self.layers.is_empty() {
            return Err(ConfigError::Dimensions {
                hidden: self.hidden,
                vocab: self.vocab,
                layers: self.layers.len(),
            });
        }
        let turned = self.frequencies.dim;
        if turned == 0
            || !turned.is_multiple_of(2)
            || turned > self.attend.key
            || index.is_some_and(|dim| turned > dim)
        {
            return Err(ConfigError::Rotation {
                head: self.attend.key,
                index,
                turned,
            });
        }
        if self.streams.streams < 2 || self.streams.rank == 0 {
            return Err(ConfigError::Streams {
                streams: self.streams.streams,
                rank: self.streams.rank,
            });
        }
        if let FeedKind::Experts {
            experts,
            top,
            inner,
            shared,
            ..
        } = self.feed
            && (top == 0 || top > experts || experts > 1 << 16 || inner == 0 || shared == 0)
        {
            return Err(ConfigError::Experts {
                top,
                experts,
                inner,
                shared,
            });
        }
        if self.guessing {
            // The first runs; it reads the past with an index.
            match self.guesses.first() {
                Some(Some(LayerKind::Indexed)) if self.index.is_some() => {}
                Some(Some(LayerKind::Indexed)) => {
                    return Err(ConfigError::DraftIndex);
                }
                Some(_) => return Err(ConfigError::DraftKind),
                None => return Err(ConfigError::MissingDraft),
            }
            // The authors' layer that guesses has n-grams if its place, one after the layers', is the first's.
            if self.ngrams.as_ref().is_some_and(|n| n.layers.contains(&0)) {
                return Err(ConfigError::DraftNgrams);
            }
        }
        if let Some(n) = &self.ngrams {
            let tables =
                n.n.checked_sub(1)
                    .and_then(|m| m.checked_mul(n.tables))
                    .filter(|&t| t > 0);
            let fits = tables.is_some_and(|t| n.embed > 0 && n.embed.is_multiple_of(t));
            let deltas = n
                .layers
                .iter()
                .all(|&l| self.layers.get(l) == Some(&LayerKind::Delta));
            if !fits || !deltas || n.base == 0 || n.divisible == 0 {
                return Err(ConfigError::Ngrams {
                    settings: Box::new(n.clone()),
                });
            }
        }
        Ok(())
    }
}

/// Which of the three, as its `model_type` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Dense,
    Moe,
    Exp,
}

impl Kind {
    fn of(model_type: &str) -> Result<Self> {
        match model_type {
            "qwen4" | "qwen4_text" => Ok(Self::Dense),
            "qwen4_moe" | "qwen4_moe_text" => Ok(Self::Moe),
            "qwen4_exp" | "qwen4_exp_text" => Ok(Self::Exp),
            other => Err(ConfigError::Model { kind: other.into() }),
        }
    }

    /// The index's heads, key heads, width, budget and block, where the settings don't say.
    const fn index(self) -> Option<[usize; 5]> {
        match self {
            Self::Dense => Some([16, 1, 256, 2048, 4]),
            Self::Moe => Some([4, 1, 256, 2048, 4]),
            Self::Exp => None,
        }
    }
}

/// A `config.json`: the text model's settings under `text_config`, or at the top alone.
#[derive(Deserialize)]
struct Document {
    text_config: Option<Text>,
    #[serde(flatten)]
    top: Text,
}

#[derive(Deserialize)]
struct Text {
    model_type: Option<String>,
    hidden_size: Option<usize>,
    vocab_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    layer_types: Option<Vec<String>>,
    full_attention_interval: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rope_parameters: Option<Rotation>,
    rope_scaling: Option<Rotation>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    rms_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    output_gate_type: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    tie_word_embeddings: Option<bool>,
    /// Absent, or as said: an empty list ends nothing.
    #[serde(default, deserialize_with = "present")]
    eos_token_id: Option<Vec<u32>>,
    hc_count: Option<usize>,
    hc_lowrank: Option<usize>,
    indexer_n_heads: Option<usize>,
    indexer_kv_heads: Option<usize>,
    indexer_head_dim: Option<usize>,
    indexer_budget: Option<usize>,
    indexer_compress_ratio: Option<usize>,
    intermediate_size: Option<usize>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    norm_topk_prob: Option<bool>,
    ple_layer_ids: Option<Vec<usize>>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: Option<usize>,
    ngram_size: Option<usize>,
    heads_per_ngram: Option<usize>,
    ngram_vocab_size_base: Option<u64>,
    make_ngram_vocab_size_divisible_by: Option<u64>,
    seed: Option<u64>,
    num_mtp_layers: Option<usize>,
    mtp_num_hidden_layers: Option<usize>,
    mtp_layer_types: Option<Vec<String>>,
    mtp: Option<Guessing>,
}

/// The older settings of the layers that guess.
#[derive(Deserialize)]
struct Guessing {
    layer_types: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Rotation {
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    #[serde(alias = "type")]
    rope_type: Option<String>,
    #[serde(flatten)]
    #[expect(
        clippy::zero_sized_map_values,
        reason = "only which keys there are counts"
    )]
    rest: BTreeMap<String, IgnoredAny>,
}

impl Rotation {
    fn is_empty(&self) -> bool {
        let said = [self.rope_theta, self.partial_rotary_factor];
        said.iter().all(Option::is_none) && self.rope_type.is_none() && self.rest.is_empty()
    }
}

fn present<'de, D: serde::Deserializer<'de>>(
    value: D,
) -> std::result::Result<Option<Vec<u32>>, D::Error> {
    rheon_core::token_ids(value).map(Some)
}

impl<'de> Deserialize<'de> for Config {
    fn deserialize<D: serde::Deserializer<'de>>(value: D) -> std::result::Result<Self, D::Error> {
        let document = Document::deserialize(value)?;
        Self::try_from(document).map_err(serde::de::Error::custom)
    }
}

/// The layers' kinds: as listed, `full_attention` read as indexed, or every `interval`th indexed.
fn layers(t: &Text, count: usize) -> Result<Vec<LayerKind>> {
    let Some(types) = &t.layer_types else {
        let interval = t.full_attention_interval.unwrap_or(4).max(1);
        let kind = |l: usize| {
            if (l + 1).is_multiple_of(interval) {
                LayerKind::Indexed
            } else {
                LayerKind::Delta
            }
        };
        return Ok((0..count).map(kind).collect());
    };
    if types.len() != count {
        return Err(ConfigError::LayerCount {
            types: types.len(),
            count,
        });
    }
    (types.iter())
        .map(|kind| match kind.as_str() {
            "linear_attention" => Ok(LayerKind::Delta),
            "indexed_attention" | "full_attention" => Ok(LayerKind::Indexed),
            other => Err(ConfigError::Kind { kind: other.into() }),
        })
        .collect()
}

impl Text {
    /// The kinds of the layers that guess, as many as said, as the authors read them: as listed, else in the older settings, else
    /// indexed attention; `full_attention` read as indexed, a kind not read or not listed as none.
    fn guesses(&self) -> Vec<Option<LayerKind>> {
        let count = self
            .num_mtp_layers
            .or(self.mtp_num_hidden_layers)
            .unwrap_or(0);
        let older = self.mtp.as_ref().and_then(|mtp| mtp.layer_types.as_ref());
        let listed = self.mtp_layer_types.as_ref().or(older);
        let kind = |kind: &String| match kind.as_str() {
            "full_attention" | "indexed_attention" => Some(LayerKind::Indexed),
            "linear_attention" => Some(LayerKind::Delta),
            _ => None,
        };
        (0..count)
            .map(|at| match listed {
                Some(types) => types.get(at).and_then(kind),
                None => Some(LayerKind::Indexed),
            })
            .collect()
    }

    /// The output gate of delta layers, as their activation is.
    fn gate(&self) -> Result<OutputGate> {
        let activation = self.hidden_act.as_deref().unwrap_or("silu");
        if activation != "silu" {
            return Err(ConfigError::Activation {
                name: activation.into(),
            });
        }
        match self.output_gate_type.as_deref().unwrap_or(activation) {
            "silu" => Ok(OutputGate::Silu),
            "sigmoid" => Ok(OutputGate::Sigmoid),
            other => Err(ConfigError::Gate { kind: other.into() }),
        }
    }

    /// The activation type, if the settings say.
    fn dtype(&self) -> Result<Option<DType>> {
        match self.dtype.as_deref().or(self.torch_dtype.as_deref()) {
            None => Ok(None),
            Some("bfloat16") => Ok(Some(DType::BF16)),
            Some("float32") => Ok(Some(DType::F32)),
            Some("float16") => Ok(Some(DType::F16)),
            Some(other) => Err(ConfigError::Dtype {
                dtype: other.into(),
            }),
        }
    }

    /// The rotation's theta and the share of a head that turns.
    fn rotation(&self) -> Result<(f64, f64)> {
        // As the authors read it: an old `rope_scaling` in place of the parameters.
        let scaling = self.rope_scaling.as_ref().filter(|r| !r.is_empty());
        let rope = scaling.or(self.rope_parameters.as_ref());
        if let Some(kind) = rope
            .and_then(|r| r.rope_type.as_deref())
            .filter(|&r| r != "default")
        {
            return Err(ConfigError::Rope { kind: kind.into() });
        }
        // Positions of text are the same in each of the sections of `mrope_section`, so those keys change nothing.
        if let Some(name) = rope.and_then(|r| r.rest.keys().find(|k| !k.starts_with("mrope_"))) {
            return Err(ConfigError::RopeField { name: name.clone() });
        }
        let theta = rope.and_then(|r| r.rope_theta).or(self.rope_theta);
        let factor = rope
            .and_then(|r| r.partial_rotary_factor)
            .or(self.partial_rotary_factor);
        Ok((theta.unwrap_or(10_000.0), factor.unwrap_or(1.0)))
    }

    /// The index, of its type's settings where these don't say; none if neither says.
    fn index(&self, kind: Kind) -> Result<Option<PooledIndex>> {
        let said = [
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        ];
        let defaults = kind.index();
        let index: Option<Vec<usize>> = (said.iter().enumerate())
            .map(|(at, v)| v.or(defaults.map(|d| d[at])))
            .collect();
        if said.iter().all(Option::is_none) && defaults.is_none() {
            return Ok(None);
        }
        let [heads, key_heads, dim, budget, block] = index
            .and_then(|i| <[usize; 5]>::try_from(i).ok())
            .ok_or(ConfigError::Index { fields: said })?;
        if key_heads != 1 {
            return Err(ConfigError::KeyHeads { key_heads });
        }
        Ok(Some(PooledIndex {
            heads,
            dim,
            topk: budget,
            block,
            tail: true,
        }))
    }

    fn feed(&self, kind: Kind) -> FeedKind {
        match kind {
            Kind::Dense => FeedKind::Dense {
                inner: self.intermediate_size.unwrap_or(12_288),
            },
            Kind::Moe | Kind::Exp => FeedKind::Experts {
                experts: self.num_experts.unwrap_or(512),
                top: self.num_experts_per_tok.unwrap_or(10),
                inner: self.moe_intermediate_size.unwrap_or(512),
                shared: self.shared_expert_intermediate_size.unwrap_or(512),
                normalize: self.norm_topk_prob.unwrap_or(true),
            },
        }
    }

    /// The n-gram embeddings before some of `count` layers, if any.
    fn ngrams(&self, kind: Kind, hidden: usize, count: usize) -> Result<Option<NGramSettings>> {
        let ple = self.ple_layer_ids.as_deref().unwrap_or(&[]);
        if kind == Kind::Dense || ple.is_empty() {
            return Ok(None);
        }
        let mut layers = (ple.iter())
            .map(|&l| l.checked_sub(1).filter(|&l| l < count))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ConfigError::Tables {
                layers: ple.to_vec(),
                count,
            })?;
        layers.sort_unstable();
        layers.dedup();
        // The text model's own, not the reply's.
        let end = *self
            .eos_token_id
            .iter()
            .flatten()
            .next()
            .ok_or(ConfigError::MissingEnd)?;
        Ok(Some(NGramSettings {
            layers,
            embed: self.ple_embed_dim.unwrap_or(hidden),
            n: self.ngram_size.unwrap_or(3),
            tables: self.heads_per_ngram.unwrap_or(8),
            base: self.ngram_vocab_size_base.unwrap_or(20_000_000),
            divisible: self.make_ngram_vocab_size_divisible_by.unwrap_or(128),
            seed: self.seed.unwrap_or(1234),
            taps: self.ple_conv_kernel_size.unwrap_or(4),
            end,
        }))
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
        let (text, top) = match document.text_config {
            Some(text) => (text, Some(document.top)),
            None => (document.top, None),
        };
        let outer = top.as_ref().and_then(|top| top.model_type.clone());
        // The reply's end tokens: the outer ones if said, even none; else the text model's.
        let ends = top.as_ref().and_then(|top| top.eos_token_id.clone());
        let tied = top.as_ref().and_then(|top| top.tie_word_embeddings);
        let t = &text;
        let kind = t.model_type.as_deref().or(outer.as_deref());
        let kind = Kind::of(kind.ok_or(ConfigError::MissingType)?)?;
        if t.attention_bias {
            return Err(ConfigError::Bias);
        }
        let (dtype, (theta, factor)) = (t.dtype()?, t.rotation()?);
        let hidden = t.hidden_size.unwrap_or(2048);
        let head = t.head_dim.unwrap_or(256);
        let eps = t.rms_norm_eps.unwrap_or(1e-6);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            reason = "a share of a head's width"
        )]
        let turned = (head as f64 * factor) as usize;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "rounded to f32"
        )]
        let scale = (head as f64).sqrt().recip() as f32;
        // Until a checkpoint's type is known.
        let typed = dtype.unwrap_or(DType::BF16);
        let count = t.num_hidden_layers.unwrap_or(40);
        let config = Self {
            dtype,
            hidden,
            vocab: t.vocab_size.unwrap_or(248_320),
            layers: layers(t, count)?,
            delta: GatedDeltaParams {
                dtype: typed,
                hidden,
                key_heads: t.linear_num_key_heads.unwrap_or(16),
                value_heads: t.linear_num_value_heads.unwrap_or(32),
                key_dim: t.linear_key_head_dim.unwrap_or(128),
                value_dim: t.linear_value_head_dim.unwrap_or(128),
                taps: t.linear_conv_kernel_dim.unwrap_or(4),
                norm_eps: eps,
                gate: t.gate()?,
            },
            attend: AttendParams {
                dtype: typed,
                heads: t.num_attention_heads.unwrap_or(16),
                key_heads: t.num_key_value_heads.unwrap_or(2),
                key: head,
                value: head,
                scale,
            },
            frequencies: Frequencies {
                dim: turned,
                theta,
                scaling: Scaling::None,
            },
            index: t.index(kind)?.map(|index| IndexedParams {
                index,
                rotated: turned,
                eps,
            }),
            streams: GatedParams {
                dtype: typed,
                hidden,
                streams: t.hc_count.unwrap_or(4),
                rank: t.hc_lowrank.unwrap_or(320),
                norm_eps: eps,
            },
            feed: t.feed(kind),
            ngrams: t.ngrams(kind, hidden, count)?,
            norm_eps: eps,
            tied: tied.or(t.tie_word_embeddings).unwrap_or(false),
            ends: ends.or_else(|| t.eos_token_id.clone()).unwrap_or_default(),
            guesses: t.guesses(),
            guessing: false,
        };
        config.validate()?;
        Ok(config)
    }
}
