//! A DeepSeek-V4.1's settings, as its checkpoint's `config.json` has them.

use rheon_core::{DType, Profile};
use serde::Deserialize;
use serde_json::{Error as DocumentError, Value};

use crate::CandidateParams;

/// Conversion and validation within this family.
type Result<T> = std::result::Result<T, ConfigError>;

/// DeepSeek-V4.1 checkpoint settings that cannot describe a supported model.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The checkpoint document does not match the family schema.
    #[error("invalid model document: {0}")]
    Document(#[from] DocumentError),

    /// The output groups must divide the combined head width.
    #[error("{heads} heads of {head} in {groups} groups")]
    Groups {
        /// Number of groups.
        groups: usize,
        /// Number of attention heads.
        heads: usize,
        /// Channels per head.
        head: usize,
    },
    /// Entry and index sources disagree with the compression ratio.
    #[error("layer {at} of {layer:?}")]
    Placement {
        /// Index of the affected layer.
        at: usize,
        /// Layer settings.
        layer: Layer,
    },
    /// The reader precedes its source.
    #[error("layer {at} reads entries that no layer before it writes or picks")]
    Source {
        /// Index of the affected layer.
        at: usize,
    },
    /// Sources do not share the reader's groups.
    #[error(
        "layer {at} reads entries of other groups, or picked of others (writer {entries}, index {index})"
    )]
    Ratio {
        /// Index of the affected layer.
        at: usize,
        /// Layer writing entries.
        entries: usize,
        /// Layer choosing entries.
        index: usize,
    },
    /// The candidate layer does not pick.
    #[error("candidates of layer {at} without an index")]
    Candidates {
        /// Index of the affected layer.
        at: usize,
    },
    /// The n-gram tables do not map to model layers.
    #[error("n-gram tables of other layers ({tables} for {layers:?})")]
    Tables {
        /// Configured layer indices.
        layers: Vec<usize>,
        /// Table count.
        tables: usize,
    },
    /// There are fewer ratios than layers.
    #[error("{count} layers' ratios missing after {ratios}")]
    Ratios {
        /// Number of entries.
        count: usize,
        /// Number of declared ratios.
        ratios: usize,
    },
    /// Unsupported key head count.
    #[error("expected one key head, got {heads}")]
    KeyHeads {
        /// Number of attention heads.
        heads: usize,
    },
    /// Unsupported shared expert count.
    #[error("expected one shared expert, got {count}")]
    Shared {
        /// Number of entries.
        count: usize,
    },
    /// Unknown routing score.
    #[error("unsupported scoring function {name}")]
    Scoring {
        /// Name in the input.
        name: String,
    },
    /// The router needs normalized scores.
    #[error("expert scores require normalization")]
    Normalize,
    /// The output head needs separate weights.
    #[error("tied embeddings are unsupported")]
    Tied,
    /// Unknown rotation.
    #[error("unsupported rotation {kind}")]
    Rope {
        /// Value in the document.
        kind: String,
    },
}

/// What one of the model's layers is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Rows of each group that compresses into an entry: 0 for a layer that reads its window alone.
    pub ratio: usize,
    /// The layer whose entries and index keys it reads, itself if it writes them; none for a window alone.
    pub entries: Option<usize>,
    /// The layer whose index picks the entries it reads, itself if it picks them; none for a window alone.
    pub index: Option<usize>,
}

/// How the turning channels turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    /// Of a layer that reads its window alone.
    pub theta: f64,
    /// Of a layer that reads entries.
    pub compressed: f64,
    /// `YaRN`'s factor, of a layer that reads entries.
    pub factor: f64,
    /// The places it was trained on.
    pub original: usize,
    /// `YaRN`'s fast and slow edges.
    pub beta: [f64; 2],
}

/// The routed and shared experts of each layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertSettings {
    /// Routed experts.
    pub routed: usize,
    /// Of them, picked a row.
    pub picked: usize,
    /// Width of an expert's activation.
    pub inner: usize,
    /// What the picks' weights are scaled by.
    pub scale: f32,
    /// What the `SwiGLU`'s gate and up are clamped to, if they are.
    pub limit: Option<f32>,
}

/// The n-gram parts.
#[derive(Clone, Debug, PartialEq)]
pub struct NGramSettings {
    /// The layers they come before.
    pub layers: Vec<usize>,
    /// Rows of each part's tables, all its heads'.
    pub rows: Vec<usize>,
    /// The longest n-gram.
    pub longest: usize,
    /// The number the hash's tables' sizes start from.
    pub base: u64,
    /// Heads of each n-gram.
    pub heads: usize,
    /// Width of a table's row.
    pub width: usize,
    /// The token a history before the sequence is filled with.
    pub pad: u32,
    /// Compressed ids.
    pub compressed: u32,
}

/// The settings of a DeepSeek-V4.1's text model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Activation type.
    pub dtype: DType,
    /// Tokens.
    pub vocab: usize,
    /// Width of a stream.
    pub hidden: usize,
    /// Query heads.
    pub heads: usize,
    /// Width of a head, and of the one key-value head.
    pub head: usize,
    /// Its last channels, which turn.
    pub rope: usize,
    /// Width of the low-rank query.
    pub q_lora: usize,
    /// Width of each group's product of the output.
    pub o_lora: usize,
    /// Groups of heads of the output.
    pub groups: usize,
    /// Rows of the window.
    pub window: usize,
    /// Epsilon of every norm.
    pub eps: f32,
    /// The model's layers, in order.
    pub layers: Vec<Layer>,
    /// How the turning channels turn.
    pub rotation: Rotation,
    /// Heads, width of a key, and entries picked, of an index.
    pub index: [usize; 3],
    /// The layer that keeps candidate blocks, and how; the indices after it pick inside them.
    pub candidates: Option<(usize, CandidateParams)>,
    /// The experts.
    pub experts: ExpertSettings,
    /// Streams of the residual, rounds of its balancing, and its mixes' epsilon.
    pub streams: (usize, usize, f32),
    /// The n-gram parts, if any.
    pub ngrams: Option<NGramSettings>,
    /// The tokens that end a turn.
    pub ends: Vec<u32>,
    /// How the indices' scores round: as the authors' code (`Replay`, read so), or in `f32` (`Native`).
    pub profile: Profile,
}

impl Config {
    /// Fails unless the settings hold together: the output's groups divide its heads' width; each layer that reads entries reads, of
    /// its own ratio, those a layer at or before it writes, picked by a layer at or before it, no earlier than their writer, that picks
    /// among the same entries; candidates are kept by a layer that picks; and the n-gram tables are each of a layer of the model's.
    pub fn validate(&self) -> Result<()> {
        let (groups, width) = (self.groups, self.heads.checked_mul(self.head));
        if groups == 0 || width.is_none_or(|width| !width.is_multiple_of(groups)) {
            return Err(ConfigError::Groups {
                groups,
                heads: self.heads,
                head: self.head,
            });
        }

        for (at, layer) in self.layers.iter().enumerate() {
            let (entries, index) = match (layer.ratio, layer.entries, layer.index) {
                (0, None, None) => continue,
                (ratio, Some(entries), Some(index)) if ratio > 0 => (entries, index),
                _ => return Err(ConfigError::Placement { at, layer: *layer }),
            };
            // Both are of its ratio, at or before it, and the layer that picks picks among the entries it reads.
            let writer = self.layers.get(entries).filter(|_| entries <= at);
            let indexer = self.layers.get(index).filter(|_| index <= at);
            let (Some(writer), Some(indexer)) = (writer, indexer) else {
                return Err(ConfigError::Source { at });
            };
            let entries_ok = writer.entries == Some(entries) && writer.ratio == layer.ratio;
            let index_ok = indexer.index == Some(index) && indexer.ratio == layer.ratio;
            if !entries_ok || !index_ok || index < entries || indexer.entries != Some(entries) {
                return Err(ConfigError::Ratio { at, entries, index });
            }
        }

        if let Some((at, _)) = self.candidates
            && !self.indexes(at)
        {
            return Err(ConfigError::Candidates { at });
        }
        if let Some(ngrams) = &self.ngrams {
            let of_layers = ngrams.layers.iter().all(|&at| at < self.layers.len());
            if ngrams.rows.len() != ngrams.layers.len() || !of_layers {
                return Err(ConfigError::Tables {
                    layers: ngrams.layers.clone(),
                    tables: ngrams.rows.len(),
                });
            }
        }
        Ok(())
    }

    /// Whether layer `at` writes the entries and index keys it reads.
    pub fn writes_entries(&self, at: usize) -> bool {
        self.layers.get(at).is_some_and(|l| l.entries == Some(at))
    }

    /// Whether layer `at` picks the entries it reads.
    pub fn indexes(&self, at: usize) -> bool {
        self.layers.get(at).is_some_and(|l| l.index == Some(at))
    }

    /// Whether layer `at`'s index picks inside the candidate source's candidates.
    pub fn reads_candidates(&self, at: usize) -> bool {
        self.indexes(at) && self.candidates.is_some_and(|(source, _)| source < at)
    }

    /// Whether a later layer reads layer `at`'s picks, as its own.
    pub fn picks_read(&self, at: usize) -> bool {
        self.indexes(at) && (at + 1..self.layers.len()).any(|l| self.layers[l].index == Some(at))
    }

    /// Whether a later index reads layer `at`'s candidates.
    pub fn candidates_read(&self, at: usize) -> bool {
        self.candidates.is_some_and(|(source, _)| source == at)
            && (at + 1..self.layers.len()).any(|l| self.reads_candidates(l))
    }
}

/// `config.json`.
#[derive(Deserialize)]
struct Document {
    text_config: Text,
    #[serde(default)]
    eos_token_id: Option<Ends>,
}

/// One end token or several.
#[derive(Deserialize)]
#[serde(untagged)]
enum Ends {
    One(u32),
    Several(Vec<u32>),
}

/// `rope_scaling`.
#[derive(Deserialize)]
struct Scaling {
    rope_type: String,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    original_max_position_embeddings: usize,
}

/// `text_config`, of the keys rheon reads.
#[derive(Deserialize)]
struct Text {
    vocab_size: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    swiglu_limit: f32,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    rope_theta: f64,
    rope_scaling: Scaling,
    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    scoring_func: String,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    sliding_window: usize,
    compress_ratios: Vec<usize>,
    compress_rope_theta: f64,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    candidate_source_layer_id: i64,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f32,
    #[serde(default)]
    engram_layer_ids: Vec<usize>,
    #[serde(default)]
    engram_num_embeddings: Vec<usize>,
    #[serde(default)]
    engram_max_ngram_size: usize,
    #[serde(default)]
    engram_vocab_size: u64,
    #[serde(default)]
    engram_n_heads: usize,
    #[serde(default)]
    engram_head_dim: usize,
    #[serde(default)]
    engram_pad_token_id: u32,
    #[serde(default)]
    engram_compressed_vocab_size: u32,
}

impl<'de> Deserialize<'de> for Config {
    fn deserialize<D: serde::Deserializer<'de>>(value: D) -> std::result::Result<Self, D::Error> {
        let document = Document::deserialize(value)?;
        Self::try_from(document).map_err(serde::de::Error::custom)
    }
}

impl Text {
    /// What each layer reads: its ratio, the last layer at or before it that writes entries, and the last that picks them.
    fn layers(&self) -> Result<Vec<Layer>> {
        let count = self.num_hidden_layers;
        let ratios = (self.compress_ratios.get(..count)).ok_or(ConfigError::Ratios {
            count,
            ratios: self.compress_ratios.len(),
        })?;
        let last = |of: &[usize], at: usize| of.iter().copied().filter(|&l| l <= at).max();
        ratios
            .iter()
            .enumerate()
            .map(|(at, &ratio)| {
                if ratio == 0 {
                    return Ok(Layer {
                        ratio,
                        entries: None,
                        index: None,
                    });
                }
                let (entries, index) = (
                    last(&self.kv_source_layer_ids, at),
                    last(&self.index_source_layer_ids, at),
                );
                let (Some(entries), Some(index)) = (entries, index) else {
                    return Err(ConfigError::Source { at });
                };
                Ok(Layer {
                    ratio,
                    entries: Some(entries),
                    index: Some(index),
                })
            })
            .collect()
    }

    fn ngrams(&self) -> Result<Option<NGramSettings>> {
        if self.engram_layer_ids.is_empty() {
            return Ok(None);
        }
        if self.engram_num_embeddings.len() != self.engram_layer_ids.len() {
            return Err(ConfigError::Tables {
                layers: self.engram_layer_ids.clone(),
                tables: self.engram_num_embeddings.len(),
            });
        }
        Ok(Some(NGramSettings {
            layers: self.engram_layer_ids.clone(),
            rows: self.engram_num_embeddings.clone(),
            longest: self.engram_max_ngram_size,
            base: self.engram_vocab_size,
            heads: self.engram_n_heads,
            width: self.engram_head_dim,
            pad: self.engram_pad_token_id,
            compressed: self.engram_compressed_vocab_size,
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
        let t = document.text_config;
        if t.num_key_value_heads != 1 {
            return Err(ConfigError::KeyHeads {
                heads: t.num_key_value_heads,
            });
        }
        if t.n_shared_experts != 1 {
            return Err(ConfigError::Shared {
                count: t.n_shared_experts,
            });
        }
        if t.scoring_func != "sqrtsoftplus" {
            return Err(ConfigError::Scoring {
                name: t.scoring_func,
            });
        }
        if !t.norm_topk_prob {
            return Err(ConfigError::Normalize);
        }
        if t.tie_word_embeddings {
            return Err(ConfigError::Tied);
        }
        if t.rope_scaling.rope_type != "yarn" {
            return Err(ConfigError::Rope {
                kind: t.rope_scaling.rope_type,
            });
        }
        let layers = t.layers()?;
        let candidates = usize::try_from(t.candidate_source_layer_id)
            .ok()
            .filter(|&at| at < layers.len());
        let candidates = candidates.map(|at| {
            let params = CandidateParams {
                block: t.candidate_block_size,
                keep: t.candidate_topk_blocks,
            };
            (at, params)
        });
        let ends = match document.eos_token_id {
            Some(Ends::One(end)) => vec![end],
            Some(Ends::Several(ends)) => ends,
            None => Vec::new(),
        };
        let config = Self {
            dtype: DType::BF16,
            vocab: t.vocab_size,
            hidden: t.hidden_size,
            heads: t.num_attention_heads,
            head: t.head_dim,
            rope: t.qk_rope_head_dim,
            q_lora: t.q_lora_rank,
            o_lora: t.o_lora_rank,
            groups: t.o_groups,
            window: t.sliding_window,
            eps: t.rms_norm_eps,
            rotation: Rotation {
                theta: t.rope_theta,
                compressed: t.compress_rope_theta,
                factor: t.rope_scaling.factor,
                original: t.rope_scaling.original_max_position_embeddings,
                beta: [t.rope_scaling.beta_fast, t.rope_scaling.beta_slow],
            },
            index: [t.index_n_heads, t.index_head_dim, t.index_topk],
            candidates,
            experts: ExpertSettings {
                routed: t.n_routed_experts,
                picked: t.num_experts_per_tok,
                inner: t.moe_intermediate_size,
                scale: t.routed_scaling_factor,
                // The authors clamp only with a limit above 0.
                limit: (t.swiglu_limit > 0.0).then_some(t.swiglu_limit),
            },
            streams: (t.hc_mult, t.hc_sinkhorn_iters, t.hc_eps),
            ngrams: t.ngrams()?,
            layers,
            ends,
            profile: Profile::Replay,
        };
        config.validate()?;
        Ok(config)
    }
}
