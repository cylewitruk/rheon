//! DeepSeek-V4.1 as a spec ([`spec`], and its records' [`records`]), and its own pieces, described: its attention ([`SparseSpec`]) and
//! its n-grams ([`NGramsSpec`]), each of a model's config, loaded by its description as rheon's pieces are.

use crate::ConfigError;
use std::{fmt, slice, sync::Arc};

use rheon_core::{
    CombineOrder, DType, Error, ExpertCatalog, Profile, QuantFormat, Result, TableRows,
    TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Gated, Holds, NoDraft, Table, Tables, part_number,
    spec::{
        Built, Compared, Composed, Describe, ExpertsSpec, GatedSpec, HyperSpec, LoadCx,
        LoadTokenMixer, LoadTokens, Name, Named, OfScoresSpec, OpenTables, Passed, RouteSpec,
        RoutedExperts, RouterSpec, RoutesSpec, Spec, StateParamsOf, TableSpec, TokensChoice,
        UsedState, Value, exact, frequencies, joined, named, ngram_hash,
    },
};
use rheon_experts::Home;
use rheon_layers::{
    attn::{Frequencies, Scaling, Weighting},
    base::{Add, BiasedLinear, Embedding, Product},
    embed::{KeyedGate, NGramHash, NGramIds},
    ffn::{FeedForward, PickWeight, SwigluArithmetic, SwigluRounding},
    moe::{Best, Normalize, OfScores, Own, Parted, SqrtSoftplus, Swiglu},
    residual::{
        HyperArithmetic, HyperConnections, Merge, MixesFrom, NormRounding, PreFrom, Residual,
        WriteBack,
    },
};
use rheon_quant_fp::ScaledRows;
use rheon_states::Recurrent;
use serde_json::json;

use crate::{
    Candidates, Config, Groups, HashSettings, IndexParams, IndexWeights, NGrams, NGramsParams,
    NGramsWeights, OutputParams, OutputWeights, SourceWeights, Sparse, SparseOps, SparseParams,
    SparseWeights, WindowWeights, WriteParams, hash,
};

/// Sparse attention and token table declarations.
#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    /// The output groups or index dimensions do not fit.
    #[error(
        "a DeepSeek-V4.1 attention of {heads} heads of {head} in {groups} groups of rank {rank}, its index {index:?}"
    )]
    Widths {
        /// Number of attention heads.
        heads: usize,
        /// Channels per head.
        head: usize,
        /// Number of groups.
        groups: usize,
        /// Projection rank.
        rank: usize,
        /// Index dimensions.
        index: [usize; 3],
    },
    /// Rotated pairs must fit the head and the index.
    #[error(
        "a DeepSeek-V4.1 attention turning {rope} channels by frequencies {dim} wide, of a head of {head} and keys of {key}"
    )]
    Rotation {
        /// Number of rotated channels.
        rope: usize,
        /// Frequency width.
        dim: usize,
        /// Channels per head.
        head: usize,
        /// Channels per index key.
        key: usize,
    },
    /// Declared state effects disagree with the layer.
    #[error("a DeepSeek-V4.1 attention of {effects:?} run with {uses:?}")]
    Effects {
        /// Expected state accesses.
        effects: Vec<Effect>,
        /// State bindings in the description.
        uses: Vec<StateUse>,
    },
    /// The token map and compressed vocabulary have different sizes.
    #[error("a token map of {count} ids for n-grams of {compressed}")]
    Map {
        /// Number of entries.
        count: u32,
        /// Declared compressed vocabulary size.
        compressed: u32,
    },
    /// The padding token has no mapping.
    #[error("pad {pad} past the token map of {count} entries")]
    Pad {
        /// Padding token identifier.
        pad: u32,
        /// Number of entries.
        count: usize,
    },
    /// N-gram layer number overflows.
    #[error("n-grams before layer {layer}")]
    Layer {
        /// Layer index.
        layer: usize,
    },
    /// The table plane must be gathered on the host.
    #[error("DeepSeek-V4.1's n-gram tables are gathered by the host: {plane} was left to memory")]
    Plane {
        /// Name of the missing plane.
        plane: String,
    },
    /// Table row count differs from its description.
    #[error("n-gram tables of {rows} rows for {expected}")]
    Rows {
        /// Number of rows.
        rows: u64,
        /// Required value.
        expected: usize,
    },
    /// N-gram projection widths overflow.
    #[error("n-grams of {streams} streams and {ids} ids of width {width} in rows {hidden} wide")]
    Table {
        /// Streams per row.
        streams: usize,
        /// Row width.
        width: usize,
        /// Identifiers per row.
        ids: usize,
        /// Hidden width.
        hidden: usize,
    },
}

/// Its routed experts: `SwiGLU`s of format `Q`.
pub type Experts<Q> = rheon_core::Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: the root of the softplus of each logit, the best by those plus a bias, whose
/// weights are divided by their sum and scaled.
pub type Route = Parted<SqrtSoftplus, Best, OfScores>;

/// DeepSeek-V4.1's pieces: its attention, a gated shared expert beside routed ones whose picks weigh their activations, routed on the
/// host, several streams, table ends, its n-grams, and no layer that guesses.
pub type DeepSeekChoices =
    Composed<Sparse, Gated, HyperConnections, Table, NGrams, NoDraft, RoutedExperts<Swiglu, Route>>;

/// A DeepSeek-V4.1 built of its spec on backend `B`, with weights in format `Q`, whose experts come from store `S`, its n-gram tables'
/// rows gathered by the host as `H`.
pub type DeepSeek<B, Q, S, H> = Built<DeepSeekChoices, B, Q, S, H>;

/// What a backend runs a DeepSeek-V4.1's layers with, its experts aside.
pub trait DeepSeekOps<Q: QuantFormat>:
    SparseOps<Q>
    + Embedding<Q>
    + FeedForward<Q>
    + Residual<HyperConnections>
    + NGramIds
    + KeyedGate
    + Add
{
}

impl<B, Q: QuantFormat> DeepSeekOps<Q> for B where
    B: SparseOps<Q>
        + Embedding<Q>
        + FeedForward<Q>
        + Residual<HyperConnections>
        + NGramIds
        + KeyedGate
        + Add
{
}

/// How its streams join: each sublayer's input mixed by the previous sublayer's `pre`, mixes from the raw streams, norms rounded once,
/// the write-back rounded once, and the head reading the streams by the last `pre`.
const HYPER: HyperArithmetic = HyperArithmetic {
    pre: PreFrom::Previous,
    mixes: MixesFrom::Raw,
    norm: NormRounding::Once,
    write_back: WriteBack::Once,
    merge: Merge::ByPre,
};

/// Its hyper-connections, of its arithmetic. A sublayer `attn` or `ffn` enters by `{}_norm` and `hc_{}_{fn,base,scale}` beside it;
/// the last merge is a norm.
pub fn hyper(config: &Config) -> HyperSpec {
    let (streams, rounds, mix_eps) = config.streams;
    HyperSpec {
        arithmetic: HYPER,
        ..HyperSpec::new(streams, rounds, config.eps, mix_eps)
    }
}

/// Where its checkpoints keep its text model: from the root, its head `head`.
pub const HOME: Home = Home::new("", "head");

/// The candidates that a layer keeps for later indices to pick inside, by name.
pub const CANDIDATES: &str = "candidates";

/// The name of the entries and index keys that layer `source` writes, which the layers of its group read.
pub fn entries_name(source: usize) -> String {
    format!("entries.{source}")
}

/// The name of the picks that layer `index` passes on, to the later layers that read by its index.
pub fn picks_name(index: usize) -> String {
    format!("picks.{index}")
}

/// The model of `c`, its n-grams' ids those of token map `map`, of `count` compressed ids ([`token_map`](crate::token_map)); its
/// tensors named from the root, its head where `home` says. Fails for settings that don't hold together ([`Config::validate`]), where
/// the token map isn't the n-grams', or for more parts than the decoder numbers.
pub fn spec(c: &Config, map: (&Arc<[u32]>, u32), home: Home) -> Result<Spec<DeepSeekChoices>> {
    spec_of(c, Some(map), home)
}

/// The same layers without n-grams, which read no token map: its experts' records, for a family's catalog and a rank that serves them.
pub fn records(c: &Config, home: Home) -> Result<Spec<DeepSeekChoices>> {
    spec_of(c, None, home)
}

/// The routed experts of a checkpoint of `config`, as its records' spec names them, with gaps for those `source` lacks in `format`.
/// Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let experts = records(config, HOME)?.resolve()?.experts()?;
    ExpertCatalog::held(
        format,
        source,
        (experts.iter()).map(|(names, params)| (names, *params)),
    )
}

/// A layer's pieces and what its attention uses and passes, made before anything is declared.
struct Made {
    ngrams: Option<NGramsSpec>,
    sparse: SparseSpec,
    uses: Vec<UsedState>,
    passed: Passed,
}

/// The model of `c`, its n-grams of token map `map` where it is given, else none.
fn spec_of(
    c: &Config,
    map: Option<(&Arc<[u32]>, u32)>,
    home: Home,
) -> Result<Spec<DeepSeekChoices>> {
    c.validate().map_err(Error::request)?;

    // What can fail is made first, a layer at a time, so that declaring layers can't.
    let made = (0..c.layers.len())
        .map(|layer| made(c, map, layer))
        .collect::<Result<Vec<_>>>()?;
    let parts: usize = (made.iter())
        .map(|layer| 2 + usize::from(layer.ngrams.is_some()))
        .sum();
    if let Some(last) = parts.checked_sub(1) {
        part_number(last)?;
    }

    let expert = gated(c);
    let experts = ExpertsSpec {
        router: RouterSpec {
            pick: Some("bias".into()),
            ..RouterSpec::default()
        },
        ..ExpertsSpec::new(expert.clone())
    };
    let mut layers = made.into_iter();

    // Each layer as the authors run it: its n-grams, if any, then its attention, then its experts with the shared one beside.
    let spec = Spec::new(c.hidden)
        .rows(c.dtype)
        .routes(routes(c))
        .joins(hyper(c))
        .ends(TableSpec {
            vocab: c.vocab,
            logits: Some(DType::F32),
            embedding: Name::under("embed"),
            head: Name::root(home.head),
            tied: false,
        })
        .layers(c.layers.len(), |layer| {
            let Some(Made {
                ngrams,
                sparse,
                uses,
                passed,
            }) = layers.next()
            else {
                return;
            };
            if let Some(ngrams) = ngrams {
                layer.tokens(ngrams, "engram");
            }
            layer
                .token_mixer(sparse, "attn")
                .after("attn")
                .uses(uses)
                .passes(passed);
            layer
                .experts(experts.clone(), "ffn")
                .beside(expert.clone(), "ffn.shared_experts")
                .after("ffn");
        })
        .last("norm")
        .stops(&c.ends);
    Ok(spec)
}

/// Layer `layer` of `c`: its n-grams, where `map` is given and the layer has them; its attention; its window of its own, then the
/// entries of its group, which it writes at their source and reads in the step elsewhere; and the values it passes. A layer that picks
/// by its own index reads the candidates where it picks inside them, and writes its picks, then the candidates, where later layers read
/// them; another reads the picks of the index it reads by.
fn made(c: &Config, map: Option<(&Arc<[u32]>, u32)>, layer: usize) -> Result<Made> {
    let ngrams = map
        .map(|map| NGramsSpec::of(c, map, layer))
        .transpose()?
        .flatten();

    let at = c.layers[layer];
    let mut uses = vec![UsedState::own()];
    let mut passed = Passed::default();
    if at.ratio > 0 {
        let unread = || Error::request(ConfigError::Source { at: layer });
        let source = at.entries.ok_or_else(unread)?;
        let effect = if c.writes_entries(layer) {
            Effect::Writes
        } else {
            Effect::ReadsStep
        };
        uses.push(UsedState::named(&entries_name(source), effect));
        match at.index.ok_or_else(unread)? {
            index if index == layer => {
                if c.reads_candidates(layer) {
                    passed.reads.push(CANDIDATES.into());
                }
                if c.picks_read(layer) {
                    passed.writes.push(picks_name(layer));
                }
                if c.candidates_read(layer) {
                    passed.writes.push(CANDIDATES.into());
                }
            }
            index => passed.reads.push(picks_name(index)),
        }
    }

    Ok(Made {
        ngrams,
        sparse: SparseSpec::of(c, layer),
        uses,
        passed,
    })
}

/// A routed or shared expert of `c`: `w1`, `w3` and `w2`, clamped as it says, its activation rounded once and weighed by its pick.
fn gated(c: &Config) -> GatedSpec {
    let arithmetic = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Activation,
    };
    GatedSpec {
        clamp: c.experts.limit,
        names: ["w1", "w3", "w2"].map(String::from),
        ..GatedSpec::new(c.experts.inner, arithmetic)
    }
}

/// How rows of `c` are routed: by `f32` logits, the picks' weights divided by their sum and scaled, added up by expert.
fn routes(c: &Config) -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    RoutesSpec {
        experts: c.experts.routed,
        top: c.experts.picked,
        route: RouteSpec {
            rounded: false,
            order: CombineOrder::ExpertId,
            weigh: OfScoresSpec {
                normalize: Normalize::Several,
                epsilon: 1e-20,
                scale: c.experts.scale,
                rounded: false,
            },
            pick: (),
        },
    }
}

/// [`Sparse`]'s description: its heads, low ranks, window and groups, the role its layer plays among the others, its profile, which
/// says how its read weighs picks, and the frequencies its kind of layer turns by. Its tensors are named as the authors' checkpoints
/// name them.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseSpec {
    /// Query heads.
    pub heads: usize,
    /// Width of the one key-value head.
    pub head: usize,
    /// Its last channels, which turn.
    pub rope: usize,
    /// Width of the low-rank query.
    pub q_lora: usize,
    /// Width of a group's product of the output.
    pub o_lora: usize,
    /// Groups of heads of the output.
    pub groups: usize,
    /// Rows of the window.
    pub window: usize,
    /// Rows of each group that compresses into an entry: 0 for a layer that reads its window alone.
    pub ratio: usize,
    /// Of the norms.
    pub eps: f32,
    /// The index's heads, the width of its keys, and the entries a row picks.
    pub index: [usize; 3],
    /// Whether it writes the entries and keys it reads.
    pub source: bool,
    /// Whether it picks the entries it reads by an index of its own.
    pub indexes: bool,
    /// What it does with candidate blocks.
    pub candidates: Candidates,
    /// Whether it passes its picks on, to later layers.
    pub passes_picks: bool,
    /// How its scores and read round.
    pub profile: Profile,
    /// What its rows turn by.
    pub frequencies: Frequencies,
}

impl SparseSpec {
    /// Layer `layer`'s of a model of `c`, one of its layers.
    pub fn of(c: &Config, layer: usize) -> Self {
        let ratio = c.layers[layer].ratio;
        let candidates = match c.candidates {
            Some((at, kept)) if at == layer && c.candidates_read(layer) => Candidates::Writes(kept),
            _ if c.reads_candidates(layer) => Candidates::Reads,
            _ => Candidates::None,
        };
        Self {
            heads: c.heads,
            head: c.head,
            rope: c.rope,
            q_lora: c.q_lora,
            o_lora: c.o_lora,
            groups: c.groups,
            window: c.window,
            ratio,
            eps: c.eps,
            index: c.index,
            source: c.writes_entries(layer),
            indexes: c.indexes(layer),
            candidates,
            passes_picks: c.picks_read(layer),
            profile: c.profile,
            frequencies: turned(c, ratio),
        }
    }

    /// Its settings, of rows of `dtype`, `hidden` wide. Fails unless its widths fit ([`widths`](Self::widths)).
    pub fn params(&self, dtype: DType, hidden: usize) -> Result<SparseParams> {
        let widths = self.widths()?;
        let [index_heads, key, topk] = self.index;
        let index = self.indexes.then_some(IndexParams {
            dtype,
            heads: index_heads,
            dim: key,
            rope: self.rope,
            ratio: self.ratio,
            topk,
            profile: self.profile,
        });
        Ok(SparseParams {
            write: WriteParams {
                dtype,
                hidden,
                head: self.head,
                rope: self.rope,
                key,
                ratio: self.ratio,
                eps: self.eps,
            },
            heads: self.heads,
            q_lora: self.q_lora,
            window: self.window,
            source: self.source,
            index,
            topk,
            candidates: self.candidates,
            passes_picks: self.passes_picks,
            output: OutputParams {
                dtype,
                groups: self.groups,
                width: widths.group,
                rank: self.o_lora,
                hidden,
            },
            // As the authors' kernel reads, or rheon's own.
            weighting: match self.profile {
                Profile::Replay => Weighting::Blocks {
                    slots: 64,
                    rounded: DType::BF16,
                },
                Profile::Native => Weighting::Wide,
            },
        })
    }

    /// The widths of its products, each checked: its heads, a group of them, which must divide them exactly, the groups' products and,
    /// where it has an index, the index's heads. Fails too unless its frequencies turn its `rope` channels, a positive even number,
    /// within its head and, where its role makes or reads index keys, within those keys.
    pub fn widths(&self) -> Result<SparseWidths> {
        let [index_heads, key, _] = self.index;
        let heads = self.heads.checked_mul(self.head);
        let group = heads
            .filter(|&heads| self.groups > 0 && heads % self.groups == 0)
            .map(|heads| heads / self.groups);
        let ranks = self.groups.checked_mul(self.o_lora);
        let index = (self.indexes)
            .then(|| index_heads.checked_mul(key).ok_or(()))
            .transpose();
        let (Some(heads), Some(group), Some(ranks), Ok(index)) = (heads, group, ranks, index)
        else {
            return Err(Error::mismatch(SpecError::Widths {
                heads: self.heads,
                head: self.head,
                groups: self.groups,
                rank: self.o_lora,
                index: self.index,
            }));
        };

        // Turned channels come in pairs, in the head and in the index keys its role uses.
        let keyed = self.source || self.indexes;
        let paired = self.rope > 0 && self.rope.is_multiple_of(2);
        let fits = self.rope <= self.head && (!keyed || self.rope <= key);
        if !paired || !fits || self.frequencies.dim != self.rope {
            return Err(Error::mismatch(SpecError::Rotation {
                rope: self.rope,
                dim: self.frequencies.dim,
                head: self.head,
                key,
            }));
        }
        Ok(SparseWidths {
            heads,
            group,
            ranks,
            index,
        })
    }

    /// The names of the matrices its role reads, under its own: not its sinks, which are read as they are stored.
    fn parts(&self) -> Vec<&'static str> {
        let mut parts = vec!["wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_a", "wo_b"];
        if self.source {
            parts.extend(["compressor.wkv", "compressor.norm"]);
            if self.ratio > 1 {
                parts.push("compressor.wgate");
            }
            parts.extend(["indexer.wk", "indexer.k_norm"]);
        }
        if self.indexes {
            parts.extend(["indexer.wq_b", "indexer.weights_proj"]);
        }
        parts
    }
}

/// The widths of a [`SparseSpec`]'s products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseWidths {
    /// Its heads': `heads · head`.
    pub heads: usize,
    /// A group's of them, of the output: `heads · head / groups`.
    pub group: usize,
    /// The groups' products: `groups · o_lora`.
    pub ranks: usize,
    /// The index's heads', `heads · key`, where it has an index.
    pub index: Option<usize>,
}

/// The frequencies of a layer of `c` of compression `ratio`: its compressed layers' `YaRN`, or plain for a window alone.
fn turned(c: &Config, ratio: usize) -> Frequencies {
    let r = c.rotation;
    if ratio > 0 {
        Frequencies {
            dim: c.rope,
            theta: r.compressed,
            scaling: Scaling::Yarn {
                factor: r.factor,
                original: r.original,
                beta_fast: r.beta[0],
                beta_slow: r.beta[1],
            },
        }
    } else {
        Frequencies {
            dim: c.rope,
            theta: r.theta,
            scaling: Scaling::None,
        }
    }
}

impl Describe for Sparse {
    type Description = SparseSpec;
}

/// Its products' and norms', and where its role reads them, its compressor's and index's: not its sinks, read as stored.
impl Named for SparseSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        (self.parts().into_iter())
            .map(|part| joined(under, part))
            .collect()
    }
}

/// Its states are its run's uses: its window, which it writes, then the entries and keys it reads, if any, which it writes at a source.
/// `wo_a` is read as row slices of one matrix, a group's each; its rotation table is that of its kind of layer, shared.
impl<B: SparseOps<Q>, Q: QuantFormat> LoadTokenMixer<B, Q, Sparse> for SparseSpec {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<StateParamsOf<Sparse, B, Q>>> {
        let own = self.params(cx.dtype, cx.hidden)?.states()?;
        let effects: Vec<Effect> = own.iter().map(|&(_, effect)| effect).collect();
        if !effects
            .iter()
            .copied()
            .eq(uses.iter().map(|used| used.effect))
        {
            return Err(Error::request(SpecError::Effects {
                effects,
                uses: uses.to_vec(),
            }));
        }
        let written = own
            .into_iter()
            .filter(|&(_, effect)| effect == Effect::Writes);
        Ok(written.map(|(params, _)| params).collect())
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(SparseParams, SparseWeights<B::Matrix, B>)> {
        // Its widths are checked before its table is made or anything is read.
        let params = self.params(cx.dtype, cx.hidden)?;
        let widths = self.widths()?;
        let frequencies = cx.table(&self.frequencies)?;
        let (l, hidden) = (cx.loader, cx.hidden);
        let name = |part: &str| joined(Some(name), part);
        let norm = |part: &str, len| l.tensor(&name(&format!("{part}.weight")), &[len]);
        let [index_heads, key, _] = self.index;
        let (heads, head, q_lora, rank) = (self.heads, self.head, self.q_lora, self.o_lora);

        // Each group's product of the output is its rows of one matrix.
        let wo_a = (0..self.groups)
            .map(|g| {
                let shape = [widths.ranks, widths.group];
                let rows = g * rank..(g + 1) * rank;
                let matrix = l.rows(&name("wo_a"), shape, slice::from_ref(&rows))?;
                Ok(Product { matrix, bias: None })
            })
            .collect::<Result<_>>()?;
        let source = self
            .source
            .then(|| {
                let wgate = (self.ratio > 1)
                    .then(|| l.matrix(&name("compressor.wgate"), head, hidden))
                    .transpose()?;
                Ok::<_, Error>(SourceWeights {
                    wkv: l.matrix(&name("compressor.wkv"), head, hidden)?,
                    wgate,
                    norm: norm("compressor.norm", head)?,
                    wk: l.matrix(&name("indexer.wk"), key, head)?,
                    k_norm: norm("indexer.k_norm", key)?,
                })
            })
            .transpose()?;
        let index = (widths.index)
            .map(|index| {
                Ok::<_, Error>(IndexWeights {
                    wq_b: l.product(&name("indexer.wq_b"), [index, q_lora], false)?,
                    weights_proj: l.matrix(&name("indexer.weights_proj"), index_heads, hidden)?,
                })
            })
            .transpose()?;

        let weights = SparseWeights {
            wq_a: l.product(&name("wq_a"), [q_lora, hidden], false)?,
            q_norm: norm("q_norm", q_lora)?,
            wq_b: l.product(&name("wq_b"), [widths.heads, q_lora], false)?,
            sink: l.tensor(&name("attn_sink"), &[heads])?,
            frequencies,
            window: WindowWeights {
                wkv: l.product(&name("wkv"), [head, hidden], false)?,
                norm: norm("kv_norm", head)?,
            },
            source,
            index,
            output: OutputWeights {
                wo_a: Groups::new(wo_a),
                wo_b: l.product(&name("wo_b"), [hidden, widths.ranks], false)?,
            },
        };
        Ok((params, weights))
    }
}

/// Its sizes, role, profile and frequencies.
impl Compared for Sparse {
    const PIECE: &'static str = "deepseek4_sparse";

    fn compared(desc: &SparseSpec) -> Value {
        json!({
            "heads": desc.heads,
            "head": desc.head,
            "rope": desc.rope,
            "q_lora": desc.q_lora,
            "o_lora": desc.o_lora,
            "groups": desc.groups,
            "window": desc.window,
            "ratio": desc.ratio,
            "eps": exact(desc.eps),
            "index": desc.index,
            "source": desc.source,
            "indexes": desc.indexes,
            "candidates": named(&desc.candidates),
            "passes_picks": desc.passes_picks,
            "profile": named(&desc.profile),
            "frequencies": frequencies(&desc.frequencies),
        })
    }
}

/// The planes of an n-gram table, as the authors' checkpoints name them under it: its values, then their scales.
const PLANES: [&str; 2] = ["weight", "scale"];

/// [`NGrams`]' description: its hash, its tables' rows and width, the streams, its gate's epsilon, and the token map its ids are
/// mapped by. Its table is `embed`, two planes ([`PLANES`]) each opened alone and joined ([`ScaledRows`]); its keys' and value's
/// product `wkv`; its gate the product of `q_weight` and `k_weight`, taken when it is loaded.
#[derive(Clone, PartialEq)]
pub struct NGramsSpec {
    /// The hash of the compressed ids.
    pub hash: NGramHash,
    /// Rows of its tables, all its heads'.
    pub rows: usize,
    /// Width of a row of them.
    pub width: usize,
    /// Streams of a row.
    pub streams: usize,
    /// Added to the mean squares of the gate.
    pub eps: f32,
    /// The compressed id of each token id: one map on the host, which a load uploads once ([`LoadCx::ids`]).
    pub map: Arc<[u32]>,
}

impl NGramsSpec {
    /// The n-gram part before layer `layer` of a model of `c`, if it has one: its ids those of token map `map`, of `count` compressed
    /// ids. Fails unless that count is the settings' and their pad is a token of the map.
    pub fn of(c: &Config, (map, count): (&Arc<[u32]>, u32), layer: usize) -> Result<Option<Self>> {
        let Some(n) = &c.ngrams else {
            return Ok(None);
        };
        let Some(at) = n.layers.iter().position(|&l| l == layer) else {
            return Ok(None);
        };
        if n.compressed != count {
            return Err(Error::mismatch(SpecError::Map {
                count,
                compressed: n.compressed,
            }));
        }

        // A history before the sequence is the pad's compressed id.
        let fill = (map.get(n.pad as usize).copied()).ok_or_else(|| {
            Error::request(SpecError::Pad {
                pad: n.pad,
                count: map.len(),
            })
        })?;
        let settings = HashSettings {
            n: n.longest,
            heads: n.heads,
            base: n.base,
            vocabulary: u64::from(n.compressed),
        };
        let layer = u16::try_from(layer).map_err(|_| Error::request(SpecError::Layer { layer }))?;
        Ok(Some(Self {
            hash: hash(&settings, (layer, at), fill)?,
            rows: n.rows.get(at).copied().unwrap_or(0),
            width: n.width,
            streams: c.streams.0,
            eps: c.eps,
            map: Arc::clone(map),
        }))
    }

    /// Its part's settings, of rows of `dtype` in streams `hidden` wide.
    pub fn params(&self, dtype: DType, hidden: usize) -> NGramsParams {
        NGramsParams {
            hash: self.hash.clone(),
            dtype,
            streams: self.streams,
            hidden,
            width: self.width,
            eps: self.eps,
        }
    }

    /// Its tables, named under `name`: each plane opened alone by `open` and joined, refused if either would be read into memory; of
    /// its rows.
    fn tables<H: TableRows>(
        &self,
        name: &str,
        open: &impl OpenTables<Rows = H>,
    ) -> Result<ScaledRows<H, H>> {
        let plane = |part: &str| {
            let plane = joined(Some(name), &format!("embed.{part}"));
            open.open(slice::from_ref(&plane))?
                .ok_or_else(|| Error::request(SpecError::Plane { plane }))
        };
        let [values, scales] = PLANES;
        let rows = ScaledRows::new(plane(values)?, plane(scales)?)?;
        if rows.rows() != self.rows as u64 {
            return Err(Error::mismatch(SpecError::Rows {
                rows: rows.rows(),
                expected: self.rows,
            }));
        }
        Ok(rows)
    }
}

/// Its map by its length.
impl fmt::Debug for NGramsSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NGramsSpec")
            .field("hash", &self.hash)
            .field("rows", &self.rows)
            .field("width", &self.width)
            .field("streams", &self.streams)
            .field("eps", &self.eps)
            .field("map", &format_args!("{} ids", self.map.len()))
            .finish()
    }
}

impl<R: 'static> Describe for NGrams<R> {
    type Description = NGramsSpec;
}

/// Its tables are rows that the host gathers, of two planes each, as the opener opens them.
impl<R: 'static> TokensChoice for NGrams<R> {
    const TABLES: bool = true;
    type Part<H: TableRows> = NGrams<ScaledRows<H, H>>;
}

/// Its product's: its gate's vectors are read as they are stored, and its table apart.
impl Named for NGramsSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        vec![joined(under, "wkv")]
    }

    fn tables(&self, under: Option<&str>) -> Vec<String> {
        vec![joined(under, "embed")]
    }
}

/// Its state is the hashed history, of the model's kind. Its gate is `f32 [streams, hidden]`, and `wkv` `[(streams + 1) · hidden, ids ·
/// width]`. A hash that reads past its tables' rows is refused before anything is read.
impl<B, Q, S, H> LoadTokens<B, Q, S, NGrams<ScaledRows<H, H>>, H> for NGramsSpec
where
    B: NGramIds + Embedding<Q> + BiasedLinear<Q> + KeyedGate,
    Q: QuantFormat,
    S: Holds<B, Recurrent>,
    H: TableRows,
{
    fn state<T: TensorSource>(&self, cx: &LoadCx<'_, B, Q, T>) -> Result<S::Params> {
        Ok(S::of(self.params(cx.dtype, cx.hidden).state()))
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
        open: &impl OpenTables<Rows = H>,
    ) -> Result<(NGramsParams, NGramsWeights<B::Matrix, B, ScaledRows<H, H>>)> {
        let params = self.params(cx.dtype, cx.hidden);
        self.hash.check_rows(self.rows as u64)?;
        let keyed =
            (self.streams.checked_add(1)).and_then(|streams| streams.checked_mul(cx.hidden));
        let ids = self.hash.ids().checked_mul(self.width);
        let (Some(keyed), Some(ids)) = (keyed, ids) else {
            return Err(Error::mismatch(SpecError::Table {
                streams: self.streams,
                width: self.width,
                ids: self.hash.ids(),
                hidden: cx.hidden,
            }));
        };
        let tables = self.tables(name, open)?;

        // The gate is the product of two vectors, taken in the first.
        let (l, gate_shape) = (cx.loader, [self.streams, cx.hidden]);
        let [wkv, q, k] = ["wkv", "q_weight", "k_weight"].map(|part| joined(Some(name), part));
        let mut gate = l.values(&q, &gate_shape)?;
        for (q, k) in gate.iter_mut().zip(l.values(&k, &gate_shape)?) {
            *q *= k;
        }
        let weights = NGramsWeights {
            tables: Tables::FromHost(tables),
            map: cx.ids(&self.map)?,
            wkv: l.product(&wkv, [keyed, ids], false)?,
            gate: l.f32s(&gate)?,
        };
        Ok((params, weights))
    }
}

/// Its hash, its tables' sizes, the streams and epsilon, and its token map by its length: not where its tables' rows are.
impl<R: 'static> Compared for NGrams<R> {
    const PIECE: &'static str = "deepseek4_ngrams";

    fn compared(desc: &NGramsSpec) -> Value {
        json!({
            "hash": ngram_hash(&desc.hash),
            "rows": desc.rows,
            "width": desc.width,
            "streams": desc.streams,
            "eps": exact(desc.eps),
            "map": desc.map.len(),
        })
    }
}
