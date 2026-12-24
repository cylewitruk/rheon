//! GLM-5's attention described: each kind's sizes and settings, apart from any backend or format, its weights chosen in the
//! description; and how a description loads its layer, its tensors named as the authors' checkpoints name them.

use rheon_core::{
    DType, DenseMatrix, Error, HostMatrix as _, QuantFormat, Result, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    ExactPiece,
    spec::{
        Compared, Describe, LoadCx, LoadTokenMixer, Named, Value, exact, joined, named,
        pooled_index,
    },
};
use rheon_layers::{
    attn::{IndexWeights, LatentArithmetic, LatentParams, LatentWeights, PooledIndex},
    base::{
        ExactGroupedLinear, ExactLinear, Linear,
        load::{Loader, check_matrix},
    },
    ssm::{self, DeltaArithmetic, DeltaAttention, DeltaParams, DeltaWeights, ExactDeltaAttention},
};
use rheon_mixers::{Or, one_use};
use rheon_states::{PooledParams, RecurrentParams, RowsParams};
use serde_json::json;

use super::{
    Delta, DeltaLayer, Latent, LatentLayer, LatentParts, TokenMixerError, delta_sizes, latent_sizes,
};
use crate::{AttentionKind, Choices, Config};

/// [`Delta`]'s products, as checkpoints name them.
const DELTA_PRODUCTS: [&str; 9] = [
    "q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj",
    "o_proj",
];

/// [`Latent`]'s products and norms, as checkpoints name them: not its index's gate, offsets or key norm's bias, read as stored.
const LATENT_MATRICES: [&str; 11] = [
    "q_a_proj",
    "q_a_layernorm",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_a_layernorm",
    "kv_b_proj",
    "o_proj",
    "indexer.wq_b",
    "indexer.wk",
    "indexer.k_norm",
    "indexer.weights_proj",
];

/// GLM-5's delta attention, apart from any backend or format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaSpec {
    /// Heads.
    pub heads: usize,
    /// Width of a head.
    pub dim: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Lower bound of the decay's exponent, negative.
    pub bound: f32,
    /// Epsilon of the output norm.
    pub norm_eps: f32,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: DeltaArithmetic,
}

impl DeltaSpec {
    /// That of a model of `config`, its weights as its profile chooses them ([`Choices`]).
    pub fn of(config: &Config) -> Self {
        let d = &config.delta;
        Self {
            heads: d.heads,
            dim: d.dim,
            taps: d.taps,
            bound: d.bound,
            norm_eps: d.norm_eps,
            arithmetic: Choices::new(config).delta(),
        }
    }

    /// Fails unless its sizes are from 1 to 2²⁰, and its convolution's and recurrence's bytes fit.
    pub fn check(&self) -> Result<()> {
        delta_sizes(self.heads, self.dim, self.taps)
    }

    /// The layer's settings, of rows of `dtype`, `hidden` wide.
    pub const fn layer(&self, dtype: DType, hidden: usize) -> DeltaLayer {
        DeltaLayer {
            params: DeltaParams {
                dtype,
                hidden,
                heads: self.heads,
                dim: self.dim,
                taps: self.taps,
                bound: self.bound,
                norm_eps: self.norm_eps,
            },
            arithmetic: self.arithmetic,
        }
    }
}

/// GLM-5's latent attention with its index, apart from any backend or format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSpec {
    /// Heads.
    pub heads: usize,
    /// Width of a head's query.
    pub query: usize,
    /// Width of a head's value.
    pub value: usize,
    /// Width of a latent.
    pub latent: usize,
    /// Epsilon of the RMS norms.
    pub norm_eps: f32,
    /// What chooses the keys a row reads.
    pub index: PooledIndex,
    /// Width that the query goes down to, if known: the weights have to agree.
    pub query_rank: Option<usize>,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: LatentArithmetic,
}

impl LatentSpec {
    /// That of a model of `config`, its weights as its profile chooses them ([`Choices`]). Fails without an index.
    pub fn of(config: &Config) -> Result<Self> {
        let l = &config.latent;
        let index = l
            .index
            .ok_or_else(|| Error::request(TokenMixerError::Index))?;
        Ok(Self {
            heads: l.heads,
            query: l.query,
            value: l.value,
            latent: l.latent,
            norm_eps: l.norm_eps,
            index,
            query_rank: config.query_rank,
            arithmetic: Choices::new(config).latent(),
        })
    }

    /// Fails unless, on rows `hidden` wide, its sizes are from 1 to 2²⁰, its index ranks whole blocks, and its products' and pooled
    /// keys' bytes fit; and, as unsupported, unless its index reads each row's unfinished block.
    pub fn check(&self, hidden: usize) -> Result<()> {
        let sizes = [self.heads, self.query, self.value, self.latent];
        latent_sizes(hidden, sizes, &self.index)?;
        if !self.index.tail {
            return Err(Error::capability(TokenMixerError::Tail));
        }
        Ok(())
    }

    /// The layer's settings, of rows of `dtype`, `hidden` wide.
    pub const fn layer(&self, dtype: DType, hidden: usize) -> LatentLayer {
        LatentLayer {
            params: LatentParams {
                dtype,
                hidden,
                heads: self.heads,
                query: self.query,
                value: self.value,
                latent: self.latent,
                norm_eps: self.norm_eps,
                index: Some(self.index),
            },
            arithmetic: self.arithmetic,
        }
    }
}

/// The attention of `layer` of a model of `config`, the model's own or one that guesses, described as its kind says.
///
/// # Panics
///
/// If there is no such layer.
pub fn attention(config: &Config, layer: usize) -> Result<Or<DeltaSpec, LatentSpec>> {
    Ok(match config.kinds(layer).0 {
        AttentionKind::Delta => Or::First(DeltaSpec::of(config)),
        AttentionKind::Latent => Or::Second(LatentSpec::of(config)?),
    })
}

impl Describe for Delta {
    type Description = DeltaSpec;
}

/// One kernel, whose sequences don't depend on each other nor on how their rows are cut.
impl<B: ExactDeltaAttention<Q>, Q: QuantFormat> ExactPiece<B, Q> for Delta {}

impl Describe for Latent {
    type Description = LatentSpec;
}

/// Its products give each row alone, grouped or not; its other parts read a row's own latents and picks, in a fixed order. A replay's
/// rounding by a step's rows is arithmetic chosen by the step, outside the claim.
impl<B: ExactLinear<Q> + ExactGroupedLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for Latent {}

/// Its products, its convolutions and its output norm: not its decays or their biases, read as stored.
impl Named for DeltaSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let convolutions = ["q_conv1d", "k_conv1d", "v_conv1d"];
        (DELTA_PRODUCTS.into_iter())
            .chain(convolutions)
            .chain(["o_norm"])
            .map(|part| joined(under, part))
            .collect()
    }
}

/// Its products and norms, its index's among them.
impl Named for LatentSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        (LATENT_MATRICES.iter())
            .map(|part| joined(under, part))
            .collect()
    }
}

/// Fails unless a layer's run uses one state, which it writes.
fn writes_one(uses: &[StateUse]) -> Result<()> {
    let effect = one_use(uses)?.effect;
    if effect != Effect::Writes {
        return Err(Error::request(TokenMixerError::Written { effect }));
    }
    Ok(())
}

/// Its own, which it writes. Its ranks are read off its low-rank products' matrices, each apart; its decays are exponentiated, and
/// its convolutions turned to be read tap by tap, on the host.
impl<B: DeltaAttention<Q>, Q: QuantFormat> LoadTokenMixer<B, Q, Delta> for DeltaSpec {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<RecurrentParams>> {
        self.check()?;
        writes_one(uses)?;
        Ok(vec![self.layer(cx.dtype, cx.hidden).state()?])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(DeltaLayer, DeltaWeights<B::Matrix, B>)> {
        self.check()?;
        let layer = self.layer(cx.dtype, cx.hidden);
        let (l, hidden) = (&cx.loader, cx.hidden);
        let name = |part: &str| joined(Some(name), part);
        let m = |part: &str, rows, cols| l.matrix(&name(part), rows, cols);
        let (heads, dim, taps, width) = (self.heads, self.dim, self.taps, layer.params.width());

        // The convolutions of `q`, `k` and `v`, stored channel by channel, become rows of one tap each.
        let mut channels = Vec::new();
        for part in ["q", "k", "v"] {
            let conv = name(&format!("{part}_conv1d.weight"));
            channels.extend(l.values(&conv, &[width, taps])?);
        }
        let conv = ssm::tap_major(&channels, taps);
        let decay = l.values(&name("A_log"), &[heads])?;
        let decay: Vec<f32> = decay.iter().map(|a| a.exp()).collect();
        // Head by head, flat or not.
        let bias = name("dt_bias");
        let bias = (l.values(&bias, &[width])).or_else(|_| l.values(&bias, &[heads, dim]))?;
        let rank = |part: &str| l.rank(&name(part), hidden);
        let (f, g) = (rank("f_a_proj")?, rank("g_a_proj")?);

        let weights = DeltaWeights {
            q: m("q_proj", width, hidden)?,
            k: m("k_proj", width, hidden)?,
            v: m("v_proj", width, hidden)?,
            f_a: m("f_a_proj", f, hidden)?,
            f_b: m("f_b_proj", width, f)?,
            g_a: m("g_a_proj", g, hidden)?,
            g_b: m("g_b_proj", width, g)?,
            b: m("b_proj", heads, hidden)?,
            o: m("o_proj", hidden, width)?,
            conv: l.f32s(&conv)?,
            decay: l.f32s(&decay)?,
            bias: l.f32s(&bias)?,
            norm: l.tensor(&name("o_norm.weight"), &[dim])?,
        };
        Ok((layer, weights))
    }
}

/// Its own, which it writes. Its query's rank is read off its matrix, and checked against the description's if it has one; each
/// head's key and value maps are rows of one matrix; its index's gate is read as stored, never quantized.
impl<B: LatentParts<Q>, Q: QuantFormat> LoadTokenMixer<B, Q, Latent> for LatentSpec {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<(RowsParams, PooledParams)>> {
        self.check(cx.hidden)?;
        writes_one(uses)?;
        Ok(vec![self.layer(cx.dtype, cx.hidden).state()?])
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(LatentLayer, LatentWeights<B::Matrix, B>)> {
        self.check(cx.hidden)?;
        let layer = self.layer(cx.dtype, cx.hidden);
        let (l, hidden) = (&cx.loader, cx.hidden);
        let name = |part: &str| joined(Some(name), part);
        let m = |part: &str, rows, cols| l.matrix(&name(part), rows, cols);
        let t = |part: &str, shape: &[usize]| l.tensor(&name(part), shape);
        let (heads, query, value, latent, index) =
            (self.heads, self.query, self.value, self.latent, self.index);

        // Each head's rows are its key matrix, then its value matrix: views of one matrix, read once.
        let kv_name = name("kv_b_proj");
        let kv = l.format.matrix(l.source, &kv_name, Some(latent))?;
        let per = query + value;
        check_matrix(&kv_name, kv.shape(), [heads * per, latent])?;
        let (mut keys, mut values) = (Vec::with_capacity(heads), Vec::with_capacity(heads));
        for head in 0..heads {
            let at = head * per;
            keys.push(l.backend.matrix(&kv.rows(at..at + query)?)?);
            values.push(l.backend.matrix(&kv.rows(at + query..at + per)?)?);
        }
        let gate = unquantized(
            l,
            &name("indexer.index_kpool_compress_gate"),
            [index.dim, hidden],
        )?;

        let q_a = name("q_a_proj");
        let rank = l.rank(&q_a, hidden)?;
        if let Some(want) = self.query_rank.filter(|want| *want != rank) {
            return Err(Error::mismatch(TokenMixerError::Rank {
                name: q_a,
                rank,
                want,
            }));
        }

        let weights = LatentWeights {
            q_a: m("q_a_proj", rank, hidden)?,
            q_norm: t("q_a_layernorm.weight", &[rank])?,
            q_b: m("q_b_proj", heads * query, rank)?,
            kv_a: m("kv_a_proj_with_mqa", latent, hidden)?,
            kv_norm: t("kv_a_layernorm.weight", &[latent])?,
            keys,
            values,
            o: m("o_proj", hidden, heads * value)?,
            index: Some(IndexWeights {
                query: m("indexer.wq_b", index.heads * index.dim, rank)?,
                key: m("indexer.wk", index.dim, hidden)?,
                key_norm: t("indexer.k_norm.weight", &[index.dim])?,
                key_bias: t("indexer.k_norm.bias", &[index.dim])?,
                weight: m("indexer.weights_proj", index.heads, hidden)?,
                gate,
                offsets: t(
                    "indexer.index_kpool_compress_ape",
                    &[index.block, index.dim],
                )?,
            }),
        };
        Ok((layer, weights))
    }
}

/// The matrix `name` of `shape`, read as it is stored, whatever `l`'s format.
fn unquantized<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    l: &Loader<'_, B, Q, T>,
    name: &str,
    shape: [usize; 2],
) -> Result<B::Matrix> {
    let matrix = DenseMatrix::new(l.source.require(name)?)?;
    check_matrix(name, matrix.shape(), shape)?;
    l.backend.matrix(&Q::unquantized(matrix))
}

/// Its sizes, its decay's bound and output norm's epsilon, and its arithmetic.
impl Compared for Delta {
    const PIECE: &'static str = "glm5_delta";

    fn compared(desc: &DeltaSpec) -> Value {
        json!({
            "heads": desc.heads,
            "dim": desc.dim,
            "taps": desc.taps,
            "bound": exact(desc.bound),
            "norm_eps": exact(desc.norm_eps),
            "arithmetic": named(&desc.arithmetic),
        })
    }
}

/// Its sizes, its norms' epsilon, its index, its query's rank if known, and its arithmetic.
impl Compared for Latent {
    const PIECE: &'static str = "glm5_latent";

    fn compared(desc: &LatentSpec) -> Value {
        json!({
            "heads": desc.heads,
            "query": desc.query,
            "value": desc.value,
            "latent": desc.latent,
            "norm_eps": exact(desc.norm_eps),
            "index": pooled_index(&desc.index),
            "query_rank": desc.query_rank,
            "arithmetic": named(&desc.arithmetic),
        })
    }
}
