//! Which entries each row reads: scores of index keys by weighted heads, the best of them, and, at the candidate source, the blocks
//! of entries that later indices pick inside.

use rheon_core::{
    Backend, CacheRows, DType, Error, Profile, QuantFormat, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    attn::{
        BlockOrder, Channels, DotOrder, HeadSum, IndexScores, MaskBlocks, Pairs, PickBest,
        PickParams, Rotate, RotateParams, ScoreParams, ScoredRows, Span, reciprocal_root,
    },
    base::{
        BiasedLinear, CopyRows, Product, RoundBlocks, RowBlockMax,
        load::{f32s, u32s},
    },
};
use rheon_states::Place;

use crate::attention::write::fp4_keys;

/// Sparse index keys, scores and visibility.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// The index ratio cannot be zero.
    #[error("an index of groups of no rows")]
    Empty,
    /// Each sequence needs its own keys.
    #[error("keys of {keys} sequences for {places}")]
    Sequences {
        /// Number of key heads.
        keys: usize,
        /// Number of scored positions.
        places: usize,
    },
    /// Key count differs from visible entries.
    #[error("{held} keys for rows that see {seen}")]
    Visibility {
        /// Stored key count.
        held: usize,
        /// Number of visible keys.
        seen: usize,
    },
    /// Empty blocks or groups.
    #[error("candidates of {params:?}, groups of {ratio}")]
    Candidates {
        /// Operation settings.
        params: CandidateParams,
        /// Rows per compressed group.
        ratio: usize,
    },
    /// A row can see more entries than were scored.
    #[error("rows that see more than {places} scored entries")]
    Scores {
        /// Number of scored positions.
        places: usize,
    },
}

/// The sizes of an index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Heads of a query.
    pub heads: usize,
    /// Width of a head and of a key.
    pub dim: usize,
    /// A head's last channels, which turn.
    pub rope: usize,
    /// Rows of each group of the source's entries.
    pub ratio: usize,
    /// Entries a row picks at most.
    pub topk: usize,
    /// How scores round.
    pub profile: Profile,
}

/// The candidate blocks a source keeps of each row: its best `keep` blocks of `block` entries by their best score, the block of its
/// newest visible entry first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateParams {
    /// Entries of a block.
    pub block: usize,
    /// Blocks a row keeps.
    pub keep: usize,
}

/// What makes an index's queries and head weights.
pub struct IndexWeights<M, B: Backend> {
    /// `[heads · dim, q_lora]`, of the low-rank query.
    pub wq_b: Product<M, B>,
    /// `[heads, hidden]`, `bf16`.
    pub weights_proj: M,
}

/// The backend's operations that an index takes.
pub trait IndexOps<Q: QuantFormat>:
    BiasedLinear<Q>
    + Rotate
    + RoundBlocks
    + IndexScores
    + PickBest
    + RowBlockMax
    + CopyRows
    + MaskBlocks
{
}

impl<B, Q: QuantFormat> IndexOps<Q> for B where
    B: BiasedLinear<Q>
        + Rotate
        + RoundBlocks
        + IndexScores
        + PickBest
        + RowBlockMax
        + CopyRows
        + MaskBlocks
{
}

/// Each sequence's rows, at their places.
fn spans(places: &[Place]) -> Vec<Span> {
    (places.iter())
        .map(|at| Span {
            start: at.start,
            rows: at.rows,
        })
        .collect()
}

/// Entries that each row of the sequences at `places` sees: those of the groups complete through its place.
fn visible(places: &[Place], ratio: usize) -> Vec<usize> {
    (places.iter())
        .flat_map(|at| at.start..at.start + at.rows)
        .map(|place| (place + 1) / ratio)
        .collect()
}

/// `counts` as a buffer of `u32`, each at most `u32::MAX`.
fn counts<B: Backend>(b: &B, counts: impl Iterator<Item = usize>) -> Result<B::Buffer> {
    let counts: Vec<u32> = counts
        .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
        .collect();
    u32s(b, &counts)
}

/// Refuses keys other than one list a sequence of the step, each of the entries its last row sees, before anything is encoded.
fn check_keys<B: Backend>(
    params: &IndexParams,
    keys: &[Vec<CacheRows<'_, B>>],
    places: &[Place],
) -> Result<()> {
    if params.ratio == 0 {
        return Err(Error::mismatch(IndexError::Empty));
    }
    if keys.len() != places.len() {
        return Err(Error::mismatch(IndexError::Sequences {
            keys: keys.len(),
            places: places.len(),
        }));
    }
    for (keys, at) in keys.iter().zip(places) {
        let (held, seen) = (
            keys.iter().map(|k| k.rows).sum::<usize>(),
            (at.start + at.rows) / params.ratio,
        );
        if held != seen {
            return Err(Error::mismatch(IndexError::Visibility { held, seen }));
        }
    }
    Ok(())
}

/// An index's scores and picks of a step.
pub struct Picked<B: Backend> {
    /// `[rows, places]` `f32`: each row's score of each entry of its sequence.
    pub scores: B::Buffer,
    /// Entries scored of a row.
    pub places: usize,
    /// `[rows]` `u32`: entries each row sees.
    pub counts: B::Buffer,
    /// `[rows, topk]` `u32`: each row's best entries among those it sees, ascending, then unpicked.
    pub picks: B::Buffer,
}

/// The picks of each row of the step's sequences at `places`, from its rows `x` and low-rank queries `qr`, of the index keys `keys` of each
/// sequence, oldest first: queries `wq_b · qr`, turned at each row's place and rounded to FP4; head weights `weights_proj · x`; the
/// scores [`IndexScores`] gives; then the best `topk` of the entries each row sees, of those `candidates` allows, if given (`[rows,
/// places]` `u8`, as [`candidates`] gives).
#[expect(clippy::too_many_arguments, reason = "an index's inputs")]
pub fn picks<B: IndexOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &IndexParams,
    (weights, frequencies): (&IndexWeights<B::Matrix, B>, &B::Buffer),
    (x, qr): (&B::Buffer, &B::Buffer),
    keys: Vec<Vec<CacheRows<'_, B>>>,
    places: &[Place],
    candidates: Option<&B::Buffer>,
) -> Result<Picked<B>> {
    check_keys(params, &keys, places)?;
    let (t, stored) = (params.dtype, WeightArithmetic::Stored);
    let rows: usize = places.iter().map(|at| at.rows).sum();
    let width = params.heads * params.dim;
    let desc = TensorDesc::new(t, [rows, width]);
    let mut projected = b.alloc_unset(&desc)?;
    weights
        .wq_b
        .encode::<Q>(b, batch, t, stored, qr, &mut projected)?;
    let turn = RotateParams {
        dtype: t,
        heads: params.heads,
        dim: params.dim,
        rotated: params.rope,
        stride: 1,
        channels: Channels::Last,
        pairs: Pairs::Adjacent,
    };
    let mut turned = b.alloc_unset(&desc)?;
    b.rotate(
        batch,
        &turn,
        frequencies,
        &spans(places),
        &projected,
        &mut turned,
    )?;
    let mut queries = b.alloc_unset(&desc)?;
    b.round_blocks(batch, t, &fp4_keys()?, &turned, &mut queries)?;
    let mut head_weights = b.alloc_unset(&TensorDesc::new(t, [rows, params.heads]))?;
    b.matmul(
        batch,
        t,
        stored,
        &weights.weights_proj,
        x,
        &mut head_weights,
    )?;
    let ends = places.iter().map(|at| (at.start + at.rows) / params.ratio);
    let width = ends.max().unwrap_or(0).max(1);
    let score = ScoreParams {
        dtype: t,
        heads: params.heads,
        dim: params.dim,
        scale: reciprocal_root(&[params.dim, params.heads]),
        inner: None,
        head_sum: HeadSum::InOrder,
        dots: DotOrder::Blocked,
        profile: params.profile,
        places: width,
    };
    let sequences: Vec<_> = (places.iter().zip(keys))
        .map(|(at, keys)| ScoredRows {
            rows: at.rows,
            keys,
        })
        .collect();
    let [queries, head_weights] = [&queries, &head_weights].map(|buffer| CacheRows {
        buffer,
        start: 0,
        rows,
    });
    // Each row scores all its sequence's keys.
    let all = vec![usize::MAX; rows];
    let mut scores = b.alloc_unset(&TensorDesc::new(DType::F32, [rows, width]))?;
    b.index_scores(
        batch,
        &score,
        &queries,
        &head_weights,
        &sequences,
        &all,
        &mut scores,
    )?;
    let counts = counts(b, visible(places, params.ratio).into_iter())?;
    let pick = PickParams {
        places: width,
        keep: params.topk,
        order: BlockOrder::ByPlace,
    };
    let mut picks = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, params.topk]))?;
    b.pick_best(batch, &pick, &scores, &counts, candidates, &mut picks)?;
    Ok(Picked {
        scores,
        places: width,
        counts,
        picks,
    })
}

/// The candidates of each row of the step's sequences at `places`, of `picked`'s scores, as a mask `[rows, places]` `u8` of the entries of
/// the blocks it keeps: the best of each block, that of the block of its newest visible entry made +∞, then the best `keep` blocks of those
/// holding an entry it sees. A block whose best is -∞, which finite scores never make, is kept as any other.
pub fn candidates<B: IndexOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    (params, ratio): (&CandidateParams, usize),
    picked: &Picked<B>,
    places: &[Place],
) -> Result<B::Buffer> {
    if params.block == 0 || ratio == 0 {
        return Err(Error::mismatch(IndexError::Candidates {
            params: *params,
            ratio,
        }));
    }
    let seen = visible(places, ratio);
    if seen.iter().any(|&seen| seen > picked.places) {
        return Err(Error::mismatch(IndexError::Scores {
            places: picked.places,
        }));
    }
    let rows = seen.len();
    let blocks = picked.places.div_ceil(params.block);
    let desc = TensorDesc::new(DType::F32, [rows, blocks]);
    let mut best = b.alloc_unset(&desc)?;
    b.row_block_max(
        batch,
        picked.places,
        params.block,
        &picked.scores,
        &mut best,
    )?;
    // Each row's maxima with that of its newest visible block +∞, gathered a value at a time: those before it, +∞, those after.
    let infinity = f32s(b, &[f32::INFINITY])?;
    let value = |buffer, start, rows| CacheRows {
        buffer,
        start,
        rows,
    };
    let gathered: Vec<_> = (seen.iter().enumerate())
        .flat_map(|(row, &seen)| {
            let first = row * blocks;
            match seen.checked_sub(1).map(|last| last / params.block) {
                Some(newest) => vec![
                    value(&best, first, newest),
                    value(&infinity, 0, 1),
                    value(&best, first + newest + 1, blocks - newest - 1),
                ],
                None => vec![value(&best, first, blocks)],
            }
        })
        .collect();
    let mut pinned = b.alloc_unset(&desc)?;
    b.copy_rows(batch, DType::F32.size_bytes(), &gathered, &mut pinned)?;
    let holding = counts(b, seen.iter().map(|&seen| seen.div_ceil(params.block)))?;
    let pick = PickParams {
        places: blocks,
        keep: params.keep,
        order: BlockOrder::ByPlace,
    };
    let mut kept = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, params.keep]))?;
    b.pick_best(batch, &pick, &pinned, &holding, None, &mut kept)?;
    let mask = PickParams {
        places: picked.places,
        keep: params.keep,
        order: BlockOrder::ByPlace,
    };
    let mut out = b.alloc_unset(&TensorDesc::new(DType::U8, [rows, picked.places]))?;
    b.mask_blocks(batch, &mask, params.block, &kept, &mut out)?;
    Ok(out)
}
