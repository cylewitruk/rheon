//! An index's steps: the mean keys of blocks, scores of keys, and the places of the blocks each row reads.

use std::slice;

use rheon_core::{DType, Profile, Result};
use rheon_layers::attn::{
    CacheRows, ExpandBlocks, IndexScores, PoolKeys, PooledIndex, RectifiedParams, RectifiedScores,
    ScoreParams, ScoredRows, Span, UNPICKED, check_expand_blocks, check_index_scores,
    check_pool_keys, check_rectified_scores,
};

use crate::{
    Backend, Batch, Buffer, Command,
    attn::{self, Segment},
    element::Element,
    math::{dot, maximum},
};

pub enum Op {
    Pool {
        t: Element,
        index: PooledIndex,
        sequences: Vec<(Vec<Segment>, usize)>,
        out: Buffer,
    },
    Rectified {
        t: Element,
        params: RectifiedParams,
        queries: Vec<Segment>,
        /// Each sequence's rows and keys.
        sequences: Vec<(usize, Vec<Segment>)>,
        counts: Vec<usize>,
        out: Buffer,
    },
    Expand {
        index: PooledIndex,
        spans: Vec<Span>,
        ids: Option<Buffer>,
        out: Buffer,
    },
    Scores {
        t: Element,
        params: ScoreParams,
        queries: Buffer,
        weights: Buffer,
        /// Each sequence's rows and keys.
        sequences: Vec<(usize, Vec<Segment>)>,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Pool {
                t,
                index,
                sequences,
                out,
            } => {
                let mut means = Vec::new();
                #[expect(clippy::cast_precision_loss, reason = "a block is small")]
                let size = index.block as f32;
                for (rows, blocks) in sequences {
                    if blocks == 0 {
                        continue;
                    }
                    let keys = attn::read_first(t, &rows, index.dim, blocks * index.block);
                    for block in keys.chunks_exact(index.block * index.dim) {
                        let mut sum = block[..index.dim].to_vec();
                        for row in block.chunks_exact(index.dim).skip(1) {
                            sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
                        }
                        means.extend(sum.into_iter().map(|s| s / size));
                    }
                }
                t.write(&out, &means)
            }
            Self::Scores {
                t,
                params,
                queries,
                weights,
                sequences,
                out,
            } => {
                let (queries, weights) = (t.read(&queries), t.read(&weights));
                let mut rows = (queries.chunks_exact(params.heads * params.dim))
                    .zip(weights.chunks_exact(params.heads));
                let mut scored = Vec::new();
                for (count, keys) in sequences {
                    let keys = attn::read_first(t, &keys, params.dim, usize::MAX);
                    for row in rows.by_ref().take(count) {
                        scored.extend(scores(t, &params, row, &keys));
                    }
                }
                Element::new(DType::F32)?.write(&out, &scored)
            }
            Self::Rectified {
                t,
                params,
                queries,
                sequences,
                counts,
                out,
            } => {
                let width = params.heads * params.dim;
                let queries = attn::read(t, &queries, width);
                let mut rows = queries.chunks_exact(width).zip(&counts);
                let mut scored = Vec::new();
                let mut first = 0;
                for (count, keys) in sequences {
                    // As many keys as its rows score.
                    let most = counts[first..first + count].iter().max().copied();
                    first += count;
                    let keys = attn::read_first(t, &keys, params.dim, most.unwrap_or(0));
                    for (row, &count) in rows.by_ref().take(count) {
                        let at = scored.len();
                        let keys = keys.chunks_exact(params.dim).take(count);
                        scored.extend(keys.map(|k| rectified(&params, row, k)));
                        scored.resize(at + params.places, f32::NEG_INFINITY);
                    }
                }
                Element::new(DType::F32)?.write(&out, &scored)
            }
            Self::Expand {
                index,
                spans,
                ids,
                out,
            } => out.overwrite(&expanded(&index, &spans, ids.map(|ids| ids.to_bytes()))),
        }
    }
}

/// The places of the blocks each row of `spans` reads, as [`ExpandBlocks`] says, in bytes; `ids`' too.
fn expanded(index: &PooledIndex, spans: &[Span], ids: Option<Vec<u8>>) -> Vec<u8> {
    let keep = index.topk / index.block;
    let ids: Option<Vec<u32>> = ids.map(|ids| {
        ids.as_chunks()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect()
    });
    let mut words = Vec::new();
    let mut ranked = 0;
    for place in spans.iter().flat_map(|s| s.start..s.start + s.rows) {
        let at = words.len();
        let seen = (place + 1) / index.block;
        let blocks: Vec<usize> = match &ids {
            Some(ids) if keep > 0 && seen > keep => (ids[ranked * keep..(ranked + 1) * keep]
                .iter())
            .map_while(|&id| usize::try_from(id).ok().filter(|&id| id < seen))
            .collect(),
            _ => (0..seen.min(keep)).collect(),
        };
        ranked += usize::from(keep > 0 && seen > keep);
        let block = |b: &usize| b * index.block..(b + 1) * index.block;
        words.extend(blocks.iter().flat_map(block));
        if index.tail {
            words.extend(seen * index.block..=place);
        }
        words.resize(at + index.picks(), UNPICKED as usize);
    }
    (words.into_iter())
        .flat_map(|w| u32::try_from(w).unwrap_or(UNPICKED).to_le_bytes())
        .collect()
}

/// A row's score of key `k`, as [`RectifiedScores`] says.
fn rectified(params: &RectifiedParams, row: &[f32], k: &[f32]) -> f32 {
    let heads = row.chunks_exact(params.dim);
    heads.map(|q| maximum(dot(q, k), 0.0)).sum::<f32>() / params.divisor
}

impl PoolKeys for Backend {
    fn pool_keys(
        &self,
        batch: &mut Batch,
        dtype: DType,
        index: &PooledIndex,
        sequences: &[&[CacheRows<'_, Self>]],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let blocks = check_pool_keys::<Self>(dtype, index, sequences, out)?;
        batch.run(Command::Index(Op::Pool {
            t,
            index: *index,
            sequences: sequences
                .iter()
                .map(|rows| attn::alias(rows))
                .zip(blocks)
                .collect(),
            out: out.alias(),
        }));
        Ok(())
    }
}

/// A row's scores of `keys`, `places` of them, from its heads' queries and weights, as [`IndexScores`] says.
fn scores(
    t: Element,
    params: &ScoreParams,
    (queries, weights): (&[f32], &[f32]),
    keys: &[f32],
) -> Vec<f32> {
    let replay = params.profile == Profile::Replay;
    let round = |v: f32| if replay { t.round(v) } else { v };
    let weights: Vec<f32> = weights.iter().map(|w| round(w * params.scale)).collect();
    let mut row: Vec<f32> = keys
        .chunks_exact(params.dim)
        .map(|key| {
            let terms = queries.chunks_exact(params.dim).zip(&weights);
            let sum = terms.fold(0.0, |sum, (q, w)| {
                sum + round(w * maximum(round(dot(q, key)), 0.0))
            });
            round(sum)
        })
        .collect();
    row.resize(params.places, f32::NEG_INFINITY);
    row
}

impl IndexScores for Backend {
    fn index_scores(
        &self,
        batch: &mut Batch,
        params: &ScoreParams,
        queries: &Buffer,
        weights: &Buffer,
        sequences: &[ScoredRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        check_index_scores::<Self>(params, queries, weights, sequences, out)?;
        batch.run(Command::Index(Op::Scores {
            t,
            params: *params,
            queries: queries.alias(),
            weights: weights.alias(),
            sequences: (sequences.iter())
                .map(|s| (s.rows, attn::alias(&s.keys)))
                .collect(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl RectifiedScores for Backend {
    fn rectified_scores(
        &self,
        batch: &mut Batch,
        params: &RectifiedParams,
        queries: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        check_rectified_scores::<Self>(params, queries, sequences, counts, out)?;
        batch.run(Command::Index(Op::Rectified {
            t,
            params: *params,
            queries: attn::alias(slice::from_ref(queries)),
            sequences: (sequences.iter())
                .map(|s| (s.rows, attn::alias(&s.keys)))
                .collect(),
            counts: counts.to_vec(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl ExpandBlocks for Backend {
    fn expand_blocks(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        spans: &[Span],
        ids: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_expand_blocks::<Self>(index, spans, ids, out)?;
        batch.run(Command::Index(Op::Expand {
            index: *index,
            spans: spans.to_vec(),
            ids: ids.map(Buffer::alias),
            out: out.alias(),
        }));
        Ok(())
    }
}
