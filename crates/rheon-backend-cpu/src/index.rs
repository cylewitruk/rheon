//! An index's steps: the mean keys of blocks, and the rows each row reads.

use rheon_core::{DType, Profile, Result};
use rheon_layers_attn::{
    BlockOrder, CacheRows, IndexScores, PickBlocks, PoolKeys, PooledIndex, PooledRows, ScoreParams,
    ScoredRows, UNPICKED, best_blocks, check_index_scores, check_pick_blocks, check_pool_keys,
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
    Pick {
        t: Element,
        index: PooledIndex,
        queries: Buffer,
        sequences: Vec<(usize, usize, Vec<Segment>)>,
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
            Self::Pick {
                t,
                index,
                queries,
                sequences,
                out,
            } => {
                let queries = t.read(&queries);
                let mut rows = queries.chunks_exact(index.heads * index.dim);
                let (mut words, mut scored, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
                let best = index.topk / index.block;
                // The authors' `f32` division, by a root taken in `f64`.
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "rounded"
                )]
                let root = (index.dim as f64).sqrt() as f32;
                for (start, count, pooled) in sequences {
                    let seen = (start + count) / index.block;
                    // Only if a row scores.
                    let keys = if count > 0 && best > 0 && seen > best {
                        attn::read_first(t, &pooled, index.dim, seen)
                    } else {
                        Vec::new()
                    };
                    for (place, row) in (start..start + count).zip(rows.by_ref()) {
                        let picked = words.len();
                        let seen = (place + 1) / index.block;
                        let score = |b: usize| {
                            let k = &keys[b * index.dim..(b + 1) * index.dim];
                            let heads = row.chunks_exact(index.dim);
                            heads.map(|q| maximum(dot(q, k), 0.0)).sum::<f32>() / root
                        };
                        best_blocks(
                            seen,
                            best,
                            BlockOrder::ByPlace,
                            score,
                            &mut scored,
                            &mut blocks,
                        );
                        let block = |b: &usize| b * index.block..(b + 1) * index.block;
                        words.extend(blocks.iter().flat_map(block));
                        if index.tail {
                            words.extend(seen * index.block..=place);
                        }
                        words.resize(picked + index.picks(), UNPICKED as usize);
                    }
                }
                let bytes: Vec<u8> = (words.into_iter())
                    .flat_map(|w| u32::try_from(w).unwrap_or(UNPICKED).to_le_bytes())
                    .collect();
                out.overwrite(&bytes)
            }
        }
    }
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

impl PickBlocks for Backend {
    fn pick_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        index: &PooledIndex,
        queries: &Buffer,
        sequences: &[PooledRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        check_pick_blocks::<Self>(dtype, index, queries, sequences, out)?;
        batch.run(Command::Index(Op::Pick {
            t,
            index: *index,
            queries: queries.alias(),
            sequences: (sequences.iter())
                .map(|s| (s.start, s.rows, attn::alias(&s.pooled)))
                .collect(),
            out: out.alias(),
        }));
        Ok(())
    }
}
