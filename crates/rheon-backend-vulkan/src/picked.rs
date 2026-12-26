//! Picked and latent attention. A host check snapshots just the listed picks
//! of the current tile. Keys and values stay in their original cache buffers.

use crate::{
    Backend, Batch, Buffer, VulkanError,
    attn::{Scratch, score_steps, spans},
    dispatch::{
        Binding, Check, Kernel, activation, dispatch, indirect, kind, mismatch, native, owns, read,
        table, word, write,
    },
    memory::Allocation,
};
use rheon_core::{
    CacheRows, DType, Error, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::attn::{
    AttendParams, AttendPicked, Combining, PickOrder, PickedReads, PickedSource, PoolGated,
    PoolParams, Weighting, check_attend_picked, check_pool_gated,
};
use std::{ops::Range, sync::Arc};

/// The logical layout of a source within one sequence.
struct Cache {
    first: usize,
    count: usize,
    keys: usize,
    values: usize,
}

/// Inputs common to all tiles of one source.
struct Source {
    lists: Option<(Arc<Allocation>, PickOrder)>,
    ranges: Vec<Range<usize>>,
    width: usize,
    sequences: Vec<Cache>,
}

/// Row positions relative to the call.
struct Row {
    sequence: usize,
    place: usize,
}

/// Per-call data retained through the last validation.
struct Plan {
    sources: Vec<Source>,
    rows: Vec<Row>,
    start: usize,
    cache: Vec<u64>,
    strides: [usize; 2],
}

/// The following two dispatches consume only the prepared rows and picks.
pub struct Tile {
    plan: Arc<Plan>,
    rows: Range<usize>,
    output: Arc<Allocation>,
}

impl Tile {
    /// Resolve a validated place against the ordered, nonempty cache spans.
    fn address(&self, mut at: usize, index: usize, stride: usize) -> u64 {
        let cache = &self.plan.cache;
        while index as u64 >= cache[at + 1] {
            at += 3;
        }
        cache[at + 2] + (index as u64 - cache[at]) * stride as u64
    }

    /// Each pick stores physical addresses, the place for score steps, and
    /// its original slot for blocked softmax (including earlier padding).
    pub fn prepare(&self) -> Result<()> {
        let plan = &self.plan;
        let mut rows = vec![Vec::new(); self.rows.len()];
        let mut slot = 0usize;
        for source in &plan.sources {
            let gather = |bytes: &[u8], rows: &mut [Vec<[u64; 4]>]| -> Result<()> {
                for (r, out) in self.rows.clone().zip(rows) {
                    let row = &plan.rows[r];
                    let cache = &source.sequences[row.sequence];
                    let mut append = |i: usize, p: usize| {
                        let at = p - cache.first;
                        out.push([
                            self.address(cache.keys, at, plan.strides[0]),
                            self.address(cache.values, at, plan.strides[1]),
                            p as u64,
                            (slot + i) as u64,
                        ]);
                    };
                    if let Some((_, order)) = &source.lists {
                        let base = (r + plan.start) * source.width * 4;
                        let ids = bytes[base..][..source.width * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(u32::from_le_bytes);
                        for (i, p) in order
                            .validate_row(ids, row.place, cache.first, cache.count)?
                            .into_iter()
                            .enumerate()
                        {
                            append(i, p);
                        }
                    } else {
                        for (i, p) in source.ranges[r].clone().enumerate() {
                            append(i, p);
                        }
                    }
                }
                Ok(())
            };
            if let Some((picks, _)) = &source.lists {
                picks.read_with(|bytes| gather(bytes, &mut rows))??;
            } else {
                gather(&[], &mut rows)?;
            }
            slot += source.width;
        }
        let mut offset = rows.len();
        self.output.write_with(0, self.output.len, |bytes| {
            let mut entries = bytes.as_chunks_mut::<32>().0.iter_mut();
            let mut emit = |words: [u64; 4]| {
                let entry = entries
                    .next()
                    .expect("tile capacity covers all validated picks");
                for (to, value) in entry.as_chunks_mut::<8>().0.iter_mut().zip(words) {
                    *to = value.to_le_bytes();
                }
            };
            for (r, row) in self.rows.clone().zip(&rows) {
                emit([
                    offset as u64,
                    row.len() as u64,
                    plan.rows[r].place as u64,
                    (plan.start + r) as u64,
                ]);
                offset += row.len();
            }
            for entry in rows.into_iter().flatten() {
                emit(entry);
            }
            Ok(())
        })
    }
}

impl Plan {
    /// Validate ownership and keep every indirectly accessed cache span alive.
    fn new<'a>(
        backend: &Backend,
        p: &AttendParams,
        sources: &[PickedSource<'a, Backend>],
        start: usize,
        held: &mut Vec<Binding<'a>>,
    ) -> Result<Self> {
        let w = p.widths()?;
        let [key, value] = [w.keys, w.values].map(|n| n * p.dtype.size_bytes());
        let mut cache = Vec::new();

        let mut inputs = Vec::new();
        for source in sources {
            let (lists, ranges, width) = match source.reads {
                PickedReads::Listed {
                    picks: (picks, width),
                    order,
                    ..
                } => {
                    owns(backend, &picks.0)?;
                    (Some((Arc::clone(&picks.0), order)), Vec::new(), width)
                }
                PickedReads::Ranges { rows, width } => (None, rows.to_vec(), width),
            };
            let sequences = source
                .sequences
                .iter()
                .map(|s| Cache {
                    first: s.first,
                    count: s.keys.iter().map(|x| x.rows).sum(),
                    keys: spans(&s.keys, key, held, &mut cache),
                    values: spans(&s.values, value, held, &mut cache),
                })
                .collect();
            inputs.push(Source {
                lists,
                ranges,
                width,
                sequences,
            });
        }
        let positions = sources[0]
            .sequences
            .iter()
            .enumerate()
            .flat_map(|(sequence, s)| {
                (s.start..s.start + s.rows).map(move |place| Row { sequence, place })
            })
            .collect();
        Ok(Plan {
            sources: inputs,
            rows: positions,
            start,
            cache,
            strides: [key, value],
        })
    }
}

/// Encode the accumulation order and block rounding for the attention kernel.
fn weight_words(weighting: Weighting) -> Result<(u32, u32, u32)> {
    Ok(match weighting {
        Weighting::Wide => (0, 1, 0),
        Weighting::Blocks { slots, rounded } => (1, word(slots)?, kind(rounded)?),
        Weighting::Once { profile } => {
            native(profile)?;
            (2, 1, 0)
        }
        Weighting::Staged => return Err(Error::capability(VulkanError::Replay)),
    })
}

impl AttendPicked for Backend {
    fn attend_picked(
        &self,
        batch: &mut Batch,
        p: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_attend_picked(p, combining, queries, sources, out)?;
        let (mode, block, rounded) = weight_words(combining.weighting)?;

        let mut held = Vec::new();
        let plan = Arc::new(Plan::new(self, p, sources, queries.start, &mut held)?);
        let steps = score_steps(&combining.steps, &mut held);
        if rows == 0 {
            return indirect(
                self,
                batch,
                Kernel::Attention,
                0,
                3,
                &[
                    write(out),
                    read(queries.buffer),
                    combining.sink.and_then(read),
                ],
                &[],
                &held,
            );
        }

        let steps = table(self, &steps)?;
        // A row header and each pick occupy four words. Per head we need
        // a weight and rescaling factor per pick plus the denominator.
        let too_large = || mismatch("picked attention scratch");
        let per_entry = p
            .heads
            .checked_mul(8)
            .and_then(|n| n.checked_add(32))
            .ok_or_else(too_large)?;
        let mut scratch = Scratch::new(self.device.limits.buffer, per_entry);
        for row in &plan.rows {
            let need = plan
                .sources
                .iter()
                .try_fold(1usize, |sum, s| {
                    let c = &s.sequences[row.sequence];
                    let seen = (row.place + 1).saturating_sub(c.first);
                    sum.checked_add(s.width.min(c.count).min(seen))
                })
                .ok_or_else(too_large)?;
            scratch.reserve(need)?;
        }
        let (tiles, peak) = scratch.finish();
        peak.checked_mul(per_entry).ok_or_else(too_large)?;
        let entries = self.alloc_unset(&TensorDesc::new(DType::U8, [peak, 32]))?;
        let weights = self.alloc_unset(&TensorDesc::new(DType::F32, [peak, p.heads, 2]))?;
        let args = [
            activation(p.dtype)?,
            word(p.heads)?,
            word(p.key_heads)?,
            word(p.key)?,
            word(p.value)?,
            p.scale.to_bits(),
            word(combining.steps.len())?,
            mode,
            block,
            rounded,
            0,
        ];
        batch.atomically(|batch| {
            for rows in tiles {
                let n = rows.len() * p.heads;
                batch.check(Check::Picks(Tile {
                    plan: Arc::clone(&plan),
                    rows,
                    output: Arc::clone(&entries.0),
                }));
                indirect(
                    self,
                    batch,
                    Kernel::Attention,
                    n,
                    3,
                    &[
                        write(&weights),
                        read(queries.buffer),
                        read(&steps),
                        combining.sink.and_then(read),
                        read(&entries),
                    ],
                    &args,
                    &held,
                )?;
                indirect(
                    self,
                    batch,
                    Kernel::Attention,
                    n * p.value,
                    4,
                    &[write(out), read(&weights), None, None, read(&entries)],
                    &args,
                    &held,
                )?;
            }
            Ok(())
        })
    }
}

impl PoolGated for Backend {
    fn pool_gated(
        &self,
        batch: &mut Batch,
        p: &PoolParams,
        values: &Buffer,
        gates: &Buffer,
        offset: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let blocks = check_pool_gated::<Self>(p, values, gates, offset, out)?;
        dispatch(
            self,
            batch,
            Kernel::Attention,
            blocks * p.width,
            5,
            &[write(out), read(values), read(gates), offset.and_then(read)],
            &[
                activation(p.dtype)?,
                activation(p.inputs)?,
                word(p.block)?,
                word(p.width)?,
                p.from.zero().to_bits(),
            ],
        )
    }
}
