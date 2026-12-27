//! Native rotation and attention over discontiguous cache rows.

use rheon_core::{
    CacheRows, DType, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_gpu_backward::attention;
use rheon_layers::attn::{
    Attend, AttendParams, Combining, KeyedRows, Pairs, Rotate, RotateParams, ScoreStep, Sources,
    Span, Unrotate, check_attend, check_rotate,
};
use std::{ops::Range, sync::Arc};

use crate::{
    Backend, Batch, Buffer,
    base::unary_args,
    dispatch::{
        Binding, Check, Kernel, activation, dispatch, indirect, mismatch, owns, read, table, word,
        write,
    },
};

impl Rotate for Backend {
    fn rotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], 1.0)
    }
}

impl Unrotate for Backend {
    fn unrotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], -1.0)
    }
}

/// Records `x`'s rows turned into `out`, by each angle, its sine times `sign`.
fn turn(
    backend: &Backend,
    batch: &mut Batch,
    params: &RotateParams,
    frequencies: &Buffer,
    spans: &[Span],
    [x, out]: [&Buffer; 2],
    sign: f32,
) -> Result<()> {
    check_rotate::<Backend>(params, frequencies, spans, x, out)?;
    owns(backend, &frequencies.0)?;
    let p = params;
    let positions: Vec<_> = spans
        .iter()
        .flat_map(|s| (0..s.rows).map(move |j| s.start + p.stride * j))
        .collect();
    let rows = positions.len();
    let turns = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.rotated]))?;
    batch.atomically(|batch| {
        batch.check(Check::Turns {
            frequencies: Arc::clone(&frequencies.0),
            turns: Arc::clone(&turns.0),
            positions,
            sign,
        });
        dispatch(
            backend,
            batch,
            Kernel::Attention,
            rows * p.heads * p.dim,
            0,
            &[write(out), read(x), read(&turns)],
            &[
                activation(p.dtype)?,
                word(p.heads)?,
                word(p.dim)?,
                word(p.rotated)?,
                word(p.pair(0).0)?,
                u32::from(p.pairs == Pairs::Adjacent),
            ],
        )
    })
}

/// Append one [first, end, address] per contiguous cache part. Starts and
/// ends are logical row indices, independent of the part's physical offset.
pub fn spans<'a>(
    parts: &[CacheRows<'a, Backend>],
    stride: usize,
    held: &mut Vec<Binding<'a>>,
    cache: &mut Vec<u64>,
) -> usize {
    let start = cache.len();
    let mut row = 0;
    for part in parts {
        held.push(read(part.buffer));
        if part.rows > 0 {
            cache.extend([
                row as u64,
                (row + part.rows) as u64,
                part.buffer.0.address() + (part.start * stride) as u64,
            ]);
            row += part.rows;
        }
    }
    start
}

/// Each step occupies five words. Per-head offsets and slopes stay device-resident.
pub fn score_steps<'a>(steps: &[ScoreStep<'a, Backend>], held: &mut Vec<Binding<'a>>) -> Vec<u64> {
    let mut words = Vec::new();
    for step in steps {
        match step {
            ScoreStep::Each(op) => words.extend(unary_args(*op).map(u64::from)),
            ScoreStep::Offset(values) | ScoreStep::Distance(values) => {
                held.push(read(values));
                let code = if matches!(step, ScoreStep::Offset(_)) {
                    9
                } else {
                    10
                };
                words.extend([code, values.0.address(), 0, 0, 0]);
            }
        }
    }
    words
}

/// Bound simultaneous rows by their actual scratch needs. A long query
/// that exceeds the target can still run on its own.
pub struct Scratch {
    target: usize,
    tiles: Vec<Range<usize>>,
    first: usize,
    rows: usize,
    used: usize,
    peak: usize,
}

impl Scratch {
    /// Tile independent rows to a common byte target, allowing one oversized row.
    pub fn rows(limit: usize, bytes: usize) -> usize {
        (limit.min(16 << 20) / bytes).max(1)
    }

    /// Count capacity in the units the shader uses to index its scratch.
    pub fn new(limit: usize, unit: usize) -> Self {
        Self {
            target: Self::rows(limit, unit),
            tiles: Vec::new(),
            first: 0,
            rows: 0,
            used: 0,
            peak: 0,
        }
    }

    /// Return this row's offset in the reusable scratch buffer.
    pub fn reserve(&mut self, need: usize) -> Result<usize> {
        if self.used != 0 && self.used.saturating_add(need) > self.target {
            self.tiles.push(self.first..self.rows);
            self.first = self.rows;
            self.used = 0;
        }
        let offset = self.used;
        self.used = offset
            .checked_add(need)
            .ok_or_else(|| mismatch("attention scratch"))?;
        self.peak = self.peak.max(self.used);
        self.rows += 1;
        Ok(offset)
    }

    /// Ranges partition the rows, even if the last tile is partial.
    pub fn finish(mut self) -> (Vec<Range<usize>>, usize) {
        if self.first < self.rows {
            self.tiles.push(self.first..self.rows);
        }
        (self.tiles, self.peak)
    }
}

impl<S: Sources> Attend<S> for Backend {
    fn attend(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        normalized::<S>(
            self, batch, params, sources, combining, queries, sequences, out, None,
        )
    }
}

/// Optionally keep the maximum and denominator from each forward softmax.
#[expect(
    clippy::too_many_arguments,
    reason = "attention operands and saved normalizers"
)]
pub fn normalized<S: Sources>(
    backend: &Backend,
    batch: &mut Batch,
    p: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, Backend>,
    queries: &Buffer,
    sequences: &[KeyedRows<'_, Backend>],
    out: &mut Buffer,
    norms: Option<&Buffer>,
) -> Result<()> {
    let reads = check_attend::<S, Backend>(p, sources, combining, queries, sequences, out)?;
    if let Some(saved) = norms {
        attention::norms::<Backend>(p, reads.len()).check_bytes(saved.0.len)?;
    }
    let width = p.widths()?;
    let size = p.dtype.size_bytes();
    let mut held = Vec::new();
    let mut cache = Vec::new();
    let mut ranges = Vec::new();
    let mut rows = Vec::new();
    let mut scratch = Scratch::new(backend.device.limits.buffer, size_of::<f32>());
    let mut by_row = reads.iter();
    for sequence in sequences {
        let keys = spans(&sequence.keys, width.keys * size, &mut held, &mut cache);
        let values = spans(&sequence.values, width.values * size, &mut held, &mut cache);
        for (place, parts) in (sequence.start..).zip(by_row.by_ref().take(sequence.rows)) {
            let first = ranges.len() / 2;
            let mut count = 0usize;
            for part in parts {
                ranges.extend([part.start as u64, part.end as u64]);
                count = count
                    .checked_add(part.len())
                    .ok_or_else(|| mismatch("attention reads"))?;
            }
            let need = count
                .checked_add(1)
                .and_then(|n| n.checked_mul(p.heads))
                .ok_or_else(|| mismatch("attention scratch"))?;
            let offset = scratch.reserve(need)?;
            // One softmax per query head. Do not pack queries into a padded rectangle.
            rows.extend(
                [
                    keys,
                    values,
                    first,
                    parts.len(),
                    place,
                    sequence.first,
                    offset,
                    count,
                ]
                .map(|n| n as u64),
            );
        }
    }
    let (tiles, peak) = scratch.finish();
    // One allocation and upload. Offsets address 64-bit words.
    let range_start = word(rows.len())?;
    rows.extend(ranges);
    let cache_start = word(rows.len())?;
    rows.extend(cache);
    let steps_start = word(rows.len())?;
    rows.extend(score_steps(&combining.steps, &mut held));
    let rows = table(backend, &rows)?;
    let weights = backend.alloc_unset(&TensorDesc::new(DType::F32, [peak]))?;
    let mut args = [
        activation(p.dtype)?,
        word(p.heads)?,
        word(p.key_heads)?,
        word(p.key)?,
        word(p.value)?,
        p.scale.to_bits(),
        word(combining.steps.len())?,
        0,
        range_start,
        cache_start,
        steps_start,
    ];
    batch.atomically(|batch| {
        for tile in tiles {
            let heads = tile.len() * p.heads;
            args[7] = word(tile.start)?;
            indirect(
                backend,
                batch,
                Kernel::Attention,
                heads,
                1,
                &[
                    write(&weights),
                    read(queries),
                    read(&rows),
                    combining.sink.and_then(read),
                    norms.and_then(write),
                ],
                &args,
                &held,
            )?;
            indirect(
                backend,
                batch,
                Kernel::Attention,
                heads * p.value,
                2,
                &[write(out), read(&weights), read(&rows)],
                &args,
                &held,
            )?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::Scratch;

    #[test]
    fn one_long_query_does_not_pad_its_neighbours() {
        let mut scratch = Scratch::new(64, 4);
        let offsets = [5, 11, 4, 30, 1, 1].map(|n| scratch.reserve(n).unwrap());
        assert_eq!(offsets, [0, 5, 0, 0, 0, 1]);
        assert_eq!(scratch.finish(), (vec![0..2, 2..3, 3..4, 4..6], 30));
    }
}
