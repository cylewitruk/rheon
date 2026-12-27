//! Recover attention weights from the forward's per-head normalization, in source order.

use std::{ops::Range, ptr};

use rheon_core::{Backend, Batch as _, CacheRows, DType, Error, Result, TensorDesc, TensorView};
use rheon_layers::{
    attn::{
        AttendGradients, AttendParams, Combining, KeyedRows, ScoreStep, Sources, check_attend_back,
    },
    base::{Contribution, CopyRows, load},
};

use crate::{Call, Dispatch, Invalid, kind, unary_args};

/// Max and sum, in each backend's native softmax precision.
pub fn norms<B: Dispatch>(p: &AttendParams, rows: usize) -> TensorDesc {
    TensorDesc::new(DType::U8, [rows, p.heads, 2 * B::NORM_BYTES])
}

/// Consecutive rows, either a view into a cache or gathered from several allocations.
enum Rows<'a, B: Backend> {
    Borrowed(&'a B::Buffer, usize),
    Joined(B::Buffer),
}

impl<B: Backend> Rows<'_, B> {
    /// Row offset in the original allocation, or zero for a joined buffer.
    fn start(&self) -> usize {
        match self {
            Self::Borrowed(_, start) => *start,
            Self::Joined(_) => 0,
        }
    }

    /// Backing buffer for this sequence.
    fn buffer(&self) -> &B::Buffer {
        match self {
            Self::Borrowed(b, _) => b,
            Self::Joined(b) => b,
        }
    }
}

/// Join split cache rows on the device. Each range has already passed `check_attend_back`.
fn join<'a, B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    width: usize,
    rows: &[CacheRows<'a, B>],
    count: usize,
) -> Result<Rows<'a, B>> {
    // Adjacent chunks may still refer to one contiguous run of the same allocation.
    if let Some(first) = rows.first()
        && rows.windows(2).all(|pair| {
            ptr::eq(pair[0].buffer, pair[1].buffer) && pair[0].start + pair[0].rows == pair[1].start
        })
    {
        return Ok(Rows::Borrowed(first.buffer, first.start));
    }
    let mut out = b.alloc_unset(&TensorDesc::new(dtype, [count.max(1), width]))?;
    if count != 0 {
        b.copy_rows(batch, width * dtype.size_bytes(), rows, &mut out)?;
    }
    Ok(Rows::Joined(out))
}

/// Each row stores its lowest key followed by the original range pairs, including repeats.
fn ranges<B: Backend>(b: &B, reads: &[Vec<Range<usize>>]) -> Result<(B::Buffer, usize)> {
    let mut span = 0;
    let mut table = vec![0u64; reads.len() + 1];
    for (row, row_reads) in reads.iter().enumerate() {
        table[row] = table.len() as u64;
        let first = row_reads.iter().map(|r| r.start).min().unwrap_or(0);
        table.push(first as u64);
        for range in row_reads {
            span = span.max(range.end - first);
            table.extend([range.start as u64, range.end as u64]);
        }
    }
    table[reads.len()] = table.len() as u64;
    let bytes: Vec<_> = table.into_iter().flat_map(u64::to_le_bytes).collect();
    let buffer = b.upload(&TensorView::new(
        TensorDesc::new(DType::U8, [bytes.len()]),
        &bytes,
    )?)?;
    Ok((buffer, span))
}

/// Score operations and compact rows of per-head offsets and distance factors.
fn steps<'a, B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    combining: &Combining<'a, B>,
    heads: usize,
) -> Result<(B::Buffer, Rows<'a, B>)> {
    let mut words = Vec::new();
    let mut values = Vec::new();
    for step in &combining.steps {
        let (op, [lo, hi]) = match step {
            ScoreStep::Each(op) => unary_args(*op),
            ScoreStep::Offset(v) | ScoreStep::Distance(v) => {
                values.push(CacheRows {
                    buffer: *v,
                    start: 0,
                    rows: 1,
                });
                (
                    if matches!(step, ScoreStep::Offset(_)) {
                        12
                    } else {
                        13
                    },
                    [0.0; 2],
                )
            }
        };
        let index = u32::try_from(values.len().saturating_sub(1))
            .map_err(|_| Error::mismatch(Invalid::Steps))?;
        words.extend([op, lo.to_bits(), hi.to_bits(), index]);
    }
    let settings = load::u32s(b, &words)?;
    let by_head = join(b, batch, DType::F32, heads, &values, values.len())?;
    Ok((settings, by_head))
}

/// Accumulator offsets for the dot planes, means and optional partial sums.
struct Workspace {
    /// Query rows per block, including a single empty block for zero rows.
    block: usize,
    /// Key heads processed together, each with all its query heads.
    group: usize,
    /// Start of the partial dK sums.
    keys: usize,
    /// Start of the partial dV sums.
    values: usize,
    /// Accumulators needed across all passes.
    len: usize,
}

/// Keep serial reductions over query rows short.
const BLOCK_ROWS: usize = 64;

/// Target independent (row, query head) pairs in a full block.
/// Measured with eight query heads on Metal. See the long-attention benchmarks.
const BLOCK_QUERIES: usize = 512;

/// Long, untransformed reads assign a thread to each dQ channel.
fn scalar_queries(key: usize, span: usize, steps: usize) -> bool {
    steps == 0 && key <= 32 && span >= 1024
}

/// Size the row-only plan from a dot budget per plane, then reuse its total
/// scratch allowance for taller blocks of complete key heads. A short tail
/// must leave the partial sums at the same offsets as a full block.
/// A value-only request has no score reduction, represented by `None`.
fn workspace(
    rows: usize,
    p: &AttendParams,
    span: usize,
    score_steps: Option<usize>,
    key_len: usize,
    value_len: usize,
) -> Result<Workspace> {
    if rows == 0 || span == 0 {
        return Ok(Workspace {
            block: rows.max(1),
            group: p.key_heads,
            keys: 0,
            values: 0,
            len: 0,
        });
    }
    let mut budget = (key_len / 8 + value_len / 8).max(1 << 20);
    if score_steps.is_some_and(|steps| scalar_queries(p.key, span, steps)) {
        // Keep independent sums in flight as the key span grows. Scale with
        // the shorter axis so a small chunk reading a long cache stays small.
        let target = rows
            .min(span)
            .saturating_mul(BLOCK_QUERIES)
            .min(u32::MAX as usize);
        budget = budget.max(target);
    }

    let block = (budget / p.heads / span).clamp(1, BLOCK_ROWS).min(rows);
    let split = block < rows;
    let overflow = || Error::mismatch(Invalid::Workspace);

    // A value-only backward needs neither dWeight nor its weighted mean.
    let stride = if score_steps.is_some() {
        span.checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(overflow)?
    } else {
        span
    };
    let keys = block
        .checked_mul(p.heads)
        .and_then(|n| n.checked_mul(stride))
        .ok_or_else(overflow)?;
    let values = keys
        .checked_add(if split { key_len } else { 0 })
        .ok_or_else(overflow)?;
    let len = values
        .checked_add(if split { value_len } else { 0 })
        .ok_or_else(overflow)?;
    let mut best = Workspace {
        block,
        group: p.key_heads,
        keys,
        values,
        len,
    };
    if !split || block == BLOCK_ROWS || (key_len == 0 && value_len == 0) {
        return Ok(best);
    }

    // The row-only plan sets the scratch ceiling. Partitioning whole key heads
    // frees space for dots by shrinking (or eliminating) the partial sums.
    let original = rows.div_ceil(block);
    let mut passes = original;
    let share = p.heads / p.key_heads;
    for height in (block + 1..=rows.min(BLOCK_ROWS)).rev() {
        let blocks = rows.div_ceil(height);
        let dk = if blocks > 1 { key_len / p.key_heads } else { 0 };
        let dv = if blocks > 1 {
            value_len / p.key_heads
        } else {
            0
        };
        let Some(queries) = height.checked_mul(share) else {
            continue;
        };
        let Some(dots) = queries.checked_mul(stride) else {
            continue;
        };
        if dots > len - dk - dv {
            continue;
        }

        // Keep both the dot grid and the tiled dQ grid addressable.
        let by_grid = u32::MAX as usize / queries / span.max(p.key.div_ceil(8));
        let capacity = (len / (dots + dk + dv)).min(by_grid);
        if capacity == 0 {
            continue;
        }
        let groups = p.key_heads.div_ceil(capacity);
        if groups > passes / blocks {
            continue;
        }

        // Narrower grids can lose more than a small pass saving earns.
        // With carries, aim to save at least 10% of the original passes.
        // Without carries, even a tie avoids writing and reading the sums.
        let cost = groups * blocks;
        if blocks == 1 || (cost < passes && original - cost >= original.div_ceil(10)) {
            // Balance both axes without increasing the number of passes.
            let group = p.key_heads.div_ceil(groups);
            let block = rows.div_ceil(blocks);
            let dots = block * share * stride;
            best = Workspace {
                block,
                group,
                keys: group * dots,
                values: group * (dots + dk),
                len: group * (dots + dk + dv),
            };
            passes = cost;
            if passes == 1 {
                break;
            }
        }
    }
    Ok(best)
}

/// The dot span and gradient destinations of a query block. Boundary blocks initialize or finish the whole cache.
fn key_ranges(
    reads: &[Vec<Range<usize>>],
    block: Range<usize>,
    held: usize,
) -> (Range<usize>, Range<usize>) {
    let boundary = block.start == 0 || block.end == reads.len();
    let active = reads[block]
        .iter()
        .flatten()
        .cloned()
        .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
        .unwrap_or_default();
    let writes = if boundary { 0..held } else { active.clone() };
    (active, writes)
}

/// One block of query rows. The cache and range table cover the entire sequence.
struct Read<'a, B: Backend> {
    inputs: [&'a B::Buffer; 8],
    work: &'a B::Buffer,
    params: &'a AttendParams,
    kind: usize,
    at: usize,
    start: usize,
    rows: usize,
    steps: usize,
    first: usize,
    key_start: usize,
    value_start: usize,
    row: usize,
    span: usize,
    more: bool,
    keys: Range<usize>,
    group: Range<usize>,
}

impl<B: Dispatch> Read<'_, B> {
    /// Prepare each distinct dot once, then replay the original ranges for each destination.
    fn gradients(
        &self,
        b: &B,
        batch: &mut B::Batch,
        plan: &Workspace,
        outputs: [Option<&Contribution<'_, B>>; 3],
    ) -> Result<()> {
        // Dot and mean passes leave the destination binding untouched.
        if self.span != 0
            && let Some(dst) = outputs.iter().flatten().next()
        {
            if outputs[0].is_some() || outputs[1].is_some() {
                self.launch(b, batch, 4, dst.out, false, 0)?;
                self.launch(b, batch, 0, dst.out, false, 0)?;
            } else {
                self.launch(b, batch, 5, dst.out, false, 0)?;
            }
        }
        for (i, (output, carry)) in outputs
            .into_iter()
            .zip([0, plan.keys, plan.values])
            .enumerate()
        {
            if let Some(dx) = output {
                self.launch(b, batch, i + 1, dx.out, dx.add, carry)?;
            }
        }
        Ok(())
    }

    /// Modes 4 and 5 prepare dots, 0 the mean, and 1–3 the tiled gradients.
    /// Modes 6 and 7 replace the mean and dQ passes on long plain reads.
    fn launch(
        &self,
        b: &B,
        batch: &mut B::Batch,
        mode: usize,
        out: &B::Buffer,
        add: bool,
        carry: usize,
    ) -> Result<()> {
        let AttendParams {
            heads,
            key_heads,
            key,
            value,
            ..
        } = *self.params;
        let rows = self.rows;
        let queries = rows * (heads / key_heads) * self.group.len();
        // Long reductions on narrow heads leave few tiles in flight. Give each
        // dQ channel a thread. Since key <= span this grid fits the dot grid.
        let mode = if mode < 2 && scalar_queries(key, self.span, self.steps) {
            mode + 6
        } else {
            mode
        };
        let count = match mode {
            0 | 6 => queries,
            7 => queries * key,
            1 => queries * key.div_ceil(8),
            2 => self.keys.len() * self.group.len() * key.div_ceil(8),
            3 => self.keys.len() * self.group.len() * value.div_ceil(8),
            _ => queries * self.span,
        };
        if count == 0 {
            return Ok(());
        }
        let sizes = [
            self.kind,
            self.at,
            self.start,
            rows,
            heads,
            key_heads,
            key,
            value,
            self.steps,
            mode,
            add.into(),
            self.first,
            self.key_start,
            self.value_start,
            self.row,
            self.span,
            carry,
            self.more.into(),
            self.keys.start * key_heads + self.group.start,
            self.group.len(),
        ];

        b.dispatch(
            batch,
            Call {
                name: "grad_attention",
                count,
                inputs: &self.inputs,
                outputs: &[self.work, out],
                sizes: &sizes,
                scalars: &[self.params.scale],
            },
        )
    }
}

/// Sum dQ over keys in source order, and dK and dV over rows then heads.
#[expect(clippy::too_many_arguments, reason = "the attention backward contract")]
pub fn backward<S: Sources, B: Dispatch + CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    p: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, B>,
    saved: [&B::Buffer; 2],
    sequences: &[KeyedRows<'_, B>],
    dy: &B::Buffer,
    gradients: AttendGradients<'_, B>,
) -> Result<()> {
    let reads = check_attend_back::<S, B>(
        p,
        sources,
        combining,
        saved,
        sequences,
        dy,
        &gradients,
        |rows| norms::<B>(p, rows),
    )?;
    let widths = p.widths()?;
    let t = kind(p.dtype)?;
    let [q, norms] = saved;
    batch.atomically(|batch| {
        // With no score transforms neither binding is read. Reuse the valid,
        // aligned normalization buffer instead of allocating two dummy tensors.
        let prepared = (!combining.steps.is_empty())
            .then(|| steps(b, batch, combining, p.heads))
            .transpose()?;
        let (settings, by_head) = match &prepared {
            Some((words, heads)) => (words, heads.buffer()),
            None => (norms, norms),
        };
        let mut at = 0;
        for (seq, g) in sequences.iter().zip(gradients.sequences) {
            let scored = gradients.queries.is_some() || g.keys.is_some();
            if !scored && g.values.is_none() {
                at += seq.rows;
                continue;
            }
            let held = seq.keys.iter().map(|r| r.rows).sum();
            let keys = join(b, batch, p.dtype, widths.keys, &seq.keys, held)?;
            let values = if scored {
                Some(join(b, batch, p.dtype, widths.values, &seq.values, held)?)
            } else {
                None
            };
            let reads = &reads[at..at + seq.rows];
            let (ranges, span) = ranges(b, reads)?;
            let plan = workspace(
                seq.rows,
                p,
                span,
                scored.then_some(combining.steps.len()),
                g.keys.as_ref().map_or(0, |_| held * widths.keys),
                g.values.as_ref().map_or(0, |_| held * widths.values),
            )?;
            let work = b.alloc_unset(&TensorDesc::new(
                DType::U8,
                [plan.len.max(1), B::NORM_BYTES],
            ))?;

            let inputs = [
                q,
                keys.buffer(),
                values.as_ref().map_or(q, Rows::buffer),
                dy,
                norms,
                &ranges,
                settings,
                by_head,
            ];
            let outputs = [
                gradients.queries.as_ref(),
                g.keys.as_ref(),
                g.values.as_ref(),
            ];
            // A group owns its carry slots until its last row block commits.
            for first in (0..p.key_heads).step_by(plan.group) {
                let end = first + plan.group.min(p.key_heads - first);
                for row in (0..seq.rows.max(1)).step_by(plan.block) {
                    let rows = plan.block.min(seq.rows - row);
                    let more = row + rows < seq.rows;
                    let (active, keys_to_write) = key_ranges(reads, row..row + rows, held);
                    let read = Read {
                        inputs,
                        work: &work,
                        // Early causal blocks may span much less than the final row.
                        span: span.min(active.len()),
                        keys: keys_to_write,
                        group: first..end,
                        params: p,
                        kind: t,
                        at: at + row,
                        start: seq.start + row,
                        rows,
                        steps: combining.steps.len(),
                        first: seq.first,
                        key_start: keys.start(),
                        value_start: values.as_ref().map_or(0, Rows::start),
                        row,
                        more,
                    };

                    read.gradients(b, batch, &plan, outputs)?;
                }
            }
            at += seq.rows;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::{AttendParams, DType, key_ranges, workspace};

    /// The 32-query benchmarks use 32 query heads sharing eight key heads.
    const WIDE: AttendParams = AttendParams {
        dtype: DType::BF16,
        heads: 32,
        key_heads: 8,
        key: 128,
        value: 128,
        scale: 0.125,
    };

    /// The row-only budget breaks at 1,025 keys, but the unsplit plan uses less scratch.
    #[test]
    fn no_carry_at_dot_budget() {
        let plane = 4096 * 8 * 128;
        for span in [1023, 1024, 1025, 1026, 2048, 4096] {
            let plan = workspace(32, &WIDE, span, Some(0), plane, plane).unwrap();
            assert_eq!((plan.block, plan.group), (32, 8));
            assert_eq!(plan.len, 32 * 32 * (2 * span + 1));
        }

        let values = workspace(32, &WIDE, 1025, None, 0, plane).unwrap();
        assert_eq!(
            (values.block, values.group, values.len),
            (32, 8, 32 * 32 * 1025)
        );
        let queries = workspace(32, &WIDE, 1025, Some(0), 0, 0).unwrap();
        assert_eq!((queries.block, queries.group), (31, 8));
    }

    /// Widths that can no longer fit every head in one pass use independent head groups.
    #[test]
    fn whole_heads_across_scratch_boundaries() {
        let plane = 4096 * 8 * 128;
        for (rows, span, groups) in [(40, 4095, 1), (40, 4096, 2), (64, 2520, 1), (64, 2521, 2)] {
            let plan = workspace(rows, &WIDE, span, Some(0), plane, plane).unwrap();
            assert_eq!(plan.block, rows);
            assert_eq!(WIDE.key_heads.div_ceil(plan.group), groups);
            assert_eq!(plan.len, plan.keys);
        }

        // Equal pass counts with partial sums keep the wider grid.
        let plane = 1024 * 8 * 128;
        let tied = workspace(1024, &WIDE, 1024, Some(0), plane, plane).unwrap();
        assert_eq!((tied.block, tied.group), (32, 8));

        // A single pass saved out of 35 still leaves partial sums.
        let plane = 1055 * 8 * 128;
        let marginal = workspace(1055, &WIDE, 1055, Some(0), plane, plane).unwrap();
        assert_eq!((marginal.block, marginal.group), (31, 8));

        // A larger row block must still fit the dot and tiled query grids.
        // Synthetic dimensions only, no allocation.
        let span = 1_usize << 23;
        let plane = span * 8 * 128;
        let large = workspace(32, &WIDE, span, Some(0), plane, plane).unwrap();
        assert!(u32::try_from(large.block * large.group * 4 * span).is_ok());

        let wide_key = AttendParams {
            key: 1 << 26,
            ..WIDE
        };
        let plane = 4096 * 8 * 128;
        let query_grid = workspace(32, &wide_key, 4096, Some(0), 0, plane).unwrap();
        assert!(
            u32::try_from(query_grid.block * query_grid.group * 4 * wide_key.key.div_ceil(8))
                .is_ok()
        );

        // Five key heads in groups of two leave a single head in the last pass.
        let uneven = AttendParams {
            heads: 30,
            key_heads: 5,
            ..WIDE
        };
        let plane = 4096 * 5 * 128;
        let plan = workspace(96, &uneven, 4096, Some(0), plane, plane).unwrap();
        assert_eq!((plan.block, plan.group), (48, 2));
        assert_eq!(plan.values - plan.keys, 4096 * 2 * 128);
        assert_eq!(plan.len - plan.values, 4096 * 2 * 128);
    }

    /// A sliding window need not move the whole cache between adjacent blocks.
    #[test]
    fn intermediate_key_ranges() {
        let reads = [
            vec![],
            vec![40..42, 36..39],
            vec![39..45, 40..42],
            vec![],
            vec![],
        ];
        assert_eq!(key_ranges(&reads, 0..1, 128), (0..0, 0..128));
        assert_eq!(key_ranges(&reads, 1..3, 128), (36..45, 36..45));
        assert_eq!(key_ranges(&reads, 3..4, 128), (0..0, 0..0));
        assert_eq!(key_ranges(&reads, 4..5, 128), (0..0, 0..128));
    }

    /// Long causal reads keep a full block without budgeting for the entire matrix.
    #[test]
    fn long_plain_queries() {
        let narrow = AttendParams {
            heads: 8,
            key_heads: 2,
            key: 32,
            value: 32,
            ..WIDE
        };
        for rows in [4096, 8192, 16384, 32768] {
            let plane = rows * 2 * 32;
            let plan = workspace(rows, &narrow, rows, Some(0), plane, plane).unwrap();
            assert_eq!((plan.block, plan.group), (64, 2));
            assert_eq!(plan.len, 512 * (2 * rows + 1) + 2 * plane);
        }

        // More heads share the same target. With no K/V carries to reuse,
        // the query-only grid has exactly 512 independent sums per block.
        let many = AttendParams {
            heads: 32,
            ..narrow
        };
        let queries = workspace(16384, &many, 16384, Some(0), 0, 0).unwrap();
        assert_eq!((queries.block, queries.group), (16, 2));

        // Carry space still allows taller blocks when processing groups of heads.
        let grouped = AttendParams {
            key_heads: 8,
            ..many
        };
        let plane = 16384 * 8 * 32;
        let split = workspace(16384, &grouped, 16384, Some(0), plane, plane).unwrap();
        assert_eq!((split.block, split.group), (39, 4));

        let window = workspace(16384, &narrow, 4096, Some(0), 0, 0).unwrap();
        assert_eq!(window.block, 64);
        assert_eq!(window.len, 512 * (2 * 4096 + 1));

        // Synthetic grid boundary only. No allocations.
        let span = 1 << 23;
        let large = workspace(span, &narrow, span, Some(0), 0, 0).unwrap();
        assert_eq!(large.block, 63);
        let queries = large.block * narrow.heads;
        assert!(u32::try_from(queries * span).is_ok());
        assert!(u32::try_from(queries * narrow.key).is_ok());

        // Short chunks, wider heads, score transforms and value-only passes retain their budgets.
        let plane = 16384 * 2 * 32;
        let chunk = workspace(64, &narrow, 16384, Some(0), plane, plane).unwrap();
        let transformed = workspace(16384, &narrow, 16384, Some(1), plane, plane).unwrap();
        let values = workspace(16384, &narrow, 16384, None, 0, plane).unwrap();
        let wider = AttendParams { key: 33, ..narrow };
        let tiled = workspace(16384, &wider, 16384, Some(0), 0, 0).unwrap();

        assert_eq!((chunk.block, chunk.group), (22, 1));
        assert!(chunk.len <= 64 * (2 * 16384 + 1) + 2 * plane);
        assert_eq!(tiled.block, 8);
        assert_eq!((transformed.block, transformed.group), (23, 1));
        assert!(values.len <= (1 << 20) + plane);
    }

    /// Dot storage tracks visible spans, independently of channel tiles and the number of blocks.
    #[test]
    fn bounded_attention_blocks() {
        let small = AttendParams {
            dtype: DType::BF16,
            heads: 4,
            key_heads: 2,
            key: 10,
            value: 9,
            scale: 0.4,
        };
        // The shared fixture exercises groups of three and two heads.
        let ragged = AttendParams {
            heads: 10,
            key_heads: 5,
            ..small
        };
        let grouped = workspace(139, &ragged, 4370, Some(0), 12000 * 50, 12000 * 45).unwrap();
        assert_eq!((grouped.block, grouped.group), (47, 3));

        let short = workspace(3, &small, 7, Some(0), 128, 256).unwrap();
        assert_eq!(short.len, 3 * 4 * (2 * 7 + 1));

        let split = workspace(131, &small, 7, Some(0), 128, 256).unwrap();
        assert_eq!(split.block, 64);
        assert_eq!(split.keys, 64 * 4 * (2 * 7 + 1));
        assert_eq!(split.values, split.keys + 128);
        assert_eq!(split.len, split.values + 256);

        let values = workspace(131, &small, 7, None, 0, 256).unwrap();
        assert_eq!(values.len, 64 * 4 * 7 + 256);
        assert_eq!(
            workspace(1000, &WIDE, 8192, Some(0), 0, 0).unwrap().block,
            4
        );
        assert_eq!(
            workspace(1000, &WIDE, 65536, Some(0), 0, 0).unwrap().block,
            1
        );
        assert_eq!(workspace(0, &small, 0, Some(0), 128, 256).unwrap().len, 0);

        // Compact carries let long dense reads cover more rows per pass.
        let plane = 65536 * 8 * 128;
        let dense = workspace(4096, &WIDE, 65536, Some(0), plane, plane).unwrap();
        assert_eq!((dense.block, dense.group), (47, 4));
        assert!(dense.len <= 8 * 32 * (2 * 65536 + 1) + 2 * plane);
        assert!(4096_usize.div_ceil(dense.block) * 8_usize.div_ceil(dense.group) < 4096 / 8);
    }
}
