//! Recover attention weights from the forward's per-head normalization, in source order.

use std::{ops::Range, ptr};

use rheon_core::{Backend, Batch as _, CacheRows, DType, Error, Result, TensorDesc, TensorView};
use rheon_layers::{
    attn::{
        AttendGradients, AttendParams, Combining, KeyedRows, ScoreStep, Sources, check_attend_back,
    },
    base::{CopyRows, load},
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

/// A row's range pairs, delimited by offsets into the same table.
fn ranges<B: Backend>(b: &B, reads: &[Vec<Range<usize>>]) -> Result<B::Buffer> {
    let mut table = vec![0u64; reads.len() + 1];
    for (row, row_reads) in reads.iter().enumerate() {
        table[row] = table.len() as u64;
        for range in row_reads {
            table.extend([range.start as u64, range.end as u64]);
        }
    }
    table[reads.len()] = table.len() as u64;
    let bytes: Vec<_> = table.into_iter().flat_map(u64::to_le_bytes).collect();
    b.upload(&TensorView::new(
        TensorDesc::new(DType::U8, [bytes.len()]),
        &bytes,
    )?)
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

/// A sequence's shared inputs. Queries, norms and dy cover the entire call, cache spans are sequence-local.
struct Read<'a, B: Backend> {
    inputs: [&'a B::Buffer; 9],
    sizes: [usize; 10],
    offsets: [usize; 3],
    scale: f32,
}

impl<B: Dispatch> Read<'_, B> {
    /// One thread per row and head for the weighted mean, then per eight gradient channels.
    fn launch(
        &self,
        b: &B,
        batch: &mut B::Batch,
        mode: usize,
        out: &B::Buffer,
        add: bool,
    ) -> Result<()> {
        let [_, _, _, rows, heads, key_heads, key, value, _, held] = self.sizes;
        let count = match mode {
            0 => rows * heads,
            1 => rows * heads * key.div_ceil(8),
            2 => held * key_heads * key.div_ceil(8),
            _ => held * key_heads * value.div_ceil(8),
        };
        if count == 0 {
            return Ok(());
        }
        let mut sizes = [0; 14];
        sizes[..9].copy_from_slice(&self.sizes[..9]);
        sizes[9] = mode;
        sizes[10] = add.into();
        sizes[11..].copy_from_slice(&self.offsets);
        b.dispatch(
            batch,
            Call {
                name: "grad_attention",
                count,
                inputs: &self.inputs,
                outputs: &[out],
                sizes: &sizes,
                scalars: &[self.scale],
            },
        )
    }
}

/// Sum dQ over keys in source order, and dK and dV over rows then heads. Neither needs a table of scores.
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
    mut gradients: AttendGradients<'_, B>,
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
            let ranges = ranges(b, &reads[at..at + seq.rows])?;

            let sizes = [
                t,
                at,
                seq.start,
                seq.rows,
                p.heads,
                p.key_heads,
                p.key,
                p.value,
                combining.steps.len(),
                held,
            ];
            let inputs = [
                q,
                keys.buffer(),
                values.as_ref().map_or(q, Rows::buffer),
                dy,
                norms,
                &ranges,
                settings,
                by_head,
                norms, // Unused by the mean and value-only passes.
            ];
            let mut read = Read {
                inputs,
                sizes,
                scale: p.scale,
                offsets: [
                    seq.first,
                    keys.start(),
                    values.as_ref().map_or(0, Rows::start),
                ],
            };
            let means;
            if scored {
                means = b.alloc_unset(&TensorDesc::new(
                    DType::U8,
                    [seq.rows.max(1), p.heads, B::NORM_BYTES],
                ))?;
                read.launch(b, batch, 0, &means, false)?;
                read.inputs[8] = &means;
            }
            if let Some(dx) = gradients.queries.as_mut() {
                read.launch(b, batch, 1, dx.out, dx.add)?;
            }
            if let Some(dx) = g.keys {
                read.launch(b, batch, 2, dx.out, dx.add)?;
            }
            if let Some(dx) = g.values {
                read.launch(b, batch, 3, dx.out, dx.add)?;
            }
            at += seq.rows;
        }
        Ok(())
    })
}
