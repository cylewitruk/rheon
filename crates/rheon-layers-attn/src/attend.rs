//! Reading of keys and values.

use std::{fmt, ops::Range};

use rheon_core::{Backend, DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_base::Unary;

use crate::{CacheRows, Sources, check_rows};

/// Sizes and settings of a [read](Attend).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads. Each is shared by as many query heads, in order.
    pub key_heads: usize,
    /// Channels of a query and of a key.
    pub key: usize,
    /// Channels of a value.
    pub value: usize,
    /// What scores are scaled by.
    pub scale: f32,
}

/// Widths of rows of heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadWidths {
    /// Of queries.
    pub queries: usize,
    /// Of keys.
    pub keys: usize,
    /// Of values.
    pub values: usize,
    /// Of what is read.
    pub read: usize,
}

impl AttendParams {
    /// Widths of rows of heads. Fails if there are none, if they are too many, or if key heads can't be shared equally.
    pub fn widths(&self) -> Result<HeadWidths> {
        let width = |heads: usize, width: usize| {
            let width = heads.checked_mul(width).filter(|&w| w > 0);
            width.ok_or_else(|| Error::Shape(format!("attention of {self:?}")))
        };
        if !self.heads.is_multiple_of(self.key_heads) {
            return Err(Error::Shape(format!("heads of {self:?}")));
        }
        Ok(HeadWidths {
            queries: width(self.heads, self.key)?,
            keys: width(self.key_heads, self.key)?,
            values: width(self.key_heads, self.value)?,
            read: width(self.heads, self.value)?,
        })
    }
}

/// A step from scores to weights, in `f32`. Buffers are `f32`, with one value per query head.
#[derive(Debug)]
pub enum ScoreStep<'a, B: Backend> {
    /// A function of each score.
    Each(Unary),
    /// Adds the head's value.
    Offset(&'a B::Buffer),
    /// Adds the head's value times how many places the key is before the row.
    Distance(&'a B::Buffer),
}

/// How scores become weights.
#[derive(Debug)]
pub struct Combining<'a, B: Backend> {
    /// What happens to each score, in order.
    pub steps: Vec<ScoreStep<'a, B>>,
    /// The head's score of nothing, which takes part in the softmax that comes then. It's after the steps.
    pub sink: Option<&'a B::Buffer>,
}

/// A way from scores to weights, made of steps.
pub trait Combine<B: Backend>: 'static {
    /// Settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer keeps for it.
    type Weights: Send + Sync;

    /// Its steps.
    fn combining<'a>(params: &Self::Params, weights: &'a Self::Weights) -> Combining<'a, B>;
}

/// A softmax over what is read.
#[derive(Clone, Copy, Debug)]
pub struct Softmax;

impl<B: Backend> Combine<B> for Softmax {
    type Params = ();
    type Weights = ();

    fn combining<'a>((): &(), (): &'a ()) -> Combining<'a, B> {
        Combining {
            steps: Vec::new(),
            sink: None,
        }
    }
}

/// A softmax that a learned score of nothing takes part in.
#[derive(Clone, Copy, Debug)]
pub struct Sink;

impl<B: Backend> Combine<B> for Sink {
    type Params = ();
    /// One per query head, `f32`.
    type Weights = B::Buffer;

    fn combining<'a>((): &(), sinks: &'a B::Buffer) -> Combining<'a, B> {
        Combining {
            steps: Vec::new(),
            sink: Some(sinks),
        }
    }
}

/// One sequence's rows of a step, and the keys and values that they may read. Those hold the same rows, of which the first is at
/// `first` in the sequence. The step's own are among them.
#[derive(Debug)]
pub struct KeyedRows<'a, B: Backend> {
    /// Place of the first row of the step.
    pub start: usize,
    /// Rows of the step.
    pub rows: usize,
    /// Place of the first key and value.
    pub first: usize,
    /// Keys, oldest first.
    pub keys: Vec<CacheRows<'a, B>>,
    /// Values, oldest first.
    pub values: Vec<CacheRows<'a, B>>,
}

/// Reading by sources `S`.
pub trait Attend<S: Sources>: Backend {
    /// Encodes `T(Σ weight · value)` for each head of each row of `queries`. Weights are the softmax of the scores
    /// `scale · (query · key)`, after the steps of `combining`, over what the row reads. Scores are `f32`. The softmax's sum, and that of
    /// values, are kept in `f32` or wider, in an order fixed by the row's reads alone. Everything is in the order of `S`, so a row is the
    /// same whatever else is in the call, and however keys and values are cut into buffers.
    #[expect(clippy::too_many_arguments, reason = "the operands of a read")]
    fn attend(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Self::Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`Attend::attend`] call, before anything is encoded. Returns what each row reads, as places among its
/// sequence's keys.
pub fn check_attend<S: Sources, B: Backend>(
    params: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, B>,
    queries: &B::Buffer,
    sequences: &[KeyedRows<'_, B>],
    out: &B::Buffer,
) -> Result<Vec<Vec<Range<usize>>>> {
    let held = check_read(params, combining, queries, sequences, out)?;
    let mut all = Vec::with_capacity(held.len());
    for (s, &held) in sequences.iter().zip(&held) {
        for row in 0..s.rows {
            let place = s.start + row;
            let mut reads = Vec::new();
            S::reads(sources, place, &mut reads);
            // Nothing is nowhere.
            reads.retain(|range| !range.is_empty());
            for range in &mut reads {
                let within = |place: usize| place.checked_sub(s.first).filter(|&at| at <= held);
                let (Some(start), Some(end)) = (within(range.start), within(range.end)) else {
                    return Err(Error::Shape(format!(
                        "row {place} reads {range:?} of {held} rows from {}",
                        s.first
                    )));
                };
                *range = start..end;
            }
            all.push(reads);
        }
    }
    Ok(all)
}

/// Checks the sizes of a read, its queries, output, steps and each sequence's keys and values. Returns how many keys each sequence has.
fn check_read<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    queries: &B::Buffer,
    sequences: &[KeyedRows<'_, B>],
    out: &B::Buffer,
) -> Result<Vec<usize>> {
    let p = params;
    let w = p.widths()?;
    let rows = TensorDesc::count_rows(p.dtype, w.queries, queries.byte_len())?;
    TensorDesc::new(p.dtype, [rows, w.read]).check_bytes(out.byte_len())?;
    let per_head = combining.steps.iter().filter_map(|step| match step {
        ScoreStep::Each(_) => None,
        ScoreStep::Offset(buffer) | ScoreStep::Distance(buffer) => Some(*buffer),
    });
    for buffer in per_head.chain(combining.sink) {
        TensorDesc::new(DType::F32, [p.heads]).check_bytes(buffer.byte_len())?;
    }
    let total = sequences.iter().try_fold(0_usize, |all, s| {
        s.start.checked_add(s.rows)?;
        all.checked_add(s.rows)
    });
    if total != Some(rows) {
        return Err(Error::Shape(format!(
            "{total:?} rows of sequences for {rows} rows"
        )));
    }
    let held = sequences.iter().map(|s| {
        let held = check_rows(p.dtype, &s.keys, w.keys)?;
        if check_rows(p.dtype, &s.values, w.values)? == held {
            Ok(held)
        } else {
            Err(Error::Shape("keys and values of other rows".into()))
        }
    });
    held.collect()
}

/// A place that a row of picks doesn't name: what follows its last pick. So the last place that a pick can name is `u32::MAX - 1`.
pub const UNPICKED: u32 = u32::MAX;

/// Reading the rows that each row of a step picks, as an index on the device chose them.
pub trait AttendPicked: Backend {
    /// As [`Attend::attend`], where each row reads the places that its row of `picks` names, `width` of them, little-endian `u32`:
    /// ascending places of its sequence, from its first key through its own place, then [`UNPICKED`] to the end of the row. A row of
    /// picks that names another place fails the batch.
    #[expect(clippy::too_many_arguments, reason = "the operands of a read")]
    fn attend_picked(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &Self::Buffer,
        sequences: &[KeyedRows<'_, Self>],
        picks: (&Self::Buffer, usize),
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`AttendPicked::attend_picked`] call, before anything is encoded. Returns the number of rows.
pub fn check_attend_picked<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    queries: &B::Buffer,
    sequences: &[KeyedRows<'_, B>],
    (picks, width): (&B::Buffer, usize),
    out: &B::Buffer,
) -> Result<usize> {
    check_read(params, combining, queries, sequences, out)?;
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    if width == 0 {
        return Err(Error::Shape("rows that pick nothing".into()));
    }
    TensorDesc::new(DType::U32, [rows, width]).check_bytes(picks.byte_len())?;
    Ok(rows)
}
