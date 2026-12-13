//! Reading of keys and values.

use std::{fmt, ops::Range};

use rheon_core::{Backend, DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};

use crate::{
    attn::{CacheRows, Sources, check_rows},
    base::{Contribution, Unary},
};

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
    /// How weights meet values.
    pub weighting: Weighting,
}

/// How a read's weights meet its values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weighting {
    /// The softmax and its products in `f32` or wider, in an order fixed by the row's reads alone.
    #[default]
    Wide,
    /// An online softmax over a row's picks in blocks of `slots` slots, in order, all in `f32`, for each head: from `m = -10^30` and
    /// sums `D = 0` and `N = 0`, each block's `m' = max(m, its largest score)`, `a = exp(m - m')` and each pick's `e = exp(score -
    /// m')`, then `D = a · D + Σ e`, the block's sum taken first, and `N = a · N + Σ round(e) · value`, each `e` rounded to `rounded`;
    /// then `D += exp(sink - m)` once, and the output `T(N / D)`. A row's slots are its sources in order, each its picks' width: its
    /// picks, then empty slots, which weigh nothing. A row with no pick gives zeros. Read only by [`AttendPicked`].
    Blocks {
        /// Slots of a block, above 0.
        slots: usize,
        /// What each weight is rounded to for its product with a value: a float.
        rounded: DType,
    },
}

/// Fails unless `combining` reads `Wide`, for a read that has no other way.
fn wide_only<B: Backend>(combining: &Combining<'_, B>) -> Result<()> {
    match combining.weighting {
        Weighting::Wide => Ok(()),
        Weighting::Blocks { .. } => Err(Error::Unsupported(
            "weights in blocks of a read other than by picks",
        )),
    }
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
            weighting: Weighting::Wide,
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
            weighting: Weighting::Wide,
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
    wide_only(combining)?;
    let (rows, held) = check_read(params, combining, queries, sequences)?;
    TensorDesc::new(params.dtype, [rows, params.widths()?.read]).check_bytes(out.byte_len())?;
    reads::<S, B>(sources, sequences, &held)
}

/// What each row of `sequences` reads, as places among its sequence's keys, of which it has `held`.
fn reads<S: Sources, B: Backend>(
    sources: &S::Params,
    sequences: &[KeyedRows<'_, B>],
    held: &[usize],
) -> Result<Vec<Vec<Range<usize>>>> {
    let mut all = Vec::with_capacity(held.len());
    for (s, &held) in sequences.iter().zip(held) {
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

/// Checks the sizes of a read, its queries, steps and each sequence's keys and values. Returns how many rows it has, and how many keys
/// each sequence has.
fn check_read<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    queries: &B::Buffer,
    sequences: &[KeyedRows<'_, B>],
) -> Result<(usize, Vec<usize>)> {
    let p = params;
    let w = p.widths()?;
    let rows = TensorDesc::count_rows(p.dtype, w.queries, queries.byte_len())?;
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
    Ok((rows, held.collect::<Result<_>>()?))
}

/// The gradients of one sequence's keys and values that are asked for, `f32`: a row for each key [`KeyedRows`] holds, in its order.
#[derive(Debug)]
pub struct KeyedGradients<'a, B: Backend> {
    /// Of keys, `[held, key heads · key]`.
    pub keys: Option<Contribution<'a, B>>,
    /// Of values, `[held, key heads · value]`.
    pub values: Option<Contribution<'a, B>>,
}

/// The gradients a read's backward gives, of those asked for.
#[derive(Debug)]
pub struct AttendGradients<'a, B: Backend> {
    /// Of the queries, `f32`, as they are laid out.
    pub queries: Option<Contribution<'a, B>>,
    /// Of each sequence's keys and values.
    pub sequences: Vec<KeyedGradients<'a, B>>,
}

/// The gradients of [`Attend`]'s reads. A training forward writes each row's and head's normalization, from which the backward makes
/// the weights again, one key at a time.
pub trait AttendBack<S: Sources>: Attend<S> {
    /// How this backend lays out the normalizations of `rows` rows: what its backward needs to make each weight again as its forward
    /// made it, the largest score (the sink's included) and the softmax's sum, in the form its arithmetic keeps them.
    fn norms(&self, params: &AttendParams, rows: usize) -> TensorDesc;

    /// Encodes [`Attend::attend`], its `out` the same bytes, and writes each row's and head's normalization into `norms`, laid out
    /// as [`norms`](Self::norms) says. A row that reads nothing and has no sink has no weights, and reads zeros; one whose scores
    /// and sink are all `-∞` reads `NaN`, as the reference's softmax gives.
    #[expect(clippy::too_many_arguments, reason = "the operands of a read")]
    fn attend_normalized(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Self::Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Self::Buffer,
        norms: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes the gradients asked for of the forward's queries, keys and values from `dy`, `f32` rows as [`Attend::attend`]'s output
    /// is laid out, its rounding passed through. `saved` are the forward's queries and `norms`. Each weight is made again from its
    /// score and the row's normalization, and no row of them is kept. A score's gradient goes back through the steps in reverse, none
    /// through a step where it stops. A query's gradient sums over what its row reads, in order; a key's and a value's over the call's
    /// rows in order and the heads that share it in order. No gradient goes to the steps' or the sink's values.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a read's backward"
    )]
    fn attend_back(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        saved: [&Self::Buffer; 2],
        sequences: &[KeyedRows<'_, Self>],
        dy: &Self::Buffer,
        gradients: AttendGradients<'_, Self>,
    ) -> Result<()>;
}

/// Checks the sizes of an [`AttendBack::attend_back`] call, before anything is encoded, its norms against `norms`, their layout for a
/// number of rows. Returns what each row reads, as places among its sequence's keys.
#[expect(
    clippy::too_many_arguments,
    reason = "the operands of a read's backward"
)]
pub fn check_attend_back<S: Sources, B: Backend>(
    params: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, B>,
    [queries, norms]: [&B::Buffer; 2],
    sequences: &[KeyedRows<'_, B>],
    dy: &B::Buffer,
    gradients: &AttendGradients<'_, B>,
    layout: impl FnOnce(usize) -> TensorDesc,
) -> Result<Vec<Vec<Range<usize>>>> {
    wide_only(combining)?;
    let (rows, held) = check_read(params, combining, queries, sequences)?;
    let w = params.widths()?;
    layout(rows).check_bytes(norms.byte_len())?;
    let f32s = |shape: [usize; 2], buffer: Option<&Contribution<'_, B>>| {
        let len = buffer.map(|c| c.out.byte_len());
        len.map_or(Ok(()), |len| {
            TensorDesc::new(DType::F32, shape).check_bytes(len)
        })
    };
    TensorDesc::new(DType::F32, [rows, w.read]).check_bytes(dy.byte_len())?;
    f32s([rows, w.queries], gradients.queries.as_ref())?;
    if gradients.sequences.len() != sequences.len() {
        return Err(Error::Shape(format!(
            "gradients of {} sequences for {}",
            gradients.sequences.len(),
            sequences.len()
        )));
    }
    for (g, &held) in gradients.sequences.iter().zip(&held) {
        f32s([held, w.keys], g.keys.as_ref())?;
        f32s([held, w.values], g.values.as_ref())?;
    }
    reads::<S, B>(sources, sequences, &held)
}

/// A place that a row of picks doesn't name: what follows its last pick. So the last place that a pick can name is `u32::MAX - 1`.
pub const UNPICKED: u32 = u32::MAX;

/// One source that a step's rows read by picks: each sequence's keys and values in it, and each row's picks there.
#[derive(Debug)]
pub struct PickedSource<'a, B: Backend> {
    /// Each sequence's rows of the step, as every source has them, and its keys and values in this source.
    pub sequences: &'a [KeyedRows<'a, B>],
    /// Each row's picks, `width` of them, little-endian `u32`: ascending places of this source, from its first key through the row's
    /// own place, then [`UNPICKED`] to the end of the row. Which places a row may see is for what makes the picks to say: such as
    /// entries that stand for blocks of rows, of which a row sees those whose blocks it has passed. A read checks only that a pick
    /// is held and not after the row.
    pub picks: (&'a B::Buffer, usize),
}

/// Reading the rows that each row of a step picks, as an index on the device chose them.
pub trait AttendPicked: Backend {
    /// As [`Attend::attend`], where each row reads the places that its row of picks names in each of `sources`: those of the first
    /// source, then the second's, and so on, in one softmax, its weights as `combining`'s [`Weighting`] says. A row that reads nothing
    /// gives zeros. A row of picks that names another place fails the batch.
    fn attend_picked(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &Self::Buffer,
        sources: &[PickedSource<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`AttendPicked::attend_picked`] call, before anything is encoded: at least one source, each of the same rows
/// of the same sequences. Returns the number of rows.
pub fn check_attend_picked<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    queries: &B::Buffer,
    sources: &[PickedSource<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    if let Weighting::Blocks { slots, rounded } = combining.weighting {
        let float = matches!(rounded, DType::F32 | DType::F16 | DType::BF16);
        if slots == 0 || !float {
            return Err(Error::InvalidConfig(format!(
                "weights in blocks of {slots} slots, rounded to {rounded:?}"
            )));
        }
    }
    let first = sources
        .first()
        .ok_or_else(|| Error::Shape("a read of no sources".into()))?;
    let spans = |source: &PickedSource<'_, B>| -> Vec<(usize, usize)> {
        source.sequences.iter().map(|s| (s.start, s.rows)).collect()
    };
    let mut rows = 0;
    for source in sources {
        if spans(source) != spans(first) {
            return Err(Error::Shape(
                "sources of a read with other rows of the step".into(),
            ));
        }
        (rows, _) = check_read(params, combining, queries, source.sequences)?;
        let (picks, width) = source.picks;
        if width == 0 {
            return Err(Error::Shape("rows that pick nothing".into()));
        }
        TensorDesc::new(DType::U32, [rows, width]).check_bytes(picks.byte_len())?;
    }
    TensorDesc::new(params.dtype, [rows, params.widths()?.read]).check_bytes(out.byte_len())?;
    Ok(rows)
}
