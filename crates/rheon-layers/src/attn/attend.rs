//! Reading of keys and values.

use std::{collections::TryReserveError, fmt, iter, ops::Range};

use rheon_core::{Backend, DType, Error, Profile, Result, TensorDesc, backend::DeviceBuffer as _};

use crate::{
    attn::{CacheRows, Sources, check_rows},
    base::{Contribution, Unary},
};

/// Read operands, weights and pick ranges rejected before attention.
#[derive(Debug, thiserror::Error)]
pub enum AttendError {
    /// Invalid head dimensions.
    #[error("attention of {params:?}")]
    Dimensions {
        /// Supplied settings.
        params: AttendParams,
    },
    /// Projected head widths overflow.
    #[error("heads of {params:?}")]
    HeadWidths {
        /// Supplied settings.
        params: AttendParams,
    },
    /// This read accepts only wide weights.
    #[error("weights other than wide, of a read other than by picks")]
    Weighting,
    /// The requested range lies outside the cache.
    #[error("row {place} reads {range:?} of {held} rows from {first}")]
    CacheRange {
        /// Query position.
        place: usize,
        /// Requested range.
        range: Range<usize>,
        /// Available rows.
        held: usize,
        /// First retained position.
        first: usize,
    },
    /// The sequence spans do not cover the query rows.
    #[error("{total:?} rows of sequences for {rows} rows")]
    Sequences {
        /// Combined row count.
        total: Option<usize>,
        /// Number of rows.
        rows: usize,
    },
    /// Key and value row counts differ.
    #[error("{keys} key rows for {values} value rows")]
    KeyValues {
        /// Keys.
        keys: usize,
        /// Number of values.
        values: usize,
    },
    /// The gradient count differs from the sequence count.
    #[error("gradients of {actual} sequences for {expected}")]
    Gradients {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The number of picks overflows.
    #[error("{rows} rows of {width} picks exceed the address space")]
    PickCount {
        /// Number of rows.
        rows: usize,
        /// Row width.
        width: usize,
    },
    /// The pick buffer cannot be reserved.
    #[error("cannot reserve {count} picks")]
    Allocation {
        /// Number of entries.
        count: usize,
        /// Original failure.
        source: TryReserveError,
    },
    /// A place collides with the missing-pick sentinel.
    #[error("pick range ending at {end} exceeds the index space")]
    PickIndex {
        /// Exclusive end.
        end: usize,
    },
    /// Weight blocks need a positive width and a floating-point type.
    #[error("weights in blocks of {slots} slots, rounded to {rounded:?}")]
    BlockWeights {
        /// Number of slots.
        slots: usize,
        /// Rounding type.
        rounded: DType,
    },
    /// The read has no sources.
    #[error("a read of no sources")]
    NoSources,
    /// The query slice exceeds its buffer.
    #[error("rows {start} + {rows} of {all} queries")]
    Queries {
        /// Starting offset.
        start: usize,
        /// Number of rows.
        rows: usize,
        /// Available query rows.
        all: usize,
    },
    /// Sources disagree on the rows of the step.
    #[error("sources of a read with other rows of the step")]
    SourceRows,
    /// A row has no picks.
    #[error("rows that pick nothing")]
    ZeroWidth,
    /// The combined slot count overflows.
    #[error("{rows} rows of sources of {slots} + {width} slots")]
    Slots {
        /// Number of rows.
        rows: usize,
        /// Number of slots.
        slots: usize,
        /// Row width.
        width: usize,
    },
    /// A pick block is empty.
    #[error("picks in blocks of no places")]
    EmptyBlock,
    /// Each row needs a range.
    #[error("{actual} ranges of {expected} rows")]
    Ranges {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// A range exceeds its row or width.
    #[error("row {place} reads {range:?} of {width} places at most")]
    ReadRange {
        /// Query position.
        place: usize,
        /// Requested range.
        range: Range<usize>,
        /// Row width.
        width: usize,
    },
    /// Latent reads require one source.
    #[error("a latent read of {count} sources")]
    LatentSources {
        /// Number of entries.
        count: usize,
    },
    /// Key and value heads cannot be shared.
    #[error("latent attention needs one shared key and value head, got {params:?}")]
    LatentHeads {
        /// Supplied settings.
        params: AttendParams,
    },
    /// The latent read has a sink or score steps.
    #[error("a latent read with a sink or steps")]
    LatentCombining,
    /// The latent cache starts after the first place.
    #[error("a latent read of keys from place {first}")]
    LatentStart {
        /// First retained position.
        first: usize,
    },
    /// Keys and values use different cache rows.
    #[error("a latent read of keys other than its values")]
    LatentValues,
    /// Read lengths do not fit the listed picks.
    #[error("read lengths {lengths:?} of {rows} rows of {width} picks")]
    Lengths {
        /// Read lengths per row.
        lengths: Vec<usize>,
        /// Number of rows.
        rows: usize,
        /// Row width.
        width: usize,
    },
    /// Staged weighting requires row lengths.
    #[error("a staged read without its rows' lengths")]
    MissingLengths,
    /// Only staged weighting accepts row lengths.
    #[error("read lengths of a read other than staged")]
    UnexpectedLengths,
}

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
            width.ok_or_else(|| Error::mismatch(AttendError::Dimensions { params: *self }))
        };
        if !self.heads.is_multiple_of(self.key_heads) {
            return Err(Error::mismatch(AttendError::HeadWidths { params: *self }));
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
    /// then `D += exp(sink - m)` once, and the output `T(N / D)`. A row's slots are its sources in order, each its width: its reads,
    /// then empty slots, which weigh nothing. A row that reads nothing gives zeros. Read only by [`AttendPicked`].
    Blocks {
        /// Slots of a block, above 0.
        slots: usize,
        /// What each weight is rounded to for its product with a value: a float.
        rounded: DType,
    },
    /// Of each head of a row, in `f32`: each query channel times the scale, scores, their softmax, and its products with the values,
    /// summed from `+0`; then rounded once. Sums go over the row's reads in their order, in partial sums that a backend may keep and
    /// combine (such as a SIMD group's), as the row's reads alone decide. `profile` is the arithmetic it stands for. Read only by
    /// [`AttendPicked`], of a [latent read](AttendPicked#latent-reads).
    Once {
        /// Whose arithmetic it stands for.
        profile: Profile,
    },
    /// As [`Once`](Self::Once), rounded to `T` at each stage, as a replay of products at each row's own count of reads: query channels
    /// `T(T(scale) · q)`, scores `T(q · k)`, weights `T(softmax)`, then `T(Σ weight · value)`. Read only by [`AttendPicked`], of a
    /// [latent read](AttendPicked#latent-reads) that gives each row's read length.
    Staged,
}

impl Weighting {
    /// Whether it is one of a latent read's.
    const fn latent(self) -> bool {
        matches!(self, Self::Once { .. } | Self::Staged)
    }
}

/// Fails unless `combining` reads `Wide`, for a read that has no other way.
fn wide_only<B: Backend>(combining: &Combining<'_, B>) -> Result<()> {
    match combining.weighting {
        Weighting::Wide => Ok(()),
        Weighting::Blocks { .. } | Weighting::Once { .. } | Weighting::Staged => {
            Err(Error::capability(AttendError::Weighting))
        }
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
    let rows = TensorDesc::count_rows(params.dtype, params.widths()?.queries, queries.byte_len())?;
    let held = check_read(params, combining, rows, sequences)?;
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
                *range = held_range(range, place, s.first, held)?;
            }
            all.push(reads);
        }
    }
    Ok(all)
}

/// `range`, places that the row at `place` reads, as places among its sequence's `held` keys, of which the first is at `first`. Fails
/// unless they are all held.
fn held_range(
    range: &Range<usize>,
    place: usize,
    first: usize,
    held: usize,
) -> Result<Range<usize>> {
    let within = |place: usize| place.checked_sub(first).filter(|&at| at <= held);
    match (within(range.start), within(range.end)) {
        (Some(start), Some(end)) => Ok(start..end),
        _ => Err(Error::mismatch(AttendError::CacheRange {
            place,
            range: range.clone(),
            held,
            first,
        })),
    }
}

/// Checks the sizes of a read of `rows` rows, its steps and each sequence's keys and values. Returns how many keys each sequence has.
fn check_read<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    rows: usize,
    sequences: &[KeyedRows<'_, B>],
) -> Result<Vec<usize>> {
    let p = params;
    let w = p.widths()?;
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
        return Err(Error::mismatch(AttendError::Sequences { total, rows }));
    }
    let held = sequences.iter().map(|s| {
        let held = check_rows(p.dtype, &s.keys, w.keys)?;
        let values = check_rows(p.dtype, &s.values, w.values)?;
        if values == held {
            Ok(held)
        } else {
            Err(Error::mismatch(AttendError::KeyValues {
                keys: held,
                values,
            }))
        }
    });
    held.collect()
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
    let w = params.widths()?;
    let rows = TensorDesc::count_rows(params.dtype, w.queries, queries.byte_len())?;
    let held = check_read(params, combining, rows, sequences)?;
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
        return Err(Error::mismatch(AttendError::Gradients {
            actual: gradients.sequences.len(),
            expected: sequences.len(),
        }));
    }
    for (g, &held) in gradients.sequences.iter().zip(&held) {
        f32s([held, w.keys], g.keys.as_ref())?;
        f32s([held, w.values], g.values.as_ref())?;
    }
    reads::<S, B>(sources, sequences, &held)
}

/// A place that a row of picks doesn't name: what follows its last pick. So the last place that a pick can name is `u32::MAX - 1`.
pub const UNPICKED: u32 = u32::MAX;

/// The order of a row's picks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PickOrder {
    /// Ascending places.
    #[default]
    Ascending,
    /// Whole blocks of `block` places, each the run from a multiple of `block`, in any order and each once; then places of the row's
    /// unfinished block, ascending.
    Blocks {
        /// Places of a block, above 0.
        block: usize,
    },
}

/// A sparse attention row has invalid picks.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum PickError {
    /// The row length disagrees with its picks.
    #[error("row {place} reads {length} of {actual} picks")]
    Length {
        /// Query row.
        place: usize,
        /// Length in elements.
        length: usize,
        /// Observed value.
        actual: usize,
    },
    /// The key is absent or in the future.
    #[error("row {place} picks {pick} with {held} keys starting at {first}")]
    Pick {
        /// Query row.
        place: usize,
        /// Selected key.
        pick: u32,
        /// First retained key.
        first: usize,
        /// Number of retained keys.
        held: usize,
    },
    /// A pick follows the end marker.
    #[error("row {place} picks after its last")]
    Trailing {
        /// Query row.
        place: usize,
    },
    /// Picks violate the required order or contain duplicates.
    #[error("row {place} picks {places:?}, not each once in {order:?}")]
    Order {
        /// Query row.
        place: usize,
        /// Keys in pick order.
        places: Vec<usize>,
        /// Required pick order.
        order: PickOrder,
    },
}

impl PickOrder {
    /// Validates one padded row and returns the absolute key positions in pick order.
    pub fn validate_row(
        self,
        mut words: impl Iterator<Item = u32>,
        place: usize,
        first: usize,
        held: usize,
    ) -> Result<Vec<usize>> {
        let mut places: Vec<usize> = Vec::new();
        for pick in words.by_ref().take_while(|&p| p != UNPICKED) {
            let at = usize::try_from(pick).ok();
            let fits = |p: &usize| p.checked_sub(first).is_some_and(|i| i < held) && *p <= place;
            let Some(at) = at.filter(fits) else {
                return Err(Error::mismatch(PickError::Pick {
                    place,
                    pick,
                    first,
                    held,
                }));
            };
            places.push(at);
        }

        if words.any(|p| p != UNPICKED) {
            return Err(Error::mismatch(PickError::Trailing { place }));
        }
        if !self.holds(&places, place) {
            return Err(Error::mismatch(PickError::Order {
                place,
                places,
                order: self,
            }));
        }

        Ok(places)
    }

    /// Whether `places`, a row's picks before its first [`UNPICKED`], none after the row's `place`, are in this order, each once. Blocks'
    /// ids are compared pairwise.
    pub fn holds(self, places: &[usize], place: usize) -> bool {
        let block = match self {
            Self::Ascending => return places.is_sorted_by(|a, b| a < b),
            Self::Blocks { block: 0 } => return false,
            Self::Blocks { block } => block,
        };
        let (blocks, tail) = places.split_at(places.len() / block * block);
        let firsts = || blocks.iter().step_by(block);
        let whole = blocks.chunks_exact(block).all(|run| {
            let first = run[0];
            first.is_multiple_of(block) && run.iter().zip(first..).all(|(&p, want)| p == want)
        });
        let once = firsts()
            .enumerate()
            .all(|(i, first)| firsts().take(i).all(|other| other != first));
        // The rest is of the row's unfinished block.
        let unfinished = (place + 1) / block * block;
        let rest = tail.iter().all(|&p| p >= unfinished) && tail.is_sorted_by(|a, b| a < b);
        whole && once && rest
    }
}

/// One source that a step's rows read by picks: each sequence's keys and values in it, and what each row reads there.
#[derive(Debug)]
pub struct PickedSource<'a, B: Backend> {
    /// Each sequence's rows of the step, as every source has them, and its keys and values in this source.
    pub sequences: &'a [KeyedRows<'a, B>],
    /// What each row reads, in one form for all of the call's rows.
    pub reads: PickedReads<'a, B>,
}

/// What each row of a call reads of a source: places, each of its first key or later and at most the row's own, as many as the source's
/// width at most.
#[derive(Debug)]
pub enum PickedReads<'a, B: Backend> {
    /// Places that the device holds, as another op wrote them. A read checks, when its batch runs, only that each pick is held, not
    /// after the row and named once, and that the picks are in `order`; a wrong row fails the batch. Which places a row may see is for
    /// what makes the picks to say: such as entries that stand for blocks of rows, of which a row sees those whose blocks it has passed.
    Listed {
        /// Each of the step's rows' picks, `width` of them, little-endian `u32`, the call's from its first row of the step's: places in
        /// `order`, then [`UNPICKED`] to the end of the row.
        picks: (&'a B::Buffer, usize),
        /// The order of each row's picks.
        order: PickOrder,
        /// Each of the call's rows' count of picks before its first [`UNPICKED`], given by the host: only and always of a
        /// [`Weighting::Staged`] read, whose products are as wide. A row whose count differs fails the batch before it reads.
        lengths: Option<&'a [usize]>,
    },
    /// One range of places a row, ascending, that the host knows: of each of the call's rows, from its first. Checked before anything
    /// is recorded. A [`Weighting::Staged`] read's products are as wide as each range.
    Ranges {
        /// Each of the call's rows' range.
        rows: &'a [Range<usize>],
        /// Places a row reads at most, above 0: its slots, as listed picks' width.
        width: usize,
    },
}

impl<B: Backend> PickedReads<'_, B> {
    /// Places a row reads at most.
    pub const fn width(&self) -> usize {
        match self {
            Self::Listed { picks, .. } => picks.1,
            Self::Ranges { width, .. } => *width,
        }
    }
}

impl<'a, B: Backend> PickedSource<'a, B> {
    /// A source whose rows of picks are ascending, without read lengths.
    pub const fn ascending(
        sequences: &'a [KeyedRows<'a, B>],
        picks: (&'a B::Buffer, usize),
    ) -> Self {
        Self {
            sequences,
            reads: PickedReads::Listed {
                picks,
                order: PickOrder::Ascending,
                lengths: None,
            },
        }
    }

    /// A source whose call's rows read `rows`, one range each, `width` places at most.
    pub const fn ranges(
        sequences: &'a [KeyedRows<'a, B>],
        rows: &'a [Range<usize>],
        width: usize,
    ) -> Self {
        Self {
            sequences,
            reads: PickedReads::Ranges { rows, width },
        }
    }
}

/// Rows of picks of `rows`, each at most `width` long, `width` words each: each range's places, ascending, then [`UNPICKED`]. Fails if
/// a place isn't below [`UNPICKED`], or if memory can't hold the words. For a backend that reads ranges as picks.
pub fn range_picks(rows: &[Range<usize>], width: usize) -> Result<Vec<u32>> {
    let too_many = || {
        Error::capability(AttendError::PickCount {
            rows: rows.len(),
            width,
        })
    };
    let mut words = Vec::new();
    let count = rows.len().checked_mul(width).ok_or_else(too_many)?;
    words
        .try_reserve_exact(count)
        .map_err(|source| Error::capability(AttendError::Allocation { count, source }))?;
    for range in rows {
        // Places end where a `u32` does, so the last is below `UNPICKED`; an empty range names none.
        if !range.is_empty() {
            let Ok(end) = u32::try_from(range.end) else {
                return Err(Error::capability(AttendError::PickIndex { end: range.end }));
            };
            let start = u32::try_from(range.start).map_or(end, |start| start.min(end));
            words.extend(start..end);
        }
        words.extend(iter::repeat_n(UNPICKED, width.saturating_sub(range.len())));
    }
    Ok(words)
}

/// Reading the rows that each row of a step picks, as an index on the device chose them.
///
/// # Latent reads
///
/// [`Weighting::Once`] and [`Weighting::Staged`] read one source of one key head, whose keys are its values: each sequence's keys and
/// values are the same rows of the same buffers, as wide, from its first place. They have no sink and no steps. Any other read of them
/// is refused.
pub trait AttendPicked: Backend {
    /// As [`Attend::attend`], where each row reads the places that each of `sources` gives it: those of the first source, then the
    /// second's, and so on, in one softmax, its weights as `combining`'s [`Weighting`] says. The call's rows are `queries`' rows, rows
    /// `queries.start..` of the step's: of `queries`, of each source's listed picks and of `out`, which hold as many, so that a call
    /// reads and writes its part of buffers of all of them; ranges and read lengths are the call's own. A row that reads nothing gives
    /// zeros. A row of picks that names another place, or not in its order, fails the batch; a range that does is refused.
    fn attend_picked(
        &self,
        batch: &mut Self::Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`AttendPicked::attend_picked`] call, before anything is encoded: at least one source, each of the same rows
/// of the same sequences, each source's ranges, its widths in all, and a [latent read](AttendPicked#latent-reads)'s limits. Returns the
/// number of the call's rows.
pub fn check_attend_picked<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    queries: &CacheRows<'_, B>,
    sources: &[PickedSource<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    if let Weighting::Blocks { slots, rounded } = combining.weighting {
        let float = matches!(rounded, DType::F32 | DType::F16 | DType::BF16);
        if slots == 0 || !float {
            return Err(Error::request(AttendError::BlockWeights { slots, rounded }));
        }
    }
    let first = sources
        .first()
        .ok_or_else(|| Error::mismatch(AttendError::NoSources))?;
    if combining.weighting.latent() {
        check_latent_read(params, combining, sources)?;
    }

    // The call's rows, of buffers of the step's.
    let w = params.widths()?;
    let rows = queries.rows;
    let all = TensorDesc::count_rows(params.dtype, w.queries, queries.buffer.byte_len())?;
    if queries.start.checked_add(rows).is_none_or(|end| end > all) {
        return Err(Error::mismatch(AttendError::Queries {
            start: queries.start,
            rows,
            all,
        }));
    }
    TensorDesc::new(params.dtype, [all, w.read]).check_bytes(out.byte_len())?;

    let spans = |source: &PickedSource<'_, B>| -> Vec<(usize, usize)> {
        source.sequences.iter().map(|s| (s.start, s.rows)).collect()
    };
    let mut slots = 0_usize;
    for source in sources {
        if spans(source) != spans(first) {
            return Err(Error::mismatch(AttendError::SourceRows));
        }
        let held = check_read(params, combining, rows, source.sequences)?;
        let width = source.reads.width();
        if width == 0 {
            return Err(Error::mismatch(AttendError::ZeroWidth));
        }
        // A row's slots, and those of all the call's rows, are sizes.
        slots = slots
            .checked_add(width)
            .filter(|&slots| slots.checked_mul(rows.max(1)).is_some())
            .ok_or_else(|| Error::mismatch(AttendError::Slots { rows, slots, width }))?;
        match source.reads {
            PickedReads::Listed {
                picks: (picks, _),
                order,
                lengths,
            } => {
                TensorDesc::new(DType::U32, [all, width]).check_bytes(picks.byte_len())?;
                if order == (PickOrder::Blocks { block: 0 }) {
                    return Err(Error::request(AttendError::EmptyBlock));
                }
                check_lengths(combining.weighting, lengths, width, rows)?;
            }
            PickedReads::Ranges { rows: ranges, .. } => {
                check_ranges(source.sequences, &held, ranges, width)?;
            }
        }
    }
    Ok(rows)
}

/// Fails unless `ranges` has one range a row of `sequences`, each ascending, of places it holds (`held` of each sequence), none after
/// its row, and at most `width` long.
fn check_ranges<B: Backend>(
    sequences: &[KeyedRows<'_, B>],
    held: &[usize],
    ranges: &[Range<usize>],
    width: usize,
) -> Result<()> {
    let places = sequences.iter().zip(held).flat_map(|(s, &held)| {
        (s.start..s.start + s.rows).map(move |place| (place, s.first, held))
    });
    if ranges.len() != places.clone().count() {
        return Err(Error::mismatch(AttendError::Ranges {
            actual: ranges.len(),
            expected: places.count(),
        }));
    }
    for (range, (place, first, held)) in ranges.iter().zip(places) {
        if range.start > range.end || range.end > place + 1 || range.len() > width {
            return Err(Error::mismatch(AttendError::ReadRange {
                place,
                range: range.clone(),
                width,
            }));
        }
        held_range(range, place, first, held)?;
    }
    Ok(())
}

/// Fails unless `sources` are a [latent read](AttendPicked#latent-reads)'s.
fn check_latent_read<B: Backend>(
    params: &AttendParams,
    combining: &Combining<'_, B>,
    sources: &[PickedSource<'_, B>],
) -> Result<()> {
    let refused = |reason| Err(Error::capability(reason));
    if sources.len() != 1 {
        return refused(AttendError::LatentSources {
            count: sources.len(),
        });
    }
    if params.key_heads != 1 || params.key != params.value {
        return refused(AttendError::LatentHeads { params: *params });
    }
    if combining.sink.is_some() || !combining.steps.is_empty() {
        return refused(AttendError::LatentCombining);
    }
    for s in sources[0].sequences {
        if s.first != 0 {
            return refused(AttendError::LatentStart { first: s.first });
        }
        let same = |a: &CacheRows<'_, B>, b: &CacheRows<'_, B>| {
            a.buffer.id() == b.buffer.id() && (a.start, a.rows) == (b.start, b.rows)
        };
        let keyed =
            s.keys.len() == s.values.len() && s.keys.iter().zip(&s.values).all(|(k, v)| same(k, v));
        if !keyed {
            return refused(AttendError::LatentValues);
        }
    }
    Ok(())
}

/// Fails unless listed picks of `width` a row give a read length for each of `rows` rows, each at most `width`, if and only if they
/// are weighed `Staged`.
fn check_lengths(
    weighting: Weighting,
    lengths: Option<&[usize]>,
    width: usize,
    rows: usize,
) -> Result<()> {
    match (weighting, lengths) {
        (Weighting::Staged, Some(lengths)) => {
            if lengths.len() != rows || lengths.iter().any(|&length| length > width) {
                return Err(Error::mismatch(AttendError::Lengths {
                    lengths: lengths.to_vec(),
                    rows,
                    width,
                }));
            }
            Ok(())
        }
        (Weighting::Staged, None) => Err(Error::request(AttendError::MissingLengths)),
        (_, Some(_)) => Err(Error::request(AttendError::UnexpectedLengths)),
        (_, None) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, error::Error as _, ops::Range, slice};

    use rheon_core::Error;

    use super::{AttendError, PickOrder, UNPICKED, range_picks};

    #[test]
    fn ranges_are_picks_of_their_places() {
        let picks = range_picks(&[0..3, 5..5, 7..8], 4).unwrap();
        let unpicked = UNPICKED;
        assert_eq!(
            picks,
            [
                0, 1, 2, unpicked, unpicked, unpicked, unpicked, unpicked, 7, unpicked, unpicked,
                unpicked
            ]
        );

        // The last place a pick can name is below `UNPICKED`, which marks no place.
        let last = UNPICKED as usize;
        let rows = [last - 2..last - 1, last - 1..last];
        assert_eq!(range_picks(&rows, 1).unwrap(), [UNPICKED - 2, UNPICKED - 1]);
        assert!(range_picks(&[0..1, last..last + 1], 1).is_err());
        assert_eq!(
            range_picks(&[last + 1..last + 1, 0..1], 1).unwrap(),
            [UNPICKED, 0]
        );

        // More words than memory holds, and more than a size.
        let refused = |ranges: &[Range<usize>]| {
            let Error::Capability(cause) = range_picks(ranges, usize::MAX).unwrap_err() else {
                panic!("oversized picks should be a capability refusal");
            };
            cause
        };
        let allocation = refused(slice::from_ref(&(0..1)));
        assert_matches!(
            allocation.source().unwrap().downcast_ref(),
            Some(AttendError::Allocation {
                count: usize::MAX,
                ..
            })
        );
        let overflow = refused(&[0..1, 0..1]);
        assert_matches!(
            overflow.source().unwrap().downcast_ref(),
            Some(AttendError::PickCount {
                rows: 2,
                width: usize::MAX
            })
        );
    }

    #[test]
    fn picks_hold_their_order_each_once() {
        let ascending = PickOrder::Ascending;
        assert!(ascending.holds(&[], 0));
        assert!(ascending.holds(&[0, 2, 5], 5));
        assert!(!ascending.holds(&[0, 2, 2], 5));
        assert!(!ascending.holds(&[2, 0], 5));

        // Of a row at 9 or 11, in blocks of 4: blocks 1 and 0, then the row's unfinished block; every place in order; blocks 2 and 0,
        // the row's own block complete.
        let blocks = PickOrder::Blocks { block: 4 };
        assert!(blocks.holds(&[4, 5, 6, 7, 0, 1, 2, 3, 8, 9], 9));
        assert!(blocks.holds(&(0..10).collect::<Vec<_>>(), 9));
        assert!(blocks.holds(&[8, 9, 10, 11, 0, 1, 2, 3], 11));

        // A block twice; one from other than a multiple of 4; a block's places out of order; the rest out of order, twice, or before
        // the row's unfinished block.
        let wrong: [&[usize]; 6] = [
            &[4, 5, 6, 7, 4, 5, 6, 7],
            &[5, 6, 7, 8],
            &[4, 6, 5, 7],
            &[0, 1, 2, 3, 9, 8],
            &[0, 1, 2, 3, 8, 8],
            &[0, 1, 2, 3, 7],
        ];
        for places in wrong {
            assert!(!blocks.holds(places, 9), "{places:?}");
        }
        assert!(!PickOrder::Blocks { block: 0 }.holds(&[], 0));
    }
}
