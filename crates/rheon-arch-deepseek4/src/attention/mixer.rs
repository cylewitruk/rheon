//! DeepSeek-V4.1's attention as a layer of the decoder: each row reads its window and the entries its index picks, in one softmax with
//! a sink.

use std::{num::NonZeroUsize, sync::Arc};

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, Channels, Combining, KeyedRows, Pairs, PickedSource,
        RotateParams, Span, UNPICKED, Unrotate, Weighting, reciprocal_root,
    },
    base::{GroupedLinear, NormParams, Product, SlotVisit, Term, load::u32s},
};
use rheon_mixers::{KeysCx, Or, Passed, TokenMixer, TokenMixerLayer, TokenMixerSlots, UsedStates};
use rheon_states::{
    Either, Held, Place, Pooled, PooledParams, Recurrent, RecurrentParams, RowTensor, Rows,
    RowsParams, State,
};

use crate::attention::{
    CandidateParams, IndexOps, IndexParams, IndexWeights, OutputParams, OutputWeights,
    SourceWeights, WindowWeights, WriteOps, WriteParams, candidates, compress_pooled,
    compress_rows, output, picks, window,
};

/// `DeepSeek` sparse mixer settings, state and passed values.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    /// A window must hold at least one row.
    #[error("a window of no rows")]
    Window,
    /// A token state was given to an attention layer.
    #[error("an attention handed the n-grams' state")]
    TokenState,
    /// The layer expects ungrouped rows.
    #[error("rows of a state of groups")]
    Rows,
    /// The layer expects compressed groups.
    #[error("groups of a state of rows")]
    Groups,
    /// The window state is absent.
    #[error("an attention of no states")]
    MissingWindow,
    /// The compressed entries are absent.
    #[error("an attention without its entries")]
    Entries,
    /// The selected indices were not passed.
    #[error("an attention without picks")]
    Picks,
    /// The state, parameters and passed values do not agree.
    #[error("a DeepSeek-V4.1 attention of {params:?} given other states, weights or values")]
    Inputs {
        /// Operation settings.
        params: Box<SparseParams>,
    },
    /// Index weights and settings must occur together.
    #[error("an index's settings without its weights")]
    Index,
    /// No candidate list was passed.
    #[error("an index without its candidates")]
    Candidates,
}

/// What a DeepSeek-V4.1 keeps of a sequence, of each part: its n-grams' last ids, a layer's window, or a source's entries and keys
/// (one to one, or of groups).
pub type SparseState = Either<Recurrent, Either<Rows, Pooled>>;

/// DeepSeek-V4.1's attention.
#[derive(Debug)]
pub struct Sparse;

/// What a layer does with candidate blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidates {
    /// Nothing.
    None,
    /// Keeps them, for later indices.
    Writes(CandidateParams),
    /// Its index picks inside them.
    Reads,
}

/// The settings of a layer of [`Sparse`].
#[derive(Clone, Debug, PartialEq)]
pub struct SparseParams {
    /// Its writes': the window's, and, at a source, the entries' and keys'.
    pub write: WriteParams,
    /// Query heads.
    pub heads: usize,
    /// Width of the low-rank query.
    pub q_lora: usize,
    /// Rows of the window.
    pub window: usize,
    /// Whether it writes the entries and keys it reads.
    pub source: bool,
    /// Its index, if it picks the entries it reads; else it reads another layer's picks.
    pub index: Option<IndexParams>,
    /// Entries a row picks.
    pub topk: usize,
    /// What it does with candidate blocks.
    pub candidates: Candidates,
    /// Whether it passes its picks on, to later layers.
    pub passes_picks: bool,
    /// Its output.
    pub output: OutputParams,
    /// How its read's weights meet values.
    pub weighting: Weighting,
}

impl SparseParams {
    /// Whether it reads entries besides its window.
    pub const fn reads_entries(&self) -> bool {
        self.write.ratio > 0
    }

    /// Its window's state.
    pub fn window_state(&self) -> Result<RowsParams> {
        let window =
            NonZeroUsize::new(self.window).ok_or_else(|| Error::request(AttentionError::Window))?;
        Ok(RowsParams {
            tensors: vec![self.rows(self.write.head)],
            window: Some(window),
        })
    }

    /// The state of the entries and keys it reads, if it reads any: of groups of rows, or a row each.
    pub fn source_state(&self) -> Option<Or<RowsParams, PooledParams>> {
        let w = &self.write;
        let made = vec![self.rows(w.head), self.rows(w.key)];
        let raw = RowTensor {
            dtype: DType::F32,
            width: w.head,
        };
        match NonZeroUsize::new(w.ratio)? {
            one if one.get() == 1 => Some(Or::First(RowsParams {
                tensors: made,
                window: None,
            })),
            block => Some(Or::Second(PooledParams::of(vec![raw, raw], made, block))),
        }
    }

    /// The states it uses, in order, and how: its window, then the entries and keys it reads, if any.
    pub fn states(&self) -> Result<Vec<(SparseStateParams, Effect)>> {
        let mut states = vec![(Or::Second(Or::First(self.window_state()?)), Effect::Writes)];
        if let Some(source) = self.source_state() {
            let effect = if self.source {
                Effect::Writes
            } else {
                Effect::ReadsStep
            };
            states.push((Or::Second(source), effect));
        }
        Ok(states)
    }

    /// The values of the step it reads and writes: another layer's picks, unless it picks; the candidates its index picks inside;
    /// and its own picks and candidates for later layers.
    pub const fn passing(&self) -> Passing {
        let reads_picks = self.reads_entries() && self.index.is_none();
        let reads_candidates = matches!(self.candidates, Candidates::Reads);
        let writes_candidates = matches!(self.candidates, Candidates::Writes(_));
        Passing {
            reads: reads_picks as usize + reads_candidates as usize,
            writes: self.passes_picks as usize + writes_candidates as usize,
        }
    }

    const fn rows(&self, width: usize) -> RowTensor {
        RowTensor {
            dtype: self.write.dtype,
            width,
        }
    }

    /// Its read: every head of the one key-value head, scaled by `head^-1/2`.
    fn attend(&self) -> AttendParams {
        AttendParams {
            dtype: self.write.dtype,
            heads: self.heads,
            key_heads: 1,
            key: self.write.head,
            value: self.write.head,
            scale: reciprocal_root(&[self.write.head]),
        }
    }

    /// Turning the last channels of each head.
    const fn turn(&self) -> RotateParams {
        RotateParams {
            dtype: self.write.dtype,
            heads: self.heads,
            dim: self.write.head,
            rotated: self.write.rope,
            stride: 1,
            channels: Channels::Last,
            pairs: Pairs::Adjacent,
        }
    }
}

/// The settings of a state of [`SparseState`].
pub type SparseStateParams = Or<RecurrentParams, Or<RowsParams, PooledParams>>;

/// The weights of a layer of [`Sparse`].
pub struct SparseWeights<M, B: Backend> {
    /// `[q_lora, hidden]`.
    pub wq_a: Product<M, B>,
    /// The low-rank query's norm, `f32` `[q_lora]`.
    pub q_norm: B::Buffer,
    /// `[heads · head, q_lora]`.
    pub wq_b: Product<M, B>,
    /// Each head's score of nothing, `f32` `[heads]`.
    pub sink: B::Buffer,
    /// The frequencies its rows turn by, a table that layers of its kind share.
    pub frequencies: Arc<B::Buffer>,
    /// What makes its window rows.
    pub window: WindowWeights<M, B>,
    /// What makes its entries and keys, at a source.
    pub source: Option<SourceWeights<M, B>>,
    /// Its index, if it picks.
    pub index: Option<IndexWeights<M, B>>,
    /// Its output.
    pub output: OutputWeights<M, B>,
}

/// The backend's operations that a layer of [`Sparse`] takes.
pub trait SparseOps<Q: QuantFormat>:
    WriteOps<Q> + IndexOps<Q> + AttendPicked + Unrotate + GroupedLinear<Q>
{
}

impl<B, Q: QuantFormat> SparseOps<Q> for B where
    B: WriteOps<Q> + IndexOps<Q> + AttendPicked + Unrotate + GroupedLinear<Q>
{
}

/// A sequence's held state as the window or a source has it.
fn arm<B: Backend>(
    held: Held<'_, B, SparseState>,
) -> Result<Or<Held<'_, B, Rows>, Held<'_, B, Pooled>>> {
    match held.split() {
        Or::Second(held) => Ok(held.split()),
        Or::First(_) => Err(Error::contract(AttentionError::TokenState)),
    }
}

/// Each sequence's state of `uses` as rows.
fn rows_of<'a, B: Backend>(
    uses: &'a mut [Held<'_, B, SparseState>],
) -> Result<Vec<Held<'a, B, Rows>>> {
    (uses.iter_mut())
        .map(|held| match arm(held.reborrow())? {
            Or::First(rows) => Ok(rows),
            Or::Second(_) => Err(Error::contract(AttentionError::Rows)),
        })
        .collect()
}

/// Each sequence's state of `uses` as groups.
fn pooled_of<'a, B: Backend>(
    uses: &'a mut [Held<'_, B, SparseState>],
) -> Result<Vec<Held<'a, B, Pooled>>> {
    (uses.iter_mut())
        .map(|held| match arm(held.reborrow())? {
            Or::Second(pooled) => Ok(pooled),
            Or::First(_) => Err(Error::contract(AttentionError::Groups)),
        })
        .collect()
}

/// Each row's places of its window: the last `window` through its own, of those held from `first` on, ascending, then unpicked.
fn window_picks(held: &[Held<'_, impl Backend, Rows>], window: usize) -> Vec<u32> {
    (held.iter())
        .flat_map(|held| {
            let first = held.first();
            (held.at.start..held.at.start + held.at.rows).flat_map(move |place| {
                let from = (place + 1).saturating_sub(window).max(first);
                let read = (from..=place).map(|p| u32::try_from(p).unwrap_or(UNPICKED));
                read.chain(std::iter::repeat(UNPICKED)).take(window)
            })
        })
        .collect()
}

/// The low-rank queries of rows `x`, `RMSNorm(wq_a · x)`, and the queries, `wq_b` times those, the last channels of each head turned
/// at each row's place.
fn queries<B: SparseOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    (params, weights): (&SparseParams, &SparseWeights<B::Matrix, B>),
    x: &B::Buffer,
    spans: &[Span],
) -> Result<(B::Buffer, B::Buffer)> {
    let (t, stored) = (params.write.dtype, WeightArithmetic::Stored);
    let rows: usize = spans.iter().map(|s| s.rows).sum();
    let low = TensorDesc::new(t, [rows, params.q_lora]);
    let (mut projected, mut qr) = (b.alloc_unset(&low)?, b.alloc_unset(&low)?);
    weights
        .wq_a
        .encode::<Q>(b, batch, t, stored, x, &mut projected)?;
    let norm = NormParams {
        dtype: t,
        width: params.q_lora,
        eps: params.write.eps,
    };
    b.rms_norm_once(batch, &norm, Some(&weights.q_norm), &projected, &mut qr)?;
    let heads = TensorDesc::new(t, [rows, params.heads * params.write.head]);
    let (mut unturned, mut queries) = (b.alloc_unset(&heads)?, b.alloc_unset(&heads)?);
    weights
        .wq_b
        .encode::<Q>(b, batch, t, stored, &qr, &mut unturned)?;
    b.rotate(
        batch,
        &params.turn(),
        &weights.frequencies,
        spans,
        &unturned,
        &mut queries,
    )?;
    Ok((qr, queries))
}

impl Sparse {
    /// The heads' values of a layer of `params` and `weights`, for all sequences of a step, as [`TokenMixer::encode`] reads them, turned
    /// back: `[rows, heads · head]`, before the grouped output.
    pub fn heads<B: SparseOps<Q>, Q: QuantFormat>(
        b: &B,
        batch: &mut B::Batch,
        (params, weights): (&SparseParams, &SparseWeights<B::Matrix, B>),
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, SparseState>,
        passed: &mut Passed<'_, B>,
    ) -> Result<B::Buffer> {
        let (values, spans) = Self::read::<B, Q>(b, batch, (params, weights), x, states, passed)?;
        Self::turned_back(b, batch, (params, weights), &spans, &values)
    }

    /// As [`heads`](Self::heads), and what the read gave before it was turned back, for tests: `[read, heads]`.
    #[cfg(feature = "testing")]
    pub fn read_and_heads<B: SparseOps<Q>, Q: QuantFormat>(
        b: &B,
        batch: &mut B::Batch,
        (params, weights): (&SparseParams, &SparseWeights<B::Matrix, B>),
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, SparseState>,
        passed: &mut Passed<'_, B>,
    ) -> Result<[B::Buffer; 2]> {
        let (values, spans) = Self::read::<B, Q>(b, batch, (params, weights), x, states, passed)?;
        let turned = Self::turned_back(b, batch, (params, weights), &spans, &values)?;
        Ok([values, turned])
    }

    /// The heads' values that the read gives, before they are turned back, and each sequence's rows.
    fn read<B: SparseOps<Q>, Q: QuantFormat>(
        b: &B,
        batch: &mut B::Batch,
        (params, weights): (&SparseParams, &SparseWeights<B::Matrix, B>),
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, SparseState>,
        passed: &mut Passed<'_, B>,
    ) -> Result<(B::Buffer, Vec<Span>)> {
        let t = params.write.dtype;
        let (window_uses, rest) = states
            .split_first_mut()
            .ok_or_else(|| Error::contract(AttentionError::MissingWindow))?;
        let mut held = rows_of(window_uses)?;
        let places: Vec<_> = held.iter().map(|h| h.at).collect();
        let rows: usize = places.iter().map(|at| at.rows).sum();
        let spans = KeysCx::<B>::spans(&held, 0);
        let (qr, queries) = queries::<B, Q>(b, batch, (params, weights), x, &spans)?;
        window::<B, Q>(
            b,
            batch,
            &params.write,
            (&weights.window, &weights.frequencies),
            x,
            &mut held,
        )?;
        let attend = params.attend();
        let combining = Combining {
            steps: Vec::new(),
            sink: Some(&weights.sink),
            weighting: params.weighting,
        };
        let window_picks = u32s(b, &window_picks(&held, params.window))?;
        let window_sources: Vec<_> = (held.iter())
            .map(|held| {
                Ok(KeyedRows {
                    start: held.at.start,
                    rows: held.at.rows,
                    first: held.first(),
                    keys: held.rows(0)?,
                    values: held.rows(0)?,
                })
            })
            .collect::<Result<_>>()?;
        let heads = TensorDesc::new(t, [rows, params.heads * params.write.head]);
        let mut values = b.alloc_unset(&heads)?;
        let rows_of_queries = CacheRows {
            buffer: &queries,
            start: 0,
            rows,
        };
        if params.reads_entries() {
            let uses = rest
                .first_mut()
                .ok_or_else(|| Error::contract(AttentionError::Entries))?;
            let mut source = Source::of(uses, params.write.ratio)?;
            if let Some(made) = weights.source.as_ref().filter(|_| params.source) {
                source.write::<Q>(b, batch, &params.write, (made, &weights.frequencies), x)?;
            }
            let (keys, entry_sources) = source.read(&places)?;
            let picked =
                index::<B, Q>(b, batch, params, (weights, x, &qr), (keys, &places), passed)?;
            let read_picks: &B::Buffer = match &picked {
                Some(own) => own,
                None => passed
                    .reads
                    .first()
                    .copied()
                    .ok_or_else(|| Error::contract(AttentionError::Picks))?,
            };
            let sources = [
                PickedSource::ascending(&window_sources, (&window_picks, params.window)),
                PickedSource::ascending(&entry_sources, (read_picks, params.topk)),
            ];
            b.attend_picked(
                batch,
                &attend,
                &combining,
                &rows_of_queries,
                &sources,
                &mut values,
            )?;
            if let Some(own) = picked.filter(|_| params.passes_picks) {
                passed.writes.insert(0, own);
            }
        } else {
            let sources = [PickedSource::ascending(
                &window_sources,
                (&window_picks, params.window),
            )];
            b.attend_picked(
                batch,
                &attend,
                &combining,
                &rows_of_queries,
                &sources,
                &mut values,
            )?;
        }
        Ok((values, spans))
    }

    /// The heads' `values` of rows `spans`, turned back.
    fn turned_back<B: SparseOps<Q>, Q: QuantFormat>(
        b: &B,
        batch: &mut B::Batch,
        (params, weights): (&SparseParams, &SparseWeights<B::Matrix, B>),
        spans: &[Span],
        values: &B::Buffer,
    ) -> Result<B::Buffer> {
        let rows: usize = spans.iter().map(|s| s.rows).sum();
        let heads = TensorDesc::new(params.write.dtype, [rows, params.heads * params.write.head]);
        let mut turned = b.alloc_unset(&heads)?;
        b.unrotate(
            batch,
            &params.turn(),
            &weights.frequencies,
            spans,
            values,
            &mut turned,
        )?;
        Ok(turned)
    }
}

impl<B: SparseOps<Q>, Q: QuantFormat> TokenMixer<B, Q> for Sparse {
    type Params = SparseParams;
    type State = SparseState;
    type Weights = SparseWeights<B::Matrix, B>;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&SparseParams, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        params: &SparseParams,
        weights: &Self::Weights,
        states: &[(&<SparseState as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let want = params.states()?;
        let fits = states.len() == want.len()
            && states
                .iter()
                .zip(&want)
                .all(|(&(got, effect), (want, wanted))| got == want && effect == *wanted);
        let weighed = weights.source.is_some() == params.source
            && weights.index.is_some() == params.index.is_some()
            && weights.output.wo_a.len() == params.output.groups;
        if fits && weighed && passing == params.passing() {
            Ok(())
        } else {
            Err(Error::request(AttentionError::Inputs {
                params: Box::new(params.clone()),
            }))
        }
    }

    fn encode<T: Term<B>>(
        b: &B,
        batch: &mut B::Batch,
        params: &SparseParams,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, SparseState>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let heads = Self::heads::<B, Q>(b, batch, (params, weights), x, states, passed)?;
        let rows = TensorDesc::count_rows(
            params.write.dtype,
            params.heads * params.write.head,
            heads.byte_len(),
        )?;
        output::<B, Q>(b, batch, &params.output, &weights.output, &heads, rows, out)
    }
}

/// The state of the entries and keys a layer reads, of each sequence: a row each, or of groups.
enum Source<'a, B: Backend> {
    Rows(Vec<Held<'a, B, Rows>>),
    Pooled(Vec<Held<'a, B, Pooled>>),
}

impl<'a, B: Backend> Source<'a, B> {
    /// Each sequence's state of `uses`, of groups of `ratio` rows.
    fn of(uses: &'a mut [Held<'_, B, SparseState>], ratio: usize) -> Result<Self> {
        Ok(if ratio == 1 {
            Self::Rows(rows_of(uses)?)
        } else {
            Self::Pooled(pooled_of(uses)?)
        })
    }

    /// Writes the step's entries and keys of its rows `x`.
    fn write<Q: QuantFormat>(
        &mut self,
        b: &B,
        batch: &mut B::Batch,
        params: &WriteParams,
        weights: (&SourceWeights<B::Matrix, B>, &B::Buffer),
        x: &B::Buffer,
    ) -> Result<()>
    where
        B: WriteOps<Q>,
    {
        match self {
            Self::Rows(held) => compress_rows::<B, Q>(b, batch, params, weights, x, held).map(drop),
            Self::Pooled(held) => {
                compress_pooled::<B, Q>(b, batch, params, weights, x, held).map(drop)
            }
        }
    }

    /// Each sequence's index keys, and its entries as a read of the sequences at `places` has them.
    #[expect(clippy::type_complexity, reason = "keys and entries of each sequence")]
    fn read(
        &self,
        places: &[Place],
    ) -> Result<(Vec<Vec<CacheRows<'_, B>>>, Vec<KeyedRows<'_, B>>)> {
        let tensor = |at: usize| -> Result<Vec<Vec<CacheRows<'_, B>>>> {
            match self {
                Self::Rows(held) => held.iter().map(|h| h.rows(at)).collect(),
                Self::Pooled(held) => held.iter().map(|h| h.pooled_of(at)).collect(),
            }
        };
        let entries = (tensor(0)?.into_iter().zip(tensor(0)?).zip(places))
            .map(|((keys, values), at)| KeyedRows {
                start: at.start,
                rows: at.rows,
                first: 0,
                keys,
                values,
            })
            .collect();
        Ok((tensor(1)?, entries))
    }
}

/// The picks of a layer's index, if it has one, of `keys`, after keeping its candidates, if it does, among the values it passes on.
fn index<B: SparseOps<Q>, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    p: &SparseParams,
    (w, x, qr): (&SparseWeights<B::Matrix, B>, &B::Buffer, &B::Buffer),
    (keys, places): (Vec<Vec<CacheRows<'_, B>>>, &[Place]),
    passed: &mut Passed<'_, B>,
) -> Result<Option<B::Buffer>> {
    let (index, weights) = match (&p.index, &w.index) {
        (Some(index), Some(weights)) => (index, weights),
        (None, None) => return Ok(None),
        _ => {
            return Err(Error::contract(AttentionError::Index));
        }
    };
    let allowed = match p.candidates {
        Candidates::Reads => Some(
            *passed
                .reads
                .last()
                .ok_or_else(|| Error::contract(AttentionError::Candidates))?,
        ),
        _ => None,
    };
    let picked = picks::<B, Q>(
        b,
        batch,
        index,
        (weights, &w.frequencies),
        (x, qr),
        keys,
        places,
        allowed,
    )?;
    if let Candidates::Writes(kept) = p.candidates {
        let mask = candidates::<B, Q>(b, batch, (&kept, index.ratio), &picked, places)?;
        passed.writes.push(mask);
    }
    Ok(Some(picked.picks))
}

impl<B: SparseOps<Q>, Q: QuantFormat> TokenMixerSlots<B, Q> for Sparse {
    fn slots<R: Send + Sync>(
        _: (&SparseParams, &Self::Weights),
        (): &mut (),
        _: &[Effect],
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        Ok(())
    }
}
