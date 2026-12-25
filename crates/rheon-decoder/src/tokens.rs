//! Parts that add to the streams what they make of the step's tokens.

use std::{convert::Infallible, fmt, marker::PhantomData};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, GatherRows as _, QuantFormat, Result, TableRows,
    TensorDesc, TensorView, WeightArithmetic, ir::Effect,
};
use rheon_layers::{
    base::{
        BiasedLinear, Binary, Elementwise, Embedding, KeptTensor, NormParams, Product, RmsNormOnce,
        SlotVisit, Term, TermSlot, borrow_slot,
    },
    embed::{GateParams, NGramHash, NGramIds, StreamGate},
    residual::Streams,
    ssm::{ShortConv, ShortConvParams},
};
use rheon_states::{
    Access, Either, Held, Or, Place, Recurrent, RecurrentParams, State, StepBuffer,
};

use crate::Never;

/// Token tables, n-gram stream settings and state.
#[derive(Debug, thiserror::Error)]
pub enum TokenError {
    /// The part cannot consume token ids.
    #[error("a part without ids of rows")]
    Ids,
    /// The part cannot gather host rows.
    #[error("a part without rows from the host")]
    Host,
    /// The n-gram dimensions are invalid.
    #[error("n-grams of {params:?}")]
    Dimensions {
        /// Supplied settings.
        params: NGramsParams,
    },
    /// The n-grams must write their own state.
    #[error("n-grams that don't write their own state")]
    Effect,
    /// The n-grams do not fit the streams.
    #[error("n-grams of {params:?} in streams of {streams:?}")]
    Streams {
        /// Supplied settings.
        params: NGramsParams,
        /// Stream layout.
        streams: TensorDesc,
    },
    /// The table row type or width differs.
    #[error("rows of tables of {actual:?}, not {width} values of {dtype:?}")]
    Table {
        /// Observed value.
        actual: (DType, usize),
        /// Row width.
        width: usize,
        /// Element type.
        dtype: DType,
    },
    /// The state does not fit the n-gram settings.
    #[error("n-grams of {own:?} with a state of another kind")]
    State {
        /// Local settings.
        own: RecurrentParams,
    },
    /// The host table requires gathered rows.
    #[error("tables from the host without the rows gathered")]
    MissingRows,
    /// In-memory tables do not use gathered rows.
    #[error("tables in memory gathered")]
    UnexpectedGather,
    /// The token id buffer has incomplete words.
    #[error("{len} bytes of u32 ids")]
    IdBytes {
        /// Requested length.
        len: usize,
    },
    /// The step lacks a writable state.
    #[error("n-grams without their state to write")]
    MissingWriter,
    /// The step uses another state kind.
    #[error("a step of another state")]
    WrongStep,
}

/// A part that adds to the streams what it makes of the step's tokens and a state of its own.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't add to the streams on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `TokenPart<{B}, {Q}>`"
)]
pub trait TokenPart<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What it keeps of a sequence.
    type State: State<B>;
    /// A state of a model with such parts whose mixers keep `S`: `Either<S, Self::State>`, or `S` if there are none.
    type Beside<S: State<B>>: StateBeside<B, S, Self::State>;
    /// What a part keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in a part of `params` and `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Whether a part fits the model's `streams` and a state with settings `state`, which it uses as `effect` says. Asked when a
    /// model is made.
    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        streams: &impl Streams,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()>;

    /// Encodes the streams after the part of weights and terms `part`, of `streams`, into `out`, which it fills, for all sequences of a
    /// step: rows of the first one come first in `tokens`, `streams` and `out`. Its rows of tables are those given, which the host gathered, if any.
    #[expect(clippy::too_many_arguments, reason = "the operands of a part")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        part: (&Self::Weights, &Self::Terms<&T::Record>),
        tokens: (&B::Buffer, Option<&B::Buffer>),
        streams: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// A gather that the host is doing.
    type Pending: Send;

    /// Encodes the ids by which the part reads rows of its tables, of `tokens` and the states, which it only reads. By default, a part
    /// has none.
    fn ids(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
    ) -> Result<B::Buffer> {
        let _ = (backend, batch, params, weights, tokens, states);
        Err(Error::capability(TokenError::Ids))
    }

    /// Starts gathering the rows that `ids`, the bytes of [`ids`](Self::ids)'s buffer, name, from tables whose rows the host gathers.
    fn start(params: &Self::Params, weights: &Self::Weights, ids: &[u8]) -> Result<Self::Pending> {
        let _ = (params, weights, ids);
        Err(Error::capability(TokenError::Host))
    }

    /// The rows of `pending`, once gathered, in a buffer of `backend`, the one that the model runs on, wherever the part does. They are
    /// as [`encode`](Self::encode) takes them.
    fn finish<U: Backend>(
        backend: &U,
        params: &Self::Params,
        pending: Self::Pending,
    ) -> Result<U::Buffer> {
        let _ = (backend, params, pending);
        Err(Error::capability(TokenError::Host))
    }
}

/// No such parts: a model's layout has none.
#[derive(Clone, Copy, Debug)]
pub struct NoTokens;

impl<B: Backend, Q: QuantFormat> TokenPart<B, Q> for NoTokens {
    type Params = Never;
    type State = Never;
    type Beside<S: State<B>> = S;
    type Weights = Never;
    type Pending = Never;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, params: &Never, _: &Never, (): &()) -> Result<()> {
        match *params {}
    }

    fn check(params: &Never, _: &Never, _: &impl Streams, _: &Never, _: Effect) -> Result<()> {
        match *params {}
    }

    fn encode<T: Term<B>>(
        _: &B,
        _: &mut B::Batch,
        params: &Never,
        _: (&Never, &()),
        _: (&B::Buffer, Option<&B::Buffer>),
        _: &B::Buffer,
        _: &mut [Held<'_, B, Never>],
        _: &mut B::Buffer,
    ) -> Result<()> {
        match *params {}
    }
}

/// A model's state, which is a mixer's, `S`, or a token part's, `P`: `S` itself where there are no such parts, whose `P` is [`Never`],
/// or [`Either`].
pub trait StateBeside<B: Backend, S: State<B>, P: State<B>>: State<B> + Sized {
    /// Its settings, of a mixer's or a token part's.
    fn of(params: Or<S::Params, P::Params>) -> Self::Params;

    /// Whose they are.
    fn whose(params: &Self::Params) -> Or<&S::Params, &P::Params>;

    /// It, as a stage has it, as whose it is.
    fn held(held: Held<'_, B, Self>) -> Or<Held<'_, B, S>, Held<'_, B, P>>;
}

impl<B: Backend, S: State<B>> StateBeside<B, S, Never> for S {
    fn of(params: Or<S::Params, Never>) -> S::Params {
        let Or::First(params) = params;
        params
    }

    fn whose(params: &S::Params) -> Or<&S::Params, &Never> {
        Or::First(params)
    }

    fn held(held: Held<'_, B, S>) -> Or<Held<'_, B, S>, Held<'_, B, Never>> {
        Or::First(held)
    }
}

impl<B: Backend, S: State<B>, P: State<B>> StateBeside<B, S, P> for Either<S, P> {
    fn of(params: Or<S::Params, P::Params>) -> Self::Params {
        params
    }

    fn whose(params: &Self::Params) -> Or<&S::Params, &P::Params> {
        params.as_ref()
    }

    fn held(held: Held<'_, B, Self>) -> Or<Held<'_, B, S>, Held<'_, B, P>> {
        held.split()
    }
}

/// There is none.
impl<B: Backend> State<B> for Never {
    type Params = Self;
    type Kept = Self;
    type Step = Self;

    fn empty(_: &B, params: &Self) -> Result<Self> {
        match *params {}
    }

    fn stage(_: &B, params: &Self, _: &Self, _: Place) -> Result<Self> {
        match *params {}
    }

    fn buffers(step: &Self) -> Vec<StepBuffer> {
        match *step {}
    }

    fn can_keep(params: &Self, _: &Self, _: Place, _: usize) -> bool {
        match *params {}
    }

    fn kept(_: &B, params: &Self, _: Self, _: Self, _: Place, _: usize) -> Self {
        match *params {}
    }
}

/// Embeddings of hashed n-grams of a row's last tokens, gated into each stream by a key of that stream, and a short convolution of
/// what was gated, normed (Qwen4's). Its state is [`Recurrent`]: the last `n - 1` tokens, then the convolution's window.
///
/// For each row: its ids ([`NGramIds`]); the rows of `tables` they name, side by side; a key per stream and a value of that; the
/// streams and keys normed, each stream on its own; the gate ([`StreamGate`]); that normed; its convolution ([`ShortConv`]); and the
/// streams plus `T(gated + conv)`. Its tables are in memory, or rows `R` that the host gathers.
#[derive(Debug)]
pub struct NGrams<R = Infallible>(PhantomData<fn() -> R>);

impl<R> Clone for NGrams<R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for NGrams<R> {}

/// Settings of [`NGrams`].
#[derive(Clone, Debug, PartialEq)]
pub struct NGramsParams {
    /// The hash.
    pub hash: NGramHash,
    /// Activation type, `T`.
    pub dtype: DType,
    /// Streams of a row.
    pub streams: usize,
    /// Width of a stream.
    pub hidden: usize,
    /// Width of a row of a table.
    pub width: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Rows between them.
    pub dilation: usize,
    /// Epsilon of the norms.
    pub eps: f32,
}

impl NGramsParams {
    /// Width of a row's embedding, a table's row for each id, and of a row's streams. Fails if either doesn't fit `usize`, or is
    /// none.
    pub fn widths(&self) -> Result<(usize, usize)> {
        self.hash.check()?;
        let embedding = self.hash.ids().checked_mul(self.width).filter(|&w| w > 0);
        let streams = self.streams.checked_mul(self.hidden).filter(|&w| w > 0);
        embedding.zip(streams).ok_or_else(|| {
            Error::mismatch(TokenError::Dimensions {
                params: self.clone(),
            })
        })
    }

    /// The convolution, of streams `wide` values wide.
    const fn conv(&self, wide: usize) -> ShortConvParams {
        ShortConvParams {
            dtype: self.dtype,
            channels: wide,
            taps: self.taps,
            dilation: self.dilation,
        }
    }

    /// The state that it keeps. Fails if its sizes do.
    pub fn state(&self) -> Result<RecurrentParams> {
        let window = self.conv(self.widths()?.1).window()?;
        Ok(RecurrentParams {
            tensors: vec![self.hash.history(), window],
        })
    }
}

/// Where a part's tables are.
#[derive(Debug)]
pub enum Tables<M, R = Infallible> {
    /// In memory: one matrix, `[rows, width]`, which the device reads by ids it makes.
    InMemory(M),
    /// Rows that the host gathers by ids the device makes, and binds.
    FromHost(R),
}

impl<M, R> Tables<M, R> {
    /// The matrix, if the tables are in memory.
    pub const fn in_memory(&self) -> Option<&M> {
        match self {
            Self::InMemory(matrix) => Some(matrix),
            Self::FromHost(_) => None,
        }
    }
}

/// Something for each of [`NGrams`]' products, such as its term.
#[derive(Clone, Copy, Debug, Default)]
pub struct NGramsTerms<S> {
    /// Of the keys.
    pub key: S,
    /// Of the value.
    pub value: S,
}

/// Weights of [`NGrams`].
#[derive(Debug)]
pub struct NGramsWeights<M, B: Backend, R = Infallible> {
    /// The tables.
    pub tables: Tables<M, R>,
    /// Keys, `[streams · hidden, embedding]`.
    pub key: Product<M, B>,
    /// Value, `[hidden, embedding]`.
    pub value: Product<M, B>,
    /// Weights of the keys' norm, as applied, `f32`, `[streams, hidden]`.
    pub key_norm: B::Buffer,
    /// Of the streams' norm.
    pub stream_norm: B::Buffer,
    /// Of the gated values' norm.
    pub conv_norm: B::Buffer,
    /// The convolution, `f32`, `[streams · hidden, taps]`.
    pub conv: B::Buffer,
}

impl<B, Q, R> TokenPart<B, Q> for NGrams<R>
where
    B: NGramIds
        + Embedding<Q>
        + BiasedLinear<Q>
        + RmsNormOnce
        + StreamGate
        + ShortConv
        + Elementwise,
    Q: QuantFormat,
    R: TableRows,
{
    type Params = NGramsParams;
    type State = Recurrent;
    type Beside<S: State<B>> = Either<S, Recurrent>;
    type Weights = NGramsWeights<B::Matrix, B, R>;
    type Pending = (R::Gather, usize);
    type Terms<P: Send + Sync> = NGramsTerms<TermSlot<P>>;

    fn borrow<P: Send + Sync>(terms: &Self::Terms<P>) -> Self::Terms<&P> {
        NGramsTerms {
            key: borrow_slot(&terms.key),
            value: borrow_slot(&terms.value),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        _: &NGramsParams,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        weights.key.check_slot::<Q, T>(backend, &terms.key)?;
        weights.value.check_slot::<Q, T>(backend, &terms.value)
    }

    fn check(
        params: &NGramsParams,
        weights: &Self::Weights,
        streams: &impl Streams,
        state: &RecurrentParams,
        effect: Effect,
    ) -> Result<()> {
        if effect != Effect::Writes {
            return Err(Error::request(TokenError::Effect));
        }
        let p = params;
        if (p.dtype, p.streams, p.hidden) != (streams.dtype(), streams.count(), streams.hidden()) {
            return Err(Error::mismatch(TokenError::Streams {
                params: p.clone(),
                streams: streams.streams(1),
            }));
        }
        let wide = p.widths()?.1;
        // A weight for each value of a row's streams.
        let norm = TensorDesc::new(DType::F32, [p.streams, p.hidden]);
        for weight in [&weights.key_norm, &weights.stream_norm, &weights.conv_norm] {
            norm.check_bytes(weight.byte_len())?;
        }
        TensorDesc::new(DType::F32, [wide, p.taps]).check_bytes(weights.conv.byte_len())?;
        if let Tables::FromHost(rows) = &weights.tables
            && rows.values() != (p.dtype, p.width)
        {
            return Err(Error::mismatch(TokenError::Table {
                actual: rows.values(),
                width: p.width,
                dtype: p.dtype,
            }));
        }
        let own = params.state()?;
        if *state != own {
            return Err(Error::request(TokenError::State { own }));
        }
        Ok(())
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        p: &NGramsParams,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        (tokens, gathered): (&B::Buffer, Option<&B::Buffer>),
        streams: &B::Buffer,
        states: &mut [Held<'_, B, Recurrent>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let b = backend;
        let t = p.dtype;
        let rows: usize = states.iter().map(|held| held.at.rows).sum();
        let (history, window) = kept(states)?;
        let alloc = |width| b.alloc_unset(&TensorDesc::new(t, [rows, width]));
        let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, p.hash.ids()]))?;
        let mut history = history;
        b.ngram_ids(batch, &p.hash, tokens, &mut history, None, &mut ids)?;
        let mut made = None;
        let read = (&weights.tables, gathered);
        let embedded = table_rows::<B, Q, R>(b, batch, (t, p.width), read, &ids, &mut made)?;
        let wide = p.widths()?.1;
        let stored = (t, WeightArithmetic::Stored);
        let (mut key, mut value) = (alloc(wide)?, alloc(p.hidden)?);
        (weights.key).encode_slot::<Q, T>(b, batch, stored, terms.key, embedded, &mut key)?;
        (weights.value).encode_slot::<Q, T>(b, batch, stored, terms.value, embedded, &mut value)?;
        let norm = NormParams {
            dtype: t,
            width: p.hidden,
            eps: p.eps,
        };
        let normed = |batch: &mut B::Batch, x: &B::Buffer, weight| {
            let mut out = alloc(wide)?;
            b.rms_norm_once(batch, &norm, Some(weight), x, &mut out)?;
            Ok::<_, Error>(out)
        };
        let key = normed(batch, &key, &weights.key_norm)?;
        let asked = normed(batch, streams, &weights.stream_norm)?;
        let gate = GateParams {
            dtype: t,
            streams: p.streams,
            hidden: p.hidden,
        };
        let mut gated = alloc(wide)?;
        b.stream_gate(batch, &gate, &key, &asked, &value, &mut gated)?;
        let conv_in = normed(batch, &gated, &weights.conv_norm)?;
        let mut conv = alloc(wide)?;
        let mut window = window;
        b.short_conv(
            batch,
            &p.conv(wide),
            &weights.conv,
            &conv_in,
            &mut window,
            &mut conv,
        )?;
        let mut added = alloc(wide)?;
        b.binary(batch, t, Binary::Add, &gated, &conv, &mut added)?;
        b.binary(batch, t, Binary::Add, streams, &added, out)
    }

    fn ids(
        backend: &B,
        batch: &mut B::Batch,
        p: &NGramsParams,
        _: &Self::Weights,
        tokens: &B::Buffer,
        states: &mut [Held<'_, B, Recurrent>],
    ) -> Result<B::Buffer> {
        hashed_ids(backend, batch, (&p.hash, None), tokens, states)
    }

    fn start(_: &NGramsParams, weights: &Self::Weights, ids: &[u8]) -> Result<Self::Pending> {
        start_gather(&weights.tables, ids)
    }

    fn finish<U: Backend>(
        backend: &U,
        p: &NGramsParams,
        pending: Self::Pending,
    ) -> Result<U::Buffer> {
        finish_gather::<U, R>(backend, (p.dtype, p.width), pending)
    }
}

/// The ids of the rows of tables that each row of a step reads, hashed by `hash` from `tokens`, mapped by `map` first if given, and the
/// history kept in tensor `0` of each sequence's state in `held`, which is only read: what the step would keep goes nowhere.
pub fn hashed_ids<B: NGramIds>(
    b: &B,
    batch: &mut B::Batch,
    (hash, map): (&NGramHash, Option<&B::Buffer>),
    tokens: &B::Buffer,
    held: &[Held<'_, B, Recurrent>],
) -> Result<B::Buffer> {
    let rows: usize = held.iter().map(|h| h.at.rows).sum();
    let mut scratch = (held.iter())
        .map(|_| b.alloc_unset(&hash.history()))
        .collect::<Result<Vec<_>>>()?;
    let mut history: Vec<KeptTensor<'_, B>> = held
        .iter()
        .zip(&mut scratch)
        .map(|(held, next)| KeptTensor {
            start: held.at.start,
            rows: held.at.rows,
            kept: &held.kept.tensors[0],
            slot: held.kept.slot,
            next,
            every_row: false,
        })
        .collect();
    let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, hash.ids()]))?;
    b.ngram_ids(batch, hash, tokens, &mut history, map, &mut ids)?;
    Ok(ids)
}

/// The rows of `tables` that `ids` name, each `width` values of `dtype`: `gathered` by the host, if given, which tables from the host
/// need; else read from tables in memory into `made`.
pub fn table_rows<'a, B: Embedding<Q>, Q: QuantFormat, R: TableRows>(
    b: &B,
    batch: &mut B::Batch,
    (dtype, width): (DType, usize),
    (tables, gathered): (&Tables<B::Matrix, R>, Option<&'a B::Buffer>),
    ids: &B::Buffer,
    made: &'a mut Option<B::Buffer>,
) -> Result<&'a B::Buffer> {
    let count = TensorDesc::count_rows(DType::U32, 1, ids.byte_len())?;
    let rows = TensorDesc::new(dtype, [count, width]);
    match (tables, gathered) {
        (_, Some(gathered)) => {
            rows.check_bytes(gathered.byte_len())?;
            Ok(gathered)
        }
        (Tables::InMemory(tables), None) => {
            let mut embedded = b.alloc_unset(&rows)?;
            b.embed_written(batch, dtype, tables, ids, &mut embedded)?;
            Ok(made.insert(embedded))
        }
        (Tables::FromHost(_), None) => Err(Error::contract(TokenError::MissingRows)),
    }
}

/// Starts gathering the rows of `tables`, which must be the host's, that `ids` (`u32`, little-endian) name; gives the gather and how
/// many rows it reads.
pub fn start_gather<M, R: TableRows>(
    tables: &Tables<M, R>,
    ids: &[u8],
) -> Result<(R::Gather, usize)> {
    let Tables::FromHost(tables) = tables else {
        return Err(Error::contract(TokenError::UnexpectedGather));
    };
    let (words, rest) = ids.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(Error::mismatch(TokenError::IdBytes { len: ids.len() }));
    }
    let ids: Vec<u64> = (words.iter())
        .map(|word| u64::from(u32::from_le_bytes(*word)))
        .collect();
    Ok((tables.gather(&ids)?, ids.len()))
}

/// The rows a gather that [`start_gather`] began read, each `width` values of `dtype`, uploaded once it finishes.
pub fn finish_gather<B: Backend, R: TableRows>(
    backend: &B,
    (dtype, width): (DType, usize),
    (gather, count): (R::Gather, usize),
) -> Result<B::Buffer> {
    let desc = TensorDesc::new(dtype, [count, width]);
    let mut bytes = vec![0; desc.byte_len()];
    gather.finish(&mut bytes)?;
    backend.upload(&TensorView::new(desc, &bytes)?)
}

/// Each sequence's kept tokens and window, as the ops take them.
#[expect(clippy::type_complexity, reason = "the two tensors of each sequence")]
fn kept<'s, B: Backend>(
    held: &'s mut [Held<'_, B, Recurrent>],
) -> Result<(Vec<KeptTensor<'s, B>>, Vec<KeptTensor<'s, B>>)> {
    let mut history = Vec::with_capacity(held.len());
    let mut window = Vec::with_capacity(held.len());
    for held in held {
        let (Access::Write(step), [tokens, rows]) = (&mut held.step, &held.kept.tensors[..]) else {
            return Err(Error::contract(TokenError::MissingWriter));
        };
        let every_row = step.every_row;
        let [next_tokens, next_rows] = &mut step.tensors[..] else {
            return Err(Error::contract(TokenError::WrongStep));
        };
        let (start, rows_, slot) = (held.at.start, held.at.rows, held.kept.slot);
        let tensor = |kept, next| KeptTensor {
            start,
            rows: rows_,
            kept,
            slot,
            next,
            every_row,
        };
        history.push(tensor(tokens, next_tokens));
        window.push(tensor(rows, next_rows));
    }
    Ok((history, window))
}

/// A [`TokenPart`] that names its terms' slots, for term files.
pub trait TokenSlots<B: Backend, Q: QuantFormat>: TokenPart<B, Q> {
    /// Visits each of `terms`' slots that a part of `params` and `weights` has, by name.
    fn slots<R: Send + Sync>(
        part: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B: Backend, Q: QuantFormat> TokenSlots<B, Q> for NoTokens {
    fn slots<R: Send + Sync>(
        (params, _): (&Never, &Never),
        (): &mut (),
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        match *params {}
    }
}

impl<B, Q, R> TokenSlots<B, Q> for NGrams<R>
where
    B: NGramIds
        + Embedding<Q>
        + BiasedLinear<Q>
        + RmsNormOnce
        + StreamGate
        + ShortConv
        + Elementwise,
    Q: QuantFormat,
    R: TableRows,
{
    /// `key` and `value`.
    fn slots<P: Send + Sync>(
        _: (&NGramsParams, &Self::Weights),
        terms: &mut Self::Terms<P>,
        visit: &mut impl SlotVisit<P>,
    ) -> Result<()> {
        visit.slot(&["key"], &mut terms.key)?;
        visit.slot(&["value"], &mut terms.value)
    }
}
