//! The n-grams before some layers: rows of tables by the hashes of each row's last tokens, mapped first, gated into each stream.

use std::{convert::Infallible, fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, QuantFormat, Result, TableRows, TensorDesc,
    WeightArithmetic, ir::Effect,
};
use rheon_decoder::{
    Holds, Tables, TokenPart, TokenSlots, finish_gather, hashed_ids, start_gather, table_rows,
};
use rheon_layers::{
    base::{BiasedLinear, Embedding, KeptTensor, Product, SlotVisit, Term},
    embed::{KeyedGate, KeyedParams, NGramHash, NGramIds},
    residual::Streams,
};
use rheon_states::{Access, Held, Recurrent, RecurrentParams};

/// State and weights used by the compressed token tables.
#[derive(Debug, thiserror::Error)]
pub enum NGramError {
    /// The table requires a writable state.
    #[error("n-grams must write their state, got {effect:?}")]
    Write {
        /// Declared state access.
        effect: Effect,
    },
    /// Row settings disagree.
    #[error("n-grams of {params:?} in streams of {streams:?}")]
    Streams {
        /// Operation settings.
        params: Box<NGramsParams>,
        /// Expected stream descriptor.
        streams: TensorDesc,
    },
    /// Incomplete token identifier.
    #[error("a map of token ids that isn't u32 ({bytes} bytes)")]
    Map {
        /// Byte count.
        bytes: usize,
    },
    /// Table row shape or type differs.
    #[error("rows of tables of {actual:?}, not {width} values of {dtype:?}")]
    Table {
        /// Observed value.
        actual: (DType, usize),
        /// Row width.
        width: usize,
        /// Element type.
        dtype: DType,
    },
    /// The state belongs to a different recurrence.
    #[error("n-grams of {own:?} with a state of another kind")]
    State {
        /// Expected state.
        own: RecurrentParams,
    },
    /// The held state is not recurrent.
    #[error("n-grams with a state of another kind")]
    Kind,
    /// Missing token history.
    #[error("n-grams without their state to write")]
    Missing,
    /// The step uses a different kind of state.
    #[error("a step of another state")]
    Step,
}

/// The least magnitude of a gate's product whose root it takes.
const FLOOR: f32 = 1e-6;

/// DeepSeek-V4.1's n-gram part. For each row: its tokens mapped to compressed ids and hashed with those before
/// ([`NGramIds`]); the rows of the tables those ids name, side by side; their product by `wkv`, a key for each stream and one value;
/// and each stream plus the value, gated by how well the stream matches its key ([`KeyedGate`]), rounded once. Its state is
/// [`Recurrent`]: the last `n - 1` compressed ids. Its tables are in memory, or rows `R` that the host gathers.
pub struct NGrams<R = Infallible>(PhantomData<fn() -> R>);

impl<R> fmt::Debug for NGrams<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NGrams")
    }
}

/// Settings of [`NGrams`].
#[derive(Clone, Debug, PartialEq)]
pub struct NGramsParams {
    /// The hash of the compressed ids.
    pub hash: NGramHash,
    /// Activation type, `T`.
    pub dtype: DType,
    /// Streams of a row.
    pub streams: usize,
    /// Width of a stream.
    pub hidden: usize,
    /// Width of a row of the tables, of type `T`.
    pub width: usize,
    /// Added to the mean squares of the gate.
    pub eps: f32,
}

impl NGramsParams {
    /// What the part keeps of a sequence: its last compressed ids.
    pub fn state(&self) -> RecurrentParams {
        RecurrentParams {
            tensors: vec![self.hash.history()],
        }
    }

    /// The width of a row of `wkv`'s products: a key for each stream, then the value.
    pub const fn keyed(&self) -> usize {
        (self.streams + 1) * self.hidden
    }

    fn gate(&self) -> KeyedParams {
        KeyedParams {
            dtype: self.dtype,
            streams: self.streams,
            width: self.hidden,
            eps: self.eps,
            floor: FLOOR,
        }
    }
}

/// Weights of [`NGrams`], of matrices `M`.
pub struct NGramsWeights<M, B: Backend, R = Infallible> {
    /// The tables: decoded in memory, or rows the host gathers.
    pub tables: Tables<M, R>,
    /// The compressed id of each token id, `u32`.
    pub map: Arc<B::Buffer>,
    /// Keys and value of the rows side by side, `[(streams + 1) · hidden, ids · width]`.
    pub wkv: Product<M, B>,
    /// What each stream's product with its key is weighed by, `f32` `[streams, hidden]`.
    pub gate: B::Buffer,
}

impl<B, Q, S, R> TokenPart<B, Q, S> for NGrams<R>
where
    B: NGramIds + Embedding<Q> + BiasedLinear<Q> + KeyedGate,
    Q: QuantFormat,
    S: Holds<B, Recurrent>,
    R: TableRows,
{
    type Params = NGramsParams;
    type Weights = NGramsWeights<B::Matrix, B, R>;
    type Pending = (R::Gather, usize);
    type Terms<P: Send + Sync> = ();

    fn borrow<P: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &NGramsParams, _: &Self::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    fn check(
        p: &NGramsParams,
        weights: &Self::Weights,
        streams: &impl Streams,
        state: &S::Params,
        effect: Effect,
    ) -> Result<()> {
        if effect != Effect::Writes {
            return Err(Error::request(NGramError::Write { effect }));
        }
        if (p.dtype, p.streams, p.hidden) != (streams.dtype(), streams.count(), streams.hidden()) {
            return Err(Error::mismatch(NGramError::Streams {
                params: Box::new(p.clone()),
                streams: streams.streams(1),
            }));
        }
        p.hash.check()?;
        TensorDesc::new(DType::F32, [p.streams, p.hidden]).check_bytes(weights.gate.byte_len())?;
        if weights.map.byte_len() % 4 != 0 {
            return Err(Error::mismatch(NGramError::Map {
                bytes: weights.map.byte_len(),
            }));
        }
        if let Tables::FromHost(rows) = &weights.tables
            && rows.values() != (p.dtype, p.width)
        {
            return Err(Error::mismatch(NGramError::Table {
                actual: rows.values(),
                width: p.width,
                dtype: p.dtype,
            }));
        }
        let own = p.state();
        if S::params(state) != Some(&own) {
            return Err(Error::request(NGramError::State { own }));
        }
        Ok(())
    }

    fn encode<T: Term<B>>(
        b: &B,
        batch: &mut B::Batch,
        p: &NGramsParams,
        (weights, ()): (&Self::Weights, &()),
        (tokens, gathered): (&B::Buffer, Option<&B::Buffer>),
        streams: &B::Buffer,
        states: &mut [Held<'_, B, S>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let t = p.dtype;
        let mut held = (states.iter_mut())
            .map(|held| S::held(held.reborrow()).ok_or_else(|| Error::contract(NGramError::Kind)))
            .collect::<Result<Vec<_>>>()?;
        let rows: usize = held.iter().map(|h| h.at.rows).sum();
        let mut history = written(&mut held)?;
        let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, p.hash.ids()]))?;
        b.ngram_ids(
            batch,
            &p.hash,
            tokens,
            &mut history,
            Some(&weights.map),
            &mut ids,
        )?;
        let mut made = None;
        let read = (&weights.tables, gathered);
        let embedded = table_rows::<B, Q, R>(b, batch, (t, p.width), read, &ids, &mut made)?;
        let mut keyed = b.alloc_unset(&TensorDesc::new(t, [rows, p.keyed()]))?;
        (weights.wkv).encode::<Q>(b, batch, t, WeightArithmetic::Stored, embedded, &mut keyed)?;
        b.keyed_gate(batch, &p.gate(), &weights.gate, &keyed, streams, out)
    }

    fn ids(
        backend: &B,
        batch: &mut B::Batch,
        p: &NGramsParams,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        states: &mut [Held<'_, B, S>],
    ) -> Result<B::Buffer> {
        hashed_ids(
            backend,
            batch,
            (&p.hash, Some(&weights.map)),
            tokens,
            states,
        )
    }

    fn start(_: &NGramsParams, weights: &Self::Weights, ids: &[u8]) -> Result<Self::Pending> {
        start_gather(&weights.tables, ids)
    }

    fn finish(backend: &B, p: &NGramsParams, pending: Self::Pending) -> Result<B::Buffer> {
        finish_gather::<B, R>(backend, (p.dtype, p.width), pending)
    }
}

/// None.
impl<B, Q, S, R> TokenSlots<B, Q, S> for NGrams<R>
where
    B: NGramIds + Embedding<Q> + BiasedLinear<Q> + KeyedGate,
    Q: QuantFormat,
    S: Holds<B, Recurrent>,
    R: TableRows,
{
    fn slots<P: Send + Sync>(
        _: (&NGramsParams, &Self::Weights),
        (): &mut (),
        _: &mut impl SlotVisit<P>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Each sequence's kept ids, and where the step's go.
fn written<'s, B: Backend>(
    held: &'s mut [Held<'_, B, Recurrent>],
) -> Result<Vec<KeptTensor<'s, B>>> {
    held.iter_mut()
        .map(|held| {
            let (Access::Write(step), [kept]) = (&mut held.step, &held.kept.tensors[..]) else {
                return Err(Error::contract(NGramError::Missing));
            };
            let every_row = step.every_row;
            let [next] = &mut step.tensors[..] else {
                return Err(Error::contract(NGramError::Step));
            };
            Ok(KeptTensor {
                start: held.at.start,
                rows: held.at.rows,
                kept,
                slot: held.kept.slot,
                next,
                every_row,
            })
        })
        .collect()
}
