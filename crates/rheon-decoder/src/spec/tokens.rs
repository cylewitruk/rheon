//! Parts that read the step's tokens, described: the choice of one and the part that runs of it ([`TokensChoice`]), how its description
//! loads it ([`LoadTokens`]), and what opens the tables it reads ([`OpenTables`]).

use std::convert::Infallible;

use rheon_core::{Backend, DType, Error, QuantFormat, Result, TableRows, TensorSource};
use rheon_layers::{
    base::{BiasedLinear, Elementwise, Embedding, ExactLinear, Linear, RmsNormOnce},
    embed::{NGramHash, NGramIds, StreamGate},
    ssm::ShortConv,
};
use rheon_states::{Either, Or, RecurrentParams, State};

use super::{Choices, Describe, LoadCx, Named, NormWeight, joined};
use crate::{ExactPiece, NGrams, NGramsParams, NGramsWeights, Never, NoTokens, Tables, TokenPart};

/// Tables and persisted n-gram hash inputs.
#[derive(Debug, thiserror::Error)]
pub enum TokenLoadError {
    /// Persisted hash parameters differ from the description.
    #[error("{name} is {stored:?}, but the description makes {derived:?}")]
    Hash {
        /// Name in the input.
        name: String,
        /// Persisted hash values.
        stored: Vec<u64>,
        /// Computed hash values.
        derived: Vec<u64>,
    },
    /// The opened table has the wrong number of rows.
    #[error("tables of {actual} rows, not {expected}")]
    Rows {
        /// Observed value.
        actual: u64,
        /// Required value.
        expected: usize,
    },
    /// The tensor is not a signed 64-bit integer tensor.
    #[error("{name} is {dtype:?}, not I64")]
    Element {
        /// Name in the input.
        name: String,
        /// Element type.
        dtype: DType,
    },
    /// The raw tensor has the wrong element type.
    #[error("{name} is {dtype}, not I64")]
    Raw {
        /// Name in the input.
        name: String,
        /// Element type.
        dtype: String,
    },
    /// The tensor shape or byte length disagrees with the table.
    #[error("{name} is {shape:?} of {bytes} bytes, not [{len}]")]
    Length {
        /// Name in the input.
        name: String,
        /// Requested shape.
        shape: Vec<usize>,
        /// Byte count.
        bytes: usize,
        /// Requested length.
        len: usize,
    },
}

/// A choice of the part that reads the step's tokens: whether it may read tables, and the part that runs, of the rows of its tables
/// that the host gathers, `H`, which building chooses as it does the experts' store.
pub trait TokensChoice: Describe {
    /// Whether its parts may read tables.
    const TABLES: bool;
    /// The part that runs, its tables' rows `H` where the host gathers them.
    type Part<H: TableRows>: 'static;
}

impl TokensChoice for NoTokens {
    const TABLES: bool = false;
    type Part<H: TableRows> = NoTokens;
}

impl<R: 'static> TokensChoice for NGrams<R> {
    const TABLES: bool = true;
    type Part<H: TableRows> = NGrams<H>;
}

/// Either kind's part.
impl<A: TokensChoice, C: TokensChoice> TokensChoice for Either<A, C> {
    const TABLES: bool = A::TABLES || C::TABLES;
    type Part<H: TableRows> = Either<A::Part<H>, C::Part<H>>;
}

/// The token part that choices `C` run, of the rows of its tables that the host gathers, `H`.
pub type TokenPartOf<C, H> = <<C as Choices>::Tokens as TokensChoice>::Part<H>;

/// What opens the tables of a model's token parts: of a table's names, rows that the host gathers, or none, for a table read into
/// memory.
pub trait OpenTables {
    /// Rows of a table that the host gathers.
    type Rows: TableRows;

    /// The rows of the table whose tensors are `names`, its shards in order or its one whole; none to read it into memory.
    fn open(&self, names: &[String]) -> Result<Option<Self::Rows>>;
}

/// Tables read into memory: it opens none.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemory;

impl OpenTables for InMemory {
    type Rows = Infallible;

    fn open(&self, _: &[String]) -> Result<Option<Infallible>> {
        Ok(None)
    }
}

/// Rows that the host gathers, of every table: what it makes of the table's names.
impl<H: TableRows, F: Fn(&[String]) -> Result<H>> OpenTables for F {
    type Rows = H;

    fn open(&self, names: &[String]) -> Result<Option<H>> {
        self(names).map(Some)
    }
}

/// What the opener it holds opens; none without one.
impl<O: OpenTables> OpenTables for Option<O> {
    type Rows = O::Rows;

    fn open(&self, names: &[String]) -> Result<Option<O::Rows>> {
        match self {
            Some(open) => open.open(names),
            None => Ok(None),
        }
    }
}

/// How a token part's description loads part `U`, the rows of its tables that the host gathers `H`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't load `{U}` on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `LoadTokens<{B}, {Q}, {U}, {H}>`"
)]
pub trait LoadTokens<B: Backend, Q: QuantFormat, U: TokenPart<B, Q>, H: TableRows>: Named {
    /// The settings of the state it keeps.
    fn state<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
    ) -> Result<<U::State as State<B>>::Params>;

    /// Its settings and weights, its tensors named under `name`: its tables' rows those `open` opens, else read into memory.
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
        open: &impl OpenTables<Rows = H>,
    ) -> Result<(U::Params, U::Weights)>;
}

/// None to load: a model without token parts declares none.
impl<B: Backend, Q: QuantFormat, H: TableRows> LoadTokens<B, Q, NoTokens, H> for Never {
    fn state<T: TensorSource>(&self, _: &LoadCx<'_, B, Q, T>) -> Result<Self> {
        match *self {}
    }

    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, B, Q, T>,
        _: &str,
        _: &impl OpenTables<Rows = H>,
    ) -> Result<(Never, Never)> {
        match *self {}
    }
}

/// The kind's own.
impl<B, Q, A, C, H, DA, DC> LoadTokens<B, Q, Either<A, C>, H> for Or<DA, DC>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenPart<B, Q>,
    C: TokenPart<B, Q>,
    H: TableRows,
    DA: LoadTokens<B, Q, A, H>,
    DC: LoadTokens<B, Q, C, H>,
{
    fn state<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
    ) -> Result<<Either<A::State, C::State> as State<B>>::Params> {
        match self {
            Self::First(own) => own.state(cx).map(Or::First),
            Self::Second(own) => own.state(cx).map(Or::Second),
        }
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
        open: &impl OpenTables<Rows = H>,
    ) -> Result<(Or<A::Params, C::Params>, Or<A::Weights, C::Weights>)> {
        Ok(match self {
            Self::First(own) => {
                let (params, weights) = own.load(cx, name, open)?;
                (Or::First(params), Or::First(weights))
            }
            Self::Second(own) => {
                let (params, weights) = own.load(cx, name, open)?;
                (Or::Second(params), Or::Second(weights))
            }
        })
    }
}

// ---- n-grams ----

/// [`NGrams`]' description: its hash, its tables' rows (padded) and their width, its convolution's taps and dilation, the streams, the
/// epsilon and storage of its norms, and its tensors' names under its own.
#[derive(Clone, Debug, PartialEq)]
pub struct NGramsSpec {
    /// The hash.
    pub hash: NGramHash,
    /// Rows of its tables' matrix.
    pub rows: usize,
    /// Width of a row of it.
    pub width: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Rows between them.
    pub dilation: usize,
    /// Streams of a row.
    pub streams: usize,
    /// The norms' epsilon.
    pub eps: f32,
    /// How their weights are stored.
    pub norm: NormWeight,
    /// Its tensors' names.
    pub names: NGramsNames,
}

/// [`NGramsSpec`]'s tensors' names, under the part's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NGramsNames {
    /// The tables' matrix, `[rows, width]`: one whole, or in shards `{table}.shard_{i}`, `i` from 0, which loading finds.
    pub table: String,
    /// The keys' product and the value's.
    pub products: [String; 2],
    /// The norms: the keys', the streams' and the gated values'.
    pub norms: [String; 3],
    /// The convolution's, stored `[streams · hidden, 1, taps]`.
    pub conv: String,
    /// The buffers of the hash that a checkpoint may keep, `i64`: its multipliers, its tables' sizes and their offsets. Where kept, they
    /// must be the description's.
    pub hash: Option<[String; 3]>,
}

impl NGramsSpec {
    /// Of `hash`, tables of `rows` rows `width` wide, a convolution of `taps` taps `dilation` rows apart, over `streams` streams, norms
    /// of epsilon `eps` stored as they are applied, named as Qwen4's checkpoints name them: `ple_embedding.ngram_embedding`, `key_proj`,
    /// `value_proj`, `norm_key`, `norm_query`, `norm_conv` and `conv1d`, and the hash's buffers `ple_embedding.layer_multipliers`,
    /// `ple_embedding.ngram_heads_vocab_sizes` and `ple_embedding.ngram_heads_offsets`.
    pub fn new(
        hash: NGramHash,
        [rows, width]: [usize; 2],
        [taps, dilation]: [usize; 2],
        streams: usize,
        eps: f32,
    ) -> Self {
        let embedding = |part: &str| format!("ple_embedding.{part}");
        Self {
            hash,
            rows,
            width,
            taps,
            dilation,
            streams,
            eps,
            norm: NormWeight::AsApplied,
            names: NGramsNames {
                table: embedding("ngram_embedding"),
                products: ["key_proj", "value_proj"].map(String::from),
                norms: ["norm_key", "norm_query", "norm_conv"].map(String::from),
                conv: "conv1d".into(),
                hash: Some(
                    [
                        "layer_multipliers",
                        "ngram_heads_vocab_sizes",
                        "ngram_heads_offsets",
                    ]
                    .map(embedding),
                ),
            },
        }
    }

    /// Its part's settings, of activations of `dtype` in streams `hidden` wide.
    pub fn params(&self, dtype: DType, hidden: usize) -> NGramsParams {
        NGramsParams {
            hash: self.hash.clone(),
            dtype,
            streams: self.streams,
            hidden,
            width: self.width,
            taps: self.taps,
            dilation: self.dilation,
            eps: self.eps,
        }
    }

    /// Fails unless each buffer of its hash that `source` keeps under `name` is the hash's: `i64`, one dimension, its values.
    fn check_hash(&self, source: &impl TensorSource, name: &str) -> Result<()> {
        let Some(kept) = &self.names.hash else {
            return Ok(());
        };
        let derived = [&self.hash.multipliers, &self.hash.sizes, &self.hash.offsets];
        for (part, derived) in kept.iter().zip(derived) {
            let name = joined(Some(name), part);
            if let Some(stored) = longs(source, &name, derived.len())?
                && stored != *derived
            {
                return Err(Error::request(TokenLoadError::Hash {
                    name,
                    stored,
                    derived: derived.clone(),
                }));
            }
        }
        Ok(())
    }

    /// Its tables, named under `name`: their rows as `open` opens them, of the shards in order, or of the one whole; else read into
    /// memory, the shards joined.
    fn tables<B: Linear<Q>, Q: QuantFormat, T: TensorSource, O: OpenTables>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        name: &str,
        open: &O,
    ) -> Result<Tables<B::Matrix, O::Rows>> {
        let (loader, shape) = (&cx.loader, [self.rows, self.width]);
        let table = joined(Some(name), &self.names.table);
        let shards: Vec<String> = (0..=u16::MAX)
            .map(|i| format!("{table}.shard_{i}"))
            .take_while(|shard| Q::held(loader.source, shard).is_some())
            .collect();

        // Gathered by the host, not joined.
        let names: Vec<String> = if shards.is_empty() {
            vec![format!("{table}.weight")]
        } else {
            (shards.iter())
                .map(|shard| format!("{shard}.weight"))
                .collect()
        };
        if let Some(opened) = open.open(&names)? {
            if opened.rows() != self.rows as u64 {
                return Err(Error::mismatch(TokenLoadError::Rows {
                    actual: opened.rows(),
                    expected: self.rows,
                }));
            }
            return Ok(Tables::FromHost(opened));
        }

        let matrix = if shards.is_empty() {
            loader.matrix(&table, self.rows, self.width)?
        } else {
            loader.joined(&shards, shape)?
        };
        Ok(Tables::InMemory(matrix))
    }
}

/// The values of the `i64` tensor `name` of `len` of them, if `source` keeps it. Fails for one of another type or shape.
fn longs(source: &impl TensorSource, name: &str, len: usize) -> Result<Option<Vec<u64>>> {
    let Some((dtype, shape, bytes)) = source.raw(name) else {
        return match source.tensor(name) {
            Some(view) => Err(Error::request(TokenLoadError::Element {
                name: name.into(),
                dtype: view.desc().dtype,
            })),
            None => Ok(None),
        };
    };
    if dtype != "I64" {
        return Err(Error::request(TokenLoadError::Raw {
            name: name.into(),
            dtype: dtype.into(),
        }));
    }
    if shape != [len] || bytes.len() != len * 8 {
        return Err(Error::mismatch(TokenLoadError::Length {
            name: name.into(),
            shape: shape.to_vec(),
            bytes: bytes.len(),
            len,
        }));
    }
    let values = (bytes.as_chunks::<8>().0.iter()).map(|word| u64::from_le_bytes(*word));
    Ok(Some(values.collect()))
}

impl<R: 'static> Describe for NGrams<R> {
    type Description = NGramsSpec;
}

/// A row's ids are of its own tokens and those before it in its sequence, its products give each row alone, and its convolution's
/// sequences don't depend on each other nor on how their rows are cut.
impl<B: ExactLinear<Q>, Q: QuantFormat, R: 'static> ExactPiece<B, Q> for NGrams<R> {}

/// Its products', norms' and convolution's; its tables are read apart.
impl Named for NGramsSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let n = &self.names;
        (n.products.iter())
            .chain(&n.norms)
            .chain([&n.conv])
            .map(|part| joined(under, part))
            .collect()
    }

    fn tables(&self, under: Option<&str>) -> Vec<String> {
        vec![joined(under, &self.names.table)]
    }
}

/// Its state holds the hashed history and the convolution's window. Its norms and convolution are `[streams ·
/// hidden]` wide, its keys' product `[streams · hidden, embedding]` and its value's `[hidden, embedding]`.
impl<B, Q, H> LoadTokens<B, Q, NGrams<H>, H> for NGramsSpec
where
    B: NGramIds
        + Embedding<Q>
        + Linear<Q>
        + BiasedLinear<Q>
        + RmsNormOnce
        + StreamGate
        + ShortConv
        + Elementwise,
    Q: QuantFormat,
    H: TableRows,
{
    fn state<T: TensorSource>(&self, cx: &LoadCx<'_, B, Q, T>) -> Result<RecurrentParams> {
        self.params(cx.dtype, cx.hidden).state()
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
        open: &impl OpenTables<Rows = H>,
    ) -> Result<(NGramsParams, NGramsWeights<B::Matrix, B, H>)> {
        let params = self.params(cx.dtype, cx.hidden);
        let (embedding, wide) = params.widths()?;
        self.hash.check_rows(self.rows as u64)?;
        self.check_hash(cx.loader.source, name)?;
        let tables = self.tables(cx, name, open)?;

        let n = &self.names;
        let [key, value] = n.products.each_ref().map(|part| joined(Some(name), part));
        let [key_norm, stream_norm, conv_norm] =
            (n.norms.each_ref()).map(|part| joined(Some(name), part));
        let conv = joined(Some(name), &n.conv);
        let loader = &cx.loader;
        let product = |name: &str, rows| loader.product(name, [rows, embedding], false);
        let norm = |name: &str| self.norm.load(cx, name, wide);

        // Stored `[channels, 1, taps]`, read as `[channels, taps]`.
        let conv = loader.values(&format!("{conv}.weight"), &[wide, 1, self.taps])?;
        let weights = NGramsWeights {
            tables,
            key: product(&key, wide)?,
            value: product(&value, cx.hidden)?,
            key_norm: norm(&key_norm)?,
            stream_norm: norm(&stream_norm)?,
            conv_norm: norm(&conv_norm)?,
            conv: loader.f32s(&conv)?,
        };
        Ok((params, weights))
    }
}
