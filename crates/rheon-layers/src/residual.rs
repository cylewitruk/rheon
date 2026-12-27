//! Residuals: how a sublayer reads the streams between layers, and how its output goes back into them.
//!
//! The streams are one activation value. A [`Plain`] residual has one stream per row; [`HyperConnections`] and [`GatedStreams`] have
//! several, which a sublayer mixes with weights computed from the streams themselves. What a sublayer computes on
//! entry and needs to write its output back is its [`Mix`].

use std::fmt;

use rheon_core::{Backend, Batch as _, DType, DeviceBuffer, Error, Result, TensorDesc, ir::Mix};

pub use crate::base::NormRounding;
use crate::base::{Add, Contribution};

/// Stream widths, mix operands and residual arithmetic.
#[derive(Debug, thiserror::Error)]
pub enum ResidualError {
    /// Hyper-connection dimensions overflow.
    #[error("streams of {params:?}")]
    Hyper {
        /// Supplied settings.
        params: HyperParams,
    },
    /// Gated stream dimensions overflow.
    #[error("streams of {params:?}")]
    Gated {
        /// Supplied settings.
        params: GatedParams,
    },
    /// Injection has no sublayer.
    #[error("a mixer injects into the streams in a sublayer, not before the head")]
    Injection,
    /// Plain streams have no mix.
    #[error("a plain residual has no mix")]
    PlainMix,
    /// A hyper-connection needs a mix.
    #[error("a hyper-connection needs its mix")]
    MissingHyperMix,
    /// The mix has the wrong buffers.
    #[error("a mix is its post and comb buffers")]
    HyperBuffers,
    /// Gated streams need a mix.
    #[error("gated streams need their mix")]
    MissingGatedMix,
    /// The mix lacks its injection.
    #[error("a gated mix is its injection")]
    GatedBuffers,
    /// The backend cannot use the requested arithmetic.
    #[error("hyper-connections of other than the default arithmetic")]
    Arithmetic,
    /// A previous mix lacks its pre buffer.
    #[error("a previous mix without its pre")]
    MissingPre,
}

/// A kind of residual.
pub trait ResidualKind: 'static {
    /// Settings shared by a model's sublayers.
    type Params: Streams;
    /// Weights of one sublayer.
    type Weights<B: Backend>: Send + Sync;
    /// Weights of what joins the streams into the rows that the head reads.
    type Last<B: Backend>: Send + Sync;
    /// What a backward does with its sublayers' forwards. By default, it reads and keeps all of them.
    const GRADS: KindGrads = KindGrads::KEPT;
}

/// What a backward does with a kind's sublayers' forwards, as a training plan's stages declare it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindGrads {
    /// Whether the backward of a sublayer's [`exit`](Residual::exit) reads its streams, and its output.
    pub exit_reads: [bool; 2],
    /// Whether a sublayer's [`enter`](Residual::enter), where it reads no other's mix, runs again for the backward rather than keep
    /// its input and its mix.
    pub entry_again: bool,
}

impl KindGrads {
    /// All is read, and kept.
    pub const KEPT: Self = Self {
        exit_reads: [true, true],
        entry_again: false,
    };
}

/// Shape of the streams.
pub trait Streams: fmt::Debug + Send + Sync + 'static {
    /// Activation type, `T`.
    fn dtype(&self) -> DType;
    /// Width of a row of activations.
    fn hidden(&self) -> usize;
    /// Streams per row.
    fn count(&self) -> usize;

    /// Descriptor of `n` rows of activations.
    fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype(), [n, self.hidden()])
    }

    /// Descriptor of the streams of `n` rows.
    fn streams(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype(), [n, self.count(), self.hidden()])
    }

    /// Rows whose streams `buffer` holds. Fails unless they fill it and there is at least one.
    fn stream_rows(&self, buffer: &impl DeviceBuffer) -> Result<usize> {
        let width = self.count().checked_mul(self.hidden()).unwrap_or(0);
        TensorDesc::count_rows(self.dtype(), width, buffer.byte_len())
    }

    /// Which of its sublayers' mixes it reads once they are written back. By default, none.
    fn mix_reads(&self) -> MixReads {
        MixReads::NONE
    }

    /// The bytes of a row of each buffer of a sublayer's mix, in order, where the merge reads the last one ([`MixReads::merge`]); none
    /// otherwise.
    fn mix_widths(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// Which of its sublayers' mixes a residual reads once they are written back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MixReads {
    /// A sublayer's entry reads the mix of the sublayer before; the first's reads none.
    pub entries: bool,
    /// The merge into the rows that the head reads reads the last sublayer's.
    pub merge: bool,
}

impl MixReads {
    /// None.
    pub const NONE: Self = Self {
        entries: false,
        merge: false,
    };
}

/// One stream: the sublayer reads its norm, and its output is added.
#[derive(Clone, Copy, Debug)]
pub struct Plain;

/// Settings of [`Plain`] residuals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlainParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row.
    pub hidden: usize,
    /// Epsilon of the norms.
    pub norm_eps: f32,
    /// Where the norms round.
    pub rounding: NormRounding,
}

impl Streams for PlainParams {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn count(&self) -> usize {
        1
    }
}

/// Weights of one [`Plain`] sublayer.
#[derive(Debug)]
pub struct PlainWeights<B: Backend> {
    /// Weight of the sublayer's input norm, `f32`.
    pub norm: B::Buffer,
}

impl ResidualKind for Plain {
    type Params = PlainParams;
    type Weights<B: Backend> = PlainWeights<B>;
    /// The weight of the last norm, `f32`.
    type Last<B: Backend> = B::Buffer;
    /// The next streams are a sum, whose gradient is each part's; and a sublayer's input is one norm of its streams.
    const GRADS: KindGrads = KindGrads {
        exit_reads: [false, false],
        entry_again: true,
    };
}

/// Several streams, mixed into each sublayer's input and back by weights computed from them.
///
/// For `S` streams of width `D`, where `T(…)` rounds to the activation type and everything else is `f32`:
///
/// - *Split.* The `S·D` values of a row, RMS-normalized without weights, times the sublayer's mixing matrix give
///   `(2 + S)·S` mixes, each part scaled and offset. `pre = sigmoid + eps`, `post = 2·sigmoid`, and
///   `comb = row softmax + eps`, then `comb` is divided by `column sum + eps` once and, `rounds - 1` times, by
///   `row sum + eps` and by `column sum + eps`.
/// - *Input.* `T(Σ pre[s] · stream[s])`, then the sublayer's RMSNorm.
/// - *Write-back.* `T(T(T(post[s]) · output) + T(Σ_t T(comb[t][s]) · stream[t]))`, all from the old streams.
/// - *Merge.* `T(Σ stream[s] · (1/S))`, summed in stream order, then the selected RMSNorm.
///
/// Those are the defaults; [`HyperArithmetic`] names the other choices of each.
#[derive(Clone, Copy, Debug)]
pub struct HyperConnections;

/// Settings of [`HyperConnections`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a stream.
    pub hidden: usize,
    /// Number of streams.
    pub streams: usize,
    /// Epsilon of every RMSNorm.
    pub norm_eps: f32,
    /// Epsilon of the mix.
    pub mix_eps: f32,
    /// Rounds of balancing.
    pub rounds: usize,
    /// Where it reads what, and rounds.
    pub arithmetic: HyperArithmetic,
}

/// The choices of a [`HyperConnections`] residual's arithmetic, each by default as its type's documentation says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperArithmetic {
    /// The `pre` that a sublayer's input mixes the streams by.
    pub pre: PreFrom,
    /// What the mixes are projected from.
    pub mixes: MixesFrom,
    /// Where the sublayers' and the last norms round.
    pub norm: NormRounding,
    /// How the write-back rounds.
    pub write_back: WriteBack,
    /// How the streams join into the rows the head reads.
    pub merge: Merge,
}

/// The `pre` that a sublayer's input mixes the streams by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PreFrom {
    /// Its own.
    #[default]
    Own,
    /// The previous sublayer's, which its [`Mix`] carries ([`HyperArithmetic::carries_pre`]); the first sublayer's is `[1, 0, …, 0]`.
    Previous,
}

/// What a sublayer's mixes are projected from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MixesFrom {
    /// The streams RMS-normalized without weights.
    #[default]
    Normed,
    /// The streams as they are, each mix then times their inverse RMS.
    Raw,
}

/// How a sublayer's write-back rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WriteBack {
    /// `T(T(T(post[s]) · output) + T(Σ_t T(comb[t][s]) · stream[t]))`.
    #[default]
    Rounded,
    /// `T(post[s] · output + Σ_t comb[t][s] · stream[t])`, the sum in stream order, all in `f32`.
    Once,
}

/// How the streams join into the rows the head reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Merge {
    /// `T(Σ stream[s] · (1/S))`.
    #[default]
    Mean,
    /// `T(Σ pre[s] · stream[s])`, by the last sublayer's `pre`, which its [`Mix`] carries, in `f32`.
    ByPre,
}

impl HyperParams {
    /// Mixes per row: `pre`, `post` and `comb`.
    pub const fn mixes(&self) -> usize {
        (2 + self.streams) * self.streams
    }

    /// The shape of a sublayer's mixing matrix, `[mixes, streams · hidden]`. Fails unless there are streams and both fit a number.
    pub fn mix_shape(&self) -> Result<[usize; 2]> {
        let (streams, hidden) = (self.streams, self.hidden);
        let mixes = (streams.checked_add(2)).and_then(|kinds| kinds.checked_mul(streams));
        match (mixes, streams.checked_mul(hidden)) {
            (Some(mixes), Some(width)) if streams > 0 => Ok([mixes, width]),
            _ => Err(Error::mismatch(ResidualError::Hyper { params: *self })),
        }
    }

    /// Descriptor of the write-back weights of `n` rows.
    pub fn post(&self, n: usize) -> TensorDesc {
        TensorDesc::new(DType::F32, [n, self.streams])
    }

    /// Descriptor of the stream-mixing matrices of `n` rows.
    pub fn comb(&self, n: usize) -> TensorDesc {
        TensorDesc::new(DType::F32, [n, self.streams, self.streams])
    }
}

impl Streams for HyperParams {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn count(&self) -> usize {
        self.streams
    }

    fn mix_reads(&self) -> MixReads {
        self.arithmetic.mix_reads()
    }

    /// Its post, comb and pre.
    fn mix_widths(&self) -> Vec<usize> {
        if !self.mix_reads().merge {
            return Vec::new();
        }
        let width = |desc: TensorDesc| desc.byte_len();
        vec![
            width(self.post(1)),
            width(self.comb(1)),
            width(self.post(1)),
        ]
    }
}

/// Weights of one [`HyperConnections`] sublayer, all `f32`.
#[derive(Debug)]
pub struct HyperWeights<B: Backend> {
    /// Weight of the sublayer's input norm, `[hidden]`.
    pub norm: B::Buffer,
    /// Mixing matrix, `[mixes, streams · hidden]`.
    pub mix: B::Buffer,
    /// Offset of each mix, `[mixes]`.
    pub base: B::Buffer,
    /// Scales of `pre`, `post` and `comb`, `[3]`.
    pub scale: B::Buffer,
}

impl ResidualKind for HyperConnections {
    type Params = HyperParams;
    type Weights<B: Backend> = HyperWeights<B>;
    /// The weight of the last norm, `f32`.
    type Last<B: Backend> = B::Buffer;
}

/// Several streams; each sublayer reads the mean of the normed streams, each value weighed by a low-rank mixer of them, and its output
/// is added to each stream, weighed per stream.
///
/// Of a row of `s` streams `x`, in `f32` but where `T(…)` rounds to the activation type:
///
/// - `n = T(x · (Σ x² / width + eps)^-1/2 · norm)`, each stream on its own, rounded once.
/// - What the sublayer reads, each channel: `T(Σ g / s)` over the streams' values `g = T(T(sigmoid(T(up · low))) · n)`, in order of the
///   streams, where `low = T(silu(T(T(down · n) / s)))`. The last mixer gives the rows that the head reads, with no norm after.
/// - Written back, each stream is `T(x + T(output · w))`, `x` as it was before the norm, of the stream's `w = T(2 ·
///   T(sigmoid(T(T(inject · n) / s))))`.
#[derive(Clone, Copy, Debug)]
pub struct GatedStreams;

/// Settings of [`GatedStreams`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a stream.
    pub hidden: usize,
    /// Number of streams.
    pub streams: usize,
    /// Rank of the mixer.
    pub rank: usize,
    /// Epsilon of the streams' norms.
    pub norm_eps: f32,
}

impl GatedParams {
    /// Width of all streams, `streams · hidden`. Fails unless the streams and their mixers' rank are positive.
    pub fn width(&self) -> Result<usize> {
        let width = self.streams.checked_mul(self.hidden);
        let width = width.filter(|_| self.rank > 0 && self.streams > 0);
        width.ok_or_else(|| Error::mismatch(ResidualError::Gated { params: *self }))
    }

    /// Descriptor of the weights of `n` rows' outputs on each stream.
    pub fn inject(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.streams])
    }
}

impl Streams for GatedParams {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn count(&self) -> usize {
        self.streams
    }
}

/// Weights of one [`GatedStreams`] mixer. `W` is the width of all streams, `streams · hidden`.
#[derive(Debug)]
pub struct GatedWeights<B: Backend> {
    /// The type that `down`, `up` and `inject` are stored in.
    pub stored: DType,
    /// Weight of each stream's norm, as it is applied, `[W]`, `f32`.
    pub norm: B::Buffer,
    /// Down to the rank, `[rank, W]`.
    pub down: B::Buffer,
    /// Back up, `[W, rank]`.
    pub up: B::Buffer,
    /// How much of the output each stream gets, `[streams, W]`; none in the last mixer.
    pub inject: Option<B::Buffer>,
}

impl ResidualKind for GatedStreams {
    type Params = GatedParams;
    type Weights<B: Backend> = GatedWeights<B>;
    /// A mixer without `inject`.
    type Last<B: Backend> = GatedWeights<B>;
}

/// Checks the sizes of a [`GatedStreams`] mixer, which injects if `injects`, on `streams`, whose mixed rows go to `out`, before anything
/// is encoded. Returns the number of rows.
pub fn check_gated<B: Backend>(
    params: &GatedParams,
    weights: &GatedWeights<B>,
    injects: bool,
    streams: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let rows = check_start(params, out, streams)?;
    let width = params.width()?;
    let stored = weights.stored;
    for (buffer, dtype, shape) in [
        (&weights.norm, DType::F32, &[width][..]),
        (&weights.down, stored, &[params.rank, width]),
        (&weights.up, stored, &[width, params.rank]),
    ] {
        TensorDesc::new(dtype, shape).check_bytes(buffer.byte_len())?;
    }
    match (&weights.inject, injects) {
        (Some(inject), true) => {
            TensorDesc::new(stored, [params.streams, width]).check_bytes(inject.byte_len())?;
        }
        (None, false) => {}
        _ => {
            return Err(Error::contract(ResidualError::Injection));
        }
    }
    Ok(rows)
}

/// Checks the sizes of a [`Residual::start`] call, before anything is encoded. Returns the number of rows.
pub fn check_start<D: DeviceBuffer>(params: &impl Streams, x: &D, streams: &D) -> Result<usize> {
    let rows = params.stream_rows(streams)?;
    params.rows(rows).check_bytes(x.byte_len())?;
    Ok(rows)
}

/// Checks the sizes of a [`Residual::merge`] call, or of a [`Plain`] one's [`enter`](Residual::enter), before anything is encoded.
/// Returns the number of rows.
pub fn check_merge<D: DeviceBuffer>(
    params: &impl Streams,
    norm: &D,
    streams: &D,
    out: &D,
) -> Result<usize> {
    TensorDesc::new(DType::F32, [params.hidden()]).check_bytes(norm.byte_len())?;
    check_start(params, out, streams)
}

/// Fails unless `mix` is a [`Plain`] residual's, which is nothing.
pub fn check_unit<B: Backend>(mix: &Mix<B>) -> Result<()> {
    match mix {
        Mix::Unit => Ok(()),
        Mix::Buffers(_) => Err(Error::mismatch(ResidualError::PlainMix)),
    }
}

/// A [`Plain`] residual's [`exit`](Residual::exit): `next = streams + output`.
pub fn plain_exit<B: Add>(
    backend: &B,
    batch: &mut B::Batch,
    params: &PlainParams,
    [streams, output]: [&B::Buffer; 2],
    mix: &Mix<B>,
    next: &mut B::Buffer,
) -> Result<()> {
    check_unit(mix)?;
    check_start(params, output, streams)?;
    backend.add(batch, params.dtype, streams, output, next)
}

/// Checks the sizes of a [`HyperConnections`] call of [`Residual::enter`], before anything is encoded. Returns the number of rows.
pub fn check_enter<B: Backend>(
    params: &HyperParams,
    weights: &HyperWeights<B>,
    streams: &B::Buffer,
    input: &B::Buffer,
) -> Result<usize> {
    let rows = check_merge(params, &weights.norm, streams, input)?;
    let (hidden, count) = (params.hidden, params.streams);
    // A row's streams fit, so there are far fewer than fit a number.
    for (buffer, shape) in [
        (&weights.mix, &[2 + count, count, count, hidden][..]),
        (&weights.base, &[2 + count, count]),
        (&weights.scale, &[3]),
    ] {
        TensorDesc::new(DType::F32, shape).check_bytes(buffer.byte_len())?;
    }
    Ok(rows)
}

/// Checks the sizes of a [`HyperConnections`] call of [`Residual::exit`], before anything is encoded. Returns the number of rows, and
/// the mix's write-back weights and matrices.
pub fn check_exit<'a, B: Backend>(
    params: &HyperParams,
    streams: &B::Buffer,
    output: &B::Buffer,
    mix: &'a Mix<B>,
    next: &B::Buffer,
) -> Result<(usize, [&'a B::Buffer; 2])> {
    let rows = check_start(params, output, streams)?;
    params.streams(rows).check_bytes(next.byte_len())?;
    let Mix::Buffers(mix) = mix else {
        return Err(Error::mismatch(ResidualError::MissingHyperMix));
    };
    let (Some(post), Some(comb)) = (mix.first(), mix.get(1)) else {
        return Err(Error::mismatch(ResidualError::HyperBuffers));
    };
    params.post(rows).check_bytes(post.byte_len())?;
    params.comb(rows).check_bytes(comb.byte_len())?;
    Ok((rows, [post, comb]))
}

/// Checks the sizes of a [`GatedStreams`] call of [`Residual::exit`], before anything is encoded. Returns the number of rows, and the
/// mix's injection.
pub fn check_gated_exit<'a, B: Backend>(
    params: &GatedParams,
    streams: &B::Buffer,
    output: &B::Buffer,
    mix: &'a Mix<B>,
    next: &B::Buffer,
) -> Result<(usize, &'a B::Buffer)> {
    let rows = check_start(params, output, streams)?;
    params.streams(rows).check_bytes(next.byte_len())?;
    let Mix::Buffers(mix) = mix else {
        return Err(Error::mismatch(ResidualError::MissingGatedMix));
    };
    let [inject] = &mix[..] else {
        return Err(Error::mismatch(ResidualError::GatedBuffers));
    };
    params.inject(rows).check_bytes(inject.byte_len())?;
    Ok((rows, inject))
}

impl Default for HyperArithmetic {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl HyperArithmetic {
    /// Each choice's default.
    pub const DEFAULT: Self = Self {
        pre: PreFrom::Own,
        mixes: MixesFrom::Normed,
        norm: NormRounding::Twice,
        write_back: WriteBack::Rounded,
        merge: Merge::Mean,
    };

    /// Which of its sublayers' mixes it reads once they are written back: the one before, for [`PreFrom::Previous`]; the last, for
    /// [`Merge::ByPre`].
    pub fn mix_reads(&self) -> MixReads {
        MixReads {
            entries: self.pre == PreFrom::Previous,
            merge: self.merge == Merge::ByPre,
        }
    }

    /// Whether a sublayer's mix carries its `pre`, as a third buffer `[rows, S]` `f32`: for the next sublayer to read
    /// ([`PreFrom::Previous`]), or the head ([`Merge::ByPre`]).
    pub fn carries_pre(&self) -> bool {
        let reads = self.mix_reads();
        reads.entries || reads.merge
    }

    /// Fails unless it is the default, for a backend that computes no other.
    pub fn check_default(&self) -> Result<()> {
        if *self == Self::DEFAULT {
            Ok(())
        } else {
            Err(Error::capability(ResidualError::Arithmetic))
        }
    }
}

/// The `pre` that `previous`, a [`HyperConnections`] sublayer's mix of `rows` rows, carries for the next ([`PreFrom::Previous`]), if
/// it is given. Fails if it doesn't carry one.
pub fn previous_pre<'a, B: Backend>(
    params: &HyperParams,
    rows: usize,
    previous: Option<&'a Mix<B>>,
) -> Result<Option<&'a B::Buffer>> {
    let Some(previous) = previous else {
        return Ok(None);
    };
    let pre = match previous {
        Mix::Buffers(mix) => mix.get(2),
        Mix::Unit => None,
    };
    let pre = pre.ok_or_else(|| Error::contract(ResidualError::MissingPre))?;
    params.post(rows).check_bytes(pre.byte_len())?;
    Ok(Some(pre))
}

/// Residuals of kind `K`.
pub trait Residual<K: ResidualKind>: Backend {
    /// Encodes the first streams: every stream of a row starts as that row of `x`.
    fn start(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        x: &Self::Buffer,
        streams: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes a sublayer's normalized input, and returns its mix. `previous` is the previous sublayer's mix, for a residual whose
    /// sublayers read it; none for the first.
    fn enter(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        weights: &K::Weights<Self>,
        streams: &Self::Buffer,
        previous: Option<&Mix<Self>>,
        input: &mut Self::Buffer,
    ) -> Result<Mix<Self>>;

    /// Encodes the streams after a sublayer, from its output and the mix [`enter`](Self::enter) returned.
    fn exit(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        streams: &Self::Buffer,
        output: &Self::Buffer,
        mix: &Mix<Self>,
        next: &mut Self::Buffer,
    ) -> Result<()>;

    /// [`exit`](Self::exit) of one sublayer, then [`enter`](Self::enter) of the next, with its `weights`, or neither if one fails.
    /// Backends override it with a fused kernel with the same bits.
    #[expect(clippy::too_many_arguments, reason = "the operands of two operations")]
    fn step(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        weights: &K::Weights<Self>,
        streams: &Self::Buffer,
        output: &Self::Buffer,
        mix: &Mix<Self>,
        next: &mut Self::Buffer,
        input: &mut Self::Buffer,
    ) -> Result<Mix<Self>> {
        batch.atomically(|batch| {
            self.exit(batch, params, streams, output, mix, next)?;
            self.enter(batch, params, weights, next, Some(mix), input)
        })
    }

    /// Encodes the rows that the head reads, joined from the streams by `last`, which the architecture selects. `previous` is the
    /// last sublayer's mix, for a residual that joins by it.
    fn merge(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        last: &K::Last<Self>,
        streams: &Self::Buffer,
        previous: Option<&Mix<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// A [`Residual`] whose rows don't depend on the other rows of the call, as exact mode requires.
pub trait ExactResidual<K: ResidualKind>: Residual<K> {}

/// The gradients of residuals of kind `K`, `f32`, laid out as their forward's operands, each step's in reverse. A mix's gradient is the
/// kind's own, as its mix is; [`Mix::Unit`] if it has none.
pub trait ResidualBack<K: ResidualKind>: Residual<K> {
    /// Encodes the gradient of [`start`](Residual::start)'s `x`: each row's streams' gradients, summed in stream order.
    fn start_back(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        dstreams: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;

    /// Encodes the gradient of [`enter`](Residual::enter)'s streams from its input's, `dinput`, and its mix's, `dmix`, those that are
    /// there; with neither, it is zero.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a step's backward"
    )]
    fn enter_back(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        weights: &K::Weights<Self>,
        streams: &Self::Buffer,
        dinput: Option<&Self::Buffer>,
        dmix: Option<&Mix<Self>>,
        dstreams: Contribution<'_, Self>,
    ) -> Result<()>;

    /// Encodes the gradients asked for of [`exit`](Residual::exit)'s streams and output, in that order, from its next streams',
    /// `dnext`, and returns its mix's. `saved` are the forward's streams and output, those the kind's backward reads, as its stage's
    /// declaration says: [`Plain`]'s reads neither.
    fn exit_back(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        saved: [Option<&Self::Buffer>; 2],
        mix: &Mix<Self>,
        dnext: &Self::Buffer,
        gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<Mix<Self>>;

    /// Encodes the gradient of [`merge`](Residual::merge)'s streams from its output's, `dout`.
    fn merge_back(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        last: &K::Last<Self>,
        streams: &Self::Buffer,
        dout: &Self::Buffer,
        dstreams: Contribution<'_, Self>,
    ) -> Result<()>;
}
