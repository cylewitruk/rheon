//! Ways to route rows to experts.

use std::{cmp::Ordering, fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Activations, Backend, CombineOrder, DType, DeviceBuffer as _, Error, HostMatrix as _,
    QuantFormat, Result, RouteRow, Routing, TensorDesc, TensorSource, TensorView,
};

use crate::{
    base::{load::check_matrix, softmax},
    moe::{MoeRouter, Normalize, RouterParams, RouterWeights},
};

mod back;
pub use back::*;

/// Score inputs, expert indices and route sizes.
#[derive(Debug, thiserror::Error)]
pub enum RouteError {
    /// A route has too many picks to index.
    #[error("the route gradient cannot address its picks")]
    GradientSize,
    /// The backward is missing the host route's saved derivative.
    #[error("the route's saved derivative is absent")]
    Tape,
    /// Bias and score counts differ.
    #[error("{actual} of {expected} biases")]
    Bias {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The token has no table entry.
    #[error("token {token:?} isn't in the table")]
    Table {
        /// Token identifier.
        token: Option<u32>,
    },
    /// The selected expert is out of range.
    #[error("expert {expert} of {count}")]
    Expert {
        /// Selected expert index.
        expert: usize,
        /// Number of entries.
        count: usize,
    },
    /// Weights must have a floating-point type.
    #[error("weights that aren't floats")]
    WeightType,
    /// The expert or pick count is invalid.
    #[error("a route of rows to {top} of {experts} experts")]
    Sizes {
        /// Picks per row.
        top: usize,
        /// Expert count.
        experts: usize,
    },
    /// The eligibility mask has a different length.
    #[error("{eligible} eligible experts of {experts}")]
    Mask {
        /// Eligibility mask length.
        eligible: usize,
        /// Expert count.
        experts: usize,
    },
    /// A packed router cannot encode these counts.
    #[error(
        "packed route of width {hidden}, rows {dtype:?}, logits {logits:?}, choosing {top} of {experts} experts"
    )]
    Packed {
        /// Hidden width.
        hidden: usize,
        /// Input element type.
        dtype: DType,
        /// Logit element type.
        logits: DType,
        /// Picks per row.
        top: usize,
        /// Number of available experts.
        experts: usize,
    },
    /// The packed route does not accept this mask or bias.
    #[error("a packed route has no eligibility mask or bias for the choice")]
    PackedMask,
}

/// A router's matrix `name` of `source`, `[experts, hidden]` as `shape` says, stored in `format`, on the host in `f32`: each weight rounded
/// to `rounded` first, if given, as a checkpoint of activations of that type holds it.
pub fn router_values<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    name: &str,
    shape: [usize; 2],
    rounded: Option<DType>,
) -> Result<Vec<f32>> {
    let matrix = format.matrix(source, name, Some(shape[1]))?;
    check_matrix(name, matrix.shape(), shape)?;
    let values = matrix.values()?.into_iter();
    Ok(match rounded {
        Some(dtype) => values.map(|w| dtype.round(w)).collect(),
        None => values.collect(),
    })
}

/// A way to route rows on backend `B`: what it records, and how its result is read on the host.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't route on `{B}`",
    label = "this doesn't implement `Routes<{B}>`"
)]
pub trait Routes<B: Backend>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer's router keeps.
    type Weights: Send + Sync;

    /// Whether it reads the rows' tokens.
    const TOKENS: bool;

    /// The rows it reads.
    fn rows(params: &Self::Params) -> Activations;

    /// Descriptor of what it writes for `n` rows.
    fn route(params: &Self::Params, n: usize) -> TensorDesc;

    /// Encodes what the host needs to know for the rows of `x` into `out`. `tokens` are the rows' (`u32`), if it reads them.
    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        tokens: Option<&B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// The route in a buffer that [`encode`](Self::encode) wrote, for rows with these tokens, if it reads them. The batch that
    /// wrote it must have completed.
    fn land(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        route: &B::Buffer,
        tokens: Option<&B::Buffer>,
    ) -> Result<Routing>;
}

/// The claim that a way to route is deterministic, and that a row's route doesn't depend on which other rows, or how many, are in
/// the batch, as exact mode requires. Tests prove it; the trait records it.
///
/// A backend's own kernel needs the backend's claim ([`ExactRouter`]):
///
/// ```
/// use rheon_layers::moe::{ExactRouter, ExactRoutes, Fused};
///
/// fn exact<B: ExactRouter>() -> impl ExactRoutes<B> {
///     Fused
/// }
/// ```
///
/// ```compile_fail,E0277
/// use rheon_layers::moe::{ExactRoutes, Fused, MoeRouter};
///
/// fn exact<B: MoeRouter>() -> impl ExactRoutes<B> {
///     Fused
/// }
/// ```
pub trait ExactRoutes<B: Backend>: Routes<B> {}

impl<B: ExactRouter> ExactRoutes<B> for Fused {}

/// The same claim, for a backend's [`MoeRouter`].
pub trait ExactRouter: MoeRouter {}

/// The same claim, for a part of a [`Parted`] route.
pub trait ExactPart: 'static {}

impl<B, S, P, W> ExactRoutes<B> for Parted<S, P, W>
where
    B: RouteSteps,
    S: Score + ExactPart,
    P: Pick + ExactPart,
    W: Weigh + ExactPart,
{
}

macro_rules! exact_parts {
    ($($part:ty),*) => { $(impl ExactPart for $part {})* };
}

exact_parts!(
    Raw,
    Sigmoid,
    SqrtSoftplus,
    Softmax,
    Best,
    Table,
    OfScores,
    SoftmaxOfPicks
);

/// The backend's own kernel ([`MoeRouter`]), which reads no scores back.
#[derive(Clone, Copy, Debug)]
pub struct Fused;

impl<B: MoeRouter> Routes<B> for Fused {
    type Params = RouterParams;
    type Weights = RouterWeights<B>;

    const TOKENS: bool = false;

    fn rows(params: &RouterParams) -> Activations {
        Activations {
            dtype: params.dtype,
            width: params.hidden,
        }
    }

    fn route(params: &RouterParams, n: usize) -> TensorDesc {
        params.route(n)
    }

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &RouterParams,
        weights: &RouterWeights<B>,
        x: &B::Buffer,
        _: Option<&B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.route(batch, params, weights, x, out)
    }

    fn land(
        backend: &B,
        params: &RouterParams,
        _: &RouterWeights<B>,
        route: &B::Buffer,
        _: Option<&B::Buffer>,
    ) -> Result<Routing> {
        backend.read_route(params, route)
    }
}

/// A way to route whose route on the device is packed as [`RouterParams::route`] describes, and which [lands](Routes::land) what that
/// says: the same experts, weights and order.
pub trait DeviceRoutes<B: Backend>: Routes<B> {
    /// The settings of that.
    fn router(params: &Self::Params) -> RouterParams;
}

impl<B: MoeRouter> DeviceRoutes<B> for Fused {
    fn router(params: &RouterParams) -> RouterParams {
        *params
    }
}

/// What a [`Parted`] route needs of a backend. The same row and weights always give the same logits, whatever else is in the batch.
pub trait RouteSteps: Backend {
    /// Encodes `out = x · matrixᵀ + bias` for the rows of `x`, of `hidden` values of the first type, and an `f32` matrix of
    /// `[experts, hidden]`, accumulated in `f32`, with an `f32` bias for each expert if there is one, and rounded once, to the second
    /// type.
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    fn logits(
        &self,
        batch: &mut Self::Batch,
        types: [DType; 2],
        hidden: usize,
        matrix: &Self::Buffer,
        bias: Option<&Self::Buffer>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// The bytes of a buffer that nothing writes any more.
    fn bytes(&self, buffer: &Self::Buffer) -> Result<Vec<u8>>;
}

/// `value` rounded to type `t`, `f32`, `f16` or `bf16`.
fn round(t: DType, value: f32) -> f32 {
    t.round(value)
}

/// How logits become scores. `t` is the logits' type.
pub trait Score: 'static {
    /// Turns a row's logits into its scores, and returns the scores' type.
    fn score(t: DType, logits: &mut [f32]) -> DType;
}

/// The logits themselves.
#[derive(Clone, Copy, Debug)]
pub struct Raw;

impl Score for Raw {
    fn score(t: DType, _: &mut [f32]) -> DType {
        t
    }
}

/// `1 / (1 + exp(-v))`, in the logits' type.
#[derive(Clone, Copy, Debug)]
pub struct Sigmoid;

impl Score for Sigmoid {
    fn score(t: DType, logits: &mut [f32]) -> DType {
        for v in logits {
            *v = round(t, 1.0 / (1.0 + (-*v).exp()));
        }
        t
    }
}

/// `sqrt(softplus(v))`, both in the logits' type.
#[derive(Clone, Copy, Debug)]
pub struct SqrtSoftplus;

impl Score for SqrtSoftplus {
    fn score(t: DType, logits: &mut [f32]) -> DType {
        for v in logits {
            *v = round(t, round(t, softplus(*v).0).sqrt());
        }
        t
    }
}

/// Softplus and the exponential its curved branch used.
fn softplus(v: f32) -> (f32, Option<f32>) {
    if v > 20.0 {
        (v, None)
    } else {
        let exp = v.exp();
        (exp.ln_1p(), Some(exp))
    }
}

/// A softmax over all experts, in `f32`.
#[derive(Clone, Copy, Debug)]
pub struct Softmax;

impl Score for Softmax {
    fn score(_: DType, logits: &mut [f32]) -> DType {
        softmax(logits);
        DType::F32
    }
}

/// [`Softmax`] in `f32`, each score then rounded to the logits' type, as MLX's routers do.
#[derive(Clone, Copy, Debug)]
pub struct RoundedSoftmax;

impl Score for RoundedSoftmax {
    fn score(t: DType, logits: &mut [f32]) -> DType {
        softmax(logits);
        for score in logits {
            *score = round(t, *score);
        }
        t
    }
}

/// Which experts a row picks.
pub trait Pick: 'static {
    /// What a layer's picks depend on.
    type Weights: fmt::Debug + Send + Sync;

    /// Whether they depend on the row's token.
    const TOKENS: bool;

    /// The picks of a row with these scores, best or first first. An expert that isn't `eligible` is never picked.
    fn pick(
        weights: &Self::Weights,
        top: usize,
        scores: &[f32],
        eligible: impl Fn(usize) -> bool,
        token: Option<u32>,
    ) -> Result<Vec<usize>>;
}

/// The experts with the best scores, the lower one first among equals. NaN is worst.
#[derive(Clone, Copy, Debug)]
pub struct Best;

impl Pick for Best {
    /// Added to the scores for the choice alone, one per expert; or nothing.
    type Weights = Vec<f32>;

    const TOKENS: bool = false;

    fn pick(
        bias: &Vec<f32>,
        top: usize,
        scores: &[f32],
        eligible: impl Fn(usize) -> bool,
        _: Option<u32>,
    ) -> Result<Vec<usize>> {
        if !bias.is_empty() && bias.len() != scores.len() {
            return Err(Error::mismatch(RouteError::Bias {
                actual: bias.len(),
                expected: scores.len(),
            }));
        }
        let score = |e: usize| scores[e] + bias.get(e).copied().unwrap_or(0.0);
        let mut ids: Vec<usize> = (0..scores.len()).filter(|&e| eligible(e)).collect();
        ids.sort_by(|&a, &b| {
            let (x, y) = (score(a), score(b));
            let nan = x.is_nan().cmp(&y.is_nan());
            nan.then_with(|| y.partial_cmp(&x).unwrap_or(Ordering::Equal))
                .then(a.cmp(&b))
        });
        ids.truncate(top);
        Ok(ids)
    }
}

/// The experts that a table gives for the row's token, in its order. One that isn't eligible is left out.
#[derive(Clone, Copy, Debug)]
pub struct Table;

impl Pick for Table {
    /// `top` experts for each token, shared by every layer that picks by them.
    type Weights = Arc<[u16]>;

    const TOKENS: bool = true;

    fn pick(
        table: &Arc<[u16]>,
        top: usize,
        scores: &[f32],
        eligible: impl Fn(usize) -> bool,
        token: Option<u32>,
    ) -> Result<Vec<usize>> {
        let missing = || Error::mismatch(RouteError::Table { token });
        let start = token
            .and_then(|t| usize::try_from(t).ok()?.checked_mul(top))
            .ok_or_else(missing)?;
        let row = table.get(start..).and_then(|rest| rest.get(..top));
        let ids = row.ok_or_else(missing)?.iter().map(|&e| usize::from(e));
        let ids: Vec<usize> = ids.collect();
        match ids.iter().find(|e| **e >= scores.len()) {
            Some(e) => Err(Error::mismatch(RouteError::Expert {
                expert: *e,
                count: scores.len(),
            })),
            None => Ok(ids.into_iter().filter(|&e| eligible(e)).collect()),
        }
    }
}

/// How much each pick counts.
pub trait Weigh: 'static {
    /// Its settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;

    /// Turns the scores of a row's picks, of type `t`, into their weights.
    fn weigh(params: &Self::Params, t: DType, scores: &mut [f32]) -> Result<()>;
}

/// The scores, divided by their sum or not, and scaled. Every result is rounded to the scores' type, then to another if one is
/// given.
#[derive(Clone, Copy, Debug)]
pub struct OfScores;

/// Settings of [`OfScores`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OfScoresParams {
    /// When they are divided by their sum.
    pub normalize: Normalize,
    /// Added to the sum.
    pub epsilon: f32,
    /// Multiplies them.
    pub scale: f32,
    /// The type of the weights, if it isn't the scores'.
    pub to: Option<DType>,
}

impl Weigh for OfScores {
    type Params = OfScoresParams;

    fn weigh(params: &OfScoresParams, t: DType, scores: &mut [f32]) -> Result<()> {
        let to = params.to.unwrap_or(t);
        if !matches!(to, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::capability(RouteError::WeightType));
        }
        if params.normalize.applies(scores.len()) {
            let sum = scores.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0);
            let sum = round(t, round(t, sum) + params.epsilon);
            for w in &mut *scores {
                *w = round(t, *w / sum);
            }
        }
        for w in scores {
            *w = round(to, round(t, *w * params.scale));
        }
        Ok(())
    }
}

/// A softmax over the picks, rounded to the scores' type.
#[derive(Clone, Copy, Debug)]
pub struct SoftmaxOfPicks;

impl Weigh for SoftmaxOfPicks {
    type Params = ();

    fn weigh((): &(), t: DType, scores: &mut [f32]) -> Result<()> {
        softmax(scores);
        for w in scores {
            *w = round(t, *w);
        }
        Ok(())
    }
}

/// Logits on the device, and the rest on the host, in parts: how logits become scores, which experts are picked, and how much each
/// counts. It reads all logits back, so it isn't for speed.
pub struct Parted<S, P, W>(PhantomData<(S, P, W)>);

/// Sizes and settings of a [`Parted`] route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartedParams<W> {
    /// Type of the rows routed.
    pub dtype: DType,
    /// Type of the logits.
    pub logits: DType,
    /// Width of a row.
    pub hidden: usize,
    /// Experts to choose from.
    pub experts: usize,
    /// Experts picked per row, at most.
    pub top: usize,
    /// How much each counts.
    pub weigh: W,
    /// Order in which a row's picks are added up.
    pub order: CombineOrder,
}

/// What a layer's [`Parted`] route keeps.
#[derive(Debug)]
pub struct PartedWeights<B: Backend, P> {
    /// `[experts, hidden]`, in `f32`.
    pub matrix: B::Buffer,
    /// Added to the logits, one per expert, in `f32`, before they are rounded.
    pub bias: Option<B::Buffer>,
    /// What the picks depend on.
    pub pick: P,
    /// Which experts may be picked, one per expert; or nothing, for all. Scores and weights don't depend on it.
    pub eligible: Vec<bool>,
}

impl<B, S, P, W> Routes<B> for Parted<S, P, W>
where
    B: RouteSteps,
    S: Score,
    P: Pick,
    W: Weigh,
{
    type Params = PartedParams<W::Params>;
    type Weights = PartedWeights<B, P::Weights>;

    const TOKENS: bool = P::TOKENS;

    fn rows(params: &Self::Params) -> Activations {
        Activations {
            dtype: params.dtype,
            width: params.hidden,
        }
    }

    fn route(params: &Self::Params, n: usize) -> TensorDesc {
        TensorDesc::new(params.logits, [n, params.experts])
    }

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        _: Option<&B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        if params.top == 0 || params.experts == 0 || params.experts > 1 << 16 {
            return Err(Error::mismatch(RouteError::Sizes {
                top: params.top,
                experts: params.experts,
            }));
        }
        let eligible = weights.eligible.len();
        if eligible != 0 && eligible != params.experts {
            return Err(Error::mismatch(RouteError::Mask {
                eligible,
                experts: params.experts,
            }));
        }
        let types = [params.dtype, params.logits];
        let (matrix, bias) = (&weights.matrix, weights.bias.as_ref());
        backend.logits(batch, types, params.hidden, matrix, bias, x, out)
    }

    fn land(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        route: &B::Buffer,
        tokens: Option<&B::Buffer>,
    ) -> Result<Routing> {
        let (mut logits, tokens) =
            read_parted::<B, P>(backend, params.logits, params.experts, route, tokens)?;
        let picks = (&weights.pick, weights.eligible.as_slice());
        Ok(Routing {
            rows: parted_rows::<S, P, W>(params, picks, &mut logits, &tokens)?,
            order: params.order,
        })
    }
}

/// Reads the logits and the token ids a parted route uses on the host.
fn read_parted<B: RouteSteps, P: Pick>(
    backend: &B,
    dtype: DType,
    experts: usize,
    logits: &B::Buffer,
    tokens: Option<&B::Buffer>,
) -> Result<(Vec<f32>, Vec<u32>)> {
    let tokens = tokens.map(|t| backend.bytes(t)).transpose()?;
    let bytes = backend.bytes(logits)?;
    let rows = TensorDesc::count_rows(dtype, experts, bytes.len())?;
    if P::TOKENS {
        TensorDesc::new(DType::U32, [rows])
            .check_bytes(tokens.as_deref().unwrap_or_default().len())?;
    }
    let words = tokens.as_deref().unwrap_or_default().as_chunks().0.iter();
    let tokens = words.map(|&word| u32::from_le_bytes(word)).collect();
    let desc = TensorDesc::new(dtype, [rows, experts]);
    let logits = TensorView::new(desc, &bytes)?.to_f32s()?;
    Ok((logits, tokens))
}

/// The rows of a [`Parted`] route from `logits`, `[rows, experts]` of them in `f32`, with what its picks depend on and which experts
/// are eligible, and the rows' tokens if it reads them: each row's scores, picks and weights. What [`Parted`] lands on the host, and a
/// backend's [`PackedRoutes`] may finish with.
pub fn parted_rows<S: Score, P: Pick, W: Weigh>(
    params: &PartedParams<W::Params>,
    (pick, eligible): (&P::Weights, &[bool]),
    logits: &mut [f32],
    tokens: &[u32],
) -> Result<Vec<RouteRow>> {
    let t = params.logits;
    logits
        .chunks_exact_mut(params.experts)
        .enumerate()
        .map(|(row, scores)| {
            let t = S::score(t, scores);
            let mut picked = choose_parted::<P>(
                params.top,
                (pick, eligible),
                scores,
                tokens.get(row).copied(),
            )?;
            W::weigh(&params.weigh, t, &mut picked.weights)?;
            Ok(picked)
        })
        .collect()
}

/// Scores picked by a parted route, in their pick order, before weighing.
fn choose_parted<P: Pick>(
    top: usize,
    (pick, eligible): (&P::Weights, &[bool]),
    scores: &[f32],
    token: Option<u32>,
) -> Result<RouteRow> {
    let eligible = |e: usize| eligible.get(e).copied().unwrap_or(true);
    let ids = P::pick(pick, top, scores, eligible, token)?;
    let picked = ids.into_iter().map(|expert| {
        let (id, score) = (u16::try_from(expert).ok(), scores.get(expert).copied());
        id.zip(score).ok_or_else(|| {
            Error::mismatch(RouteError::Expert {
                expert,
                count: scores.len(),
            })
        })
    });
    let (ids, weights) = picked.collect::<Result<Vec<_>>>()?.into_iter().unzip();
    Ok(RouteRow { ids, weights })
}

/// Logits and their route both on the device: [`Parted`]'s settings and weights, its route finished on the device into packed picks
/// and weights ([`RouterParams::route`]), which the host reads, or experts run from in place. Only with [`Best`], for rows that each
/// pick `top` experts: no eligibility mask and no bias for the choice, which keep [`Parted`].
pub struct Packed<S, P, W>(PhantomData<(S, P, W)>);

/// A backend that finishes a [`Packed`] route on the device, its scores made by `S` and its picks weighed by `W`.
pub trait PackedRoutes<S: Score, W: Weigh>: RouteSteps {
    /// Encodes the route of `logits`, `[rows, experts]` of `params.logits`' type, into `out`, packed as [`RouterParams::route`]
    /// describes: each row's best `top` experts by score (NaN worst, the lower of equals first) and their weights.
    fn finish(
        &self,
        batch: &mut Self::Batch,
        params: &PartedParams<W::Params>,
        logits: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The claim that a backend's packed route is deterministic, and that a row's picks and weights don't depend on which other rows, or how
/// many, are in the batch, as exact mode requires. Tests prove it; the trait records it, for [`Packed`]'s [`ExactRoutes`]:
///
/// ```
/// use rheon_layers::moe::{Best, ExactPackedRoutes, ExactRoutes, OfScores, Packed, Softmax};
///
/// fn exact<R: ExactRoutes<B>, B: ExactPackedRoutes<Softmax, OfScores>>() {}
///
/// fn packed<B: ExactPackedRoutes<Softmax, OfScores>>() {
///     exact::<Packed<Softmax, Best, OfScores>, B>();
/// }
/// ```
///
/// Not on a backend that finishes them and claims nothing:
///
/// ```compile_fail,E0277
/// use rheon_layers::moe::{Best, ExactRoutes, OfScores, Packed, PackedRoutes, Softmax};
///
/// fn exact<R: ExactRoutes<B>, B: PackedRoutes<Softmax, OfScores>>() {}
///
/// fn packed<B: PackedRoutes<Softmax, OfScores>>() {
///     exact::<Packed<Softmax, Best, OfScores>, B>();
/// }
/// ```
pub trait ExactPackedRoutes<S: Score, W: Weigh>: PackedRoutes<S, W> {}

impl<B, S, W> ExactRoutes<B> for Packed<S, Best, W>
where
    B: ExactPackedRoutes<S, W>,
    S: Score,
    W: Weigh,
{
}

/// Checks a [`RouteSteps::logits`] call before anything is encoded, and returns its rows and experts: `x` holds rows of `hidden`
/// values of the first type, one at least, `matrix` an `f32` row of `hidden` for each expert, `out` the experts' logits for each row in
/// the second type, and `bias`, if any, an `f32` for each expert.
pub fn check_logits<B: Backend>(
    [from, to]: [DType; 2],
    hidden: usize,
    matrix: &B::Buffer,
    bias: Option<&B::Buffer>,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<[usize; 2]> {
    let rows = TensorDesc::count_rows(from, hidden, x.byte_len())?;
    let experts = TensorDesc::count_rows(DType::F32, hidden, matrix.byte_len())?;
    TensorDesc::new(to, [rows, experts]).check_bytes(out.byte_len())?;
    if let Some(bias) = bias {
        TensorDesc::new(DType::F32, [experts]).check_bytes(bias.byte_len())?;
    }
    Ok([rows, experts])
}

/// Whether the picks fit and each expert can be numbered by a u16.
pub fn valid_route_sizes(experts: usize, top: usize) -> bool {
    top > 0 && top <= experts && experts <= 1 << 16
}

/// Checks the sizes of a route of rows to `top` of `experts` each: `1 <= top <= experts <= 65,536`, as experts are numbered by a `u16`.
pub fn check_route_sizes(experts: usize, top: usize) -> Result<()> {
    if !valid_route_sizes(experts, top) {
        return Err(Error::mismatch(RouteError::Sizes { top, experts }));
    }
    Ok(())
}

/// Checks a [`PackedRoutes::finish`] call before anything is encoded, and returns its rows: `logits` holds rows of the experts'
/// logits, one at least, and `out` a packed route of as many rows.
pub fn check_finish<B: Backend, W: fmt::Debug>(
    params: &PartedParams<W>,
    logits: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    check_packed(params)?;
    let rows = TensorDesc::count_rows(params.logits, params.experts, logits.byte_len())?;
    packed_router(params)
        .route(rows)
        .check_bytes(out.byte_len())?;
    Ok(rows)
}

/// Checks a [`Packed`] route's sizes ([`check_route_sizes`]).
pub fn check_packed<W: fmt::Debug>(params: &PartedParams<W>) -> Result<()> {
    if !valid_route_sizes(params.experts, params.top) {
        return Err(Error::mismatch(RouteError::Packed {
            hidden: params.hidden,
            dtype: params.dtype,
            logits: params.logits,
            top: params.top,
            experts: params.experts,
        }));
    }
    Ok(())
}

/// The router's settings that a [`Packed`] route's packing has: its picks' weights are final.
pub fn packed_router<W>(params: &PartedParams<W>) -> RouterParams {
    RouterParams {
        dtype: params.dtype,
        hidden: params.hidden,
        experts: params.experts,
        top: params.top,
        normalize: Normalize::Never,
        scale: 1.0,
        order: params.order,
    }
}

impl<B, S, W> Routes<B> for Packed<S, Best, W>
where
    B: PackedRoutes<S, W>,
    S: Score,
    W: Weigh,
{
    type Params = PartedParams<W::Params>;
    type Weights = PartedWeights<B, Vec<f32>>;

    const TOKENS: bool = false;

    fn rows(params: &Self::Params) -> Activations {
        Activations {
            dtype: params.dtype,
            width: params.hidden,
        }
    }

    fn route(params: &Self::Params, n: usize) -> TensorDesc {
        packed_router(params).route(n)
    }

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        _: Option<&B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        check_packed(params)?;
        if !weights.eligible.is_empty() || !weights.pick.is_empty() {
            return Err(Error::capability(RouteError::PackedMask));
        }
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        let mut logits =
            backend.alloc_unset(&TensorDesc::new(params.logits, [rows, params.experts]))?;
        let types = [params.dtype, params.logits];
        let (matrix, bias) = (&weights.matrix, weights.bias.as_ref());
        backend.logits(batch, types, params.hidden, matrix, bias, x, &mut logits)?;
        backend.finish(batch, params, &logits, out)
    }

    fn land(
        backend: &B,
        params: &Self::Params,
        _: &Self::Weights,
        route: &B::Buffer,
        _: Option<&B::Buffer>,
    ) -> Result<Routing> {
        packed_router(params).decode(&backend.bytes(route)?)
    }
}

impl<B, S, W> DeviceRoutes<B> for Packed<S, Best, W>
where
    B: PackedRoutes<S, W>,
    S: Score,
    W: Weigh,
{
    fn router(params: &Self::Params) -> RouterParams {
        packed_router(params)
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use half::{bf16, f16};

    use super::*;

    const ALL: fn(usize) -> bool = |_| true;

    #[test]
    fn the_best_come_first_and_the_lower_of_equals() {
        let best = |bias: &[f32], eligible: fn(usize) -> bool| {
            Best::pick(
                &bias.to_vec(),
                2,
                &[1.0, 3.0, 3.0, f32::NAN],
                eligible,
                None,
            )
            .unwrap()
        };
        assert_eq!(best(&[], ALL), [1, 2]);
        assert_eq!(best(&[4.0, 0.0, 0.0, 0.0], ALL), [0, 1]);
        assert_eq!(best(&[], |e| e != 1), [2, 0]);
        assert_eq!(best(&[], |e| e == 3), [3]);
        assert_matches!(
            Best::pick(&vec![0.0], 1, &[1.0, 2.0], ALL, None),
            Err(Error::Mismatch(_))
        );
    }

    #[test]
    fn a_table_picks_by_token_in_its_order() {
        let table = Arc::from([2, 0, 1, 2, 0, 1]);
        let pick =
            |eligible: fn(usize) -> bool, token| Table::pick(&table, 2, &[0.0; 3], eligible, token);
        assert_eq!(pick(ALL, Some(0)).unwrap(), [2, 0]);
        assert_eq!(pick(ALL, Some(2)).unwrap(), [0, 1]);
        assert_eq!(pick(|e| e != 2, Some(1)).unwrap(), [1]);
        assert_matches!(pick(ALL, Some(3)), Err(Error::Mismatch(_)));
        assert_matches!(pick(ALL, None), Err(Error::Mismatch(_)));
        assert_matches!(
            Table::pick(&Arc::from([9]), 1, &[0.0; 3], ALL, Some(0)),
            Err(Error::Mismatch(_))
        );
    }

    #[test]
    fn weights_are_divided_scaled_and_rounded_where_asked() {
        let weigh = |normalize, t, scores: &[f32]| {
            let mut scores = scores.to_vec();
            let params = OfScoresParams {
                normalize,
                epsilon: 0.0,
                scale: 2.0,
                to: None,
            };
            OfScores::weigh(&params, t, &mut scores).unwrap();
            scores
        };
        assert_eq!(
            weigh(Normalize::Always, DType::F32, &[1.0, 3.0]),
            [0.5, 1.5]
        );
        assert_eq!(weigh(Normalize::Several, DType::F32, &[3.0]), [6.0]);
        assert_eq!(weigh(Normalize::Never, DType::F32, &[1.0, 3.0]), [2.0, 6.0]);
        let third = bf16::from_f32(1.0 / 3.0).to_f32() * 2.0;
        let got = weigh(Normalize::Always, DType::BF16, &[1.0, 2.0]);
        assert_eq!(got[0], third);
        let mut picks = [0.0, 0.0];
        SoftmaxOfPicks::weigh(&(), DType::F32, &mut picks).unwrap();
        assert_eq!(picks, [0.5, 0.5]);

        // To another type at the end.
        let to = |to| {
            let params = OfScoresParams {
                normalize: Normalize::Never,
                epsilon: 0.0,
                scale: 1.0,
                to: Some(to),
            };
            let mut scores = [0.1];
            OfScores::weigh(&params, DType::F32, &mut scores).map(|()| scores[0])
        };
        assert_eq!(to(DType::F16).unwrap(), f16::from_f32(0.1).to_f32());
        assert_eq!(to(DType::BF16).unwrap(), bf16::from_f32(0.1).to_f32());
        assert_eq!(to(DType::F32).unwrap(), 0.1);
        assert_matches!(to(DType::U8), Err(Error::Capability(_)));
    }
}
