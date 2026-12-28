//! Score and weight gradients with fixed picks.

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, Result, Routing, TensorDesc,
};

use super::{
    Best, Fused, OfScores, OfScoresParams, Packed, PackedRoutes, Parted, PartedParams, Pick, Raw,
    RoundedSoftmax, RouteError, Routes, Score, Sigmoid, Softmax, SoftmaxOfPicks, SqrtSoftplus,
    Weigh, choose_parted, read_parted, round, softmax, softplus,
};
use crate::{
    base::load,
    moe::{Normalize, ROUTER_EPSILON, RouterParams},
};

/// A route's saved input and weights, and its input and output cotangents.
pub struct RouterBackward<'a, B: Backend> {
    /// The route the forward used.
    pub route: &'a Routing,
    /// Its input rows.
    pub x: &'a B::Buffer,
    /// One f32 cotangent per pick, in row and pick order.
    pub dy: &'a B::Buffer,
    /// The input's f32 cotangents.
    pub dx: &'a mut B::Buffer,
    /// Factors captured when a route scored and weighed on the host.
    pub tape: Option<&'a B::Buffer>,
}

/// Differentiates a route with fixed picks.
#[diagnostic::on_unimplemented(
    message = "route `{Self}` has no backward on `{B}`",
    label = "this does not implement `RoutesBack<{B}>`"
)]
pub trait RoutesBack<B: Backend>: Routes<B> {
    /// Lands the route and captures the derivative of any score or weight calculations done here.
    fn land_training(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        route: &B::Buffer,
        tokens: Option<&B::Buffer>,
    ) -> Result<(Routing, Option<B::Buffer>)> {
        Self::land(backend, params, weights, route, tokens).map(|route| (route, None))
    }

    /// Writes the f32 input gradient from the forward's picks and their cotangents.
    fn backward(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        gradient: RouterBackward<'_, B>,
    ) -> Result<()>;
}

/// Scores made by a device route and the settings used to weigh its picks.
pub struct DeviceScores<'a, B: Backend> {
    /// Unbiased f32 scores from the forward scoring operation.
    pub scores: &'a B::Buffer,
    /// When picked scores are divided by their sum.
    pub normalize: Normalize,
    /// Added to the sum of picked scores.
    pub epsilon: f32,
    /// Multiplies the final weights.
    pub scale: f32,
}

/// Compact score factors of a host-landed route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreFactors {
    /// Raw scores contribute an identity.
    Identity,
    /// One diagonal factor per score.
    Diagonal,
    /// One probability per score.
    Softmax,
    /// A diagonal and rank-one factors per score.
    General,
}

impl ScoreFactors {
    /// Number of stored f32 values per score.
    pub const fn width(self) -> usize {
        match self {
            Self::Identity => 0,
            Self::Diagonal | Self::Softmax => 1,
            Self::General => 3,
        }
    }
}

/// Values used to differentiate a route's score and weight operations.
pub enum RouteDerivatives<'a, B: Backend> {
    /// For each score, then each pick, the factors of a diagonal plus an outer product.
    Landed(ScoreFactors, &'a B::Buffer),
    /// Each score is a sigmoid.
    Sigmoid(DeviceScores<'a, B>),
    /// The scores are a softmax over all experts.
    Softmax(DeviceScores<'a, B>),
}

/// The common fixed-pick pullback and the transpose of the router's dense product.
pub trait FixedRouteBack: Backend {
    /// Writes one f32 logit cotangent per expert and row.
    fn fixed_route_back(
        &self,
        batch: &mut Self::Batch,
        experts: usize,
        route: &Routing,
        derivatives: RouteDerivatives<'_, Self>,
        dy: &Self::Buffer,
        dlogits: &mut Self::Buffer,
    ) -> Result<()>;

    /// Writes `dlogits · matrix` in f32.
    fn router_product_back(
        &self,
        batch: &mut Self::Batch,
        hidden: usize,
        matrix: &Self::Buffer,
        dlogits: &Self::Buffer,
        dx: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Fused route scores, with the backend's ordinary projection and sigmoid.
pub trait FusedRouteScores: crate::moe::MoeRouter {
    /// Encodes the unbiased sigmoid scores, before choosing any picks.
    fn fused_scores(
        &self,
        batch: &mut Self::Batch,
        params: &RouterParams,
        matrix: &Self::Buffer,
        x: &Self::Buffer,
        scores: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The device softmax shared with a packed route.
pub trait PackedRouteScores: PackedRoutes<Softmax, OfScores> {
    /// Encodes the probabilities before choosing any picks.
    fn packed_scores(
        &self,
        batch: &mut Self::Batch,
        params: &PartedParams<OfScoresParams>,
        logits: &Self::Buffer,
        scores: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the route and the device buffers used by its backward.
pub fn check_fixed_route<B: Backend>(
    experts: usize,
    route: &Routing,
    derivatives: &RouteDerivatives<'_, B>,
    dy: &B::Buffer,
    dlogits: &B::Buffer,
) -> Result<usize> {
    route.validate()?;
    let rows = route.rows.len();
    let mut picks = 0;
    for row in &route.rows {
        if let Some(&id) = row.ids.iter().find(|&&id| usize::from(id) >= experts) {
            return Err(Error::mismatch(RouteError::Expert {
                expert: usize::from(id),
                count: experts,
            }));
        }
        picks = usize::checked_add(picks, row.ids.len())
            .ok_or_else(|| Error::mismatch(RouteError::GradientSize))?;
    }
    let desc = TensorDesc::new(DType::F32, [rows, experts]);
    desc.check_bytes(dlogits.byte_len())?;
    TensorDesc::new(DType::F32, [picks]).check_bytes(dy.byte_len())?;
    match derivatives {
        RouteDerivatives::Landed(score, tape) => {
            let factors = desc
                .numel()
                .checked_mul(score.width())
                .and_then(|scores| scores.checked_add(picks.checked_mul(3)?))
                .ok_or_else(|| Error::mismatch(RouteError::GradientSize))?;
            TensorDesc::new(DType::F32, [factors]).check_bytes(tape.byte_len())?;
        }
        RouteDerivatives::Sigmoid(s) | RouteDerivatives::Softmax(s) => {
            desc.check_bytes(s.scores.byte_len())?;
        }
    }
    Ok(picks)
}

/// Packs the row starts followed by expert ids, both in the captured route's order.
pub fn route_back_table(route: &Routing) -> Result<Vec<u32>> {
    let mut table = Vec::with_capacity(route.rows.len() + 1);
    table.push(0_u32);
    for row in &route.rows {
        let len = u32::try_from(row.ids.len()).ok();
        let offset = len
            .and_then(|len| table.last().copied()?.checked_add(len))
            .ok_or_else(|| Error::mismatch(RouteError::GradientSize))?;
        table.push(offset);
    }
    table.extend(
        route
            .rows
            .iter()
            .flat_map(|row| row.ids.iter().map(|&id| u32::from(id))),
    );
    Ok(table)
}

impl<B: FusedRouteScores + FixedRouteBack> RoutesBack<B> for Fused {
    fn backward(
        backend: &B,
        batch: &mut B::Batch,
        p: &Self::Params,
        weights: &Self::Weights,
        gradient: RouterBackward<'_, B>,
    ) -> Result<()> {
        let rows = gradient.route.rows.len();
        let mut scores = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.experts]))?;
        batch.atomically(|batch| {
            backend.fused_scores(batch, p, &weights.matrix, gradient.x, &mut scores)?;
            let weighting = DeviceScores {
                scores: &scores,
                normalize: p.normalize,
                epsilon: ROUTER_EPSILON,
                scale: p.scale,
            };
            pullback(
                backend,
                batch,
                [p.experts, p.hidden],
                &weights.matrix,
                RouteDerivatives::Sigmoid(weighting),
                gradient,
            )
        })
    }
}

impl<B: PackedRouteScores + FixedRouteBack> RoutesBack<B> for Packed<Softmax, Best, OfScores> {
    fn backward(
        backend: &B,
        batch: &mut B::Batch,
        p: &Self::Params,
        weights: &Self::Weights,
        gradient: RouterBackward<'_, B>,
    ) -> Result<()> {
        let rows = gradient.route.rows.len();
        let mut logits = backend.alloc_unset(&TensorDesc::new(p.logits, [rows, p.experts]))?;
        let mut scores = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.experts]))?;
        batch.atomically(|batch| {
            backend.logits(
                batch,
                [p.dtype, p.logits],
                p.hidden,
                &weights.matrix,
                weights.bias.as_ref(),
                gradient.x,
                &mut logits,
            )?;
            backend.packed_scores(batch, p, &logits, &mut scores)?;
            let weigh = &p.weigh;
            let weighting = DeviceScores {
                scores: &scores,
                normalize: weigh.normalize,
                epsilon: weigh.epsilon,
                scale: weigh.scale,
            };
            pullback(
                backend,
                batch,
                [p.experts, p.hidden],
                &weights.matrix,
                RouteDerivatives::Softmax(weighting),
                gradient,
            )
        })
    }
}

/// Records the shared pick and product pullbacks in order.
fn pullback<B: FixedRouteBack>(
    backend: &B,
    batch: &mut B::Batch,
    [experts, hidden]: [usize; 2],
    matrix: &B::Buffer,
    derivatives: RouteDerivatives<'_, B>,
    gradient: RouterBackward<'_, B>,
) -> Result<()> {
    let RouterBackward { route, dy, dx, .. } = gradient;
    let mut dlogits =
        backend.alloc_unset(&TensorDesc::new(DType::F32, [route.rows.len(), experts]))?;
    batch.atomically(|batch| {
        backend.fixed_route_back(batch, experts, route, derivatives, dy, &mut dlogits)?;
        backend.router_product_back(batch, hidden, matrix, &dlogits, dx)
    })
}

/// An operation whose transpose Jacobian is a diagonal plus an outer product, in that order.
/// Each value's factors are [diagonal, left, right].
pub type Factors = [f32; 3];

/// The scoring operation and its derivative at the host's forward logits.
pub trait ScoreBack: Score {
    /// What the tape needs from each score.
    const FACTORS: ScoreFactors;
    /// Turns the logits into their scores and appends the factors of each score.
    fn score_back(dtype: DType, logits: &mut [f32], factors: &mut Vec<f32>) -> DType;
}

/// The weight operation's derivative at the host's forward scores.
pub trait WeighBack: Weigh {
    /// Appends one set of factors per picked score, in pick order.
    fn weigh_back(params: &Self::Params, dtype: DType, scores: &[f32], factors: &mut Vec<Factors>);
}

impl ScoreBack for Raw {
    const FACTORS: ScoreFactors = ScoreFactors::Identity;

    fn score_back(dtype: DType, _: &mut [f32], _: &mut Vec<f32>) -> DType {
        dtype
    }
}

impl ScoreBack for Sigmoid {
    const FACTORS: ScoreFactors = ScoreFactors::Diagonal;

    fn score_back(dtype: DType, logits: &mut [f32], factors: &mut Vec<f32>) -> DType {
        for value in logits {
            let sigmoid = 1.0 / (1.0 + (-*value).exp());
            factors.push(sigmoid * (1.0 - sigmoid));
            *value = round(dtype, sigmoid);
        }
        dtype
    }
}

impl ScoreBack for SqrtSoftplus {
    const FACTORS: ScoreFactors = ScoreFactors::Diagonal;

    fn score_back(dtype: DType, logits: &mut [f32], factors: &mut Vec<f32>) -> DType {
        for value in logits {
            let (positive, exp) = softplus(*value);
            let root = round(dtype, positive).sqrt();
            let slope = exp.map_or(1.0, |exp| exp / (1.0 + exp));
            // A score flushed to zero has reached its limiting slope.
            let slope = if root == 0.0 {
                0.0
            } else {
                slope / (2.0 * root)
            };
            factors.push(slope);
            *value = round(dtype, root);
        }
        dtype
    }
}

impl ScoreBack for Softmax {
    const FACTORS: ScoreFactors = ScoreFactors::Softmax;

    fn score_back(_: DType, logits: &mut [f32], factors: &mut Vec<f32>) -> DType {
        softmax(logits);
        factors.extend_from_slice(logits);
        DType::F32
    }
}

impl ScoreBack for RoundedSoftmax {
    const FACTORS: ScoreFactors = ScoreFactors::Softmax;

    fn score_back(dtype: DType, logits: &mut [f32], factors: &mut Vec<f32>) -> DType {
        Softmax::score_back(dtype, logits, factors);
        for p in logits {
            *p = round(dtype, *p);
        }
        dtype
    }
}

impl WeighBack for OfScores {
    fn weigh_back(params: &Self::Params, dtype: DType, scores: &[f32], factors: &mut Vec<Factors>) {
        if params.normalize.applies(scores.len()) {
            let sum = scores.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0);
            let sum = round(dtype, round(dtype, sum) + params.epsilon);
            let diagonal = params.scale / sum;
            // Store the normalized score so no factor squares a tiny denominator.
            factors.extend(scores.iter().map(|&s| [diagonal, -diagonal, s / sum]));
        } else {
            factors.extend(std::iter::repeat_n([params.scale, 0.0, 0.0], scores.len()));
        }
    }
}

impl WeighBack for SoftmaxOfPicks {
    fn weigh_back((): &(), _: DType, scores: &[f32], factors: &mut Vec<Factors>) {
        let mut scores = scores.to_vec();
        softmax(&mut scores);
        factors.extend(scores.iter().map(|&p| [p, -p, p]));
    }
}

impl<B, S, P, W> RoutesBack<B> for Parted<S, P, W>
where
    B: super::RouteSteps + FixedRouteBack,
    S: ScoreBack,
    P: Pick,
    W: WeighBack,
{
    fn land_training(
        backend: &B,
        p: &Self::Params,
        weights: &Self::Weights,
        logits: &B::Buffer,
        tokens: Option<&B::Buffer>,
    ) -> Result<(Routing, Option<B::Buffer>)> {
        let (mut logits, tokens) =
            read_parted::<B, P>(backend, p.logits, p.experts, logits, tokens)?;
        let mut score_factors = Vec::with_capacity(logits.len() * S::FACTORS.width());
        let mut pick_factors = Vec::new();
        let mut rows = Vec::new();
        for (row, scores) in logits.chunks_exact_mut(p.experts).enumerate() {
            let dtype = S::score_back(p.logits, scores, &mut score_factors);
            let pick = (&weights.pick, weights.eligible.as_slice());
            let mut picked = choose_parted::<P>(p.top, pick, scores, tokens.get(row).copied())?;
            W::weigh_back(&p.weigh, dtype, &picked.weights, &mut pick_factors);
            W::weigh(&p.weigh, dtype, &mut picked.weights)?;
            rows.push(picked);
        }
        score_factors.extend_from_slice(pick_factors.as_flattened());
        let tape = load::f32s(backend, &score_factors)?;
        Ok((
            Routing {
                rows,
                order: p.order,
            },
            Some(tape),
        ))
    }

    fn backward(
        backend: &B,
        batch: &mut B::Batch,
        p: &Self::Params,
        weights: &Self::Weights,
        gradient: RouterBackward<'_, B>,
    ) -> Result<()> {
        let tape = gradient
            .tape
            .ok_or_else(|| Error::contract(RouteError::Tape))?;
        pullback(
            backend,
            batch,
            [p.experts, p.hidden],
            &weights.matrix,
            RouteDerivatives::Landed(S::FACTORS, tape),
            gradient,
        )
    }
}
