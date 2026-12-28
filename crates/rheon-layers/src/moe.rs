//! Mixture-of-experts op families.
//!
//! A backend implements [`MoeExperts`] for each kind of expert and weight format it supports, and [`MoeCombine`]. [`MoeBlock`] is
//! composed from the two by default; backends override it with a fused kernel. What a model's experts are run by is a
//! type of its own ([`RunsExperts`]), such as [`Own`], the backend's kernels. Architectures and plan passes name these traits as
//! bounds, so a backend that lacks one fails to compile.
//!
//! A step's activations have one row per token. Each row of the [`Routing`] picks its own experts, and one
//! expert may serve several rows, so experts come with the picks they serve ([`ExpertRows`]).
//!
//! Outputs are taken as `&mut`, so a leased expert buffer (shared, read-only) can never be an output.

mod back;
mod cuts;
mod parts;
mod route;
mod routed;
pub mod terms;

pub use crate::base::{Binary, Elementwise, Unary};
pub use back::{
    ExpertBackward, MoeExpertsBack, RunsExpertsBack, check_listed_picks, moe_block_back,
};
pub use cuts::{CutError, RouteBoundary, RoutedBlock, RoutedParts, boundaries, boundary_at};
pub use parts::{
    ByParts, ExactExpertSteps, ExactFormula, ExpertSteps, Formula, PartError, Steps, Values,
    check_take,
};
pub use route::{
    Best, DeviceRoutes, DeviceScores, ExactPackedRoutes, ExactPart, ExactRouter, ExactRoutes,
    Factors, FixedRouteBack, Fused, FusedRouteScores, OfScores, OfScoresParams, Packed,
    PackedRouteScores, PackedRoutes, Parted, PartedParams, PartedWeights, Pick, Raw,
    RoundedSoftmax, RouteDerivatives, RouteError, RouteSteps, RouterBackward, Routes, RoutesBack,
    Score, ScoreBack, ScoreFactors, Sigmoid, Softmax, SoftmaxOfPicks, SqrtSoftplus, Table, Weigh,
    WeighBack, check_finish, check_fixed_route, check_logits, check_packed, check_route_sizes,
    packed_router, parted_rows, route_back_table, router_values,
};
pub use routed::{
    Early, ExactMoeRouted, ExactRouted, Kept, Listed, Lists, MakeRouted, MoeEarly, MoeRouted,
    OnHost, RoutedError, RunsRouted, Started, check_early, check_list, check_rest, check_routed,
};

use std::{collections::BTreeSet, ptr};

use rheon_core::{
    Activations, Backend, Batch as _, CombineOrder, DType, DeviceBuffer as _, Error, Expert,
    ExpertLayout, ExpertParams, ExpertStore, Experts, Landed, Layout, Lease, PickId, Picks, Pins,
    Priority, QuantFormat, RecordArithmetic, RecordLayout, RecordMatrix, Records, Result, RouteRow,
    Routing, TensorDesc, check_weights,
};

use crate::{
    base::{Operation, Reading, Reads, Usage, reading},
    ffn::SwigluParams,
};

/// Route encoding and expert records.
#[derive(Debug, thiserror::Error)]
pub enum MoeError {
    /// A listed replay does not describe the same picks as its forward.
    #[error("listed replay has different pick rows")]
    ListedPicks,
    /// A leased row's weight differs from the route that picked it.
    #[error("weight of {pick:?} differs from the route")]
    PickWeight {
        /// Pick whose supplied weight differs.
        pick: PickId,
    },
    /// A row has the wrong number of ids or weights.
    #[error("{ids} ids and {weights} weights, expected {expected} of each")]
    Picks {
        /// Number of expert ids.
        ids: usize,
        /// Weight count.
        weights: usize,
        /// Required value.
        expected: usize,
    },
    /// Encoded route storage overflows.
    #[error("{rows} rows of {top} picks overflow the route")]
    Rows {
        /// Number of rows.
        rows: usize,
        /// Picks per row.
        top: usize,
    },
    /// A decoded expert id is invalid.
    #[error("route names expert {id} of {experts}")]
    Expert {
        /// Identifier.
        id: u32,
        /// Expert count.
        experts: usize,
    },
    /// Router dimensions are invalid.
    #[error("a router of {params:?}")]
    Router {
        /// Supplied settings.
        params: RouterParams,
    },
    /// A pick refers to another expert.
    #[error("expert {expert} for {pick:?}, which names another")]
    Assignment {
        /// Expert index.
        expert: u16,
        /// Expert pick.
        pick: PickId,
    },
    /// The record does not fit the projections.
    #[error("a record that isn't a SwiGLU of {params:?}")]
    Swiglu {
        /// Supplied settings.
        params: SwigluParams,
    },
    /// A lease is too short for a record.
    #[error("a {bytes}-byte record in {held} bytes")]
    Record {
        /// Byte count.
        bytes: usize,
        /// Available bytes.
        held: usize,
    },
    /// A pick names a row outside the batch.
    #[error("{pick:?} of {rows} rows")]
    Pick {
        /// Expert pick.
        pick: PickId,
        /// Number of rows.
        rows: usize,
    },
    /// The sum cannot include a shared expert.
    #[error("a shared expert in a sum that doesn't take one")]
    Shared,
    /// The landed values differ in length or precision.
    #[error("{len} bytes of values of {value} landed for {rows:?} of {dtype:?}")]
    Landing {
        /// Requested length.
        len: usize,
        /// Supplied value.
        value: usize,
        /// Number of rows.
        rows: Option<usize>,
        /// Element type.
        dtype: DType,
    },
}

/// How a router turns scores into picks and weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterParams {
    /// Activation type of the rows routed.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Experts to choose from.
    pub experts: usize,
    /// Experts picked per row.
    pub top: usize,
    /// When the weights of a row are divided by their sum.
    pub normalize: Normalize,
    /// Multiplies the weights.
    pub scale: f32,
    /// Order in which a row's picks are added up; the architecture's contract.
    pub order: CombineOrder,
}

/// When a router divides a row's weights by their sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalize {
    /// Never.
    Never,
    /// If the row picks several experts.
    Several,
    /// Also if it picks one.
    Always,
}

impl Normalize {
    /// Whether the weights of a row with `picks` picks are divided.
    pub const fn applies(self, picks: usize) -> bool {
        match self {
            Self::Never => false,
            Self::Several => picks > 1,
            Self::Always => true,
        }
    }
}

impl RouterParams {
    /// Whether weights are divided by their sum.
    pub fn normalizes(&self) -> bool {
        self.normalize.applies(self.top)
    }

    /// Descriptor of the route of `n` rows: for each row its picks' ids, as `u32`, then their weights, as `f32`.
    pub fn route(&self, n: usize) -> TensorDesc {
        TensorDesc::new(DType::U32, [n, 2, self.top])
    }

    /// `rows` packed as [`route`](Self::route) describes. Fails unless each row picks `top` experts, with a weight each.
    pub fn encode(&self, rows: &[RouteRow]) -> Result<Vec<u8>> {
        let picks = |row: &&RouteRow| row.ids.len() != self.top || row.weights.len() != self.top;
        if let Some(row) = rows.iter().find(picks) {
            return Err(Error::mismatch(MoeError::Picks {
                ids: row.ids.len(),
                weights: row.weights.len(),
                expected: self.top,
            }));
        }
        let bytes = self.route(rows.len()).checked_byte_len();
        let bytes = bytes.ok_or_else(|| {
            Error::mismatch(MoeError::Rows {
                rows: rows.len(),
                top: self.top,
            })
        })?;
        let mut out = Vec::with_capacity(bytes);
        for row in rows {
            out.extend(row.ids.iter().flat_map(|&id| u32::from(id).to_le_bytes()));
            out.extend(row.weights.iter().flat_map(|w| w.to_le_bytes()));
        }
        Ok(out)
    }

    /// The route in `bytes`, as [`route`](Self::route) describes it. Fails if a pick isn't an expert.
    pub fn decode(&self, bytes: &[u8]) -> Result<Routing> {
        let width = self.top.checked_mul(2).unwrap_or(0);
        TensorDesc::count_rows(DType::U32, width, bytes.len())?;
        let words: Vec<u32> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect();
        let rows = words
            .chunks_exact(width)
            .map(|row| {
                let (ids, weights) = row.split_at(self.top);
                let ids = ids.iter().map(|&id| {
                    u16::try_from(id)
                        .ok()
                        .filter(|id| usize::from(*id) < self.experts)
                        .ok_or_else(|| {
                            Error::contract(MoeError::Expert {
                                id,
                                experts: self.experts,
                            })
                        })
                });
                Ok(RouteRow {
                    ids: ids.collect::<Result<_>>()?,
                    weights: weights.iter().map(|&w| f32::from_bits(w)).collect(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Routing {
            rows,
            order: self.order,
        })
    }
}

/// Weights of a router, `f32`.
#[derive(Debug)]
pub struct RouterWeights<B: Backend> {
    /// `[experts, hidden]`.
    pub matrix: B::Buffer,
    /// Added to the scores when choosing, `[experts]`.
    pub bias: B::Buffer,
}

/// What [`MoeRouter`] adds to the sum of a row's weights before dividing by it.
pub const ROUTER_EPSILON: f32 = 1e-20;

/// Routes rows to experts, in `f32`: the scores of a row are `sigmoid(matrix · x)`. Its picks are the `top` experts with
/// the highest `score + bias`, the lower id first among equals, in that order. Their weights are their scores without
/// bias, divided by `sum + ROUTER_EPSILON` ([`ROUTER_EPSILON`]) if [normalized](RouterParams::normalize), times the scale.
pub trait MoeRouter: Backend {
    /// Encodes the route of the rows of `x` into `out`, as [`RouterParams::route`] describes it.
    fn route(
        &self,
        batch: &mut Self::Batch,
        params: &RouterParams,
        weights: &RouterWeights<Self>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// The route in a buffer that [`route`](Self::route) wrote. The batch that wrote it must have completed.
    fn read_route(&self, params: &RouterParams, route: &Self::Buffer) -> Result<Routing>;
}

/// Checks a [`MoeRouter::route`] call before anything is encoded, and returns its rows.
pub fn check_router<B: Backend>(
    params: &RouterParams,
    weights: &RouterWeights<B>,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
    if !route::valid_route_sizes(params.experts, params.top) {
        return Err(Error::mismatch(MoeError::Router { params: *params }));
    }
    let matrix = TensorDesc::new(DType::F32, [params.experts, params.hidden]);
    matrix.check_bytes(weights.matrix.byte_len())?;
    TensorDesc::new(DType::F32, [params.experts]).check_bytes(weights.bias.byte_len())?;
    params.route(rows).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// One leased expert and the picks it serves.
#[derive(Debug)]
pub struct ExpertRows<B: Backend> {
    /// The expert's weights.
    pub lease: Lease<B>,
    /// The picks it serves, each in the row it names.
    pub picks: Vec<PickId>,
    /// Each pick's weight in the route, in the order of `picks`, for experts that apply it themselves
    /// ([`PickWeight::Activation`](crate::ffn::PickWeight::Activation)); none at all is a weight of 1 each.
    pub weights: Vec<f32>,
}

/// Leases the experts that `picks` need from `store`, each once. Guesses that it leaves out aren't there.
pub fn request<B: Backend>(
    store: &impl ExpertStore<B>,
    layer: u16,
    picks: &Picks,
    prio: Priority,
) -> Result<Vec<ExpertRows<B>>> {
    picks.check_weights()?;
    let rows = picks.rows;
    let mut picks = picks.by_expert_weighted();
    let experts: Vec<_> = picks.keys().copied().collect();
    let used = picks.values().map(|picks| {
        let rows: BTreeSet<_> = picks.iter().map(|(pick, _)| pick.row).collect();
        rows.len()
    });
    let used: Vec<_> = used.collect();
    let leases = store.request_for(layer, &experts, rows, &used, prio)?;
    let rows = leases.into_iter().map(|lease| {
        let (picks, weights) = picks
            .remove(&lease.key().expert)
            .unwrap_or_default()
            .into_iter()
            .unzip();
        ExpertRows {
            lease,
            picks,
            weights,
        }
    });
    Ok(rows.collect())
}

/// Each pick's weight, in [`pick_order`], where a SwiGLU's activation applies it
/// ([`PickWeight::Activation`](crate::ffn::PickWeight::Activation)); `None` where it doesn't. An expert without weights weighs its
/// picks by 1.
pub fn pick_weights<B: Backend>(
    params: &SwigluParams,
    experts: &[ExpertRows<B>],
) -> Option<Vec<f32>> {
    params.arithmetic.weighs().then(|| {
        (experts.iter())
            .flat_map(|expert| match &expert.weights[..] {
                [] => vec![1.0; expert.picks.len()],
                given => given.to_vec(),
            })
            .collect()
    })
}

/// The picks that `experts` serve, in the order [`MoeExperts::moe_experts`] writes their outputs.
pub fn pick_order<B: Backend>(experts: &[ExpertRows<B>]) -> Vec<PickId> {
    experts
        .iter()
        .flat_map(|e| e.picks.iter().copied())
        .collect()
}

/// Checks a [`MoeBlock`] call before anything is encoded: `x` and `out` have one row per row of `route`, and
/// `experts` serve each of its picks exactly once, with the expert the route names.
pub fn check_block<B: Backend>(
    activations: &Activations,
    x: &B::Buffer,
    route: &Routing,
    experts: &[ExpertRows<B>],
    out: &B::Buffer,
) -> Result<()> {
    route.validate()?;
    let rows = activations.rows(route.rows.len());
    rows.check_bytes(x.byte_len())?;
    rows.check_bytes(out.byte_len())?;
    assignments(route, experts).map(|_| ())
}

/// Checks the picks' leases and finds their rows, in their original pick order.
fn assignments<B: Backend>(route: &Routing, experts: &[ExpertRows<B>]) -> Result<Vec<Vec<usize>>> {
    let places = route.locate(pick_order(experts))?;
    for ExpertRows {
        lease,
        picks,
        weights,
    } in experts
    {
        let expert = lease.key().expert;
        check_weights(picks.len(), weights.len())?;
        if let Some(pick) = picks
            .iter()
            .find(|p| route.rows[p.row].ids[p.position] != expert)
        {
            return Err(Error::mismatch(MoeError::Assignment {
                expert,
                pick: *pick,
            }));
        }
    }
    Ok(places)
}

/// Shapes of the matrices of a SwiGLU expert, in the order of its record: gate, up and down.
pub const fn swiglu_shapes(params: &SwigluParams) -> [[usize; 2]; 3] {
    let (hidden, inner) = (params.hidden, params.intermediate);
    [[inner, hidden], [inner, hidden], [hidden, inner]]
}

/// Gate, up and down matrices, `down · (silu(gate · x) × (up · x))`.
#[derive(Clone, Copy, Debug)]
pub struct Swiglu;

impl Expert for Swiglu {
    type Params = SwigluParams;

    fn shapes(params: &SwigluParams) -> Vec<[usize; 2]> {
        swiglu_shapes(params).into()
    }

    fn activations(params: &SwigluParams) -> Activations {
        params.activations()
    }

    fn weighs(params: &SwigluParams) -> bool {
        params.arithmetic.weighs()
    }
}

/// The gate, up and down matrices of `record`, which must have the shapes that `params` give.
pub fn swiglu_record<'a, L: Layout>(
    params: &SwigluParams,
    record: &'a RecordLayout<L>,
) -> Result<&'a [RecordMatrix<L>; 3]> {
    let matrices = <&[_; 3]>::try_from(record.matrices()).ok();
    let shapes = swiglu_shapes(params);
    matrices
        .filter(|m| params.intermediate > 0 && m.each_ref().map(|m| [m.rows, m.cols]) == shapes)
        .ok_or_else(|| Error::mismatch(MoeError::Swiglu { params: *params }))
}

/// Fails unless `backend` reads every matrix of `record` in experts' products on activations of `dtype`, matrix `i` with the weights
/// `arithmetic.at(i)`, as stored or decoded: the first it doesn't, by its place in the record, and why.
pub fn check_reads<B: Reads<L>, L: Layout>(
    backend: &B,
    record: &RecordLayout<L>,
    dtype: DType,
    arithmetic: &RecordArithmetic,
) -> std::result::Result<(), (usize, Error)> {
    let usage = |at| Some(Usage::new(Operation::Gathered, dtype, arithmetic.at(at)));
    record_decodes(backend, record, usage).map(|_| ())
}

/// Whether `backend` decodes any matrix it reads of the experts of `experts` that have picks, matrix `i` of a record in `usage(i)` if
/// it is read, as [`reading`] decides: asked once for each distinct layout among them that is one of the layer's first 64 layouts, and
/// for each expert of a later one, with the same answer each time. Fails for the first it reads in neither way.
pub fn served_decodes<B: Reads<L>, L: Layout, R: Backend>(
    backend: &B,
    records: &impl Records<L>,
    experts: &[ExpertRows<R>],
    usage: impl Fn(usize) -> Option<Usage>,
) -> Result<bool> {
    let layouts = records.layouts();
    // The layouts asked about, by their place among `layouts`. Once all are, there is nothing more to ask.
    let mut asked = 0_u64;
    let all = 1_u64.checked_shl(u32::try_from(layouts.len()).unwrap_or(u32::MAX));
    let all = all.map(|bit| bit - 1);
    let mut decodes = false;
    for expert in experts.iter().filter(|expert| !expert.picks.is_empty()) {
        if asked != 0 && all == Some(asked) {
            break;
        }
        let record = records.of(expert.lease.key())?;
        let at = layouts.iter().position(|layout| ptr::eq(layout, record));
        let bit = at.and_then(|at| 1_u64.checked_shl(u32::try_from(at).ok()?));
        if bit.is_some_and(|bit| asked & bit != 0) {
            continue;
        }
        asked |= bit.unwrap_or(0);
        decodes |= record_decodes(backend, record, &usage).map_err(|(_, e)| e)?;
    }
    Ok(decodes)
}

/// Whether `backend` decodes any matrix of `record` it reads, matrix `i` in `usage(i)` if it is read. Fails for the first it reads in
/// neither way: its place in the record, and why.
fn record_decodes<B: Reads<L>, L: Layout>(
    backend: &B,
    record: &RecordLayout<L>,
    usage: impl Fn(usize) -> Option<Usage>,
) -> std::result::Result<bool, (usize, Error)> {
    let mut decodes = false;
    for (at, matrix) in record.matrices().iter().enumerate() {
        if let Some(usage) = usage(at) {
            let read = reading(backend, usage, &matrix.layout).map_err(|e| (at, e))?;
            decodes |= matches!(read, Reading::Decode(_));
        }
    }
    Ok(decodes)
}

/// Checks the experts of a [`MoeExperts::moe_experts`] call on `rows` rows before anything is encoded: their leases hold
/// their records, their picks' rows exist, and their weights are none or one a pick. Returns the number of picks.
pub fn check_experts<B: Backend, L: Layout>(
    records: &impl Records<L>,
    rows: usize,
    experts: &[ExpertRows<B>],
) -> Result<usize> {
    let mut picks = 0;
    for expert in experts {
        let record = records.of(expert.lease.key())?;
        let held = expert.lease.buffer().byte_len();
        if held < record.size() {
            return Err(Error::mismatch(MoeError::Record {
                bytes: record.size(),
                held,
            }));
        }
        if let Some(pick) = expert.picks.iter().find(|p| p.row >= rows) {
            return Err(Error::mismatch(MoeError::Pick { pick: *pick, rows }));
        }
        check_weights(expert.picks.len(), expert.weights.len())?;
        picks += expert.picks.len();
    }
    Ok(picks)
}

/// Outputs of routed experts of kind `K`, one per pick, unweighted. The kind comes first, so that a crate may implement this
/// for its own kind on any backend, for every format.
pub trait MoeExperts<K: Expert, Q: QuantFormat>: Backend {
    /// Encodes `experts` on the rows of `x` into `batch`. `out` gets one row per pick, as wide as a row of
    /// `x`, in [`pick_order`]. `records` says where each expert's matrices are in its lease, which may
    /// be larger than its record. Experts may differ in how they are stored. `arithmetic` holds for every pick, and each matrix is
    /// a product of its own. The batch waits for each expert's load and keeps its lease until it completes.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_experts(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Self::Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// One set of per-pick outputs for [`MoeCombine`]: row `j` of `rows` is the output for `picks[j]`.
#[derive(Clone, Copy, Debug)]
pub struct PickRows<'a, B: Backend> {
    /// The picks, one per row.
    pub picks: &'a [PickId],
    /// Their outputs.
    pub rows: &'a B::Buffer,
}

/// How a combine adds a row's outputs.
#[derive(Debug)]
pub enum Sum<'a, B: Backend> {
    /// Each output times its pick's weight, rounded to `T`, then added in `T`.
    Weighted,
    /// The outputs as they are, weighted by their experts already, added in `f32`, then `shared`'s row if given, rounded to `T` once.
    Added {
        /// A shared expert's outputs, a row of the activations for each row of the route.
        shared: Option<&'a B::Buffer>,
    },
}

impl<B: Backend> Clone for Sum<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for Sum<'_, B> {}

impl<'a, B: Backend> Sum<'a, B> {
    /// The sum of experts of kind `K` with `params`, without a shared expert: [`Added`](Self::Added) if they [weigh](Expert::weighs)
    /// their own picks, else [`Weighted`](Self::Weighted).
    pub fn of<K: Expert>(params: &K::Params) -> Self {
        if K::weighs(params) {
            Self::Added { shared: None }
        } else {
            Self::Weighted
        }
    }

    /// The same, with `shared`, a shared expert's outputs, a term of the sum if given. Fails for a sum of outputs weighted by the
    /// combine, which has no such term.
    pub fn with(self, shared: Option<&'a B::Buffer>) -> Result<Self> {
        match (self, shared) {
            (sum, None) => Ok(sum),
            (Self::Added { shared: None }, Some(shared)) => Ok(Self::Added {
                shared: Some(shared),
            }),
            _ => Err(Error::capability(MoeError::Shared)),
        }
    }

    /// Checks that a shared expert's outputs, if any, are rows of `activations`, one for each of `rows`.
    pub fn check(&self, activations: &Activations, rows: usize) -> Result<()> {
        match self {
            Self::Added {
                shared: Some(shared),
            } => activations.rows(rows).check_bytes(shared.byte_len()),
            Self::Weighted | Self::Added { shared: None } => Ok(()),
        }
    }
}

/// Checks a combine's buffers before anything is encoded: `out` holds a row of `activations` for each row of `route`, one at least, and
/// each of `parts` one for each of its picks.
pub fn check_combine<B: Backend>(
    activations: &Activations,
    route: &Routing,
    parts: &[PickRows<'_, B>],
    out: &B::Buffer,
) -> Result<()> {
    TensorDesc::count_rows(activations.dtype, activations.width, out.byte_len())?;
    activations
        .rows(route.rows.len())
        .check_bytes(out.byte_len())?;
    for part in parts {
        let held = activations.rows(part.picks.len());
        held.check_bytes(part.rows.byte_len())?;
    }
    Ok(())
}

/// Restores per-pick outputs to their places in the route and combines them.
pub trait MoeCombine: Backend {
    /// Encodes the combination of `parts` into `out`, one row per row of `route`, in [`Routing::combine_order`], as `sum` says.
    /// Together the parts must cover every pick exactly once. Outputs and parts are rows of `activations`.
    fn moe_combine(
        &self,
        batch: &mut Self::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        sum: Sum<'_, Self>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// A combine that also reads one part's outputs from pinned memory, where another device put them.
pub trait MoeCombinePlaced: MoeCombine + Pins {
    /// As [`MoeCombine::moe_combine`], with the outputs of `picks`, one row each, after those of `parts`: those `landed` holds, which
    /// the batch waits for and keeps until it resolves. Fails unless `landed` holds exactly their rows.
    #[expect(clippy::too_many_arguments, reason = "the operands of a combine")]
    fn moe_combine_placed<H: Clone + Send + 'static>(
        &self,
        batch: &mut Self::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        picks: &[PickId],
        landed: &Landed<Self, H>,
        sum: Sum<'_, Self>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks that `landed` holds a row of `activations` for each of `picks`, in values of `activations`' type.
pub fn check_landed<B: Pins, H: Clone + Send + 'static>(
    activations: &Activations,
    picks: &[PickId],
    landed: &Landed<B, H>,
) -> Result<()> {
    let rows = activations.rows(picks.len()).checked_byte_len();
    if rows == Some(landed.len()) && landed.value() == activations.dtype.size_bytes() {
        Ok(())
    } else {
        Err(Error::mismatch(MoeError::Landing {
            len: landed.len(),
            value: landed.value(),
            rows,
            dtype: activations.dtype,
        }))
    }
}

/// Mixture-of-experts block for experts of kind `K` in format `Q`: routed experts and their combination on one rank.
pub trait MoeBlock<K: Expert, Q: QuantFormat>: MoeExperts<K, Q> + MoeCombine {
    /// Encodes the routed experts on `x` into `batch`, writing their weighted combination to `out`. Together
    /// `experts` must serve every pick of `route` exactly once.
    ///
    /// The default runs [`check_block`], then [`MoeExperts`] into scratch, then [`MoeCombine`]. Backends
    /// override it with a fused kernel, after the same check. Like [`MoeExperts`], an override makes the batch
    /// wait for each expert's load and keep its lease until it completes.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_block(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Self::Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let activations = K::activations(params);
        experts_then_combine(
            self,
            batch,
            &activations,
            x,
            (route, Sum::of::<K>(params)),
            experts,
            out,
            |batch, experts, rows| {
                self.moe_experts(batch, params, records, arithmetic, x, experts, rows)
            },
        )
    }
}

/// What [`MoeBlock::moe_block`] does by default, with `run` to encode the experts into scratch. If it fails, `batch` is as it was.
#[expect(clippy::too_many_arguments, reason = "the operands of a block")]
pub fn experts_then_combine<B: MoeCombine>(
    backend: &B,
    batch: &mut B::Batch,
    activations: &Activations,
    x: &B::Buffer,
    (route, sum): (&Routing, Sum<'_, B>),
    experts: Vec<ExpertRows<B>>,
    out: &mut B::Buffer,
    run: impl FnOnce(&mut B::Batch, Vec<ExpertRows<B>>, &mut B::Buffer) -> Result<()>,
) -> Result<()> {
    check_block(activations, x, route, &experts, out)?;
    let picks = pick_order(&experts);
    let mut rows = backend.alloc(&activations.rows(picks.len()))?;
    batch.atomically(|batch| {
        run(batch, experts, &mut rows)?;
        let parts = [PickRows {
            picks: &picks,
            rows: &rows,
        }];
        backend.moe_combine(batch, activations, route, &parts, sum, out)
    })
}

/// A way to run experts `X` on backend `B`. A type of its own, so that any crate can write one.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run experts `{X}` on `{B}`",
    label = "this doesn't implement `RunsExperts<{B}, {X}>`"
)]
pub trait RunsExperts<B: MoeCombine, X: Experts>: 'static {
    /// Fails for experts of `params` that it can't run, asked when a model of them is built: none by default.
    fn check(params: &ExpertParams<X>) -> Result<()> {
        let _ = params;
        Ok(())
    }

    /// As [`MoeExperts::moe_experts`].
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn experts(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// As [`MoeBlock::moe_block`].
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn block(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let activations = X::Kind::activations(params);
        experts_then_combine(
            backend,
            batch,
            &activations,
            x,
            (route, Sum::of::<X::Kind>(params)),
            experts,
            out,
            |batch, experts, rows| {
                Self::experts(
                    backend, batch, params, records, arithmetic, x, experts, rows,
                )
            },
        )
    }
}

/// The backend's own kernels.
#[derive(Clone, Copy, Debug)]
pub struct Own;

impl<B, X: Experts> RunsExperts<B, X> for Own
where
    B: MoeBlock<X::Kind, X::Quant>,
{
    fn experts(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.moe_experts(batch, params, records, arithmetic, x, experts, out)
    }

    fn block(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.moe_block(batch, params, records, arithmetic, x, route, experts, out)
    }
}

/// A [`MoeBlock`] whose results are deterministic and don't depend on which other rows, or how many, are in
/// the batch, as exact mode requires. Fixtures prove it; the trait records the claim.
pub trait ExactMoe<K: Expert, Q: QuantFormat>: MoeBlock<K, Q> {}

/// The same claim, for a way to run experts.
pub trait ExactExperts<B: MoeCombine, X: Experts>: RunsExperts<B, X> {}

impl<B, X: Experts> ExactExperts<B, X> for Own where B: ExactMoe<X::Kind, X::Quant> {}
