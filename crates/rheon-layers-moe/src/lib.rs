//! Mixture-of-experts op families.
//!
//! A backend implements [`MoeExperts`] for each weight format it supports, and [`MoeCombine`]. [`MoeBlock`] is
//! composed from the two by default; backends override it with a fused kernel. Architectures and plan passes
//! name these traits as bounds, so a backend that lacks one fails to compile.
//!
//! A step's activations have one row per token. Each row of the [`Routing`] picks its own experts, and one
//! expert may serve several rows, so experts come with the picks they serve ([`ExpertRows`]).
//!
//! Outputs are taken as `&mut`, so a leased expert buffer (shared, read-only) can never be an output.

#![forbid(unsafe_code)]

use rheon_core::{
    Backend, CombineOrder, DType, DeviceBuffer as _, Error, ExpertStore, Layout, Lease, PickId,
    Picks, Priority, QuantFormat, RecordArithmetic, RecordLayout, RecordMatrix, Result, RouteRow,
    Routing, TensorDesc,
};
use rheon_layers_ffn::SwigluParams;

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

impl RouterParams {
    /// Whether weights are divided by their sum.
    pub fn normalizes(&self) -> bool {
        match self.normalize {
            Normalize::Never => false,
            Normalize::Several => self.top > 1,
            Normalize::Always => true,
        }
    }

    /// Descriptor of the route of `n` rows: for each row its picks' ids, as `u32`, then their weights, as `f32`.
    pub fn route(&self, n: usize) -> TensorDesc {
        TensorDesc::new(DType::U32, [n, 2, self.top])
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
                        .ok_or_else(|| Error::Backend(format!("a route to expert {id}")))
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

/// Routes rows to experts, in `f32`: the scores of a row are `sigmoid(matrix · x)`. Its picks are the `top` experts with
/// the highest `score + bias`, the lower id first among equals, in that order. Their weights are their scores without
/// bias, divided by `sum + 1e-20` if [normalized](RouterParams::normalize), times the scale.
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
    if params.top == 0 || params.top > params.experts || params.experts > 1 << 16 {
        return Err(Error::Shape(format!("a router of {params:?}")));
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
}

/// Leases the experts that `picks` need from `store`, each once.
pub fn request<B: Backend>(
    store: &impl ExpertStore<B>,
    layer: u16,
    picks: &Picks,
    prio: Priority,
) -> Result<Vec<ExpertRows<B>>> {
    let (experts, picks): (Vec<_>, Vec<_>) = picks.by_expert().into_iter().unzip();
    let leases = store.request(layer, &experts, prio)?;
    Ok(leases
        .into_iter()
        .zip(picks)
        .map(|(lease, picks)| ExpertRows { lease, picks })
        .collect())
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
    params: &SwigluParams,
    x: &B::Buffer,
    route: &Routing,
    experts: &[ExpertRows<B>],
    out: &B::Buffer,
) -> Result<()> {
    route.validate()?;
    let rows = params.rows(route.rows.len());
    rows.check_bytes(x.byte_len())?;
    rows.check_bytes(out.byte_len())?;
    route.locate(pick_order(experts))?;
    for ExpertRows { lease, picks } in experts {
        let expert = lease.key().expert;
        if let Some(pick) = picks
            .iter()
            .find(|p| route.rows[p.row].ids[p.position] != expert)
        {
            return Err(Error::Shape(format!(
                "expert {expert} for {pick:?}, which names another"
            )));
        }
    }
    Ok(())
}

/// Shapes of the matrices of a SwiGLU expert, in the order of its record: gate, up and down.
pub const fn swiglu_shapes(params: &SwigluParams) -> [[usize; 2]; 3] {
    let (hidden, inner) = (params.hidden, params.intermediate);
    [[inner, hidden], [inner, hidden], [hidden, inner]]
}

/// The gate, up and down matrices of `record`, which must have the shapes that `params` give.
pub fn swiglu_record<'a, L: Layout>(
    params: &SwigluParams,
    record: &'a RecordLayout<L>,
) -> Result<&'a [RecordMatrix<L>; 3]> {
    let matrices = <&[_; 3]>::try_from(record.matrices()).ok();
    let shapes = swiglu_shapes(params);
    matrices
        .filter(|m| m.each_ref().map(|m| [m.rows, m.cols]) == shapes)
        .ok_or_else(|| Error::Shape(format!("a record that isn't a SwiGLU of {params:?}")))
}

/// Checks the experts of a [`MoeExperts::moe_experts`] call on `rows` rows before anything is encoded: their leases hold
/// records, and their picks' rows exist. Returns the number of picks.
pub fn check_experts<B: Backend, L: Layout>(
    params: &SwigluParams,
    record: &RecordLayout<L>,
    rows: usize,
    experts: &[ExpertRows<B>],
) -> Result<usize> {
    if params.intermediate == 0 {
        return Err(Error::Shape(format!("experts of {params:?}")));
    }
    let mut picks = 0;
    for expert in experts {
        let held = expert.lease.buffer().byte_len();
        if held < record.size() {
            return Err(Error::Shape(format!(
                "a {}-byte record in {held} bytes",
                record.size()
            )));
        }
        if let Some(pick) = expert.picks.iter().find(|p| p.row >= rows) {
            return Err(Error::Shape(format!("{pick:?} of {rows} rows")));
        }
        picks += expert.picks.len();
    }
    Ok(picks)
}

/// Outputs of routed experts, one per pick, unweighted.
pub trait MoeExperts<Q: QuantFormat>: Backend {
    /// Encodes `experts` on the rows of `x` into `batch`. `out` gets one row per pick, as wide as a row of
    /// `x`, in [`pick_order`]. `record` says where an expert's gate, up and down matrices are in its lease, which may
    /// be larger than the record. `arithmetic` holds for every pick, and each matrix is a product of its own, also if
    /// `params` are stacked. The batch waits for each expert's load and keeps its
    /// lease until it completes.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_experts(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        record: &RecordLayout<Q::Layout>,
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

/// Restores per-pick outputs to their places in the route and combines them.
pub trait MoeCombine: Backend {
    /// Encodes the weighted combination of `parts` into `out`, one row per row of `route`: each output times its
    /// weight, rounded to `T`, then added in `T` in [`Routing::combine_order`]. Together the parts must cover every
    /// pick exactly once. Outputs and parts are rows of activations, as `params` describes them.
    fn moe_combine(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Mixture-of-experts block for weights in format `Q`: routed experts and their combination on one rank.
pub trait MoeBlock<Q: QuantFormat>: MoeExperts<Q> + MoeCombine {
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
        params: &SwigluParams,
        record: &RecordLayout<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Self::Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        experts_then_combine(
            self, batch, params, record, arithmetic, x, route, experts, out,
        )
    }
}

/// What [`MoeBlock::moe_block`] does by default. If it fails, `batch` may hold the experts.
#[expect(clippy::too_many_arguments, reason = "the operands of a block")]
pub fn experts_then_combine<Q: QuantFormat, B: MoeExperts<Q> + MoeCombine>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    record: &RecordLayout<Q::Layout>,
    arithmetic: &RecordArithmetic,
    x: &B::Buffer,
    route: &Routing,
    experts: Vec<ExpertRows<B>>,
    out: &mut B::Buffer,
) -> Result<()> {
    check_block(params, x, route, &experts, out)?;
    let picks = pick_order(&experts);
    let mut rows = backend.alloc(&params.rows(picks.len()))?;
    backend.moe_experts(batch, params, record, arithmetic, x, experts, &mut rows)?;
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    backend.moe_combine(batch, params, route, &parts, out)
}

/// A [`MoeBlock`] whose results are deterministic and don't depend on which other rows, or how many, are in
/// the batch, as exact mode requires. Fixtures prove it; the trait records the claim.
pub trait ExactMoe<Q: QuantFormat>: MoeBlock<Q> {}
