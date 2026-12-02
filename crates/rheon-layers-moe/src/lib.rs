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
    Backend, DType, DeviceBuffer as _, Error, ExpertStore, Lease, PickId, Picks, Priority,
    QuantFormat, Result, Routing, TensorDesc,
};

/// Sizes and activation of a layer's experts: SwiGLU, `down · (silu(gate · x) × (up · x))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertParams {
    /// Element type of activations.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Width between the projections.
    pub intermediate: usize,
    /// Limit on the activation's inputs, if any: the gate is capped at it, and the up projection is kept
    /// between its negative and itself. A config that writes "no limit" as zero maps it to `None`.
    pub clamp: Option<f32>,
}

impl ExpertParams {
    /// Descriptor of `n` rows of activations.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.hidden])
    }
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
    params: &ExpertParams,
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

/// Outputs of routed experts, one per pick, unweighted.
pub trait MoeExperts<Q: QuantFormat>: Backend {
    /// Encodes `experts` on the rows of `x` into `batch`. `out` gets one row per pick, as wide as a row of
    /// `x`, in [`pick_order`]. The batch waits for each expert's load and keeps its lease until it completes.
    fn moe_experts(
        &self,
        batch: &mut Self::Batch,
        params: &ExpertParams,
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
    /// Encodes the weighted combination of `parts` into `out`, one row per row of `route`, adding each row's
    /// picks in [`Routing::combine_order`]. Together the parts must cover every pick exactly once. Outputs and
    /// parts are rows of activations, as `params` describes them.
    fn moe_combine(
        &self,
        batch: &mut Self::Batch,
        params: &ExpertParams,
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
    fn moe_block(
        &self,
        batch: &mut Self::Batch,
        params: &ExpertParams,
        x: &Self::Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        check_block(params, x, route, &experts, out)?;
        let picks = pick_order(&experts);
        let mut rows = self.alloc(&params.rows(picks.len()))?;
        self.moe_experts(batch, params, x, experts, &mut rows)?;
        self.moe_combine(
            batch,
            params,
            route,
            &[PickRows {
                picks: &picks,
                rows: &rows,
            }],
            out,
        )
    }
}

/// A [`MoeBlock`] whose results are deterministic and don't depend on which other rows, or how many, are in
/// the batch, as exact mode requires. Fixtures prove it; the trait records the claim.
pub trait ExactMoe<Q: QuantFormat>: MoeBlock<Q> {}
