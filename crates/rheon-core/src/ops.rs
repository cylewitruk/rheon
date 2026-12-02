//! Op families.
//!
//! Each family is an opt-in trait with [`Backend`] as its supertrait, so a model that needs a family the
//! backend lacks fails to compile. Composite families have default methods built from primitive ones;
//! backends override them with fused kernels.
//!
//! Outputs are taken as `&mut`, so a leased expert buffer (shared, read-only) can never be an output.

use crate::{Backend, DType, DeviceBuffer as _, Error, Lease, QuantFormat, Result, TensorDesc};

/// The order in which [`MoeCombine`] adds per-pick contributions. Part of an architecture's arithmetic
/// contract: changing it changes floating-point association.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CombineOrder {
    /// Ascending expert id, ties by pick position (GLM-5's contract).
    #[default]
    ExpertId,
    /// Pick order.
    Pick,
}

/// Top-k routing for one token, in pick order, with the combine order its architecture requires.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Routing {
    /// Selected expert ids.
    pub ids: Vec<u16>,
    /// Combine weight per pick.
    pub weights: Vec<f32>,
    /// Order in which contributions are added; set by the architecture that produced the route.
    pub order: CombineOrder,
}

impl Routing {
    /// Number of picks.
    pub fn picks(&self) -> usize {
        self.ids.len()
    }

    /// Pick positions in [combination order](Self::order).
    pub fn combine_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.picks()).collect();
        match self.order {
            CombineOrder::ExpertId => order.sort_by_key(|&i| (self.ids[i], i)),
            CombineOrder::Pick => {}
        }
        order
    }

    /// Checks that ids and weights pair up.
    pub fn validate(&self) -> Result<()> {
        if self.weights.len() == self.ids.len() {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "{} route ids, {} weights",
                self.ids.len(),
                self.weights.len()
            )))
        }
    }
}

/// A subset of a route's picks, e.g. those one rank owns.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Picks {
    /// Pick positions within the route.
    pub positions: Vec<usize>,
    /// Expert id of each pick.
    pub ids: Vec<u16>,
}

impl Picks {
    /// The picks of `route` whose expert ids satisfy `keep`, in pick order.
    pub fn select(route: &Routing, mut keep: impl FnMut(u16) -> bool) -> Self {
        let (positions, ids) = route
            .ids
            .iter()
            .enumerate()
            .filter(|&(_, &id)| keep(id))
            .map(|(p, &id)| (p, id))
            .unzip();
        Self { positions, ids }
    }
}

/// Per-pick outputs of routed experts, unweighted.
pub trait MoeExperts<Q: QuantFormat>: Backend {
    /// Encodes `experts` on `x` into `batch`. Row `i` of `out` (`experts.len()` rows, each the size of `x`)
    /// receives expert `i`'s output. The batch waits for each expert's load and keeps its lease until the
    /// batch completes.
    fn moe_experts(
        &self,
        batch: &mut Self::Batch,
        x: &Self::Buffer,
        experts: Vec<Lease<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// One set of per-pick outputs for [`MoeCombine`]: row `j` of `rows` is the output for pick `positions[j]`.
pub struct PickRows<'a, B: Backend> {
    /// Pick positions within the route.
    pub positions: &'a [usize],
    /// Per-pick outputs, one row per position.
    pub rows: &'a B::Buffer,
}

/// Restores per-pick outputs to pick order and combines them.
pub trait MoeCombine: Backend {
    /// Encodes the weighted combination of `parts` into `out`, in [`Routing::combine_order`]. Together the
    /// parts must cover every pick exactly once.
    fn moe_combine(
        &self,
        batch: &mut Self::Batch,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Mixture-of-experts block for weights in format `Q`: routed experts and their combination on one rank.
pub trait MoeBlock<Q: QuantFormat>: MoeExperts<Q> + MoeCombine {
    /// Encodes the routed experts on `x` into `batch`, writing their weighted combination to `out`.
    /// `experts[i]` serves pick `i` of `route`.
    ///
    /// The default runs [`MoeExperts`] into scratch, then [`MoeCombine`]. Backends override it with a fused
    /// kernel.
    fn moe_block(
        &self,
        batch: &mut Self::Batch,
        x: &Self::Buffer,
        route: &Routing,
        experts: Vec<Lease<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        route.validate()?;
        if experts.len() != route.picks() {
            return Err(Error::Shape(format!(
                "{} route picks, {} experts",
                route.picks(),
                experts.len()
            )));
        }
        let all: Vec<usize> = (0..route.picks()).collect();
        let mut rows = self.alloc(&TensorDesc::new(
            DType::U8,
            [route.picks() * out.byte_len()],
        ))?;
        self.moe_experts(batch, x, experts, &mut rows)?;
        self.moe_combine(
            batch,
            route,
            &[PickRows {
                positions: &all,
                rows: &rows,
            }],
            out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(order: CombineOrder) -> Routing {
        Routing {
            ids: vec![7, 2, 7, 1],
            weights: vec![0.25; 4],
            order,
        }
    }

    #[test]
    fn expert_id_order_sorts_by_id_then_pick() {
        assert_eq!(route(CombineOrder::ExpertId).combine_order(), [3, 1, 0, 2]);
    }

    #[test]
    fn pick_order_keeps_picks_as_routed() {
        assert_eq!(route(CombineOrder::Pick).combine_order(), [0, 1, 2, 3]);
    }

    #[test]
    fn default_order_is_expert_id() {
        assert_eq!(Routing::default().order, CombineOrder::ExpertId);
    }
}
