//! Experts that the device finds itself.

use std::{collections::BTreeMap, fmt, sync::Arc};

use rheon_core::{
    Backend, Completion as _, DeviceBuffer as _, Error, Expert, ExpertCatalog, ExpertParams,
    ExpertStore, Experts, Layout, Lease, QuantFormat, RecordArithmetic, Records, Result,
    TensorDesc,
};

use crate::{DeviceRoutes, ExactMoe, MoeCombine, Own, RouterParams, Routes};

/// Runs a layer's experts from a route that stays on the device.
pub trait MoeRouted<K: Expert, Q: QuantFormat>: MoeCombine {
    /// Where experts of a layer are, on the device. It holds their leases, so they stay there.
    type List: Send + Sync + 'static;

    /// A list of a layer's loaded experts, of `count` that there are. An expert without a lease isn't on it. Fails if one isn't
    /// loaded, but not if one isn't [taken](Self::takes).
    fn list(
        &self,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
    ) -> Result<Self::List>;

    /// Whether [`moe_routed`](Self::moe_routed) can run experts of `list` with these weights, as it does others.
    fn takes(&self, list: &Self::List, arithmetic: &RecordArithmetic) -> bool;

    /// Encodes what [`MoeBlock::moe_block`](crate::MoeBlock::moe_block) does, with the same bytes, for the route that
    /// [`MoeRouter::route`](crate::MoeRouter::route) wrote to `picks` with `router`. The batch holds `list`. It fails if a pick isn't on
    /// the list. Then `out` holds anything, and commands after this may have run on it: they may write only what nobody reads if the batch
    /// fails.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_routed(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        list: &Arc<Self::List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The claim that a backend's [`MoeRouted`] gives what its [`MoeBlock`](crate::MoeBlock) does, byte for byte, for which it claims
/// [`ExactMoe`]. Tests prove it; the trait records it.
pub trait ExactMoeRouted<K: Expert, Q: QuantFormat>: MoeRouted<K, Q> + ExactMoe<K, Q> {}

/// Checks the experts of a [`MoeRouted::list`] call, and returns them by their number: they are of one layer, each once, loaded, and
/// their leases hold their records.
pub fn check_list<B: Backend, L: Layout>(
    records: &impl Records<L>,
    count: usize,
    experts: Vec<Lease<B>>,
) -> Result<Vec<Option<Lease<B>>>> {
    let mut list: Vec<Option<Lease<B>>> = (0..count).map(|_| None).collect();
    let layer = experts.first().map(|lease| lease.key().layer);
    for lease in experts {
        let key = lease.key();
        let (record, held) = (records.of(key)?, lease.buffer().byte_len());
        if held < record.size() {
            return Err(Error::Shape(format!(
                "a {}-byte record in {held} bytes",
                record.size()
            )));
        }
        match lease.loaded().poll() {
            Some(loaded) => loaded?,
            None => return Err(Error::InvalidConfig(format!("{key:?} is still loading"))),
        }
        let place = list.get_mut(usize::from(key.expert));
        match place {
            Some(place @ None) if Some(key.layer) == layer => *place = Some(lease),
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "{key:?} in a list of {count} experts of layer {layer:?}"
                )));
            }
        }
    }
    Ok(list)
}

/// Checks the sizes of a [`MoeRouted::moe_routed`] call before anything is encoded, and returns its rows. `count` experts may be on the
/// list.
pub fn check_routed<B: Backend>(
    router: &RouterParams,
    count: usize,
    picks: &B::Buffer,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let rows = TensorDesc::count_rows(router.dtype, router.hidden, x.byte_len())?;
    if router.top == 0 || router.experts != count {
        return Err(Error::Shape(format!("{router:?} for {count} experts")));
    }
    router.route(rows).check_bytes(picks.byte_len())?;
    TensorDesc::new(router.dtype, [rows, router.hidden]).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// Runs layers of experts `X` on backend `B`, where it can, from routes by `R` that stay on the device. A type of its own, so that any
/// crate can write one.
pub trait RunsRouted<B: Backend, X: Experts, R: Routes<B>>: Send + Sync + 'static {
    /// Whether [`block`](Self::block) can run layer `layer` with these weights.
    fn takes(&self, backend: &B, layer: u16, arithmetic: &RecordArithmetic) -> bool;

    /// As [`RunsExperts::block`](crate::RunsExperts::block), with the same bytes, for the route that [`Routes::encode`] wrote to `picks`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn block(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        layer: u16,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// The claim that a way gives what [`RunsExperts::block`](crate::RunsExperts::block) does, byte for byte, which
/// [`ExactExperts`](crate::ExactExperts) is about.
pub trait ExactRouted<B: Backend, X: Experts, R: Routes<B>>: RunsRouted<B, X, R> {}

/// None does: every route is read on the host.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnHost;

impl<B: Backend, X: Experts, R: Routes<B>> RunsRouted<B, X, R> for OnHost {
    fn takes(&self, _: &B, _: u16, _: &RecordArithmetic) -> bool {
        false
    }

    fn block(
        &self,
        _: &B,
        _: &mut B::Batch,
        _: u16,
        _: &ExpertParams<X>,
        _: &RecordArithmetic,
        _: &R::Params,
        _: &B::Buffer,
        _: &B::Buffer,
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::Unsupported("experts by a route on the device"))
    }
}

impl<B: Backend, X: Experts, R: Routes<B>> ExactRouted<B, X, R> for OnHost {}

/// Where a backend finds a layer's experts.
type List<B, X> = <B as MoeRouted<<X as Experts>::Kind, <X as Experts>::Quant>>::List;

/// The layers all of whose experts are loaded, and stay: the backend finds their picks itself.
pub struct Lists<B: MoeRouted<X::Kind, X::Quant>, X: Experts>(BTreeMap<u16, Arc<List<B, X>>>);

impl<B: MoeRouted<X::Kind, X::Quant>, X: Experts> fmt::Debug for Lists<B, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Lists").field(&self.0.keys()).finish()
    }
}

impl<B: MoeRouted<X::Kind, X::Quant>, X: Experts> Lists<B, X> {
    /// Lists the layers of `catalog` that [stay](ExpertStore::stay) in `store`, and holds their experts.
    pub fn new(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Self> {
        let mut lists = BTreeMap::new();
        for (layer, records) in catalog.layers() {
            let (leases, count) = (store.stay(layer)?, records.count());
            if leases.len() == count {
                let list = backend.list(records.params(), records, count, leases)?;
                lists.insert(layer, Arc::new(list));
            }
        }
        Ok(Self(lists))
    }
}

impl<B, X, R> RunsRouted<B, X, R> for Lists<B, X>
where
    B: MoeRouted<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
    fn takes(&self, backend: &B, layer: u16, arithmetic: &RecordArithmetic) -> bool {
        let list = self.0.get(&layer);
        list.is_some_and(|list| backend.takes(list, arithmetic))
    }

    fn block(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        layer: u16,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let list = self.0.get(&layer);
        let list = list.ok_or_else(|| Error::InvalidConfig(format!("no list of layer {layer}")))?;
        let router = R::router(route);
        backend.moe_routed(batch, params, list, arithmetic, router, picks, x, out)
    }
}

impl<B, X, R> ExactRouted<B, X, R> for Lists<B, X>
where
    B: ExactMoeRouted<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
}
