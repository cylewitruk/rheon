//! Experts that the device finds itself.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

use super::MoeError;
use rheon_core::{
    Activations, Backend, Completion as _, DeviceBuffer as _, Error, Expert, ExpertCatalog,
    ExpertKey, ExpertParams, ExpertStore, Experts, LayerExperts, Layout, Lease, PickId,
    QuantFormat, RecordArithmetic, Records, Result, Routing, TensorDesc,
};

use crate::moe::{DeviceRoutes, ExactMoe, ExpertRows, MoeCombine, Own, RouterParams, Routes};

/// Device routing, leases and expert list requirements.
#[derive(Debug, thiserror::Error)]
pub enum RoutedError {
    /// Rows disagree on pick count.
    #[error("route rows disagree on the number of picks (first has {top})")]
    Width {
        /// Picks per row.
        top: usize,
    },
    /// A pick is duplicated or absent from the route.
    #[error("{pick:?} of {key:?} isn't in the route, or is repeated")]
    Pick {
        /// Expert pick.
        pick: PickId,
        /// Requested key.
        key: ExpertKey,
    },
    /// An expert record has not finished loading.
    #[error("{key:?} is still loading")]
    Loading {
        /// Requested key.
        key: ExpertKey,
    },
    /// An expert is repeated or belongs to another list.
    #[error("{key:?} in a list of {count} experts of layer {layer:?}")]
    List {
        /// Requested key.
        key: ExpertKey,
        /// Number of entries.
        count: usize,
        /// Layer index.
        layer: Option<u16>,
    },
    /// The route size overflows.
    #[error("{router:?} for {rows} rows")]
    Rows {
        /// Router settings.
        router: RouterParams,
        /// Number of rows.
        rows: usize,
    },
    /// The router and list have different expert counts.
    #[error("{router:?} for {count} experts")]
    Experts {
        /// Router settings.
        router: RouterParams,
        /// Number of entries.
        count: usize,
    },
    /// The backend cannot start experts early.
    #[error("experts that start early")]
    Early,
    /// The backend cannot route on device.
    #[error("experts by a route on the device")]
    Device,
    /// The layer has no expert list.
    #[error("no list of layer {layer}")]
    MissingList {
        /// Layer index.
        layer: u16,
    },
    /// The backend requires a host route.
    #[error("experts without a route on the host")]
    Host,
}

/// Runs a layer's experts from a route that stays on the device.
pub trait MoeRouted<K: Expert, Q: QuantFormat>: MoeCombine {
    /// Where experts of a layer are, on the device. It holds their leases, so they stay there.
    type List: Send + Sync + 'static;

    /// The same without the leases: it can only be used again for a list of experts in the same places.
    type Table: Send + Sync + 'static;

    /// A list of a layer's loaded experts, of `count` that there are. An expert without a lease isn't on it. Fails if one isn't
    /// loaded, but not if one isn't [taken](Self::takes). `known` is the table of an earlier list that was made with the same `records`.
    /// It's used again if it fits.
    fn list(
        &self,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
        known: Option<&Arc<Self::Table>>,
    ) -> Result<Self::List>;

    /// The list's table.
    fn table(list: &Self::List) -> &Arc<Self::Table>;

    /// Whether [`moe_routed`](Self::moe_routed) can run experts of `list` with these weights, as it does others.
    fn takes(&self, list: &Self::List, arithmetic: &RecordArithmetic) -> bool;

    /// Encodes what [`MoeBlock::moe_block`](crate::moe::MoeBlock::moe_block) does, with the same bytes, for the route that
    /// [`MoeRouter::route`](crate::moe::MoeRouter::route) wrote to `picks` with `router`. The batch holds `list`. It fails if a pick isn't on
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

/// Runs a layer's experts in two halves: those that are listed from a route that is on the device, and the others once it's on the host.
pub trait MoeEarly<K: Expert, Q: QuantFormat>: MoeRouted<K, Q> {
    /// For each expert, whether it's listed.
    fn listed(&self, list: &Self::List) -> Vec<bool>;

    /// Encodes the picks that are listed, unweighted, as [`moe_routed`](MoeRouted::moe_routed) runs them. `outputs` gets a row for each pick,
    /// by row and then place; it holds anything for one that isn't listed. The batch holds `list`, and fails if an id isn't an expert's.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_early(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        list: &Arc<Self::List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Self::Buffer,
        x: &Self::Buffer,
        outputs: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes the picks that `experts` serve, and adds up all: the others' outputs are in `outputs`, as
    /// [`moe_early`](Self::moe_early) wrote them. Gives what [`MoeBlock::moe_block`](crate::moe::MoeBlock::moe_block) does, with the same bytes.
    /// Every row has as many picks.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn moe_rest(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Self::Buffer,
        route: &Routing,
        outputs: &Self::Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks a [`MoeEarly::moe_rest`] call, and returns where each pick's output is, by row and then place: in `outputs`, or, counted on, among
/// those of `experts`.
pub fn check_rest<B: Backend>(
    activations: &Activations,
    x: &B::Buffer,
    route: &Routing,
    outputs: &B::Buffer,
    experts: &[ExpertRows<B>],
    out: &B::Buffer,
) -> Result<Vec<Vec<usize>>> {
    route.validate()?;
    let (rows, top) = (
        route.rows.len(),
        route.rows.first().map_or(0, |row| row.ids.len()),
    );
    if route.rows.iter().any(|row| row.ids.len() != top) {
        return Err(Error::mismatch(RoutedError::Width { top }));
    }
    let total = rows * top;
    activations.rows(rows).check_bytes(x.byte_len())?;
    activations.rows(rows).check_bytes(out.byte_len())?;
    activations.rows(total).check_bytes(outputs.byte_len())?;
    let mut sources: Vec<Vec<usize>> = (0..rows)
        .map(|row| (row * top..(row + 1) * top).collect())
        .collect();
    let mut at = total;
    for ExpertRows { lease, picks, .. } in experts {
        for pick in picks {
            let id = route
                .rows
                .get(pick.row)
                .and_then(|row| row.ids.get(pick.position));
            let source = sources
                .get_mut(pick.row)
                .and_then(|row| row.get_mut(pick.position));
            match source {
                Some(source) if *source < total && id == Some(&lease.key().expert) => *source = at,
                _ => {
                    return Err(Error::mismatch(RoutedError::Pick {
                        pick: *pick,
                        key: lease.key(),
                    }));
                }
            }
            at += 1;
        }
    }
    Ok(sources)
}

/// The claim that a backend's [`MoeRouted`], and its [`MoeEarly`] if it has that, gives what its [`MoeBlock`](crate::moe::MoeBlock) does, byte for byte, for which it claims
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
            return Err(Error::mismatch(MoeError::Record {
                bytes: record.size(),
                held,
            }));
        }
        match lease.loaded().poll() {
            Some(loaded) => loaded?,
            None => return Err(Error::contract(RoutedError::Loading { key })),
        }
        let place = list.get_mut(usize::from(key.expert));
        match place {
            Some(place @ None) if Some(key.layer) == layer => *place = Some(lease),
            _ => {
                return Err(Error::contract(RoutedError::List { key, count, layer }));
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
    let rows = check_picks::<B>(router, count, picks, x)?;
    TensorDesc::new(router.dtype, [rows, router.hidden]).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// The same of a [`MoeEarly::moe_early`] call, whose `outputs` have a row for each pick.
pub fn check_early<B: Backend>(
    router: &RouterParams,
    count: usize,
    picks: &B::Buffer,
    x: &B::Buffer,
    outputs: &B::Buffer,
) -> Result<usize> {
    let rows = check_picks::<B>(router, count, picks, x)?;
    let total = rows.checked_mul(router.top);
    let total = total.ok_or_else(|| {
        Error::mismatch(RoutedError::Rows {
            router: *router,
            rows,
        })
    })?;
    TensorDesc::new(router.dtype, [total, router.hidden]).check_bytes(outputs.byte_len())?;
    Ok(rows)
}

fn check_picks<B: Backend>(
    router: &RouterParams,
    count: usize,
    picks: &B::Buffer,
    x: &B::Buffer,
) -> Result<usize> {
    let rows = TensorDesc::count_rows(router.dtype, router.hidden, x.byte_len())?;
    if router.top == 0 || router.experts != count {
        return Err(Error::mismatch(RoutedError::Experts {
            router: *router,
            count,
        }));
    }
    router.route(rows).check_bytes(picks.byte_len())?;
    Ok(rows)
}

/// What was recorded of a block that starts early, as [`Early`](rheon_core::ir::Early) has it.
#[derive(Debug)]
pub struct Started<B: Backend> {
    /// Each pick's output.
    pub outputs: B::Buffer,
    /// Whether each expert is listed.
    pub listed: Vec<bool>,
    /// The listed experts' leases.
    pub pins: Vec<Lease<B>>,
}

/// Runs layers of experts `X` on backend `B`, where it can, from routes by `R` that stay on the device. A type of its own, so that any
/// crate can write one.
pub trait RunsRouted<B: Backend, X: Experts, R: Routes<B>>: Send + Sync + 'static {
    /// What it needs to know to start a layer [early](Self::early).
    type Start;

    /// Whether it can start layer `layer` before its route is on the host, with what `store` keeps of it; and with what. By default not.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn start(
        &self,
        _backend: &B,
        _store: &impl ExpertStore<B>,
        _layer: u16,
        _records: &LayerExperts<X>,
        _arithmetic: &RecordArithmetic,
        _route: &R::Params,
        _rows: usize,
    ) -> Result<Option<Self::Start>> {
        Ok(None)
    }

    /// Encodes what can be of layer's picks, which [`Routes::encode`] wrote to `picks`, for `x`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn early(
        &self,
        _start: Self::Start,
        _backend: &B,
        _batch: &mut B::Batch,
        _params: &ExpertParams<X>,
        _arithmetic: &RecordArithmetic,
        _route: &R::Params,
        _picks: &B::Buffer,
        _x: &B::Buffer,
    ) -> Result<Started<B>> {
        Err(Error::capability(RoutedError::Early))
    }

    /// Encodes the picks that `experts` serve, and adds up all: the others' are in `outputs`, as [`early`](Self::early) wrote them. With
    /// [`RunsExperts::block`](crate::moe::RunsExperts::block)'s bytes.
    #[expect(clippy::too_many_arguments, reason = "the operands of a block")]
    fn rest(
        &self,
        _backend: &B,
        _batch: &mut B::Batch,
        _records: &LayerExperts<X>,
        _arithmetic: &RecordArithmetic,
        _x: &B::Buffer,
        _route: &Routing,
        _outputs: &B::Buffer,
        _experts: Vec<ExpertRows<B>>,
        _out: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::capability(RoutedError::Early))
    }

    /// Whether [`block`](Self::block) can run layer `layer` with these weights.
    fn takes(&self, backend: &B, layer: u16, arithmetic: &RecordArithmetic) -> bool;

    /// As [`RunsExperts::block`](crate::moe::RunsExperts::block), with the same bytes, for the route that [`Routes::encode`] wrote to `picks`.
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

/// A way to run experts `X` from routes by `R` that stay on the device, apart from any backend: it makes what runs them on `B`, of
/// their catalog and their store.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run experts `{X}` routed by `{R}` on `{B}`",
    label = "this doesn't implement `MakeRouted<{B}, {X}, {R}>`",
    note = "`OnHost` runs them on any backend, from routes on the host; `Listed` and `Early` from routes on the device, on a backend that routes there"
)]
pub trait MakeRouted<B: Backend, X: Experts, R: Routes<B>>: 'static {
    /// What runs them.
    type Runner: RunsRouted<B, X, R>;

    /// It, for the experts of `catalog` in `store`.
    fn runner(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Self::Runner>;
}

/// The claim that a way gives what [`RunsExperts::block`](crate::moe::RunsExperts::block) does, byte for byte, which
/// [`ExactExperts`](crate::moe::ExactExperts) is about.
pub trait ExactRouted<B: Backend, X: Experts, R: Routes<B>>: RunsRouted<B, X, R> {}

/// None does: every route is read on the host.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnHost;

impl<B: Backend, X: Experts, R: Routes<B>> RunsRouted<B, X, R> for OnHost {
    type Start = Infallible;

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
        Err(Error::capability(RoutedError::Device))
    }
}

impl<B: Backend, X: Experts, R: Routes<B>> ExactRouted<B, X, R> for OnHost {}

/// Itself.
impl<B: Backend, X: Experts, R: Routes<B>> MakeRouted<B, X, R> for OnHost {
    type Runner = Self;

    fn runner(_: &B, _: &ExpertCatalog<X>, _: &impl ExpertStore<B>) -> Result<Self> {
        Ok(Self)
    }
}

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
                let list = backend.list(records.params(), records, count, leases, None)?;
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
    type Start = Infallible;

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
        let list = list.ok_or_else(|| Error::contract(RoutedError::MissingList { layer }))?;
        let router = R::router(route);
        backend.moe_routed(batch, params, list, arithmetic, &router, picks, x, out)
    }
}

impl<B, X, R> ExactRouted<B, X, R> for Lists<B, X>
where
    B: ExactMoeRouted<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
}

/// Layers all of whose experts stay run from their route on the device ([`Lists`]); the others' routes land on the host.
#[derive(Clone, Copy, Debug, Default)]
pub struct Listed;

impl<B, X, R> MakeRouted<B, X, R> for Listed
where
    B: MoeRouted<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
    type Runner = Lists<B, X>;

    fn runner(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Lists<B, X>> {
        Lists::new(backend, catalog, store)
    }
}

/// What a backend knows of where a layer's experts are.
type Table<B, X> = <B as MoeRouted<<X as Experts>::Kind, <X as Experts>::Quant>>::Table;

/// Layers start early, with the experts that their store [keeps](ExpertStore::kept). The host reads every route.
pub struct Kept<B: MoeEarly<X::Kind, X::Quant>, X: Experts>(Mutex<BTreeMap<u16, Arc<Table<B, X>>>>);

impl<B: MoeEarly<X::Kind, X::Quant>, X: Experts> fmt::Debug for Kept<B, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Kept").finish_non_exhaustive()
    }
}

impl<B: MoeEarly<X::Kind, X::Quant>, X: Experts> Default for Kept<B, X> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<B: MoeEarly<X::Kind, X::Quant>, X: Experts> Kept<B, X> {
    /// As [`Lists::new`], for models that start layers early.
    pub fn new(_: &B, _: &ExpertCatalog<X>, _: &impl ExpertStore<B>) -> Result<Self> {
        Ok(Self::default())
    }
}

impl<B, X, R> RunsRouted<B, X, R> for Kept<B, X>
where
    B: MoeEarly<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
    type Start = (Arc<List<B, X>>, Vec<Lease<B>>);

    fn start(
        &self,
        backend: &B,
        store: &impl ExpertStore<B>,
        layer: u16,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        rows: usize,
    ) -> Result<Option<Self::Start>> {
        let count = records.count();
        // The most that the call can ask for.
        let need = rows.saturating_mul(R::router(route).top).min(count);
        let leases = store.kept(layer, need)?;
        if leases.is_empty() {
            return Ok(None);
        }
        let pins = leases.clone();
        let tables = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let known = tables().get(&layer).cloned();
        let list = backend.list(records.params(), records, count, leases, known.as_ref())?;
        let table = B::table(&list);
        if known.is_none_or(|known| !Arc::ptr_eq(&known, table)) {
            tables().insert(layer, Arc::clone(table));
        }
        let takes = backend.takes(&list, arithmetic);
        Ok(takes.then(|| (Arc::new(list), pins)))
    }

    fn early(
        &self,
        (list, pins): Self::Start,
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
    ) -> Result<Started<B>> {
        let router = R::router(route);
        let rows = TensorDesc::count_rows(router.dtype, router.hidden, x.byte_len())?;
        let total = rows.checked_mul(router.top);
        let total = total.ok_or_else(|| Error::mismatch(RoutedError::Rows { router, rows }))?;
        let outputs = TensorDesc::new(router.dtype, [total, router.hidden]);
        let mut outputs = backend.alloc(&outputs)?;
        backend.moe_early(
            batch,
            params,
            &list,
            arithmetic,
            &router,
            picks,
            x,
            &mut outputs,
        )?;
        Ok(Started {
            outputs,
            listed: backend.listed(&list),
            pins,
        })
    }

    fn rest(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        route: &Routing,
        outputs: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let params = records.params();
        backend.moe_rest(
            batch, params, records, arithmetic, x, route, outputs, experts, out,
        )
    }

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
        Err(Error::capability(RoutedError::Host))
    }
}

impl<B, X, R> ExactRouted<B, X, R> for Kept<B, X>
where
    B: ExactMoeRouted<X::Kind, X::Quant> + MoeEarly<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
}

/// Layers start early from their route on the device, with the experts that their store keeps ([`Kept`]); the host reads every route.
#[derive(Clone, Copy, Debug, Default)]
pub struct Early;

impl<B, X, R> MakeRouted<B, X, R> for Early
where
    B: MoeEarly<X::Kind, X::Quant>,
    X: Experts<By = Own>,
    R: DeviceRoutes<B>,
{
    type Runner = Kept<B, X>;

    fn runner(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Kept<B, X>> {
        Kept::new(backend, catalog, store)
    }
}
