//! Experts that the GPU finds itself.

use std::sync::Arc;

use rheon_core::{
    Batch as _, CombineOrder, Dense, Error, Lease, QuantFormat, RecordArithmetic, Records, Result,
    WeightArithmetic, backend::Backend as _,
};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::{
    ExactMoeRouted, MoeRouted, RouterParams, Swiglu, check_list, check_routed, swiglu_record,
};
use rheon_quant_mlx::Affine;

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    affine::{self, Picks, Places},
    base::{self, Scalar, Size, Stored, constant, view},
    dispatch::{Arguments, Found},
    ffn,
    kernels::{Family, Kernel},
};

/// Where a layer's experts are.
#[derive(Debug)]
pub struct List {
    params: SwigluParams,
    count: usize,
    /// Gates, ups and downs, if the GPU can look them up.
    places: Option<[Places; 3]>,
    found: Arc<Found>,
}

impl ExactMoeRouted<Swiglu, Dense> for Backend {}

impl ExactMoeRouted<Swiglu, Affine> for Backend {}

/// With the stored weights of quantized matrices that are alike.
impl<Q: QuantFormat<Layout: Stored>> MoeRouted<Swiglu, Q> for Backend {
    type List = List;

    fn list(
        &self,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
    ) -> Result<List> {
        Scalar::new(params.dtype)?;
        let experts = check_list(records, count, experts)?;
        let matrices = experts.iter().map(|lease| {
            let Some(lease) = lease else { return Ok(None) };
            let [gate, up, down] = swiglu_record(params, records.of(lease.key())?)?
                .each_ref()
                .map(|m| (m.layout).matrix([m.rows, m.cols], &m.parts, &lease.buffer().0));
            Ok(Some([gate?, up?, down?]))
        });
        // What isn't supported runs, or fails, by a route on the host, if it's picked at all.
        let matrices = match matrices.collect::<Result<Vec<_>>>() {
            Err(Error::Unsupported(_)) => Vec::new(),
            matrices => matrices?,
        };
        let places = [0, 1, 2].map(|at| {
            let of = matrices
                .iter()
                .map(|matrices| matrices.as_ref().map(|all| &all[at]));
            Places::new(self, params.dtype, &of.collect::<Vec<_>>())
        });
        let [gate, up, down] = places;
        let places = match (gate?, up?, down?) {
            (Some(gate), Some(up), Some(down)) => Some([gate, up, down]),
            _ => None,
        };
        Ok(List {
            params: *params,
            count,
            places,
            found: Arc::new(Found::new(experts.into_iter().flatten().collect())),
        })
    }

    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        let stored = (0..3).all(|at| arithmetic.at(at) == WeightArithmetic::Stored);
        stored && list.places.is_some()
    }

    fn moe_routed(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_routed::<Self>(router, list.count, picks, x, out)?;
        let own = (router.dtype, router.hidden) == (params.dtype, params.hidden);
        if list.params != *params || !own {
            return Err(Error::InvalidConfig("a list of other experts".into()));
        }
        let taken = MoeRouted::<Swiglu, Q>::takes(self, list, arithmetic);
        let Some([gates, ups, downs]) = list.places.as_ref().filter(|_| taken) else {
            return Err(Error::Unsupported("these experts by a route on the GPU"));
        };
        let too_large = || Error::Unsupported("as many picks on Metal");
        let total = rows.checked_mul(router.top).ok_or_else(too_large)?;
        let picks = Picks {
            route: view(picks),
            top: router.top,
        };
        let narrow = params.inner(total);
        let scratch = [&narrow, &narrow, &narrow, &params.rows(total)];
        let [gate, up, act, outputs] = scratch.map(|desc| self.alloc(desc));
        let whole = |buffer: &Buffer, width| view(buffer).part(params.dtype, 0, total * width);
        let (hidden, inner) = (params.hidden, params.intermediate);
        let [gate, up, act] = [gate?, up?, act?].map(|buffer| whole(&buffer, inner));
        let outputs = whole(&outputs?, hidden);
        batch.atomically(|batch| {
            let product = |batch: &mut Batch, places: &Places, own, views| {
                let [outputs, inputs] = places.shape();
                let size = Size {
                    rows: total,
                    inputs,
                    outputs,
                    together: outputs,
                };
                let found = &list.found;
                // SAFETY: `views` hold a row per pick, or a row per row and the route's, which is checked; the list holds its experts.
                unsafe { affine::routed(self, batch, places, found, &picks, own, views, size) }
            };
            product(batch, gates, false, [view(x), gate.clone()])?;
            product(batch, ups, false, [view(x), up.clone()])?;
            let views = [gate, up, act.clone()];
            // SAFETY: all three hold `inner` values per pick.
            unsafe { ffn::activation(self, batch, params, total * inner, views) }?;
            product(batch, downs, true, [act, outputs.clone()])?;
            let (table, count) = gates.table();
            let buffers = [
                (outputs, Use::Read),
                (picks.route.clone(), Use::Read),
                (table.clone(), Use::Read),
                (view(out), Use::Write),
            ];
            let constants = [hidden, router.top, count].map(constant);
            let [hidden_, top, count] = constants;
            let arguments = Arguments::in_order(buffers, [hidden_?, top?, count?]);
            let arguments = arguments.flag(self, 7, "a pick of an expert that isn't listed")?;
            let by_id = router.order == CombineOrder::ExpertId;
            let kinds = [Scalar::new(params.dtype)?.to_string(), by_id.to_string()];
            let kernel = Kernel::new(Family::Moe, "combine_routed", &kinds);
            // SAFETY: `outputs` holds a row per pick, the route and `out` hold their rows, and the table an entry per expert.
            unsafe { base::values(self, batch, kernel, [hidden, rows], arguments) }
        })
    }
}
