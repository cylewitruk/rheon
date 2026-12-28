//! Experts that the GPU finds itself.

use std::sync::Arc;

use rheon_core::{
    Batch as _, BufferId, CombineOrder, DType, Dense, DeviceBuffer as _, Error, Lease, QuantFormat,
    RecordArithmetic, Records, Result, Routing, TensorDesc, WeightArithmetic,
    backend::Backend as _,
};
use rheon_layers::{
    ffn::SwigluParams,
    moe::{
        ExactMoeRouted, ExpertRows, MoeEarly, MoeExperts, MoeRouted, RouterParams, Sum, Swiglu,
        check_early, check_list, check_rest, check_routed, swiglu_record,
    },
};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::Affine;

#[cfg(feature = "quant-mlx")]
use crate::affine::{self, Places};
use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, DensePlaces, Scalar, Size, Stored, constant, view},
    dispatch::{Arguments, Found, ValidationError},
    ffn,
    kernels::{Family, Kernel},
    memory::View,
    moe::{Rest, Sums},
};

/// A Metal route cannot use the supplied experts.
#[derive(Debug, thiserror::Error)]
pub enum RouteError {
    /// The expert list or router has incompatible settings.
    #[error("list settings {listed:?} do not fit experts {params:?} and router {router:?}")]
    Settings {
        /// Settings of the supplied table.
        listed: SwigluParams,
        /// Requested expert settings.
        params: SwigluParams,
        /// Settings used to route the inputs.
        router: RouterParams,
    },
    /// The projections or arithmetic cannot execute on the GPU.
    #[error("these experts by a route on the GPU")]
    Unsupported,
    /// The route exceeds the supported index range.
    #[error("{rows} rows of {top} picks with width {intermediate} exceed the Metal route capacity")]
    Capacity {
        /// Number of rows.
        rows: usize,
        /// Picks per row.
        top: usize,
        /// Intermediate width.
        intermediate: usize,
    },
}

/// Where a layer's experts are.
#[derive(Debug)]
pub struct Table {
    params: SwigluParams,
    /// Each one's buffer.
    experts: Vec<Option<BufferId>>,
    /// Gates, ups and downs, if the GPU can look them up.
    places: Option<Projections>,
}

/// A route on the device, as `route` of `moe.metal` writes it.
#[derive(Clone, Debug)]
pub struct Picks {
    /// For each row, its picks' ids and then their weights.
    pub route: View,
    /// Picks of a row.
    pub top: usize,
}

/// Where a layer's experts' gates, ups and downs are, by their kind.
#[derive(Debug)]
enum Projections {
    /// Quantized.
    #[cfg(feature = "quant-mlx")]
    Affine([Places; 3]),
    /// Dense, plain or escaped.
    Dense([DensePlaces; 3]),
}

impl Projections {
    /// Projection `at`'s table, its experts and each one's words.
    fn table(&self, at: usize) -> (&View, usize, usize) {
        match self {
            #[cfg(feature = "quant-mlx")]
            Self::Affine(places) => places[at].table(),
            Self::Dense(places) => places[at].table(),
        }
    }

    /// Whether routed products take projection `at`'s weights with `arithmetic`. Dense weights give the same product with each.
    #[cfg_attr(not(feature = "quant-mlx"), allow(unused_variables))]
    fn takes(&self, at: usize, arithmetic: WeightArithmetic) -> bool {
        match self {
            #[cfg(feature = "quant-mlx")]
            Self::Affine(places) => places[at].takes(arithmetic),
            Self::Dense(_) => true,
        }
    }
}

/// A table with its experts' leases.
#[derive(Debug)]
pub struct List {
    table: Arc<Table>,
    found: Arc<Found>,
}

impl ExactMoeRouted<Swiglu, Dense> for Backend {}

#[cfg(feature = "quant-mlx")]
impl ExactMoeRouted<Swiglu, Affine> for Backend {}

/// Only a projection's capability refusal allows a host route. Inspect all three
/// results so a refused projection cannot hide another projection's failure.
fn projections<T>(matrices: [Result<T>; 3]) -> Result<Option<[T; 3]>> {
    let [gate, up, down] = matrices.map(|result| match result {
        Err(Error::Capability(_)) => Ok(None),
        other => other.map(Some),
    });

    Ok(match (gate?, up?, down?) {
        (Some(gate), Some(up), Some(down)) => Some([gate, up, down]),
        _ => None,
    })
}

/// With the stored weights of matrices that are alike: quantized, or dense, plain or escaped.
impl<Q: QuantFormat<Layout: Stored>> MoeRouted<Swiglu, Q> for Backend {
    type List = List;
    type Table = Table;

    fn list(
        &self,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
        known: Option<&Arc<Table>>,
    ) -> Result<List> {
        Scalar::new(params.dtype)?;
        let experts = check_list(records, count, experts)?;
        let buffers = experts.iter();
        let buffers: Vec<_> = buffers
            .map(|lease| lease.as_ref().map(|lease| lease.buffer().id()))
            .collect();
        let fits = |table: &&Arc<Table>| table.params == *params && table.experts == buffers;
        if let Some(table) = known.filter(fits) {
            return Ok(List {
                table: Arc::clone(table),
                found: Arc::new(Found::new(experts.into_iter().flatten().collect())),
            });
        }
        // After a refusal we still validate every remaining expert. A partial
        // GPU table would treat an unsupported expert as an absent one.
        let mut table = Some(Vec::with_capacity(experts.len()));
        for lease in &experts {
            let Some(lease) = lease else {
                if let Some(entries) = &mut table {
                    entries.push(None);
                }
                continue;
            };

            let record = records.of(lease.key())?;
            let parts = swiglu_record(params, record)?;
            let group = projections(parts.each_ref().map(|m| {
                m.layout
                    .matrix([m.rows, m.cols], &m.parts, &lease.buffer().0)
            }))?;
            match (&mut table, group) {
                (_, None) => table = None,
                (Some(entries), Some(group)) => entries.push(Some(group)),
                (None, Some(_)) => {}
            }
        }

        let matrices = table.unwrap_or_default();
        let of = |at: usize| -> Vec<_> {
            (matrices.iter())
                .map(|matrices| matrices.as_ref().map(|all| &all[at]))
                .collect()
        };
        // Quantized if every matrix is, else dense if every one is.
        #[cfg(feature = "quant-mlx")]
        let quantized = match [0, 1, 2].map(|at| Places::new(self, params.dtype, &of(at))) {
            [gate, up, down] => match (gate?, up?, down?) {
                (Some(gate), Some(up), Some(down)) => Some(Projections::Affine([gate, up, down])),
                _ => None,
            },
        };
        #[cfg(not(feature = "quant-mlx"))]
        let quantized = None;
        let places = match quantized {
            Some(places) => Some(places),
            None => match [0, 1, 2].map(|at| DensePlaces::new(self, params.dtype, &of(at))) {
                [gate, up, down] => match (gate?, up?, down?) {
                    (Some(gate), Some(up), Some(down)) => {
                        Some(Projections::Dense([gate, up, down]))
                    }
                    _ => None,
                },
            },
        };
        let table = Table {
            params: *params,
            experts: buffers,
            places,
        };
        Ok(List {
            table: Arc::new(table),
            found: Arc::new(Found::new(experts.into_iter().flatten().collect())),
        })
    }

    fn table(list: &List) -> &Arc<Table> {
        &list.table
    }

    /// Not experts of other than the default arithmetic, which its kernels don't compute.
    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        let places = list.table.places.as_ref();
        let plain = list.table.params.arithmetic.check_default().is_ok();
        plain && places.is_some_and(|places| (0..3).all(|at| places.takes(at, arithmetic.at(at))))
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
        params.arithmetic.check_default()?;
        let scalar = Scalar::new(params.dtype)?;
        let count = list.table.experts.len();
        let rows = check_routed::<Self>(router, count, picks, x, out)?;
        let call = Call::new::<Q>(self, params, list, arithmetic, router, picks, rows, None)?;
        let (hidden, total) = (params.hidden, call.total);
        let outputs = self.alloc(&params.rows(total))?;
        let outputs = view(&outputs).part(params.dtype, 0, total * hidden);
        // For each pick in the order they're added up: where its output is, and its weight; and where each row's picks start.
        let tables = self.alloc(&TensorDesc::new(DType::U32, [2 * total + rows + 1]))?;
        let table = |at, count| view(&tables).part(DType::U32, at, count);
        let (sources, weights) = (table(0, total), table(total, total));
        let starts = table(2 * total, rows + 1);
        batch.atomically(|batch| {
            let (table, count, stride) = call.places.table(0);
            let order = Arguments::in_order(
                [
                    (call.picks.route.clone(), Use::Read),
                    (table.clone(), Use::Read),
                    (sources.clone(), Use::Write),
                    (weights.clone(), Use::Write),
                    (starts.clone(), Use::Write),
                ],
                [constant(router.top)?, constant(count)?],
            );
            let order = order.flag(self, 7, ValidationError::UnlistedExpert)?;
            let by_id = router.order == CombineOrder::ExpertId;
            let arguments = [by_id.to_string(), stride.to_string()];
            let kernel = Kernel::new(Family::Moe, "order_route", &arguments);
            // SAFETY: the route holds its rows, the table an entry per expert, and the tables what `combine` needs for them.
            unsafe { base::values(self, batch, kernel, [rows, 1], order) }?;
            call.record(self, batch, view(x), Some(outputs.clone()))?;
            let combine = Arguments::default().buffer(0, outputs, Use::Read);
            let combine = combine
                .buffer(1, sources, Use::Read)
                .buffer(2, weights, Use::Read)
                .buffer(3, starts, Use::Read)
                .buffer(4, view(out), Use::Write)
                .constant(5, constant(hidden)?.to_ne_bytes());
            let kernel = Kernel::new(Family::Moe, "combine", &[scalar.to_string()]);
            // SAFETY: every source is an output, `starts` has an entry per row and one more, and `out` holds the rows.
            unsafe { base::values(self, batch, kernel, [hidden, rows], combine) }
        })
    }
}

/// With the same experts as [`MoeRouted`].
impl<Q: QuantFormat<Layout: Stored>> MoeEarly<Swiglu, Q> for Backend {
    fn listed(&self, list: &List) -> Vec<bool> {
        list.table.experts.iter().map(Option::is_some).collect()
    }

    fn moe_early(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        outputs: &mut Buffer,
    ) -> Result<()> {
        let count = list.table.experts.len();
        let rows = check_early::<Self>(router, count, picks, x, outputs)?;
        let call = Call::new::<Q>(self, params, list, arithmetic, router, picks, rows, None)?;
        let outputs = view(outputs).part(params.dtype, 0, call.total * params.hidden);
        batch.atomically(|batch| {
            let check = Arguments::in_order(
                [(call.picks.route.clone(), Use::Read)],
                [constant(router.top)?, constant(count)?],
            );
            let check = check.flag(self, 3, ValidationError::ExpertIndex)?;
            let kernel = Kernel::new(Family::Moe, "check_route", &["2".into()]);
            // SAFETY: the route holds its rows.
            unsafe { base::values(self, batch, kernel, [rows, 1], check) }?;
            call.record(self, batch, view(x), Some(outputs))
        })
    }

    fn moe_rest(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        route: &Routing,
        outputs: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        params.arithmetic.check_default()?;
        let scalar = Scalar::new(params.dtype)?;
        let activations = params.activations();
        let found = check_rest(&activations, x, route, outputs, &experts, out)?;
        let sums = Sums::new(route, &found)?;
        let left = experts.iter().map(|expert| expert.picks.len()).sum();
        batch.atomically(|batch| {
            let mut rest = None;
            if left > 0 {
                let mut outputs = self.alloc(&activations.rows(left))?;
                MoeExperts::<Swiglu, Q>::moe_experts(
                    self,
                    batch,
                    params,
                    records,
                    arithmetic,
                    x,
                    experts,
                    &mut outputs,
                )?;
                rest = Some(Rest::At(sums.picks, view(&outputs)));
            }
            let (kind, views) = ((scalar, params.hidden), [view(outputs), view(out)]);
            // SAFETY: every source is an output of one or the other, and `out` holds the rows.
            unsafe { sums.record(self, batch, kind, views, rest, Sum::Weighted) }
        })
    }
}

/// The picks of a route on the device.
struct Call<'a> {
    params: &'a SwigluParams,
    places: &'a Projections,
    #[cfg_attr(not(feature = "quant-mlx"), allow(dead_code))]
    arithmetic: [WeightArithmetic; 3],
    found: &'a Arc<Found>,
    picks: Picks,
    /// How many there are.
    total: usize,
    /// What gates and ups are written to.
    projected: [View; 2],
}

impl<'a> Call<'a> {
    /// Fails unless the list is of such experts, and takes them.
    #[expect(
        clippy::too_many_arguments,
        reason = "device route and saved projections"
    )]
    fn new<Q: QuantFormat<Layout: Stored>>(
        backend: &Backend,
        params: &'a SwigluParams,
        list: &'a List,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        rows: usize,
        projected: Option<[&Buffer; 2]>,
    ) -> Result<Self> {
        let own = (router.dtype, router.hidden) == (params.dtype, params.hidden);
        if list.table.params != *params || !own {
            return Err(Error::mismatch(RouteError::Settings {
                listed: list.table.params,
                params: *params,
                router: *router,
            }));
        }
        let taken = MoeRouted::<Swiglu, Q>::takes(backend, list, arithmetic);
        let Some(places) = list.table.places.as_ref().filter(|_| taken) else {
            return Err(Error::capability(RouteError::Unsupported));
        };
        let too_large = || {
            Error::capability(RouteError::Capacity {
                rows,
                top: router.top,
                intermediate: params.intermediate,
            })
        };
        let total = rows.checked_mul(router.top).ok_or_else(too_large)?;
        router.route(rows).check_bytes(picks.byte_len())?;
        let values = total
            .checked_mul(params.intermediate)
            .ok_or_else(too_large)?;
        let narrow = params.inner(total);
        let projected = if let Some([gate, up]) = projected {
            narrow.check_bytes(gate.byte_len())?;
            narrow.check_bytes(up.byte_len())?;
            [view(gate), view(up)]
        } else {
            [
                view(&backend.alloc(&narrow)?),
                view(&backend.alloc(&narrow)?),
            ]
        };
        let projected = projected.map(|b| b.part(params.dtype, 0, values));
        Ok(Self {
            params,
            places,
            arithmetic: [0, 1, 2].map(|at| arithmetic.at(at)),
            found: &list.found,
            picks: Picks {
                route: view(picks),
                top: router.top,
            },
            total,
            projected,
        })
    }

    /// Records each pick's output, unweighted, from the rows of `x`. That of one that isn't listed is zeros. Matrices read decoded
    /// are decoded first, together.
    fn record(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        x: View,
        outputs: Option<View>,
    ) -> Result<()> {
        match self.places {
            #[cfg(feature = "quant-mlx")]
            Projections::Affine(places) => self.record_affine(backend, batch, places, x, outputs),
            Projections::Dense(places) => self.record_dense(backend, batch, places, x, outputs),
        }
    }

    /// [`Call::record`] for quantized experts.
    #[cfg(feature = "quant-mlx")]
    fn record_affine(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        places: &[Places; 3],
        x: View,
        outputs: Option<View>,
    ) -> Result<()> {
        let matrices = [0, 1, 2].map(|at| (&places[at], self.arithmetic[at]));
        // SAFETY: the route holds its picks, and the list its experts.
        let decoded = unsafe {
            if outputs.is_some() {
                affine::decode_routed(
                    backend,
                    batch,
                    matrices,
                    self.found,
                    &self.picks,
                    self.total,
                )?
            } else {
                let [gate, up, _] = matrices;
                let [gate, up] = affine::decode_routed(
                    backend,
                    batch,
                    [gate, up],
                    self.found,
                    &self.picks,
                    self.total,
                )?;
                [gate, up, None]
            }
        };
        let product = |batch: &mut Batch, at: usize, own, views| {
            let (places, arithmetic) = (&places[at], self.arithmetic[at]);
            let [outputs, inputs] = places.shape();
            let size = Size {
                rows: self.total,
                inputs,
                outputs,
                together: outputs,
            };
            let (found, picks) = (self.found, &self.picks);
            // SAFETY: `views` hold a row per pick, or a row per row and the route's, which is checked; the list holds its experts.
            unsafe {
                affine::routed(
                    backend,
                    batch,
                    (places, decoded[at].as_ref()),
                    arithmetic,
                    found,
                    picks,
                    own,
                    views,
                    size,
                )
            }
        };
        let [gate, up] = self.projected.clone();
        product(batch, 0, false, [x.clone(), gate.clone()])?;
        product(batch, 1, false, [x, up.clone()])?;
        let Some(outputs) = outputs else {
            return Ok(());
        };
        let act = view(&backend.alloc(&self.params.inner(self.total))?);
        let (views, values) = (
            [gate, up, act.clone()],
            self.total * self.params.intermediate,
        );
        // SAFETY: all three hold `intermediate` values per pick.
        unsafe { ffn::activation(backend, batch, self.params, values, views, None) }?;
        product(batch, 2, true, [act, outputs])
    }
}

impl Call<'_> {
    /// [`Call::record`] for dense experts, plain or escaped, read in place.
    fn record_dense(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        places: &[DensePlaces; 3],
        x: View,
        outputs: Option<View>,
    ) -> Result<()> {
        let product = |batch: &mut Batch, at: usize, own, views| {
            let [outputs, inputs] = places[at].shape();
            let size = Size {
                rows: self.total,
                inputs,
                outputs,
                together: outputs,
            };
            let route = (&self.picks.route, self.picks.top);
            // SAFETY: `views` hold a row per pick, or a row per row and the route's, which is checked; the list holds its experts.
            unsafe {
                base::dense_routed(
                    backend,
                    batch,
                    &places[at],
                    self.found,
                    route,
                    own,
                    views,
                    size,
                )
            }
        };
        let [gate, up] = self.projected.clone();
        product(batch, 0, false, [x.clone(), gate.clone()])?;
        product(batch, 1, false, [x, up.clone()])?;
        let Some(outputs) = outputs else {
            return Ok(());
        };
        let act = view(&backend.alloc(&self.params.inner(self.total))?);
        let (views, values) = (
            [gate, up, act.clone()],
            self.total * self.params.intermediate,
        );
        // SAFETY: all three hold `intermediate` values per pick.
        unsafe { ffn::activation(backend, batch, self.params, values, views, None) }?;
        product(batch, 2, true, [act, outputs])
    }
}

/// Uses the listed forward's own projections for the captured picks.
pub fn replay_listed<Q: QuantFormat<Layout: Stored>>(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    records: &impl Records<Q::Layout>,
    arithmetic: &RecordArithmetic,
    experts: &[rheon_layers::moe::ExpertRows<Backend>],
    replay: rheon_gpu_backward::moe::ExpertReplay<'_, Backend>,
) -> Result<()> {
    let x = replay.x;
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, x.byte_len())?;
    rheon_gpu_backward::moe::replay_listed(
        backend,
        batch,
        p,
        experts,
        replay,
        |batch, router, picks, gate_up, y| {
            let leases = experts.iter().map(|expert| expert.lease.clone()).collect();
            let list = Arc::new(MoeRouted::<Swiglu, Q>::list(
                backend,
                p,
                records,
                router.experts,
                leases,
                None,
            )?);
            let call = Call::new::<Q>(
                backend,
                p,
                &list,
                arithmetic,
                router,
                picks,
                rows,
                Some(gate_up),
            )?;
            call.record(backend, batch, view(x), y.map(view))?;
            batch.keep(list);
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::projections;
    use crate::{CommandError, KernelError, MatrixError, ProductError};
    use rheon_core::Error;
    use std::assert_matches;

    /// Only a direct refusal by a matrix can send the table to the host.
    #[test]
    fn a_host_route_cannot_hide_projection_failures() {
        let refused = || Err(Error::capability(ProductError::Dense));
        assert_eq!(projections([Ok(1), Ok(2), Ok(3)]).unwrap(), Some([1, 2, 3]));
        assert_matches!(projections([Ok(1), refused(), Ok(3)]), Ok(None));

        let invalid = Error::mismatch(MatrixError::Empty { rows: 0, cols: 4 });
        assert_matches!(
            projections([refused(), Err(invalid), Ok(3)]),
            Err(Error::Mismatch(_))
        );
        let broken = Error::backend(KernelError::Broken {
            kernel: "projection".into(),
        });
        assert_matches!(
            projections([Ok(1), Err(broken), Ok(3)]),
            Err(Error::Operation(_))
        );
        let missing = Error::backend(CommandError::Buffer);
        assert_matches!(
            projections([Ok(1), Ok(2), Err(missing)]),
            Err(Error::Operation(_))
        );
    }
}
