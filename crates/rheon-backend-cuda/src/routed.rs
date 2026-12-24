//! Device routes into leased records. The route stays on the stream until combine.
use std::sync::Arc;

use rheon_core::{
    Backend as _, Batch as _, CombineOrder, DType, Error, Lease, QuantFormat, RecordArithmetic,
    Records, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    ffn::SwigluParams,
    moe::{
        MoeRouted, OfScores, OfScoresParams, PackedRoutes, PartedParams, RouterParams, Softmax,
        Swiglu, check_finish, check_list, check_routed, swiglu_record,
    },
};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, kernel, launch_over, record, u64_of},
    ffn::swiglu_launch,
    kernels::{Arg, Launch},
    matrix::{Kind, Stored, Values},
    tables::table,
};

/// The CUDA route cannot use these experts.
#[derive(Debug, thiserror::Error)]
pub enum RouteError {
    /// The router, requested experts and list must agree.
    #[error("expert list {listed:?} does not fit {params:?} and {router:?}")]
    Shapes {
        /// Settings in the supplied list.
        listed: SwigluParams,
        /// Requested expert settings.
        params: SwigluParams,
        /// Settings used to produce the route.
        router: RouterParams,
    },
    /// The requested arithmetic or storage is unavailable.
    #[error("routed expert arithmetic or storage")]
    Unsupported,
    /// The table has no device matrices.
    #[error("routed storage")]
    Storage,
}

impl PackedRoutes<Softmax, OfScores> for Backend {
    fn finish(
        &self,
        batch: &mut Batch,
        p: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_finish::<Self, _>(p, logits, out)?;
        let scores = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, p.experts]))?;
        let w = p.weigh;
        let args = vec![
            Arg::input(logits),
            Arg::output(&scores),
            Arg::output(out),
            Arg::U64(u64_of(rows)),
            Arg::U64(u64_of(p.experts)),
            Arg::U64(u64_of(p.top)),
            Kind::of(p.logits)?.arg(),
            Arg::U32(u32::from(w.normalize.applies(p.top))),
            Arg::F32(w.epsilon),
            Arg::F32(w.scale),
            Kind::of(w.to.unwrap_or(DType::F32))?.arg(),
        ];
        record(
            batch,
            Launch::over(
                &self.device,
                kernel(self, "finish_route")?,
                u64_of(rows),
                args,
            )?,
        );
        Ok(())
    }
}

/// Raw addresses alone do not pin the records. Only a list may submit the table.
pub struct Table {
    params: SwigluParams,
    /// Allocation identities distinguish reuse of a freed address.
    identities: Vec<Option<u64>>,
    /// Three matrices per expert, in record order.
    words: Vec<[u64; 8]>,
    device: Option<Buffer>,
    /// Whether each projection accepts rounded weights across all experts.
    rounded: [bool; 3],
}

/// Leases protect the addresses until the last consumer has finished.
pub struct List {
    table: Arc<Table>,
    leases: Vec<Lease<Backend>>,
}

impl<Q: QuantFormat<Layout: Stored>> MoeRouted<Swiglu, Q> for Backend {
    type Table = Table;
    type List = List;

    fn list(
        &self,
        p: &SwigluParams,
        records: &impl Records<Q::Layout>,
        count: usize,
        experts: Vec<Lease<Self>>,
        known: Option<&Arc<Table>>,
    ) -> Result<List> {
        let t = Element::new(p.dtype)?;
        let experts = check_list(records, count, experts)?;
        let mut words = Vec::new();
        let mut identities = Vec::new();
        let mut supported = true;
        let mut rounded = [true; 3];
        for lease in &experts {
            identities.push(lease.as_ref().map(|l| l.buffer().0.id()));
            let Some(lease) = lease else {
                words.extend([[0; 8]; 3]);
                continue;
            };
            let matrices = swiglu_record(p, records.of(lease.key())?)?;
            for (at, m) in matrices.iter().enumerate() {
                let matrix = m
                    .layout
                    .matrix(&lease.buffer().0, [m.rows, m.cols], &m.parts)?;
                if let Some(rounds) = matrix.rounds() {
                    rounded[at] &= rounds && t == Element::Bf16;
                }
                words.push(match matrix.values() {
                    Values::Dense { weight, kind } => {
                        [weight.address(), 0, 0, *kind as u64, 0, 0, 0, 0]
                    }
                    #[cfg(feature = "quant-mlx")]
                    Values::Affine(packed) => packed.routed(),
                    _ => {
                        supported = false;
                        [0; 8]
                    }
                });
            }
        }
        let leases = experts.into_iter().flatten().collect();
        let same = known.filter(|old| {
            old.params == *p
                && old.identities == identities
                && old.words == words
                && old
                    .device
                    .as_ref()
                    .is_some_and(|b| Arc::ptr_eq(b.0.device(), &self.device))
        });
        let table = if let Some(old) = same {
            Arc::clone(old)
        } else {
            let device = supported
                .then(|| table(self, words.as_flattened()))
                .transpose()?;
            Arc::new(Table {
                params: *p,
                identities,
                words,
                device,
                rounded,
            })
        };
        Ok(List { table, leases })
    }

    fn table(list: &List) -> &Arc<Table> {
        &list.table
    }

    fn takes(&self, list: &List, arithmetic: &RecordArithmetic) -> bool {
        // Landed records use read_launch directly, including under Projections.
        // Fused therefore uses the stored order here too. WarpExperts is a separate runner.
        list.table.device.is_some()
            && (0..3)
                .all(|i| arithmetic.at(i) != WeightArithmetic::Rounded || list.table.rounded[i])
    }

    fn moe_routed(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        picks: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(p.dtype)?;
        if list.table.params != *p || router.dtype != p.dtype || router.hidden != p.hidden {
            return Err(Error::mismatch(RouteError::Shapes {
                listed: list.table.params,
                params: *p,
                router: *router,
            }));
        }
        if !<Self as MoeRouted<Swiglu, Q>>::takes(self, list, arithmetic) {
            return Err(Error::capability(RouteError::Unsupported));
        }
        let matrices = list
            .table
            .device
            .as_ref()
            .ok_or_else(|| Error::capability(RouteError::Storage))?;
        let rows = check_routed::<Self>(router, list.table.identities.len(), picks, x, out)?;
        let total = rows * router.top;
        let gate = self.alloc_unset(&p.inner(total))?;
        let up = self.alloc_unset(&p.inner(total))?;
        let act = self.alloc_unset(&p.inner(total))?;
        let outputs = self.alloc_unset(&p.rows(total))?;
        let ids = self.alloc_unset(&TensorDesc::new(DType::U32, [total]))?;
        let weights = self.alloc_unset(&TensorDesc::new(DType::F32, [total]))?;
        let project = |at: usize, input: &Buffer, output: &Buffer| {
            let (cols, height, repeat) = if at == 2 {
                (p.intermediate, p.hidden, 1)
            } else {
                (p.hidden, p.intermediate, router.top)
            };
            let mut args = vec![
                Arg::input(matrices),
                Arg::input(&ids),
                Arg::input(input),
                Arg::output(output),
            ];
            args.extend([total, cols, height, repeat, at].map(|n| Arg::U64(u64_of(n))));
            args.push(Arg::U32(u32::from(
                arithmetic.at(at) == WeightArithmetic::Rounded,
            )));
            args.extend(
                list.leases
                    .iter()
                    .map(|lease| Arg::Held(Arc::clone(&lease.buffer().0))),
            );
            let family = Family::new("routed_product_f32", "routed_product_bf16");
            launch_over(self, t, family, total * height, args)
        };
        batch.atomically(|batch| {
            if batch.route_error.is_none() {
                batch.route_error = Some(table(self, &[0_u32])?.0);
            }
            let flag = batch.route_error.as_ref().expect("initialized above");
            let mut args = vec![
                Arg::input(picks),
                Arg::input(matrices),
                Arg::output(&ids),
                Arg::output(&weights),
                Arg::Out(Arc::clone(flag)),
            ];
            args.extend([rows, router.experts, router.top].map(|n| Arg::U64(u64_of(n))));
            args.push(Arg::U32(u32::from(router.order == CombineOrder::ExpertId)));
            record(
                batch,
                Launch::over(
                    &self.device,
                    kernel(self, "route_order")?,
                    u64_of(rows),
                    args,
                )?,
            );

            record(batch, project(0, x, &gate)?);
            record(batch, project(1, x, &up)?);
            let args = [Arg::input(&gate), Arg::input(&up), Arg::output(&act)];
            let at_activation = p.arithmetic.weighs();
            let factors = if at_activation {
                Arg::input(&weights)
            } else {
                Arg::Null
            };
            record(
                batch,
                swiglu_launch(self, p, args, total * p.intermediate, factors)?,
            );
            record(batch, project(2, &act, &outputs)?);

            let factors = if at_activation {
                Arg::Null
            } else {
                Arg::input(&weights)
            };
            let mut args = vec![Arg::input(&outputs), factors, Arg::output(out)];
            args.extend([rows, p.hidden, router.top].map(|n| Arg::U64(u64_of(n))));
            let family = Family::new("routed_sum_f32", "routed_sum_bf16");
            record(batch, launch_over(self, t, family, rows * p.hidden, args)?);
            batch.keep(Arc::clone(list));
            Ok(())
        })
    }
}
