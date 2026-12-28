//! Mixture-of-experts kernels. An expert's buffer holds its record: its gate, up and down matrices.

use std::ops::Range;

use rheon_core::{
    Activations, Batch as _, DType, Dense, DeviceBuffer as _, Error, Landed, PickId, QuantFormat,
    RecordArithmetic, Records, Result, Routing, TensorDesc, backend::Backend as _,
};
use rheon_layers::{
    base::{Operation, Usage},
    ffn::SwigluParams,
    moe::{
        ExactMoe, ExactPackedRoutes, ExactRouter, ExpertRows, MoeBlock, MoeCombine,
        MoeCombinePlaced, MoeExperts, MoeRouter, OfScores, OfScoresParams, PackedRoutes,
        PartedParams, PickRows, RouterParams, RouterWeights, Softmax, Sum, Swiglu, check_combine,
        check_experts, check_finish, check_landed, check_router, experts_then_combine, pick_order,
        pick_weights, served_decodes, swiglu_record,
    },
};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::Affine;

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, Size, Stored, constant, view},
    dispatch::{Arguments, Grid},
    ffn,
    kernels::{Family, Kernel},
    memory::View,
};

/// A Metal expert launch cannot use the supplied route.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// The router cannot normalize a single pick.
    #[error("a single pick divided by its weight")]
    Normalize,
    /// The arena offset requires a full word.
    #[error("a place without its word")]
    Place,
}

/// The kernels' constants: whether a combine adds outputs as they are, and whether it adds a shared row.
const COMBINE_ADDED: usize = 370;
const COMBINE_SHARED: usize = 371;

/// A packed route stops before the choice when saving scores for backward.
const ROUTE_SCORES_ONLY: usize = 379;

/// For each row, in combine order: where its picks' outputs are, and their weights; and where each row's picks start.
pub struct Sums {
    /// How many picks there are.
    pub picks: usize,
    rows: usize,
    sources: Vec<u8>,
    weights: Vec<u8>,
    starts: Vec<u8>,
}

impl Sums {
    /// The sums of `route`, each of whose picks' outputs is where `found` says.
    pub fn new(route: &Routing, found: &[Vec<usize>]) -> Result<Self> {
        let (mut sources, mut weights, mut starts) = (Vec::new(), Vec::new(), vec![0]);
        for (row, (picks, found)) in route.rows.iter().zip(found).enumerate() {
            for position in route.combine_order(row) {
                sources.push(found[position]);
                weights.push(picks.weights[position].to_ne_bytes());
            }
            starts.push(sources.len());
        }
        Ok(Self {
            picks: sources.len(),
            rows: route.rows.len(),
            sources: counts(&sources)?,
            weights: weights.concat(),
            starts: counts(&starts)?,
        })
    }

    /// Records the sums of outputs of `hidden` values, to `out`, as `sum` says. From a number of sources on, they are of other
    /// outputs, if there are.
    ///
    /// # Safety
    ///
    /// The outputs must hold what the sums are of, and `out` and a shared expert's outputs, if any, a row for each.
    pub unsafe fn record(
        self,
        backend: &Backend,
        batch: &mut Batch,
        (scalar, hidden): (Scalar, usize),
        [outputs, out]: [View; 2],
        rest: Option<Rest>,
        sum: Sum<'_, Backend>,
    ) -> Result<()> {
        let (added, shared) = match sum {
            Sum::Weighted => (false, None),
            Sum::Added { shared } => (true, shared),
        };
        let mut arguments = Arguments::default()
            .buffer(0, outputs, Use::Read)
            .table(backend, 1, self.sources)?
            .table(backend, 2, self.weights)?
            .table(backend, 3, self.starts)?
            .buffer(4, out, Use::Write)
            .constant(5, constant(hidden)?.to_ne_bytes());
        let mut template = "combine";
        match rest {
            None => {}
            Some(Rest::At(split, rest)) => {
                template = "combine_both";
                arguments = arguments
                    .buffer(6, rest, Use::Read)
                    .constant(7, constant(split)?.to_ne_bytes());
            }
            Some(Rest::Placed {
                split,
                rest,
                place,
                limit,
            }) => {
                template = "combine_placed";
                arguments = arguments
                    .buffer(6, rest, Use::Read)
                    .constant(7, constant(split)?.to_ne_bytes())
                    .buffer(8, place, Use::Read)
                    .constant(9, constant(limit)?.to_ne_bytes());
            }
        }
        if let Some(shared) = shared {
            arguments = arguments.buffer(10, view(shared), Use::Read);
        }
        let kernel = Kernel::new(Family::Moe, template, &[scalar.to_string()])
            .with_constants(&[(COMBINE_ADDED, added), (COMBINE_SHARED, shared.is_some())]);
        // SAFETY: as for this function, and `starts` has an entry per row and one more.
        unsafe { base::values(backend, batch, kernel, [hidden, self.rows], arguments) }
    }
}

/// The outputs of the sources from `split` on, in another buffer than the first ones.
pub enum Rest {
    /// From its start.
    At(usize, View),
    /// From the value whose index the first word of `place` holds when the work runs. Past its first `limit` values, they are zero.
    Placed {
        split: usize,
        rest: View,
        place: View,
        limit: usize,
    },
}

/// `values`, as tables hold counts.
fn counts(values: &[usize]) -> Result<Vec<u8>> {
    let values = values.iter().map(|&value| constant(value));
    let bytes: Result<Vec<_>> = values.map(|v| v.map(i32::to_ne_bytes)).collect();
    Ok(bytes?.concat())
}

impl MoeRouter for Backend {
    fn route(
        &self,
        batch: &mut Batch,
        params: &RouterParams,
        weights: &RouterWeights<Self>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_router(params, weights, x, out)?;
        if params.top == 1 && params.normalizes() {
            return Err(Error::capability(ExpertError::Normalize));
        }
        let logits = self.alloc(&TensorDesc::new(DType::F32, [rows, params.experts]))?;
        let pick = Launch {
            kernel: Kernel::new(
                Family::Moe,
                "route",
                &[if params.normalizes() { "0" } else { "1" }.into()],
            ),
            grid: Grid::Groups([rows, 1, 1]),
            group: [32, 1, 1],
        };
        let picks = Arguments::default()
            .buffer(0, view(&logits), Use::Read)
            .buffer(1, view(&weights.bias), Use::Read)
            .buffer(2, view(out), Use::Write)
            .constant(3, constant(params.experts)?.to_ne_bytes())
            .constant(4, constant(params.top)?.to_ne_bytes())
            .constant(5, params.scale.to_ne_bytes());
        batch.atomically(|batch| {
            fused_logits(self, batch, params, &weights.matrix, x, &logits)?;
            // SAFETY: `logits` and `bias` hold a value per expert, for each row and once, and `out` the route of `rows`.
            unsafe { base::launch(self, batch, &pick, picks) }
        })
    }

    fn read_route(&self, params: &RouterParams, route: &Buffer) -> Result<Routing> {
        params.decode(&route.to_bytes())
    }
}

/// The fused router's logits, with the same wide input and reduction in either pass.
fn fused_logits(
    backend: &Backend,
    batch: &mut Batch,
    p: &RouterParams,
    matrix: &Buffer,
    x: &Buffer,
    logits: &Buffer,
) -> Result<()> {
    let [rows, experts] = rheon_layers::moe::check_logits::<Backend>(
        [p.dtype, DType::F32],
        p.hidden,
        matrix,
        None,
        x,
        logits,
    )?;
    TensorDesc::new(DType::F32, [rows, p.experts]).check_bytes(logits.byte_len())?;
    let scalar = Scalar::new(p.dtype)?;
    let hidden = p.hidden;
    let size = Size {
        rows,
        inputs: hidden,
        outputs: experts,
        together: experts,
    };
    size.check_offsets(experts, hidden.checked_mul(8))?;
    let wide = match scalar {
        Scalar::F32 => None,
        Scalar::Bf16 => Some(backend.alloc(&TensorDesc::new(DType::F32, [rows, hidden]))?),
    };
    if let Some(wide) = &wide {
        // SAFETY: both buffers hold rows times hidden values.
        unsafe {
            base::convert(
                backend,
                batch,
                [scalar, Scalar::F32],
                rows * hidden,
                [view(x), view(wide)],
            )?;
        }
    }
    let x = view(wide.as_ref().unwrap_or(x));
    // SAFETY: the buffers and dimensions were checked.
    unsafe {
        base::by_inputs(
            backend,
            batch,
            Scalar::F32,
            [view(matrix), x, view(logits)],
            size,
        )
    }
}

impl rheon_layers::moe::FusedRouteScores for Backend {
    fn fused_scores(
        &self,
        batch: &mut Batch,
        p: &RouterParams,
        matrix: &Buffer,
        x: &Buffer,
        scores: &mut Buffer,
    ) -> Result<()> {
        let logits = self.alloc_unset(&TensorDesc::new(DType::U8, [scores.byte_len()]))?;
        batch.atomically(|batch| {
            fused_logits(self, batch, p, matrix, x, &logits)?;
            rheon_layers::base::Elementwise::unary(
                self,
                batch,
                DType::F32,
                rheon_layers::base::Unary::Sigmoid,
                &logits,
                scores,
            )
        })
    }
}

/// A softmax's best picks, weighed by their scores, finished on the device: near the host's, not its bytes (Metal's `exp`).
impl PackedRoutes<Softmax, OfScores> for Backend {
    fn finish(
        &self,
        batch: &mut Batch,
        params: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_finish::<Self, _>(params, logits, out)?;
        packed(self, batch, params, logits, out, rows, false)
    }
}

impl rheon_layers::moe::PackedRouteScores for Backend {
    fn packed_scores(
        &self,
        batch: &mut Batch,
        params: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(params.logits, params.experts, logits.byte_len())?;
        TensorDesc::new(DType::F32, [rows, params.experts]).check_bytes(out.byte_len())?;
        packed(self, batch, params, logits, out, rows, true)
    }
}

/// Records the packed route's own softmax, optionally stopping before selection.
fn packed(
    backend: &Backend,
    batch: &mut Batch,
    params: &PartedParams<OfScoresParams>,
    logits: &Buffer,
    out: &Buffer,
    rows: usize,
    scores_only: bool,
) -> Result<()> {
    let weigh = &params.weigh;
    // A softmax's scores are `f32`, so its weights are rounded to that, then to their own type.
    let to = Scalar::new(weigh.to.unwrap_or(DType::F32))?;
    let launch = Launch {
        kernel: Kernel::new(
            Family::Moe,
            "route_softmax",
            &[Scalar::new(params.logits)?.to_string(), to.to_string()],
        )
        .with_constants(&[(ROUTE_SCORES_ONLY, scores_only)]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [32, 1, 1],
    };
    let normalize = i32::from(weigh.normalize.applies(params.top));
    let arguments = Arguments::default()
        .buffer(0, view(logits), Use::Read)
        .buffer(1, view(out), Use::Write)
        .constant(2, constant(params.experts)?.to_ne_bytes())
        .constant(3, constant(params.top)?.to_ne_bytes())
        .constant(4, normalize.to_ne_bytes())
        .constant(5, weigh.epsilon.to_ne_bytes())
        .constant(6, weigh.scale.to_ne_bytes());
    // SAFETY: `logits` holds a value per expert and row, and `out` the route of `rows`.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl<Q: QuantFormat<Layout: Stored>> MoeExperts<Swiglu, Q> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        batch.atomically(|batch| {
            for expert in &experts {
                batch.wait(expert.lease.loaded());
            }
            experts_forward::<Q>(
                self,
                batch,
                params,
                records,
                arithmetic,
                x,
                &experts,
                Some(out),
                None,
            )
        })?;
        for expert in experts {
            batch.retain(expert.lease);
        }
        Ok(())
    }
}

/// Records the native expert projections, exposing gate and up for the backward.
#[expect(
    clippy::too_many_arguments,
    reason = "record projections and their optional intermediates"
)]
#[expect(
    clippy::too_many_lines,
    reason = "shared per-expert projections and their operand checks"
)]
fn experts_forward<Q: QuantFormat<Layout: Stored>>(
    backend: &Backend,
    batch: &mut Batch,
    params: &SwigluParams,
    records: &impl Records<Q::Layout>,
    arithmetic: &RecordArithmetic,
    x: &Buffer,
    experts: &[ExpertRows<Backend>],
    out: Option<&Buffer>,
    saved: Option<[&mut Buffer; 2]>,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
    let total = check_experts(records, rows, experts)?;
    // Whether any matrix is decoded first: decided once for each layout the experts served have.
    let usage = |at| Usage::new(Operation::Gathered, params.dtype, arithmetic.at(at));
    let projections = if out.is_some() { 3 } else { 2 };
    let decodes = served_decodes(backend, records, experts, |at| {
        (at < projections).then(|| usage(at))
    })?;
    if let Some(out) = out {
        params.rows(total).check_bytes(out.byte_len())?;
    }
    let (hidden, inner) = (params.hidden, params.intermediate);

    // Each expert's matrices, as views into its record, and how many picks it has. Without picks, nothing is read.
    let mut served = Vec::with_capacity(experts.len());
    for expert in experts.iter().filter(|e| !e.picks.is_empty()) {
        let lease = &expert.lease.buffer().0;
        let record = records.of(expert.lease.key())?;
        let [gate, up, down] = swiglu_record(params, record)?
            .each_ref()
            .map(|m| m.layout.matrix([m.rows, m.cols], &m.parts, lease));
        served.push(([gate?, up?, down?], expert.picks.len()));
    }
    let picked: Vec<_> = pick_order(experts).iter().map(|pick| pick.row).collect();
    let weights = pick_weights(params, experts);
    let in_order: Vec<_> = (0..total).collect();
    let any_rows = [0, 1].into_iter().all(|at| {
        let matrices = served.iter().map(|(matrices, _)| &matrices[at]);
        base::takes_any_rows(arithmetic.at(at), matrices)
    });
    let narrow = params.inner(total);
    let [gate, up] = if let Some([gate, up]) = saved {
        narrow.check_bytes(gate.byte_len())?;
        narrow.check_bytes(up.byte_len())?;
        [view(gate), view(up)]
    } else {
        [
            view(&backend.alloc(&narrow)?),
            view(&backend.alloc(&narrow)?),
        ]
    };
    batch.atomically(|batch| {
        if total == 0 {
            return Ok(());
        }
        // Each matrix as its product reads it, those decoded decoded together.
        let all = (served.iter()).flat_map(|(matrices, _)| {
            matrices[..projections]
                .iter()
                .zip(0..)
                .map(|(m, at)| (m, usage(at)))
        });
        let read = if decodes {
            base::read_all(backend, batch, all)?
        } else {
            None
        };
        let matrices = |at: usize| -> Vec<_> {
            match &read {
                Some(read) => (read.chunks_exact(projections).zip(&served))
                    .map(|(matrices, (_, count))| (&*matrices[at], *count))
                    .collect(),
                None => served.iter().map(|(m, n)| (&m[at], *n)).collect(),
            }
        };
        let (inputs, rows) = if any_rows {
            (view(x), &picked)
        } else {
            let inputs = view(&backend.alloc(&params.rows(total))?);
            // SAFETY: every row taken is one of `x`, and `inputs` holds a row per pick.
            unsafe {
                base::take_rows(
                    backend,
                    batch,
                    scalar,
                    hidden,
                    (view(x), &picked),
                    inputs.clone(),
                )
            }?;
            (inputs, &in_order)
        };
        let product = |batch: &mut Batch, at, x, out, ends| {
            let (dtype, arithmetic, matrices) = (params.dtype, arithmetic.at(at), matrices(at));
            // SAFETY: `x` holds the rows, which follow each other unless any are taken, and `out` one per pick.
            unsafe { base::gathered(backend, batch, dtype, arithmetic, &matrices, x, out, ends) }
        };
        let [gates, ups] = [0, 1].map(matrices);
        let both = [arithmetic.at(0), arithmetic.at(1)];
        // SAFETY: `inputs` holds the rows, which follow each other unless any are taken, and `gate` and `up` one per pick.
        unsafe {
            base::gathered_both(
                backend,
                batch,
                params.dtype,
                both,
                [&gates, &ups],
                (&inputs, rows),
                [&gate, &up],
                [hidden, inner],
            )
        }?;
        let Some(out) = out else {
            return Ok(());
        };
        let act = view(&backend.alloc(&narrow)?);
        let views = [&gate, &up, &act].map(View::clone);
        // SAFETY: all three hold `inner` values per pick.
        unsafe {
            ffn::activation(
                backend,
                batch,
                params,
                total * inner,
                views,
                weights.as_deref(),
            )
        }?;
        product(batch, 2, (&act, &in_order), &view(out), [inner, hidden])
    })
}

impl<Q: crate::base::Format<Layout: Stored>> rheon_gpu_backward::moe::ExpertBackProducts<Q>
    for Backend
where
    Backend: rheon_layers::base::LinearBack<Q, Matrix = crate::base::Matrix>,
{
    fn replay_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        experts: &[ExpertRows<Self>],
        replay: rheon_gpu_backward::moe::ExpertReplay<'_, Self>,
    ) -> Result<()> {
        if replay.listed.is_some() {
            return crate::routed::replay_listed::<Q>(
                self, batch, params, records, arithmetic, experts, replay,
            );
        }
        experts_forward::<Q>(
            self,
            batch,
            params,
            records,
            arithmetic,
            replay.x,
            experts,
            replay.y.as_deref(),
            Some(replay.gate_up),
        )
    }

    fn transpose_record(
        &self,
        batch: &mut Batch,
        types: (DType, rheon_core::WeightArithmetic),
        (record, lease): (
            &rheon_core::RecordMatrix<Q::Layout>,
            &rheon_core::Lease<Self>,
        ),
        rows: Range<usize>,
        dy: &Buffer,
        dx: rheon_layers::base::Contribution<'_, Self>,
    ) -> Result<()> {
        let matrix =
            record
                .layout
                .matrix([record.rows, record.cols], &record.parts, &lease.buffer().0)?;
        crate::base::linear_back_rows::<Q>(self, batch, types, &matrix, rows, dy, dx)
    }
}

impl<Q: crate::base::Format<Layout: Stored>> rheon_layers::moe::terms::LeasedMatrices<Q> for Backend
where
    Self: rheon_layers::base::LinearBack<Q, Matrix = base::Matrix>,
{
    fn leased_matrix(
        &self,
        matrix: &rheon_core::RecordMatrix<Q::Layout>,
        lease: &rheon_core::Lease<Self>,
    ) -> Result<base::Matrix> {
        matrix
            .layout
            .matrix([matrix.rows, matrix.cols], &matrix.parts, &lease.buffer().0)
    }
}

impl rheon_layers::moe::terms::PickedSwiglu for Backend {
    fn picked_swiglu(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        [gate, up]: [&Buffer; 2],
        weights: &[f32],
        out: &mut Buffer,
    ) -> Result<()> {
        let inner = p.inner(weights.len());
        inner.check_bytes(gate.byte_len())?;
        inner.check_bytes(up.byte_len())?;
        inner.check_bytes(out.byte_len())?;
        // SAFETY: each view has a cell per activation, and the weights have one entry per row.
        unsafe {
            ffn::activation(
                self,
                batch,
                p,
                inner.numel(),
                [view(gate), view(up), view(out)],
                Some(weights),
            )
        }
    }

    fn expert_output_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        out: &Buffer,
        dy: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::output_weight_back(self, batch, p, out, dy, dw)
    }

    fn expert_activation_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        gate_up: [&Buffer; 2],
        da: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::activation_weight_back(self, batch, p, gate_up, da, dw)
    }
}

impl<Q: crate::base::Format<Layout: Stored>> rheon_layers::moe::MoeExpertsBack<Swiglu, Q>
    for Backend
where
    Backend: rheon_layers::base::LinearBack<Q, Matrix = crate::base::Matrix>,
{
    fn moe_experts_back(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        experts: Vec<ExpertRows<Self>>,
        gradient: rheon_layers::moe::ExpertBackward<'_, Self>,
    ) -> Result<()> {
        rheon_gpu_backward::moe::experts_back::<Self, Q>(
            self, batch, p, records, arithmetic, experts, gradient,
        )
    }
}

impl MoeCombine for Backend {
    fn moe_combine(
        &self,
        batch: &mut Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        sum: Sum<'_, Self>,
        out: &mut Buffer,
    ) -> Result<()> {
        combine(self, batch, activations, (route, sum), parts, None, out)
    }
}

/// Picks' outputs in `arena`, from the value whose index the first 32-bit word of `place` holds when the work runs.
struct InArena<'a> {
    picks: &'a [PickId],
    arena: &'a Buffer,
    place: &'a Buffer,
}

impl MoeCombinePlaced for Backend {
    fn moe_combine_placed<H: Clone + Send + 'static>(
        &self,
        batch: &mut Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        picks: &[PickId],
        landed: &Landed<Self, H>,
        sum: Sum<'_, Self>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_landed(activations, picks, landed)?;
        let placed = InArena {
            picks,
            arena: landed.arena().whole(),
            place: landed.place(),
        };
        // All of it, or nothing: a combine that fails leaves no wait behind.
        batch.atomically(|batch| {
            // Only once the values are there, which says where they are.
            batch.wait(landed.done());
            combine(
                self,
                batch,
                activations,
                (route, sum),
                parts,
                Some(&placed),
                out,
            )?;
            batch.keep(landed.hold().clone());
            Ok(())
        })
    }
}

/// Combines the outputs of `parts`, and of `placed` after them, as `sum` says.
fn combine(
    backend: &Backend,
    batch: &mut Batch,
    activations: &Activations,
    (route, sum): (&Routing, Sum<'_, Backend>),
    parts: &[PickRows<'_, Backend>],
    placed: Option<&InArena<'_>>,
    out: &mut Buffer,
) -> Result<()> {
    route.validate()?;
    sum.check(activations, route.rows.len())?;
    let (dtype, hidden) = (activations.dtype, activations.width);
    let scalar = Scalar::new(dtype)?;
    check_combine(activations, route, parts, out)?;
    let placed = placed.filter(|placed| !placed.picks.is_empty());
    let arena_values = match placed {
        Some(placed) if placed.place.byte_len() >= 4 => {
            placed.arena.byte_len() / dtype.size_bytes()
        }
        Some(_) => return Err(Error::mismatch(ExpertError::Place)),
        None => 0,
    };
    let all = parts.iter().map(|p| p.picks).chain(placed.map(|p| p.picks));
    let found = route.locate(all.flat_map(|picks| picks.iter().copied()))?;

    let sums = Sums::new(route, &found)?;
    let total = sums.picks;
    let filled: Vec<_> = parts.iter().filter(|part| !part.picks.is_empty()).collect();
    // Up to two places, read where they are.
    let direct = match (&filled[..], placed) {
        ([part], None) => Some((view(part.rows), None)),
        ([first, second], None) => Some((
            view(first.rows),
            Some(Rest::At(first.picks.len(), view(second.rows))),
        )),
        (filled @ ([] | [_]), Some(placed)) => {
            let rest = Rest::Placed {
                split: filled.first().map_or(0, |part| part.picks.len()),
                rest: view(placed.arena),
                place: view(placed.place),
                limit: arena_values,
            };
            let first = filled.first().map_or(placed.arena, |part| part.rows);
            Some((view(first), Some(rest)))
        }
        _ => None,
    };
    if let Some((outputs, rest)) = direct {
        return batch.atomically(|batch| {
            // SAFETY: every source is an output of one or the other, and `out` holds the rows.
            unsafe {
                sums.record(
                    backend,
                    batch,
                    (scalar, hidden),
                    [outputs, view(out)],
                    rest,
                    sum,
                )
            }
        });
    }
    let joined = backend.alloc_unset(&activations.rows(total))?;
    batch.atomically(|batch| {
        let outputs = {
            let mut at = 0;
            for part in &filled {
                let grid = part.picks.len() * hidden;
                let to = view(&joined).skip(dtype, at * hidden);
                let buffers = [view(part.rows), to];
                // SAFETY: the part holds that many values, and so does its place in `joined`.
                unsafe { base::convert(backend, batch, [scalar; 2], grid, buffers) }?;
                at += part.picks.len();
            }
            if let Some(placed) = placed {
                let grid = placed.picks.len() * hidden;
                let to = view(&joined).skip(dtype, at * hidden);
                let buffers = [view(placed.arena), view(placed.place), to];
                // SAFETY: its place in `joined` holds that many values, the arena `arena_values`, and the place a word.
                unsafe {
                    base::convert_placed(backend, batch, [scalar; 2], [grid, arena_values], buffers)
                }?;
            }
            view(&joined)
        };
        // SAFETY: every source is an output, and `out` holds the rows.
        unsafe {
            sums.record(
                backend,
                batch,
                (scalar, hidden),
                [outputs, view(out)],
                None,
                sum,
            )
        }
    })
}

/// Experts into scratch, then combine, or nothing.
impl<Q: QuantFormat<Layout: Stored>> MoeBlock<Swiglu, Q> for Backend {
    fn moe_block(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        route: &Routing,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        batch.atomically(|batch| {
            let activations = params.activations();
            experts_then_combine(
                self,
                batch,
                &activations,
                x,
                (route, Sum::of::<Swiglu>(params)),
                experts,
                out,
                |batch, experts, rows| {
                    MoeExperts::<Swiglu, Q>::moe_experts(
                        self, batch, params, records, arithmetic, x, experts, rows,
                    )
                },
            )
        })
    }
}

/// A pick's bytes depend on its own row and expert, and a row's on its own picks.
impl ExactMoe<Swiglu, Dense> for Backend {}

/// Every row goes through the same launches' arithmetic, whatever is beside it.
impl ExactRouter for Backend {}

/// Every row has a group of its own, which reads that row's logits alone.
impl ExactPackedRoutes<Softmax, OfScores> for Backend {}

/// As for [`Dense`].
#[cfg(feature = "quant-mlx")]
impl ExactMoe<Swiglu, Affine> for Backend {}

#[cfg(test)]
mod tests {
    use std::{assert_matches, sync::Arc};

    use rheon_core::{
        Backend as _, Batch as _, CombineOrder, Completion as _, DenseLayout, Error, ExpertKey,
        Layout, PickId, Queue as _, RecordLayout, RouteRow, Slot, TensorView,
    };
    use rheon_layers::{
        ffn::SwigluArithmetic,
        moe::{Normalize, Sum, Swiglu, swiglu_shapes},
    };
    #[cfg(feature = "quant-mlx")]
    use rheon_quant_mlx::{AffineLayout, AffineParams};
    use rheon_weights_safetensors::Safetensors;

    use crate::{buffer, queue::Step};

    #[cfg(feature = "quant-mlx")]
    use super::Affine;
    use super::{
        Backend, Batch, Buffer, DType, Dense, ExpertRows, MoeBlock, MoeCombine as _, MoeExperts,
        MoeRouter as _, PickRows, RecordArithmetic, RouterParams, RouterWeights, Routing, Scalar,
        Size, SwigluParams, TensorDesc, Use, base, view,
    };

    /// Rows of a placed part that run past the arena's end read as zeros, and so do those of a place far past it: the kernel's own
    /// bound, whatever a place says.
    #[test]
    fn a_place_past_the_arenas_end_reads_zeros() {
        let backend = Backend::new().unwrap();
        let activations = rheon_core::Activations {
            dtype: DType::F32,
            width: 2,
        };
        let route = Routing {
            rows: vec![RouteRow {
                ids: vec![0, 1],
                weights: vec![1.0, 1.0],
            }],
            ..Routing::default()
        };
        let picks = [
            PickId {
                row: 0,
                position: 0,
            },
            PickId {
                row: 0,
                position: 1,
            },
        ];
        let floats = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        // One row in the arena: [3, 4].
        let arena = backend
            .upload(
                &TensorView::new(TensorDesc::new(DType::F32, [1, 2]), &floats(&[3.0, 4.0]))
                    .unwrap(),
            )
            .unwrap();
        for (at, want) in [
            (0_u32, [3.0_f32, 4.0]),
            (2, [0.0, 0.0]),
            (u32::MAX, [0.0, 0.0]),
        ] {
            let place = backend
                .upload(
                    &TensorView::new(TensorDesc::new(DType::U32, [1]), &at.to_ne_bytes()).unwrap(),
                )
                .unwrap();
            let placed = super::InArena {
                picks: &picks,
                arena: &arena,
                place: &place,
            };
            let mut out = backend.alloc(&activations.rows(1)).unwrap();
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            super::combine(
                &backend,
                &mut batch,
                &activations,
                (&route, Sum::Weighted),
                &[],
                Some(&placed),
                &mut out,
            )
            .unwrap();
            queue.commit(batch).wait_host().unwrap();
            let got: Vec<f32> = out
                .to_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            // The first pick's row where the place says, the second's after it, which is past the end.
            assert_eq!(got, want, "{at}");
        }
    }

    fn batch(backend: &Backend) -> Batch {
        backend.new_queue().unwrap().batch()
    }

    /// The allocations that each launch reads, then those that it writes.
    fn recorded(batch: &Batch) -> Vec<[Vec<u64>; 2]> {
        let only = |uses: &[(u64, Use)], mode| {
            let uses = uses.iter().filter(|(_, m)| *m == mode);
            uses.map(|(id, _)| *id).collect()
        };
        let launches = batch.launches().into_iter();
        launches
            .map(|(_, uses)| [Use::Read, Use::Write].map(|mode| only(&uses, mode)))
            .collect()
    }

    fn params(dtype: DType) -> SwigluParams {
        SwigluParams {
            dtype,
            hidden: 4,
            intermediate: 2,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        }
    }

    #[test]
    fn routes_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        for dtype in [DType::F32, DType::BF16] {
            let params = RouterParams {
                dtype,
                hidden: 4,
                experts: 5,
                top: 2,
                normalize: Normalize::Several,
                scale: 1.0,
                order: CombineOrder::default(),
            };
            let weights = RouterWeights {
                matrix: buffer(&backend, DType::F32, [5, 4]),
                bias: buffer(&backend, DType::F32, [5, 1]),
            };
            let x = buffer(&backend, dtype, [3, 4]);
            let mut out = backend.alloc(&params.route(3)).unwrap();
            let mut batch = batch(&backend);
            backend
                .route(&mut batch, &params, &weights, &x, &mut out)
                .unwrap();
            let launches = recorded(&batch);
            let [first @ .., scores, pick] = &launches[..] else {
                panic!("{launches:?}")
            };
            let from = match (dtype, first) {
                (DType::BF16, [[read, written]]) => {
                    assert_eq!(*read, [x.0.id()]);
                    written[0]
                }
                (_, rest) => {
                    assert_eq!(rest.len(), 0);
                    x.0.id()
                }
            };
            let read = [weights.matrix.0.id(), from];
            assert!(scores[0].len() == 2 && read.iter().all(|id| scores[0].contains(id)));
            assert_eq!(pick[0], [scores[1][0], weights.bias.0.id()]);
            assert_eq!(pick[1], [out.0.id()]);
        }
    }

    /// Two experts' records in slots, and their picks.
    fn experts<L: Layout>(
        backend: &Backend,
        layout: &RecordLayout<L>,
    ) -> (Vec<Arc<Slot<Backend>>>, Vec<ExpertRows<Backend>>) {
        let size = TensorDesc::new(DType::U8, [layout.size()]);
        (0..2_u16)
            .map(|expert| {
                let mut slot = Slot::new(backend, u32::from(expert), &size).unwrap();
                let key = ExpertKey { layer: 0, expert };
                let fill = Slot::assign(&mut slot, key, backend).unwrap();
                fill.finish(Ok(()));
                let position = usize::from(expert);
                let rows = ExpertRows {
                    lease: Slot::lease(&slot).unwrap(),
                    picks: vec![PickId { row: 1, position }],
                    weights: Vec::new(),
                };
                (slot, rows)
            })
            .unzip()
    }

    fn layout(dtype: DType) -> RecordLayout<DenseLayout> {
        let shapes = swiglu_shapes(&params(dtype));
        RecordLayout::new(shapes.map(|[r, c]| (r, c, DenseLayout::Plain(dtype)))).unwrap()
    }

    /// Dense experts are a launch for gate and up and one for down, which read every expert by address and write their own outputs.
    #[test]
    fn dense_experts_are_a_launch_for_gate_and_up_and_one_for_down() {
        let backend = Backend::new().unwrap();
        if !backend.kernels.read_addresses() {
            return;
        }
        let dtype = DType::BF16;
        let layout = layout(dtype);
        let (_slots, experts) = experts(&backend, &layout);
        let records: Vec<u64> = experts.iter().map(|e| e.lease.buffer().0.id()).collect();
        let x = buffer(&backend, dtype, [3, 4]);
        let mut out = buffer(&backend, dtype, [2, 4]);
        let mut batch = batch(&backend);
        MoeExperts::<Swiglu, Dense>::moe_experts(
            &backend,
            &mut batch,
            &params(dtype),
            &layout,
            &RecordArithmetic::default(),
            &x,
            experts,
            &mut out,
        )
        .unwrap();
        let launches = recorded(&batch);
        let [take, both, act, down] = &launches[..] else {
            panic!("{launches:?}")
        };
        let inputs = take[1][0];
        // The rows, then each record each time a tile reaches it; a small table goes with the launch.
        let [read, written] = both;
        let reached = [inputs, records[0], records[1], records[0], records[1]];
        assert!(read.ends_with(&reached), "{read:?}");
        let (gate, up) = (written[0], written[1]);
        assert_ne!(gate, up);
        assert_eq!(act[0], [gate, up]);
        let reached = [act[1][0], records[0], records[1]];
        assert!(down[0].ends_with(&reached), "{down:?}");
        assert_eq!(down[1], [out.0.id()]);
    }

    /// Without reads by address, each expert's matrix is a launch of its own.
    #[test]
    fn experts_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap().without_addresses();
        let dtype = DType::BF16;
        let layout = layout(dtype);
        let (_slots, experts) = experts(&backend, &layout);
        let records: Vec<u64> = experts.iter().map(|e| e.lease.buffer().0.id()).collect();
        let x = buffer(&backend, dtype, [3, 4]);
        let mut out = buffer(&backend, dtype, [2, 4]);
        let mut batch = batch(&backend);
        MoeExperts::<Swiglu, Dense>::moe_experts(
            &backend,
            &mut batch,
            &params(dtype),
            &layout,
            &RecordArithmetic::default(),
            &x,
            experts,
            &mut out,
        )
        .unwrap();
        // The loads come first.
        assert!(
            batch.steps[..2]
                .iter()
                .all(|step| matches!(step, Step::Wait(_)))
        );
        let launches = recorded(&batch);
        let [take, gate_a, gate_b, up_a, up_b, act, downs @ ..] = &launches[..] else {
            panic!("{launches:?}")
        };
        assert_eq!(take[0][0], x.0.id());
        let inputs = take[1][0];
        let (gate, up) = (gate_a[1][0], up_a[1][0]);
        assert_ne!(gate, up);
        for (at, [read, written]) in [gate_a, gate_b, up_a, up_b].into_iter().enumerate() {
            assert_eq!(*read, [records[at % 2], inputs]);
            assert_eq!(*written, [[gate, up][at / 2]]);
        }
        assert_eq!(act[0], [gate, up]);
        assert_eq!(downs.len(), 2);
        for ([read, written], record) in downs.iter().zip(&records) {
            assert_eq!(*read, [*record, act[1][0]]);
            assert_eq!(*written, [out.0.id()]);
        }
    }

    /// Quantized experts are a launch per matrix, which takes its rows itself and reads the experts by address.
    #[cfg(feature = "quant-mlx")]
    #[test]
    fn quantized_experts_are_a_launch_per_matrix() {
        let backend = Backend::new().unwrap();
        let params = SwigluParams {
            dtype: DType::BF16,
            hidden: 64,
            intermediate: 128,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let quantized = AffineLayout::Quantized {
            params: AffineParams::new(4, 64).unwrap(),
            scales: params.dtype,
        };
        let shapes = swiglu_shapes(&params).map(|[rows, cols]| (rows, cols, quantized));
        let layout = RecordLayout::new(shapes).unwrap();
        let (_slots, experts) = experts(&backend, &layout);
        let records: Vec<u64> = experts.iter().map(|e| e.lease.buffer().0.id()).collect();
        let x = buffer(&backend, params.dtype, [3, 64]);
        let mut out = buffer(&backend, params.dtype, [2, 64]);
        let mut batch = batch(&backend);
        MoeExperts::<Swiglu, Affine>::moe_experts(
            &backend,
            &mut batch,
            &params,
            &layout,
            &RecordArithmetic::default(),
            &x,
            experts,
            &mut out,
        )
        .unwrap();
        let launches = recorded(&batch);
        let [gate, up, act, down] = &launches[..] else {
            panic!("{launches:?}")
        };
        // Each has the three parts of both records.
        let parts: Vec<u64> = records.iter().flat_map(|id| [*id; 3]).collect();
        let product = |from: u64, to: u64| [[vec![from], parts.clone()].concat(), vec![to]];
        assert_eq!(*gate, product(x.0.id(), gate[1][0]));
        assert_eq!(*up, product(x.0.id(), up[1][0]));
        assert_ne!(gate[1], up[1]);
        assert_eq!(act[0], [gate[1][0], up[1][0]]);
        assert_eq!(*down, product(act[1][0], out.0.id()));
    }

    /// Also when it is a product that fails, after the waits and the rows.
    #[test]
    fn experts_that_fail_record_nothing() {
        let backend = Backend::new().unwrap();
        let layout = layout(DType::BF16);
        let (slots, experts) = experts(&backend, &layout);
        let x = buffer(&backend, DType::F32, [3, 4]);
        let mut out = buffer(&backend, DType::F32, [2, 4]);
        let mut batch = batch(&backend);
        let got = MoeExperts::<Swiglu, Dense>::moe_experts(
            &backend,
            &mut batch,
            &params(DType::F32),
            &layout,
            &RecordArithmetic::default(),
            &x,
            experts,
            &mut out,
        );
        assert_matches!(got, Err(Error::Capability(_)));
        assert!(batch.steps.is_empty());
        assert!(!slots.iter().any(Slot::is_busy));
    }

    /// What a batch held before stays, and the leases of what is undone are dropped.
    #[test]
    fn what_fails_later_undoes_the_experts_and_their_leases() {
        let backend = Backend::new().unwrap();
        let dtype = DType::BF16;
        let layout = layout(dtype);
        let x = buffer(&backend, dtype, [3, 4]);
        let mut batch = batch(&backend);
        let call = |batch: &mut Batch, fails: bool| {
            let (slots, experts) = experts(&backend, &layout);
            let mut out = buffer(&backend, dtype, [2, 4]);
            let done = batch.atomically(|batch| {
                MoeExperts::<Swiglu, Dense>::moe_experts(
                    &backend,
                    batch,
                    &params(dtype),
                    &layout,
                    &RecordArithmetic::default(),
                    &x,
                    experts,
                    &mut out,
                )?;
                if fails {
                    return Err(Error::Abandoned);
                }
                Ok(())
            });
            assert_eq!(done.is_err(), fails);
            slots
        };
        let kept = call(&mut batch, false);
        let steps = batch.steps.len();
        let undone = call(&mut batch, true);
        assert_eq!((batch.steps.len(), batch.leases.len()), (steps, 2));
        assert!(kept.iter().all(Slot::is_busy) && !undone.iter().any(Slot::is_busy));
    }

    #[test]
    fn combinations_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        let row = |ids: &[u16]| RouteRow {
            ids: ids.to_vec(),
            weights: vec![0.5; ids.len()],
        };
        let route = Routing {
            rows: vec![row(&[3, 1]), row(&[2])],
            ..Routing::default()
        };
        let picks = [(0, 0), (0, 1), (1, 0)].map(|(row, position)| PickId { row, position });
        let rows = |count| buffer(&backend, DType::F32, [count, 4]);
        let (all, some, rest, mut out) = (rows(3), rows(1), rows(2), rows(2));
        let out_id = out.0.id();
        let mut combine = |parts: &[(&[PickId], &Buffer)]| {
            let parts: Vec<_> = parts
                .iter()
                .map(|&(picks, rows)| PickRows { picks, rows })
                .collect();
            let mut batch = batch(&backend);
            backend
                .moe_combine(
                    &mut batch,
                    &params(DType::F32).activations(),
                    &route,
                    &parts,
                    Sum::Weighted,
                    &mut out,
                )
                .unwrap();
            recorded(&batch)
        };
        // One part is read where it is.
        let launches = combine(&[(&picks, &all)]);
        let [[read, written]] = &launches[..] else {
            panic!("{launches:?}")
        };
        assert_eq!((read[0], &written[..]), (all.0.id(), &[out_id][..]));
        // Two are read where they are too, in one launch.
        let launches = combine(&[(&picks[..1], &some), (&picks[1..], &rest)]);
        let [[read, written]] = &launches[..] else {
            panic!("{launches:?}")
        };
        assert!(
            read.contains(&some.0.id()) && read.contains(&rest.0.id()),
            "{read:?}"
        );
        assert_eq!(&written[..], &[out_id][..]);
        // More are copied next to each other.
        let (one, two) = (rows(1), rows(1));
        let launches = combine(&[
            (&picks[..1], &some),
            (&picks[1..2], &one),
            (&picks[2..], &two),
        ]);
        let [first, second, third, last] = &launches[..] else {
            panic!("{launches:?}")
        };
        assert_eq!(
            [first[0][0], second[0][0], third[0][0]],
            [some.0.id(), one.0.id(), two.0.id()]
        );
        assert_eq!(
            (first[1].clone(), second[1].clone()),
            (third[1].clone(), third[1].clone())
        );
        assert_eq!((last[0][0], &last[1][..]), (first[1][0], &[out_id][..]));
    }

    /// All logits, also those of experts that aren't picked.
    #[test]
    fn logits_equal_mlxs() {
        let file = include_bytes!("../tests/fixtures/mlx_moe.safetensors");
        let file = Safetensors::parse(file.as_slice()).unwrap();
        let backend = Backend::new().unwrap();
        for case in ["small", "one", "many", "raw", "wide"] {
            let get = |part: &str| file.get(&format!("route.{case}.{part}")).unwrap();
            let (matrix, x, want) = (get("matrix"), get("x"), get("logits"));
            let [experts, hidden] = matrix.desc().shape[..] else {
                panic!("not a matrix")
            };
            let rows = x.desc().shape[0];
            let wide: Vec<u8> = x
                .to_f32s()
                .unwrap()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let desc = TensorDesc::new(DType::F32, [rows, hidden]);
            let x = backend
                .upload(&TensorView::new(desc, &wide).unwrap())
                .unwrap();
            let matrix = backend.upload(&matrix).unwrap();
            let out = buffer(&backend, DType::F32, [rows, experts]);
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let size = Size {
                rows,
                inputs: hidden,
                outputs: experts,
                together: experts,
            };
            let views = [view(&matrix), view(&x), view(&out)];
            // SAFETY: the buffers hold the matrix and the rows.
            unsafe { base::by_inputs(&backend, &mut batch, Scalar::F32, views, size) }.unwrap();
            queue.commit(batch).wait_host().unwrap();
            assert_eq!(out.to_bytes(), want.bytes(), "{case}");
        }
    }

    /// A block whose combination fails leaves nothing, and what the batch held before runs.
    #[test]
    fn a_block_that_fails_midway_records_nothing() {
        let backend = Backend::new().unwrap();
        let dtype = DType::BF16;
        let layout = layout(dtype);
        let x = buffer(&backend, dtype, [2, 4]);
        let route = Routing {
            rows: vec![
                RouteRow::default(),
                RouteRow {
                    ids: vec![0, 1],
                    weights: vec![0.5; 2],
                },
            ],
            ..Routing::default()
        };
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let call = |batch: &mut Batch| {
            let (slots, experts) = experts(&backend, &layout);
            let mut out = buffer(&backend, dtype, [2, 4]);
            let done = MoeBlock::<Swiglu, Dense>::moe_block(
                &backend,
                batch,
                &params(dtype),
                &layout,
                &RecordArithmetic::default(),
                &x,
                &route,
                experts,
                &mut out,
            );
            (done, slots)
        };
        let (done, kept) = call(&mut batch);
        done.unwrap();
        let held = (batch.steps.len(), batch.leases.len());
        backend.kernels.break_kernel("combine");
        let (done, undone) = call(&mut batch);
        assert_matches!(done, Err(Error::Operation(_)));
        assert_eq!((batch.steps.len(), batch.leases.len()), held);
        assert!(!undone.iter().any(Slot::is_busy));
        queue.commit(batch).wait_host().unwrap();
        assert!(!kept.iter().any(Slot::is_busy));
    }
}
