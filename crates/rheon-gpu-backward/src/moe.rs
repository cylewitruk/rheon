//! Checked resident expert and router gradient calls.

use std::ops::Range;

use rheon_core::{DType, DeviceBuffer as _, Error, Result, Routing, TensorDesc};
use rheon_layers::{
    base::load,
    ffn::{SwigluParams, SwigluRounding},
    moe::{Normalize, RouteDerivatives, ScoreFactors, check_fixed_route, route_back_table},
};

use crate::{Call, Dispatch, kind};

/// Applies the two fixed-pick Jacobians on the device.
pub fn fixed_route_back<B: Dispatch>(
    backend: &B,
    batch: &mut B::Batch,
    experts: usize,
    route: &Routing,
    derivatives: RouteDerivatives<'_, B>,
    dy: &B::Buffer,
    dlogits: &mut B::Buffer,
) -> Result<()> {
    check_fixed_route(experts, route, &derivatives, dy, dlogits)?;
    let mode = match &derivatives {
        RouteDerivatives::Landed(ScoreFactors::General, _) => 0,
        RouteDerivatives::Landed(ScoreFactors::Identity, _) => 3,
        RouteDerivatives::Landed(ScoreFactors::Diagonal, _) => 4,
        RouteDerivatives::Landed(ScoreFactors::Softmax, _) => 5,
        RouteDerivatives::Sigmoid(_) => 1,
        RouteDerivatives::Softmax(_) => 2,
    };
    let (scores, norm, epsilon, scale) = match derivatives {
        RouteDerivatives::Landed(_, tape) => (tape, Normalize::Never, 0., 0.),
        RouteDerivatives::Sigmoid(s) | RouteDerivatives::Softmax(s) => {
            (s.scores, s.normalize, s.epsilon, s.scale)
        }
    };
    let norm = match norm {
        Normalize::Never => 0,
        Normalize::Several => 1,
        Normalize::Always => 2,
    };
    let table = load::u32s(backend, &route_back_table(route)?)?;
    let rows = route.rows.len();
    backend.dispatch(
        batch,
        Call {
            name: "grad_route",
            count: rows,
            inputs: &[scores, &table, dy],
            outputs: &[dlogits],
            sizes: &[rows, experts, mode, norm],
            scalars: &[epsilon, scale],
        },
    )
}

/// The transpose of the router's f32 matrix.
pub fn router_product_back<B: Dispatch>(
    backend: &B,
    batch: &mut B::Batch,
    hidden: usize,
    matrix: &B::Buffer,
    dy: &B::Buffer,
    dx: &mut B::Buffer,
) -> Result<()> {
    let experts = TensorDesc::count_rows(DType::F32, hidden, matrix.byte_len())?;
    let rows = TensorDesc::count_rows(DType::F32, experts, dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows, hidden]).check_bytes(dx.byte_len())?;
    backend.dispatch(
        batch,
        Call {
            name: "grad_dense",
            count: rows * hidden,
            inputs: &[matrix, dy],
            outputs: &[dx],
            sizes: &[0, experts, hidden, 0],
            scalars: &[],
        },
    )
}

/// Dots each pick's unweighted output with its f32 cotangent in row order.
pub fn output_weight_back<B: Dispatch>(
    backend: &B,
    batch: &mut B::Batch,
    p: &SwigluParams,
    y: &B::Buffer,
    dy: &B::Buffer,
    dw: &mut B::Buffer,
) -> Result<()> {
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, y.byte_len())?;
    TensorDesc::new(DType::F32, [rows, p.hidden]).check_bytes(dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows]).check_bytes(dw.byte_len())?;
    backend.dispatch(
        batch,
        Call {
            name: "grad_dot",
            count: rows,
            inputs: &[y, dy],
            outputs: &[dw],
            sizes: &[kind(p.dtype)?, 0, p.hidden],
            scalars: &[],
        },
    )
}

/// Dots each f32 activation cotangent with its gate's unrounded weighted input.
pub fn activation_weight_back<B: Dispatch>(
    backend: &B,
    batch: &mut B::Batch,
    p: &SwigluParams,
    [gate, up]: [&B::Buffer; 2],
    da: &B::Buffer,
    dw: &mut B::Buffer,
) -> Result<()> {
    let width = p.intermediate;
    let rows = TensorDesc::count_rows(p.dtype, width, gate.byte_len())?;
    p.inner(rows).check_bytes(up.byte_len())?;
    TensorDesc::new(DType::F32, [rows, width]).check_bytes(da.byte_len())?;
    TensorDesc::new(DType::F32, [rows]).check_bytes(dw.byte_len())?;
    let twice = usize::from(p.arithmetic.rounding == SwigluRounding::Twice);
    backend.dispatch(
        batch,
        Call {
            name: "grad_activation_weight",
            count: rows,
            inputs: &[gate, up, da],
            outputs: &[dw],
            sizes: &[width, kind(p.dtype)?, twice, usize::from(p.clamp.is_some())],
            scalars: &[p.clamp.unwrap_or_default()],
        },
    )
}

use rheon_core::{
    Backend, Batch as _, Lease, QuantFormat, RecordArithmetic, RecordMatrix, Records,
    WeightArithmetic,
};
use rheon_layers::{
    base::{Contribution, CopyRows, Elementwise},
    ffn::SwigluBack,
    moe::{
        ExpertBackward, ExpertRows, check_experts, check_listed_picks, pick_order, swiglu_record,
    },
};

/// Forward expert operands and the values used by their backward.
pub struct ExpertReplay<'a, B: Backend> {
    /// Whether the forward ran from the device route.
    pub listed: Option<&'a Routing>,
    /// Original token rows.
    pub x: &'a B::Buffer,
    /// Gate and up projections, rounded as the backend used them.
    pub gate_up: [&'a mut B::Buffer; 2],
    /// The unweighted output, when the combine applies the weight.
    pub y: Option<&'a mut B::Buffer>,
}

/// Native reads and projections for a backend's resident records.
pub trait ExpertBackProducts<Q: QuantFormat>:
    Dispatch + CopyRows + Elementwise + SwigluBack
{
    /// Makes the needed values by the forward's own projection path.
    fn replay_experts(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        experts: &[ExpertRows<Self>],
        replay: ExpertReplay<'_, Self>,
    ) -> Result<()>;

    /// Applies the transpose of one leased projection, with f32 inputs and outputs.
    fn transpose_record(
        &self,
        batch: &mut Self::Batch,
        types: (DType, WeightArithmetic),
        leased: (&RecordMatrix<Q::Layout>, &Lease<Self>),
        rows: Range<usize>,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;
}

/// Checks that both f32 gradient buffers contain the rows a transposed matrix reads and writes.
pub fn check_transpose_rows(
    widths: [usize; 2],
    bytes: [usize; 2],
    rows: &Range<usize>,
) -> Result<()> {
    for (width, bytes) in widths.into_iter().zip(bytes) {
        let held = TensorDesc::count_rows(DType::F32, width, bytes)?;
        if rows.start > rows.end || rows.end > held {
            return Err(Error::mismatch(crate::Invalid::Row {
                row: rows.end,
                held,
            }));
        }
    }
    Ok(())
}

/// Copies whole f32 or short elements by row, using one device command.
pub fn copy_indexed<B: Dispatch + CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    width: usize,
    source: &B::Buffer,
    indices: &[usize],
    out: &mut B::Buffer,
) -> Result<()> {
    if width == 0 || !width.is_multiple_of(2) {
        let from: Vec<_> = indices
            .iter()
            .map(|&start| rheon_core::CacheRows {
                buffer: source,
                start,
                rows: 1,
            })
            .collect();
        return backend.copy_rows(batch, width, &from, out);
    }
    let desc = TensorDesc::new(DType::U8, [indices.len(), width]);
    desc.check_bytes(out.byte_len())?;
    let held = TensorDesc::count_rows(DType::U8, width, source.byte_len())?;
    let indices: Vec<_> = indices
        .iter()
        .map(|&row| {
            u32::try_from(row)
                .ok()
                .filter(|_| row < held)
                .ok_or_else(|| Error::mismatch(crate::Invalid::Row { row, held }))
        })
        .collect::<Result<_>>()?;
    if indices.is_empty() {
        return Ok(());
    }
    let select = load::u32s(backend, &indices)?;
    let whole_words = width.is_multiple_of(4);
    let unit = if whole_words { 4 } else { 2 };
    backend.dispatch(
        batch,
        Call {
            name: "grad_gather",
            count: out.byte_len() / unit,
            inputs: &[source, &select],
            outputs: &[out],
            sizes: &[width / unit, usize::from(whole_words)],
            scalars: &[],
        },
    )
}

/// Shared expert backward ordering and weighting for the device backends.
#[expect(
    clippy::too_many_lines,
    reason = "the two weighting points share one ordered batch"
)]
pub fn experts_back<B: ExpertBackProducts<Q>, Q: QuantFormat>(
    backend: &B,
    batch: &mut B::Batch,
    p: &SwigluParams,
    records: &impl Records<Q::Layout>,
    arithmetic: &RecordArithmetic,
    experts: Vec<ExpertRows<B>>,
    gradient: ExpertBackward<'_, B>,
) -> Result<()> {
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, gradient.x.byte_len())?;
    let picks = check_experts(records, rows, &experts)?;
    if let Some(listed) = gradient.listed {
        check_listed_picks(rows, listed, &experts)?;
    }
    TensorDesc::new(DType::F32, [rows, p.hidden]).check_bytes(gradient.dy.byte_len())?;
    if let Some(dx) = &gradient.inputs {
        TensorDesc::new(DType::F32, [picks, p.hidden]).check_bytes(dx.byte_len())?;
    }
    if let Some(dw) = &gradient.weights {
        TensorDesc::new(DType::F32, [picks]).check_bytes(dw.byte_len())?;
    }
    if picks == 0 || (gradient.inputs.is_none() && gradient.weights.is_none()) {
        return Ok(());
    }
    let at_activation = p.arithmetic.weighs();
    let weights: Vec<_> = experts
        .iter()
        .flat_map(|expert| {
            expert
                .weights
                .iter()
                .copied()
                .chain(std::iter::repeat(1.))
                .take(expert.picks.len())
        })
        .collect();
    let weights = load::f32s(backend, &weights)?;
    let pick_desc = TensorDesc::new(DType::F32, [picks, p.hidden]);
    let mut dy = backend.alloc_unset(&pick_desc)?;
    let mut gate = backend.alloc_unset(&p.inner(picks))?;
    let mut up = backend.alloc_unset(&p.inner(picks))?;
    let mut y = (!at_activation && gradient.weights.is_some())
        .then(|| backend.alloc_unset(&p.rows(picks)))
        .transpose()?;
    let from: Vec<_> = pick_order(&experts)
        .into_iter()
        .map(|pick| pick.row)
        .collect();
    let project =
        |batch: &mut B::Batch, at, dy: &B::Buffer, dx: Contribution<'_, B>| -> Result<()> {
            let mut start = 0;
            for expert in experts.iter().filter(|expert| !expert.picks.is_empty()) {
                let end = start + expert.picks.len();
                let record = swiglu_record(p, records.of(expert.lease.key())?)?;
                backend.transpose_record(
                    batch,
                    (p.dtype, arithmetic.at(at)),
                    (&record[at], &expert.lease),
                    start..end,
                    dy,
                    Contribution {
                        out: dx.out,
                        add: dx.add,
                    },
                )?;
                start = end;
            }
            Ok(())
        };

    batch.atomically(|batch| {
        for expert in &experts {
            batch.wait(expert.lease.loaded());
        }
        backend.copy_indexed(
            batch,
            p.hidden * size_of::<f32>(),
            gradient.dy,
            &from,
            &mut dy,
        )?;
        backend.replay_experts(
            batch,
            p,
            records,
            arithmetic,
            &experts,
            ExpertReplay {
                listed: gradient.listed,
                x: gradient.x,
                gate_up: [&mut gate, &mut up],
                y: y.as_mut(),
            },
        )?;

        let scalar = DType::F32;
        let inner_desc = TensorDesc::new(scalar, [picks, p.intermediate]);
        let mut da = (at_activation || gradient.inputs.is_some())
            .then(|| backend.alloc_unset(&inner_desc))
            .transpose()?;
        if let (true, Some(da)) = (at_activation, da.as_mut()) {
            project(batch, 2, &dy, Contribution::written(da))?;
            if let Some(dw) = gradient.weights {
                activation_weight_back(backend, batch, p, [&gate, &up], da, dw)?;
            }
        } else {
            if let (Some(y), Some(dw)) = (y.as_ref(), gradient.weights) {
                output_weight_back(backend, batch, p, y, &dy, dw)?;
            }
            if let Some(da) = da.as_mut() {
                let mut weighted = backend.alloc_unset(&pick_desc)?;
                backend.scale_rows(batch, scalar, p.hidden, &weights, &dy, &mut weighted)?;
                project(batch, 2, &weighted, Contribution::written(da))?;
            }
        }
        if let (Some(dx), Some(da)) = (gradient.inputs, da.as_ref()) {
            let mut dg = backend.alloc_unset(&inner_desc)?;
            let mut du = backend.alloc_unset(&inner_desc)?;
            let weighted = if at_activation {
                let mut weighted = backend.alloc_unset(&inner_desc)?;
                backend.scale_rows(batch, scalar, p.intermediate, &weights, da, &mut weighted)?;
                Some(weighted)
            } else {
                None
            };
            backend.swiglu_back(
                batch,
                p,
                [&gate, &up],
                weighted.as_ref().unwrap_or(da),
                [
                    Contribution::written(&mut dg),
                    Contribution::written(&mut du),
                ],
            )?;
            project(batch, 0, &dg, Contribution::written(dx))?;
            project(batch, 1, &du, Contribution::added(dx))?;
        }
        Ok(())
    })?;
    for expert in experts {
        batch.retain(expert.lease);
    }
    Ok(())
}

/// Replays the packed picks, then copies their rows back into expert-pick order.
pub fn replay_listed<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    p: &SwigluParams,
    experts: &[ExpertRows<B>],
    replay: ExpertReplay<'_, B>,
    run: impl FnOnce(
        &mut B::Batch,
        &rheon_layers::moe::RouterParams,
        &B::Buffer,
        [&B::Buffer; 2],
        Option<&B::Buffer>,
    ) -> Result<()>,
) -> Result<()> {
    use rheon_core::{CombineOrder, Error, TensorView};
    use rheon_layers::moe::RouterParams;

    let route = replay
        .listed
        .ok_or_else(|| Error::contract(rheon_layers::moe::RouteError::Tape))?;
    let count = |expert: &ExpertRows<B>| usize::from(expert.lease.key().expert) + 1;
    let router = RouterParams {
        dtype: p.dtype,
        hidden: p.hidden,
        experts: experts.iter().map(count).max().unwrap_or_default(),
        top: route.rows.first().map_or(0, |r| r.ids.len()),
        normalize: Normalize::Never,
        scale: 1.,
        order: CombineOrder::Pick,
    };
    let packed = router.encode(&route.rows)?;
    let packed = backend.upload(&TensorView::new(router.route(route.rows.len()), &packed)?)?;
    let order = pick_order(experts);
    let gate = backend.alloc_unset(&p.inner(order.len()))?;
    let up = backend.alloc_unset(&p.inner(order.len()))?;
    let y = replay
        .y
        .as_ref()
        .map(|_| backend.alloc_unset(&p.rows(order.len())))
        .transpose()?;
    run(batch, &router, &packed, [&gate, &up], y.as_ref())?;
    let from: Vec<_> = order
        .iter()
        .map(|pick| pick.row * router.top + pick.position)
        .collect();
    let copy = |batch: &mut B::Batch, width, source: &B::Buffer, out: &mut B::Buffer| {
        backend.copy_indexed(batch, width, source, &from, out)
    };
    let [out_gate, out_up] = replay.gate_up;
    let scalar = p.dtype.size_bytes();
    copy(batch, p.intermediate * scalar, &gate, out_gate)?;
    copy(batch, p.intermediate * scalar, &up, out_up)?;
    if let (Some(y), Some(out)) = (&y, replay.y) {
        copy(batch, p.hidden * scalar, y, out)?;
    }
    Ok(())
}
