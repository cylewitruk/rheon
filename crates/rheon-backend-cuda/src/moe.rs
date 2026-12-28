//! Mixture-of-experts: the router, an expert's steps on its record in its lease's buffer, SwiGLU experts made of those steps, and
//! the weighted combination of their outputs.

use std::{ops::Range, sync::Arc};

use rheon_core::{
    Activations, DType, Error, ExpertKey, PickId, QuantFormat, RecordArithmetic, Records, Result,
    Routing, TensorDesc, WeightArithmetic,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
};
use rheon_layers::{
    base::{Operation, Usage},
    ffn::SwigluParams,
    moe::{
        ExactMoe, ExactRouter, ExpertRows, ExpertSteps, MoeBlock, MoeCombine, MoeExperts,
        MoeRouter, PickRows, RouteSteps, RouterParams, RouterWeights, Sum, Swiglu, check_combine,
        check_experts, check_logits, check_router, check_take, pick_order, pick_weights,
        served_decodes, swiglu_record,
    },
};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, kernel, read_launch, record, u64_of},
    ffn::swiglu_launch,
    kernels::{Arg, Launch},
    matrix::{Matrix, Stored, Values, read_all},
    queue::{Command, Step, copy},
    tables::table,
};

const ROUTER_SCORES: Family = Family::new("router_scores_f32", "router_scores_bf16");
const ADD_VECTOR: Family = Family::new("add_vector_f32", "add_vector_bf16");
const COMBINE: Family = Family::new("combine_f32", "combine_bf16");

/// The CUDA expert record or its operands are invalid.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// The record lacks a required matrix.
    #[error("matrix {matrix} missing from {key:?}")]
    Matrix {
        /// Requested matrix.
        matrix: usize,
        /// Expert key.
        key: ExpertKey,
    },
    /// Rounded weights require bf16 activations and scales.
    #[error("rounded weights unless scales and activations are bf16")]
    Rounded,
    /// A vector must have one column.
    #[error("a vector of {width} columns")]
    Vector {
        /// Row width.
        width: usize,
    },
    /// Packed expert rows exceed the address space.
    #[error("expert input of {rows} rows and {inputs} columns overflows")]
    Rows {
        /// Number of rows.
        rows: usize,
        /// Input width.
        inputs: usize,
    },
    /// The byte count differs from the packed rows.
    #[error("{actual} bytes for {expected} bytes of expert rows")]
    Bytes {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The vector cannot use escaped storage.
    #[error("an escaped vector")]
    Escaped,
    /// The vector cannot be quantized.
    #[error("a quantized vector")]
    Quantized,
    /// The pick index exceeds a kernel word.
    #[error("too many picks")]
    Picks,
}

/// One expert's matrix, and the rows of its picks: their inputs start at byte `x_at` of the call's, and their outputs at `out_at`.
struct Served {
    matrix: Matrix,
    x_at: usize,
    out_at: usize,
    rows: usize,
}

/// Each expert with picks, its matrix `matrix` in its record, and its rows, for matrices that each turn a row of `x` into one of
/// `out`; with an arithmetic, products, which it must allow, else vectors (one column), which are added. Experts may differ in
/// width: each one's rows start where the rows before it end.
fn served<Q: QuantFormat<Layout: Stored>>(
    t: Element,
    records: &impl Records<Q::Layout>,
    experts: &[ExpertRows<Backend>],
    matrix: usize,
    arithmetic: Option<WeightArithmetic>,
    [x, out]: [&Buffer; 2],
) -> Result<Vec<Served>> {
    check_experts(records, usize::MAX, experts)?;
    let size = t.dtype().size_bytes();
    let (mut x_at, mut out_at) = (0_usize, 0_usize);
    let mut served = Vec::new();
    for expert in experts.iter().filter(|expert| !expert.picks.is_empty()) {
        let record = records.of(expert.lease.key())?;
        let stored = record.matrices().get(matrix);
        let stored = stored.ok_or_else(|| {
            Error::mismatch(ExpertError::Matrix {
                matrix,
                key: expert.lease.key(),
            })
        })?;
        let rounded = arithmetic == Some(WeightArithmetic::Rounded);
        if rounded
            && stored
                .layout
                .rounds()
                .is_some_and(|rounds| !(rounds && t == Element::Bf16))
        {
            return Err(Error::capability(ExpertError::Rounded));
        }
        let [height, width] = [stored.rows, stored.cols];
        if arithmetic.is_none() && width != 1 {
            return Err(Error::mismatch(ExpertError::Vector { width }));
        }
        let view =
            stored
                .layout
                .matrix(&expert.lease.buffer().0, [height, width], &stored.parts)?;
        let rows = expert.picks.len();
        let inputs = if arithmetic.is_none() { height } else { width };
        let too_many = || Error::mismatch(ExpertError::Rows { rows, inputs });
        let ins = rows
            .checked_mul(inputs)
            .and_then(|n| n.checked_mul(size))
            .ok_or_else(too_many)?;
        let outs = rows
            .checked_mul(height)
            .and_then(|n| n.checked_mul(size))
            .ok_or_else(too_many)?;
        served.push(Served {
            matrix: view,
            x_at,
            out_at,
            rows,
        });
        x_at = x_at.checked_add(ins).ok_or_else(too_many)?;
        out_at = out_at.checked_add(outs).ok_or_else(too_many)?;
    }
    for (buffer, bytes) in [(x, x_at), (out, out_at)] {
        if buffer.byte_len() != bytes {
            return Err(Error::mismatch(ExpertError::Bytes {
                actual: buffer.byte_len(),
                expected: bytes,
            }));
        }
    }
    Ok(served)
}

/// Bytes of a row of `width` values of `t`.
const fn row_bytes(t: Element, width: usize) -> usize {
    width * t.dtype().size_bytes()
}

impl<Q: QuantFormat<Layout: Stored>> ExpertSteps<Q> for Backend {
    fn take(
        &self,
        batch: &mut Batch,
        activations: &Activations,
        x: &Buffer,
        picks: &[PickId],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(activations.dtype)?;
        check_take::<Self>(activations, x, picks, out)?;
        let len = row_bytes(t, activations.width);
        let copies = picks.iter().enumerate().map(|(at, pick)| Command::Copy {
            from: Arc::clone(&x.0),
            from_at: pick.row * len,
            to: Arc::clone(&out.0),
            to_at: at * len,
            len,
        });
        batch
            .steps
            .extend(copies.filter(|_| len > 0).map(Step::Run));
        Ok(())
    }

    fn record_product(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let served = served::<Q>(t, records, experts, matrix, Some(arithmetic), [x, out])?;
        // Whether any is decoded first: decided once for each layout the experts served have.
        let usage = Usage::new(Operation::Gathered, dtype, arithmetic);
        let decodes = served_decodes(self, records, experts, |at| (at == matrix).then_some(usage))?;
        batch.atomically(|batch| {
            // Each matrix as its product reads it, those decoded decoded together.
            let all = served.iter().map(|s| (&s.matrix, usage));
            let read = if decodes {
                read_all(self, batch, all)?
            } else {
                None
            };
            for (at, s) in served.iter().enumerate() {
                let matrix = read.as_ref().map_or(&s.matrix, |read| &*read[at]);
                let x = Arg::At(Arc::clone(&x.0), s.x_at);
                let out = Arg::OutAt(Arc::clone(&out.0), s.out_at);
                let args = [x, out];
                let launch = read_launch(
                    self, batch, t, arithmetic, false, matrix, None, args, s.rows,
                )?;
                record(batch, launch);
            }
            Ok(())
        })
    }

    fn record_sum(
        &self,
        batch: &mut Batch,
        dtype: DType,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let served = served::<Q>(t, records, experts, matrix, None, [x, out])?;
        let launches = served
            .iter()
            .map(|s| {
                let (weight, kind) = match s.matrix.values() {
                    Values::Dense { weight, kind } => (weight, kind),
                    Values::Escaped(_) => return Err(Error::capability(ExpertError::Escaped)),
                    #[cfg(feature = "quant-mlx")]
                    Values::Affine(_) => return Err(Error::capability(ExpertError::Quantized)),
                    #[cfg(feature = "quant-fp")]
                    Values::Blocks(_) => return Err(Error::capability(ExpertError::Quantized)),
                };
                let width = s.matrix.rows();
                Launch::over(
                    &self.device,
                    kernel(self, t.kernel(ADD_VECTOR))?,
                    u64_of(s.rows * width),
                    vec![
                        Arg::At(Arc::clone(&x.0), s.x_at),
                        weight.arg(),
                        kind.arg(),
                        Arg::OutAt(Arc::clone(&out.0), s.out_at),
                        Arg::U64(u64_of(s.rows)),
                        Arg::U64(u64_of(width)),
                    ],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for launch in launches {
            record(batch, launch);
        }
        Ok(())
    }
}

impl<Q: QuantFormat<Layout: Stored>> MoeExperts<Swiglu, Q> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &rheon_core::RecordArithmetic,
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
fn experts_forward<Q: QuantFormat<Layout: Stored>>(
    backend: &Backend,
    batch: &mut Batch,
    params: &SwigluParams,
    records: &impl Records<Q::Layout>,
    arithmetic: &RecordArithmetic,
    x: &Buffer,
    experts: &[ExpertRows<Backend>],
    out: Option<&mut Buffer>,
    saved: Option<[&mut Buffer; 2]>,
) -> Result<()> {
    let t = Element::new(params.dtype)?;
    let rows = t.rows(x, params.hidden)?;
    for layout in records.layouts() {
        swiglu_record(params, layout)?;
    }
    let picks = check_experts(records, rows, experts)?;
    if let Some(out) = &out {
        params.rows(picks).check_bytes(out.byte_len())?;
    }
    let activations = params.activations();
    let order = pick_order(experts);
    let mut taken = backend.alloc_unset(&params.rows(picks))?;
    let inner = params.inner(picks);
    let [mut gate_alloc, mut up_alloc];
    let [gate, up] = if let Some([gate, up]) = saved {
        inner.check_bytes(gate.byte_len())?;
        inner.check_bytes(up.byte_len())?;
        [gate, up]
    } else {
        gate_alloc = backend.alloc_unset(&inner)?;
        up_alloc = backend.alloc_unset(&inner)?;
        [&mut gate_alloc, &mut up_alloc]
    };
    let weights = match pick_weights(params, experts) {
        Some(weights) if picks > 0 => Arg::In(table(backend, &weights)?.0),
        _ => Arg::Null,
    };
    let product = |batch: &mut Batch, at: usize, x: &Buffer, out: &mut Buffer| {
        ExpertSteps::<Q>::record_product(
            backend,
            batch,
            params.dtype,
            arithmetic.at(at),
            records,
            experts,
            at,
            x,
            out,
        )
    };
    batch.atomically(|batch| {
        if picks > 0 {
            ExpertSteps::<Q>::take(backend, batch, &activations, x, &order, &mut taken)?;
            product(batch, 0, &taken, gate)?;
            product(batch, 1, &taken, up)?;
            let Some(out) = out else {
                return Ok(());
            };
            let act = backend.alloc_unset(&inner)?;
            let args = [
                Arg::In(Arc::clone(&gate.0)),
                Arg::In(Arc::clone(&up.0)),
                Arg::Out(Arc::clone(&act.0)),
            ];
            let n = picks * params.intermediate;
            record(batch, swiglu_launch(backend, params, args, n, weights)?);
            product(batch, 2, &act, out)?;
        }
        Ok(())
    })
}

impl<Q: QuantFormat<Layout: Stored>> rheon_gpu_backward::moe::ExpertBackProducts<Q> for Backend
where
    Backend: rheon_layers::base::LinearBack<Q, Matrix = crate::matrix::Matrix>,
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
            replay.y,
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
                .matrix(&lease.buffer().0, [record.rows, record.cols], &record.parts)?;
        crate::backward::linear_rows(self, batch, types, &matrix, rows, dy, dx)
    }
}

impl<Q: QuantFormat<Layout: Stored>> rheon_layers::moe::terms::LeasedMatrices<Q> for Backend
where
    Self: rheon_layers::base::LinearBack<Q, Matrix = Matrix>,
{
    fn leased_matrix(
        &self,
        matrix: &rheon_core::RecordMatrix<Q::Layout>,
        lease: &rheon_core::Lease<Self>,
    ) -> Result<Matrix> {
        matrix
            .layout
            .matrix(&lease.buffer().0, [matrix.rows, matrix.cols], &matrix.parts)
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
        let weights = rheon_layers::base::load::f32s(self, weights)?;
        let args = [
            Arg::In(Arc::clone(&gate.0)),
            Arg::In(Arc::clone(&up.0)),
            Arg::Out(Arc::clone(&out.0)),
        ];
        let weights = Arg::In(weights.0);
        record(batch, swiglu_launch(self, p, args, inner.numel(), weights)?);
        Ok(())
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

impl<Q: QuantFormat<Layout: Stored>> rheon_layers::moe::MoeExpertsBack<Swiglu, Q> for Backend
where
    Backend: rheon_layers::base::LinearBack<Q, Matrix = crate::matrix::Matrix>,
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
        route.validate()?;
        sum.check(activations, route.rows.len())?;
        let t = Element::new(activations.dtype)?;
        check_combine(activations, route, parts, out)?;
        let sources = route.locate(parts.iter().flat_map(|p| p.picks.iter().copied()))?;
        let (mut starts, mut from, mut weights) = (vec![0_u32], Vec::new(), Vec::new());
        for (row, (picked, sources)) in route.rows.iter().zip(&sources).enumerate() {
            for position in route.combine_order(row) {
                from.push(
                    u32::try_from(sources[position])
                        .map_err(|_| Error::mismatch(ExpertError::Picks))?,
                );
                weights.push(picked.weights[position]);
            }
            starts
                .push(u32::try_from(from.len()).map_err(|_| Error::mismatch(ExpertError::Picks))?);
        }
        let (starts, from_rows) = (table(self, &starts)?, table(self, &from)?);
        // Weights for a weighted sum, else a shared expert's rows, if any.
        let (weights, shared) = match sum {
            Sum::Weighted => (Arg::In(table(self, &weights)?.0), Arg::Null),
            Sum::Added { shared } => (
                Arg::Null,
                shared.map_or(Arg::Null, |shared| Arg::In(Arc::clone(&shared.0))),
            ),
        };
        // Every output in one buffer: the only part's, or the parts' one after another.
        // Recorded once the launch is ready, so a failure leaves the batch as it was.
        let mut joins = Vec::new();
        let outputs = if let [part] = parts {
            Arc::clone(&part.rows.0)
        } else {
            let all: usize = parts.iter().map(|p| p.rows.byte_len()).sum();
            let joined = self.alloc_unset(&TensorDesc::new(DType::U8, [all]))?;
            let mut at = 0;
            for part in parts {
                let len = part.rows.byte_len();
                copy(&mut joins, part.rows, 0, &joined, at, len);
                at += len;
            }
            joined.0
        };
        let rows = route.rows.len();
        let launch = Launch::over(
            &self.device,
            kernel(self, t.kernel(COMBINE))?,
            u64_of(rows * activations.width),
            vec![
                Arg::In(outputs),
                Arg::In(starts.0),
                Arg::In(from_rows.0),
                weights,
                shared,
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(rows)),
                Arg::U64(u64_of(activations.width)),
            ],
        )?;
        batch.steps.extend(joins);
        record(batch, launch);
        Ok(())
    }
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
        let sigmoids = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, params.experts]))?;
        let scored = fused_scores(self, params, &weights.matrix, x, &sigmoids)?;
        let picked = Launch::over(
            &self.device,
            kernel(self, "router_picks")?,
            u64_of(rows),
            vec![
                Arg::In(sigmoids.0),
                Arg::In(Arc::clone(&weights.bias.0)),
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(rows)),
                Arg::U64(u64_of(params.experts)),
                Arg::U64(u64_of(params.top)),
                Arg::U32(u32::from(params.normalizes())),
                Arg::F32(params.scale),
            ],
        )?;
        record(batch, scored);
        record(batch, picked);
        Ok(())
    }

    fn read_route(&self, params: &RouterParams, route: &Buffer) -> Result<Routing> {
        params.decode(&route.to_bytes()?)
    }
}

/// Records the same unbiased scores in either pass.
fn fused_scores(
    backend: &Backend,
    p: &RouterParams,
    matrix: &Buffer,
    x: &Buffer,
    scores: &Buffer,
) -> Result<Launch> {
    let [rows, _] =
        check_logits::<Backend>([p.dtype, DType::F32], p.hidden, matrix, None, x, scores)?;
    TensorDesc::new(DType::F32, [rows, p.experts]).check_bytes(scores.byte_len())?;
    let t = Element::new(p.dtype)?;
    Launch::over(
        &backend.device,
        kernel(backend, t.kernel(ROUTER_SCORES))?,
        u64_of(rows * p.experts),
        vec![
            Arg::input(x),
            Arg::input(matrix),
            Arg::output(scores),
            Arg::U64(u64_of(rows)),
            Arg::U64(u64_of(p.hidden)),
            Arg::U64(u64_of(p.experts)),
        ],
    )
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
        record(batch, fused_scores(self, p, matrix, x, scores)?);
        Ok(())
    }
}

impl RouteSteps for Backend {
    fn logits(
        &self,
        batch: &mut Batch,
        [from, to]: [DType; 2],
        hidden: usize,
        matrix: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let types = [from, to];
        let (from, to) = (Element::new(from)?, Element::new(to)?);
        let [rows, experts] = check_logits::<Self>(types, hidden, matrix, bias, x, out)?;
        let name = match (from, to) {
            (Element::F32, Element::F32) => "logits_f32_f32",
            (Element::F32, Element::Bf16) => "logits_f32_bf16",
            (Element::Bf16, Element::F32) => "logits_bf16_f32",
            (Element::Bf16, Element::Bf16) => "logits_bf16_bf16",
        };
        let launch = Launch::over(
            &self.device,
            kernel(self, name)?,
            u64_of(rows * experts),
            vec![
                Arg::In(Arc::clone(&x.0)),
                Arg::In(Arc::clone(&matrix.0)),
                bias.map_or(Arg::Null, |bias| Arg::In(Arc::clone(&bias.0))),
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(rows)),
                Arg::U64(u64_of(hidden)),
                Arg::U64(u64_of(experts)),
            ],
        )?;
        record(batch, launch);
        Ok(())
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        buffer.to_bytes()
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl<Q: QuantFormat<Layout: Stored>> MoeBlock<Swiglu, Q> for Backend {}

/// Every output is computed by one thread, in a fixed order.
impl<Q: QuantFormat<Layout: Stored>> ExactMoe<Swiglu, Q> for Backend {}

impl ExactRouter for Backend {}
