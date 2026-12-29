//! CPU derivatives of resident experts and routers.

use std::iter;

use rheon_core::{
    DType, DeviceBuffer as _, QuantFormat, RecordArithmetic, Records, Result, Routing, TensorDesc,
};
use rheon_layers::{
    base::{LinearBack, softmax},
    ffn::{SwigluParams, SwigluWeights, scalar},
    moe::{
        ExpertBackward, ExpertRows, Factors, FixedRouteBack, FusedRouteScores, MoeExpertsBack,
        Normalize, OfScoresParams, PackedRouteScores, PartedParams, RouteDerivatives, RouterParams,
        ScoreFactors, Swiglu, check_experts, check_fixed_route, check_listed_picks, check_logits,
    },
};

use super::{Op as Moe, Served, serve, sigmoid_scores};
use crate::{
    Backend, Batch, Buffer, Command, Uses, base, element::Element, ffn::activation_back, math::dot,
};

/// A CPU command of a routed backward.
pub enum Op {
    Experts(Experts),
    Weight(Weight),
    Sigmoid {
        t: Element,
        hidden: usize,
        matrix: Buffer,
        x: Buffer,
        out: Buffer,
    },
    Softmax {
        t: Element,
        experts: usize,
        logits: Buffer,
        out: Buffer,
    },
    Project {
        hidden: usize,
        experts: usize,
        matrix: Buffer,
        dy: Buffer,
        dx: Buffer,
    },
    Route {
        route: Routing,
        experts: usize,
        read: Derivatives,
        dy: Buffer,
        out: Buffer,
    },
}

/// Reads the score and normalization factors of a recorded route.
pub enum Derivatives {
    Landed(ScoreFactors, Buffer),
    Device {
        scores: Buffer,
        softmax: bool,
        normalize: Normalize,
        epsilon: f32,
        scale: f32,
    },
}

impl Op {
    /// Runs one recorded derivative command.
    pub fn run(self) -> Result<()> {
        match self {
            Self::Experts(experts) => experts.run(),
            Self::Weight(weight) => weight.run(),
            Self::Sigmoid {
                t,
                hidden,
                matrix,
                x,
                out,
            } => {
                let matrix = matrix.f32s();
                let x = t.read(&x);
                let scores = x
                    .chunks_exact(hidden)
                    .flat_map(|x| sigmoid_scores(&matrix, hidden, x))
                    .collect::<Vec<_>>();
                Element::F32.write(&out, &scores)
            }
            Self::Softmax {
                t,
                experts,
                logits,
                out,
            } => {
                let mut scores = t.read(&logits);
                for row in scores.chunks_exact_mut(experts) {
                    softmax(row);
                }
                Element::F32.write(&out, &scores)
            }
            Self::Project {
                hidden,
                experts,
                matrix,
                dy,
                dx,
            } => {
                let matrix = matrix.f32s();
                let dy = dy.f32s();
                let dx_rows = dy
                    .chunks_exact(experts)
                    .flat_map(|dy| base::transposed(matrix.chunks_exact(hidden), hidden, dy))
                    .collect::<Vec<_>>();
                Element::F32.write(&dx, &dx_rows)
            }
            Self::Route {
                route,
                experts,
                read,
                dy,
                out,
            } => apply_route(&route, experts, read, &dy, &out),
        }
    }
}

/// Applies the recorded score and weight operations over all route rows.
fn apply_route(
    route: &Routing,
    experts: usize,
    read: Derivatives,
    dy: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let dy = dy.f32s();
    let mut logits = vec![0.; route.rows.len() * experts];
    let mut first = 0;
    match read {
        Derivatives::Landed(kind, tape) => {
            let tape = tape.f32s();
            let width = experts * kind.width();
            let (scores, weights) = tape.split_at(logits.len() * kind.width());
            let weights = weights.as_chunks::<3>().0;
            let mut factors = Vec::with_capacity(experts);
            for (row, (picks, out)) in route
                .rows
                .iter()
                .zip(logits.chunks_exact_mut(experts))
                .enumerate()
            {
                let scores = &scores[row * width..][..width];
                factors.clear();
                let score: &[Factors] = match kind {
                    ScoreFactors::Identity => {
                        factors.resize(experts, [1.0, 0.0, 0.0]);
                        &factors
                    }
                    ScoreFactors::Diagonal => {
                        factors.extend(scores.iter().map(|&d| [d, 0.0, 0.0]));
                        &factors
                    }
                    ScoreFactors::Softmax => {
                        factors.extend(scores.iter().map(|&p| [p, -p, p]));
                        &factors
                    }
                    ScoreFactors::General => scores.as_chunks::<3>().0,
                };
                let end = first + picks.ids.len();
                pull_row(
                    &picks.ids,
                    &dy[first..end],
                    score,
                    &weights[first..end],
                    out,
                );
                first = end;
            }
        }
        Derivatives::Device {
            scores,
            softmax,
            normalize,
            epsilon,
            scale,
        } => {
            let scores = scores.f32s();
            let mut score_factors = Vec::with_capacity(experts);
            let mut weight_factors = Vec::new();
            for ((picks, scores), out) in route
                .rows
                .iter()
                .zip(scores.chunks_exact(experts))
                .zip(logits.chunks_exact_mut(experts))
            {
                let end = first + picks.ids.len();
                score_factors.clear();
                score_factors.extend(scores.iter().map(|&p| {
                    if softmax {
                        [p, -p, p]
                    } else {
                        [p * (1.0 - p), 0., 0.]
                    }
                }));
                weight_factors.clear();
                if normalize.applies(picks.ids.len()) {
                    let sum = picks
                        .ids
                        .iter()
                        .map(|&id| scores[usize::from(id)])
                        .reduce(|a, b| a + b)
                        .unwrap_or_default()
                        + epsilon;
                    let diag = scale / sum;
                    weight_factors.extend(
                        picks
                            .ids
                            .iter()
                            .map(|&id| [diag, -diag, scores[usize::from(id)] / sum]),
                    );
                } else {
                    weight_factors.resize(picks.ids.len(), [scale, 0., 0.]);
                }
                pull_row(
                    &picks.ids,
                    &dy[first..end],
                    &score_factors,
                    &weight_factors,
                    out,
                );
                first = end;
            }
        }
    }
    Element::F32.write(out, &logits)
}

/// Applies the two transpose Jacobians to one row in pick order.
fn pull_row(ids: &[u16], dy: &[f32], score: &[Factors], weights: &[Factors], out: &mut [f32]) {
    let mut weight_dot = 0.;
    for (&dy, &[_, _, right]) in dy.iter().zip(weights) {
        if right != 0. {
            weight_dot += dy * right;
        }
    }
    let mut score_dot = 0.;
    for ((&id, &dy), &[diagonal, left, _]) in ids.iter().zip(dy).zip(weights) {
        let id = usize::from(id);
        let g = if left == 0. {
            diagonal * dy
        } else {
            diagonal * dy + left * weight_dot
        };
        out[id] += g;
        if score[id][2] != 0. {
            score_dot += g * score[id][2];
        }
    }
    for (g, &[diagonal, left, _]) in out.iter_mut().zip(score) {
        let local = if *g == 0. { 0. } else { diagonal * *g };
        *g = if left == 0. {
            local
        } else {
            local + left * score_dot
        };
    }
}

impl FusedRouteScores for Backend {
    fn fused_scores(
        &self,
        batch: &mut Batch,
        p: &RouterParams,
        matrix: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let dims = check_logits::<Self>([p.dtype, DType::F32], p.hidden, matrix, None, x, out)?;
        TensorDesc::new(DType::F32, [dims[0], p.experts]).check_bytes(out.byte_len())?;
        let mut uses = Uses::default();
        let op = Op::Sigmoid {
            t: Element::new(p.dtype)?,
            hidden: p.hidden,
            matrix: matrix.read_by(&mut uses),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
        };
        batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
        Ok(())
    }
}

impl PackedRouteScores for Backend {
    fn packed_scores(
        &self,
        batch: &mut Batch,
        p: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(p.logits, p.experts, logits.byte_len())?;
        TensorDesc::new(DType::F32, [rows, p.experts]).check_bytes(out.byte_len())?;
        let mut uses = Uses::default();
        let op = Op::Softmax {
            t: Element::new(p.logits)?,
            experts: p.experts,
            logits: logits.read_by(&mut uses),
            out: out.written_by(&mut uses),
        };
        batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
        Ok(())
    }
}

impl FixedRouteBack for Backend {
    fn fixed_route_back(
        &self,
        batch: &mut Batch,
        experts: usize,
        route: &Routing,
        derivatives: RouteDerivatives<'_, Self>,
        dy: &Buffer,
        dlogits: &mut Buffer,
    ) -> Result<()> {
        check_fixed_route(experts, route, &derivatives, dy, dlogits)?;
        let mut uses = Uses::default();
        let softmax = matches!(&derivatives, RouteDerivatives::Softmax(_));
        let read = match derivatives {
            RouteDerivatives::Landed(kind, tape) => {
                Derivatives::Landed(kind, tape.read_by(&mut uses))
            }
            RouteDerivatives::Sigmoid(s) | RouteDerivatives::Softmax(s) => Derivatives::Device {
                scores: s.scores.read_by(&mut uses),
                softmax,
                normalize: s.normalize,
                epsilon: s.epsilon,
                scale: s.scale,
            },
        };
        let op = Op::Route {
            route: route.clone(),
            experts,
            read,
            dy: dy.read_by(&mut uses),
            out: dlogits.written_by(&mut uses),
        };
        batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
        Ok(())
    }

    fn router_product_back(
        &self,
        batch: &mut Batch,
        hidden: usize,
        matrix: &Buffer,
        dy: &Buffer,
        dx: &mut Buffer,
    ) -> Result<()> {
        let experts = TensorDesc::count_rows(DType::F32, hidden, matrix.byte_len())?;
        let rows = TensorDesc::count_rows(DType::F32, experts, dy.byte_len())?;
        TensorDesc::new(DType::F32, [rows, hidden]).check_bytes(dx.byte_len())?;
        let mut uses = Uses::default();
        let op = Op::Project {
            hidden,
            experts,
            matrix: matrix.read_by(&mut uses),
            dy: dy.read_by(&mut uses),
            dx: dx.written_by(&mut uses),
        };
        batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
        Ok(())
    }
}

/// A per-pick weight cotangent.
pub struct Weight {
    t: Element,
    width: usize,
    values: Buffer,
    activation: Option<(Buffer, SwigluParams)>,
    seed: Buffer,
    out: Buffer,
}

impl Weight {
    /// Writes each row's dot in its original order.
    fn run(self) -> Result<()> {
        let left = self.t.read(&self.values);
        let seed = self.seed.f32s();
        let rows = left
            .chunks_exact(self.width)
            .zip(seed.chunks_exact(self.width));
        let result: Vec<_> = if let Some((up, p)) = self.activation {
            let up = self.t.read(&up);
            rows.zip(up.chunks_exact(self.width))
                .map(|((gate, seed), up)| {
                    gate.iter()
                        .zip(up)
                        .zip(seed)
                        .map(|((&g, &u), &dy)| {
                            let before = scalar::before_weight(
                                |v| self.t.round(v),
                                g,
                                u,
                                p.clamp,
                                p.arithmetic.rounding,
                            );
                            dy * before
                        })
                        .sum()
                })
                .collect()
        } else {
            rows.map(|(y, dy)| dot(dy, y)).collect()
        };
        Element::F32.write(&self.out, &result)
    }
}

/// Records a dot at the expert's weighting boundary.
fn weight_back(
    batch: &mut Batch,
    p: &SwigluParams,
    values: &Buffer,
    up: Option<&Buffer>,
    dy: &Buffer,
    dw: &mut Buffer,
) -> Result<()> {
    let t = Element::new(p.dtype)?;
    let width = if up.is_some() {
        p.intermediate
    } else {
        p.hidden
    };
    let rows = t.rows(values, width)?;
    TensorDesc::new(DType::F32, [rows, width]).check_bytes(dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows]).check_bytes(dw.byte_len())?;
    let mut uses = Uses::default();
    let activation = if let Some(up) = up {
        p.inner(rows).check_bytes(up.byte_len())?;
        Some((up.read_by(&mut uses), *p))
    } else {
        None
    };
    let op = Op::Weight(Weight {
        t,
        width,
        activation,
        values: values.read_by(&mut uses),
        seed: dy.read_by(&mut uses),
        out: dw.written_by(&mut uses),
    });
    batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
    Ok(())
}

impl rheon_layers::moe::terms::PickedSwiglu for Backend {
    fn picked_swiglu(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        gate_up: [&Buffer; 2],
        weights: &[f32],
        out: &mut Buffer,
    ) -> Result<()> {
        crate::ffn::activation(batch, p, gate_up, Some(weights), out)
    }

    fn expert_output_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        out: &Buffer,
        dy: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        weight_back(batch, p, out, None, dy, dw)
    }

    fn expert_activation_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        [gate, up]: [&Buffer; 2],
        da: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        weight_back(batch, p, gate, Some(up), da, dw)
    }
}

/// The record assignments of one expert backward command.
pub struct Experts {
    t: Element,
    params: SwigluParams,
    arithmetic: SwigluWeights<rheon_core::WeightArithmetic>,
    served: Vec<Served>,
    x: Buffer,
    dy: Buffer,
    dx: Option<Buffer>,
    dw: Option<Buffer>,
}

impl Experts {
    fn run(self) -> Result<()> {
        let x = self.t.read(&self.x);
        let dy = self.dy.f32s();
        let width = self.params.hidden;
        let mut inputs = Vec::new();
        let mut weights_out = Vec::new();
        for (record, matrices, picks, weights) in self.served {
            let [gate, up, down] = {
                let record = record.lock();
                // Each pick uses every matrix up to twice, so decoding them once is cheaper.
                let [g, u, d] = matrices.each_ref().map(|m| m.load(&record)?.into_owned());
                [g?, u?, d?]
            };
            let a = self.arithmetic;
            let weight_at_activation = self.params.arithmetic.weighs();
            let rounding = self.params.arithmetic.rounding;
            let clamp = self.params.clamp;
            for (pick, w) in picks
                .iter()
                .zip(weights.into_iter().chain(iter::repeat(1.0)))
            {
                let row = pick.row * width;
                let x = &x[row..][..width];
                let dy = &dy[row..][..width];
                let g = gate.product(self.t, a.gate, x);
                let u = up.product(self.t, a.up, x);
                let before = || {
                    g.iter().zip(&u).map(|(&g, &u)| {
                        scalar::before_weight(|v| self.t.round(v), g, u, clamp, rounding)
                    })
                };
                let mut da = if weight_at_activation {
                    let da = down.transposed_sums(a.down, dy);
                    if self.dw.is_some() {
                        weights_out.push(da.iter().zip(before()).map(|(&da, v)| da * v).sum());
                    }
                    da
                } else {
                    if self.dw.is_some() {
                        let act: Vec<_> = before().map(|v| self.t.round(v)).collect();
                        weights_out.push(dot(dy, &down.product(self.t, a.down, &act)));
                    }
                    if self.dx.is_none() {
                        continue;
                    }
                    let weighted: Vec<_> = dy.iter().map(|dy| w * dy).collect();
                    down.transposed_sums(a.down, &weighted)
                };
                if self.dx.is_some() {
                    if weight_at_activation {
                        for da in &mut da {
                            *da *= w;
                        }
                    }
                    let (dg, du): (Vec<_>, Vec<_>) = g
                        .into_iter()
                        .zip(u)
                        .zip(da)
                        .map(|((g, u), da)| {
                            let [g, u] = activation_back(self.t, clamp, rounding, g, u, da);
                            (g, u)
                        })
                        .unzip();
                    let from_gate = gate.transposed_sums(a.gate, &dg);
                    let from_up = up.transposed_sums(a.up, &du);
                    inputs.extend(from_gate.into_iter().zip(from_up).map(|(g, u)| g + u));
                }
            }
        }
        if let Some(dx) = self.dx {
            Element::F32.write(&dx, &inputs)?;
        }
        if let Some(dw) = self.dw {
            Element::F32.write(&dw, &weights_out)?;
        }
        Ok(())
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> MoeExpertsBack<Swiglu, Q> for Backend
where
    Self: LinearBack<Q>,
{
    fn moe_experts_back(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        experts: Vec<ExpertRows<Self>>,
        gradient: ExpertBackward<'_, Self>,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(gradient.x, params.hidden)?;
        let picks = check_experts(records, rows, &experts)?;
        if let Some(listed) = gradient.listed {
            check_listed_picks(rows, listed, &experts)?;
        }
        TensorDesc::new(DType::F32, [rows, params.hidden]).check_bytes(gradient.dy.byte_len())?;
        if let Some(dx) = &gradient.inputs {
            TensorDesc::new(DType::F32, [picks, params.hidden]).check_bytes(dx.byte_len())?;
        }
        if let Some(dw) = &gradient.weights {
            TensorDesc::new(DType::F32, [picks]).check_bytes(dw.byte_len())?;
        }
        let mut uses = Uses::default();
        let served = serve::<Q>(batch, &mut uses, t, params, records, arithmetic, experts)?;
        let op = Op::Experts(Experts {
            t,
            params: *params,
            arithmetic: SwigluWeights::from(arithmetic),
            served,
            x: gradient.x.read_by(&mut uses),
            dy: gradient.dy.read_by(&mut uses),
            dx: gradient.inputs.map(|dx| dx.written_by(&mut uses)),
            dw: gradient.weights.map(|dw| dw.written_by(&mut uses)),
        });
        batch.run(Command::Moe(Box::new(Moe::Back(op))), uses);
        Ok(())
    }
}
