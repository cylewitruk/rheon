//! Backward families: gradients in `f32`, every sum in order.

use std::iter;

use rheon_core::{
    Backend as _, DType, Dense, Error, Result, TensorDesc, WeightArithmetic,
    backend::DeviceBuffer as _,
};
use rheon_layers::base::{
    AdamParams, AdamStep, AddGradient, Binary, Contribution, ElementwiseBack, ExactLinearBack,
    LinearBack, LinearGrad, NormParams, RmsNormBack, RmsNormOnceBack, Running, TokenStats,
    TokenStatsBack, Unary,
};

#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::Affine;

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    base::{Matrix, same_size},
    element::{Element, decode},
    math::{dot, inverse_rms, sigmoid},
};

/// A backward pass or optimizer step has incompatible inputs.
#[derive(Debug, thiserror::Error)]
pub enum GradientError {
    /// The target is outside the score row.
    #[error("target {target} of {width} scores")]
    Target {
        /// Requested class index.
        target: u32,
        /// Row width.
        width: usize,
    },
    /// A gradient matrix has an empty axis.
    #[error("the gradient of a [{outputs}, {inputs}] matrix")]
    Matrix {
        /// Output count.
        outputs: usize,
        /// Input count.
        inputs: usize,
    },
    /// The input cannot be partitioned among weight rows.
    #[error("{groups} rows of weights for rows of {bytes} bytes")]
    Groups {
        /// Number of weight groups.
        groups: usize,
        /// Byte count.
        bytes: usize,
    },
    /// Every input and output must hold the same number of f32 elements.
    #[error("an Adam step needs equal f32 buffers, got {bytes:?} bytes")]
    Adam {
        /// Byte count.
        bytes: [usize; 7],
    },
}

/// A gradient a command writes or adds to.
pub struct Out {
    buffer: Buffer,
    add: bool,
}

impl Out {
    /// `contribution`, for a command that writes it (or adds to it): recorded in `uses`.
    pub fn new(contribution: &mut Contribution<'_, Backend>, uses: &mut Uses) -> Self {
        Self {
            buffer: contribution.out.written_by(uses),
            add: contribution.add,
        }
    }

    /// Writes `values`, or adds each to what is there, once, in `f32`.
    pub fn put(&self, mut values: Vec<f32>) -> Result<()> {
        if self.add {
            let before = Element::F32.read(&self.buffer);
            for (v, before) in values.iter_mut().zip(before) {
                *v += before;
            }
        }
        Element::F32.write(&self.buffer, &values)
    }
}

/// A matrix's gradient in progress, one running sum over rows: `f32`, `[outputs, inputs]`.
#[derive(Debug)]
pub struct Fold {
    sum: Buffer,
    outputs: usize,
    inputs: usize,
}

pub enum Op {
    Adam {
        params: AdamParams,
        inputs: [Buffer; 4],
        next: [Buffer; 3],
    },
    LinearBack {
        arithmetic: WeightArithmetic,
        matrix: Matrix,
        dy: Buffer,
        dx: Out,
    },
    LinearGrad {
        t: Element,
        outputs: usize,
        inputs: usize,
        x: Buffer,
        dy: Buffer,
        sum: Buffer,
    },
    RmsNorm {
        t: Element,
        params: NormParams,
        /// One row or several, which rows of `x` take in turn; none weighs each value by one.
        weight: Option<Buffer>,
        x: Buffer,
        dy: Buffer,
        dx: Out,
    },
    Unary {
        t: Element,
        op: Unary,
        x: Buffer,
        dy: Buffer,
        dx: Out,
    },
    Binary {
        t: Element,
        op: Binary,
        a: Buffer,
        b: Buffer,
        dy: Buffer,
        gradients: [Option<Out>; 2],
    },
    ScaleRows {
        t: Element,
        width: usize,
        scales: Buffer,
        x: Buffer,
        dy: Buffer,
        gradients: [Option<Out>; 2],
    },
    /// A gradient's values, given as a contribution.
    Contribute { part: Buffer, out: Out },
    TokenStats {
        t: Element,
        width: usize,
        scores: Buffer,
        targets: Buffer,
        stats: Buffer,
    },
    TokenStatsBack {
        t: Element,
        width: usize,
        scores: Buffer,
        targets: Buffer,
        dstats: Buffer,
        dscores: Out,
    },
}

impl Op {
    #[expect(clippy::too_many_lines, reason = "one arm per command")]
    pub fn run(self) -> Result<()> {
        let read = |buffer: &Buffer| Element::F32.read(buffer);
        match self {
            Self::Adam {
                params,
                inputs,
                next,
            } => adam(&params, &inputs, &next),
            Self::LinearBack {
                arithmetic,
                matrix,
                dy,
                dx,
            } => {
                let matrix = matrix.materialized()?;
                dx.put(
                    read(&dy)
                        .chunks_exact(matrix.rows())
                        .flat_map(|dy| matrix.transposed_sums(arithmetic, dy))
                        .collect(),
                )
            }
            Self::LinearGrad {
                t,
                outputs,
                inputs,
                x,
                dy,
                sum,
            } => {
                let (x, dy) = (t.read(&x), read(&dy));
                // In place: the fold is as large as its matrix.
                sum.0.change(|bytes| {
                    let rows = x.chunks_exact(inputs).zip(dy.chunks_exact(outputs));
                    for (x, dy) in rows {
                        for (row, &dy) in bytes.chunks_exact_mut(inputs * 4).zip(dy) {
                            for (w, x) in row.as_chunks_mut::<4>().0.iter_mut().zip(x) {
                                *w = (f32::from_le_bytes(*w) + dy * x).to_le_bytes();
                            }
                        }
                    }
                });
                Ok(())
            }
            Self::RmsNorm {
                t,
                params,
                weight,
                x,
                dy,
                dx,
            } => {
                let ones = vec![1.0; params.width];
                let weight = weight.map_or(ones, |weight| weight.f32s());
                let groups = weight.chunks_exact(params.width).cycle();
                let (x, dy) = (t.read(&x), read(&dy));
                let rows = x
                    .chunks_exact(params.width)
                    .zip(dy.chunks_exact(params.width));
                dx.put(
                    rows.zip(groups)
                        .flat_map(|((x, dy), w)| rms_norm_back(x, w, dy, params.eps))
                        .collect(),
                )
            }
            Self::Unary { t, op, x, dy, dx } => dx.put(
                t.read(&x)
                    .iter()
                    .zip(read(&dy))
                    .map(|(&v, dy)| slope(t, op, v).map_or(0.0, |slope| dy * slope))
                    .collect(),
            ),
            Self::Binary {
                t,
                op,
                a,
                b,
                dy,
                gradients: [da, db],
            } => {
                let (a, b, dy) = (t.read(&a), t.read(&b), read(&dy));
                let times = |other: &[f32]| match op {
                    Binary::Add => dy.clone(),
                    Binary::Multiply => dy.iter().zip(other).map(|(dy, o)| dy * o).collect(),
                };
                if let Some(da) = da {
                    da.put(times(&b))?;
                }
                if let Some(db) = db {
                    db.put(times(&a))?;
                }
                Ok(())
            }
            Self::ScaleRows {
                t,
                width,
                scales,
                x,
                dy,
                gradients: [dx, dscales],
            } => {
                let (scales, x, dy) = (t.read(&scales), t.read(&x), read(&dy));
                let rows = || {
                    scales
                        .iter()
                        .zip(x.chunks_exact(width).zip(dy.chunks_exact(width)))
                };
                if let Some(dx) = dx {
                    dx.put(
                        rows()
                            .flat_map(|(s, (_, dy))| dy.iter().map(move |dy| dy * s))
                            .collect(),
                    )?;
                }
                if let Some(dscales) = dscales {
                    dscales.put(rows().map(|(_, (x, dy))| dot(dy, x)).collect())?;
                }
                Ok(())
            }
            Self::Contribute { part, out } => out.put(read(&part)),
            Self::TokenStats {
                t,
                width,
                scores,
                targets,
                stats,
            } => {
                let scores = t.read(&scores);
                let mut values = Vec::new();
                for (row, target) in scores.chunks_exact(width).zip(targeted(&targets, width)?) {
                    let (top, total) = normalization(row);
                    let log_total = total.ln();
                    let log_p = f64::from(row[target]) - f64::from(top) - log_total;
                    // An infinite largest score is the sum's log itself, as the reference's `logsumexp` has it, unless a score is `NaN`.
                    let log_sum = if top.is_infinite() && !row.iter().any(|s| s.is_nan()) {
                        f64::from(top)
                    } else {
                        f64::from(top) + log_total
                    };
                    #[expect(clippy::cast_possible_truncation, reason = "rounded once")]
                    values.extend([log_p as f32, log_sum as f32]);
                }
                Element::F32.write(&stats, &values)
            }
            Self::TokenStatsBack {
                t,
                width,
                scores,
                targets,
                dstats,
                dscores,
            } => {
                let (scores, dstats) = (t.read(&scores), read(&dstats));
                let rows = scores.chunks_exact(width).zip(targeted(&targets, width)?);
                let mut values = Vec::with_capacity(scores.len());
                for ((row, target), dstats) in rows.zip(dstats.as_chunks::<2>().0) {
                    let ((top, total), [dlog_p, dlog_sum]) =
                        (normalization(row), dstats.map(f64::from));
                    let infinite = top.is_infinite() && !row.iter().any(|s| s.is_nan());
                    for (j, &score) in row.iter().enumerate() {
                        let p = f64::from((score - top).exp()) / total;
                        // Each statistic's part on its own; one seeded with zero adds nothing.
                        let mut gradient = 0.0;
                        if dlog_p != 0.0 {
                            gradient += dlog_p * (f64::from(u8::from(j == target)) - p);
                        }
                        if dlog_sum != 0.0 {
                            // Against an infinite largest score, `log Σ`'s is `exp(score - log Σ)` with the forward's `log Σ`, as the
                            // reference's `logsumexp` has it.
                            let p = if infinite {
                                f64::from(score - top).exp()
                            } else {
                                p
                            };
                            gradient += dlog_sum * p;
                        }
                        #[expect(clippy::cast_possible_truncation, reason = "rounded once")]
                        values.push(gradient as f32);
                    }
                }
                dscores.put(values)
            }
        }
    }
}

/// A row of scores' largest, and its softmax's sum of `exp(score - largest)`, in `f64`.
fn normalization(row: &[f32]) -> (f32, f64) {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (top, row.iter().map(|&s| f64::from((s - top).exp())).sum())
}

/// Each row's target among `width` scores, from `u32`s. Fails for one out of range.
fn targeted(targets: &Buffer, width: usize) -> Result<Vec<usize>> {
    let words = decode(&targets.lock(), u32::from_le_bytes);
    let index = |t: u32| usize::try_from(t).ok().filter(|&t| t < width);
    let rows = words.into_iter().map(|t| {
        index(t).ok_or_else(|| Error::mismatch(GradientError::Target { target: t, width }))
    });
    rows.collect()
}

/// Checks a statistics call's `scores` of type `t`, its targets and an `f32` buffer of `[rows, width]` per row. Returns the rows.
fn check_stats(
    t: Element,
    width: usize,
    [scores, targets]: [&Buffer; 2],
    per_row: &[(&Buffer, usize)],
) -> Result<usize> {
    let rows = t.rows(scores, width)?;
    TensorDesc::new(DType::U32, [rows]).check_bytes(targets.byte_len())?;
    for &(buffer, width) in per_row {
        TensorDesc::new(DType::F32, [rows, width]).check_bytes(buffer.byte_len())?;
    }
    Ok(rows)
}

impl TokenStats for Backend {
    fn token_stats(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        [scores, targets]: [&Buffer; 2],
        stats: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        check_stats(t, width, [scores, targets], &[(stats, 2)])?;
        batch.run(
            Command::Back(Op::TokenStats {
                t,
                width,
                scores: scores.read_by(&mut uses),
                targets: targets.read_by(&mut uses),
                stats: stats.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl TokenStatsBack for Backend {
    fn token_stats_back(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        [scores, targets]: [&Buffer; 2],
        dstats: &Buffer,
        mut dscores: Contribution<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        check_stats(
            t,
            width,
            [scores, targets],
            &[(dstats, 2), (dscores.out, width)],
        )?;
        batch.run(
            Command::Back(Op::TokenStatsBack {
                t,
                width,
                scores: scores.read_by(&mut uses),
                targets: targets.read_by(&mut uses),
                dstats: dstats.read_by(&mut uses),
                dscores: Out::new(&mut dscores, &mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// The gradient of a row `x` of an RMS norm weighed by `w`, from its output gradient `dy`.
fn rms_norm_back(x: &[f32], w: &[f32], dy: &[f32], eps: f32) -> Vec<f32> {
    let inverse = inverse_rms(x, eps);
    let weighed: Vec<f32> = dy.iter().zip(w).map(|(dy, w)| dy * w).collect();
    #[expect(clippy::cast_precision_loss, reason = "row widths are far below 2^24")]
    let mean = dot(&weighed, x) / x.len() as f32;
    let cubed = inverse * inverse * inverse;
    weighed
        .iter()
        .zip(x)
        .map(|(g, x)| inverse * g - x * cubed * mean)
        .collect()
}

/// `op`'s derivative at `v`, or `None` where it is flat. Limits are rounded to `t`, as the forward's are.
pub fn slope(t: Element, op: Unary, v: f32) -> Option<f32> {
    match op {
        Unary::Copy | Unary::Offset(_) => Some(1.0),
        Unary::Scale(by) => Some(by),
        Unary::Square => Some(2.0 * v),
        Unary::Tanh => Some(1.0 - v.tanh() * v.tanh()),
        Unary::Sigmoid => {
            let s = sigmoid(v);
            Some(s * (1.0 - s))
        }
        Unary::Silu => Some(silu_slope(v)),
        // As the reference's: none at zero or below, and `NaN` passes.
        Unary::Relu => {
            if v <= 0.0 {
                None
            } else {
                Some(1.0)
            }
        }
        Unary::Clamp { low, high } => {
            let above = low.is_none_or(|low| v > t.round(low));
            let below = high.is_none_or(|high| v < t.round(high));
            // With no limit it is the value itself, `NaN` too.
            let bounded = low.is_some() || high.is_some();
            (above && below && !(bounded && v.is_nan())).then_some(1.0)
        }
    }
}

/// SiLU's derivative at `v`.
pub fn silu_slope(v: f32) -> f32 {
    let s = sigmoid(v);
    s * (1.0 + v * (1.0 - s))
}

/// `f32` rows of `width` in `buffer`.
fn gradient_rows(buffer: &Buffer, width: usize) -> Result<usize> {
    Element::F32.rows(buffer, width)
}

macro_rules! linear_back {
    ($(#[$cfg:meta])* $format:ty) => {
        $(#[$cfg])*
        impl LinearBack<$format> for Backend {
            fn linear_back(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                dy: &Buffer,
                mut dx: Contribution<'_, Self>,
            ) -> Result<()> {
                let mut uses = Uses::default();
                matrix.check_arithmetic(Element::new(dtype)?, arithmetic)?;
                let rows = gradient_rows(dy, matrix.rows())?;
                TensorDesc::new(DType::F32, [rows, matrix.cols()]).check_bytes(dx.out.byte_len())?;
                batch.run(Command::Back(Op::LinearBack {
                    arithmetic,
                    matrix: matrix.read_by(&mut uses),
                    dy: dy.read_by(&mut uses),
                    dx: Out::new(&mut dx, &mut uses),
                }), uses);
                Ok(())
            }
        }

        /// Every row is computed on its own, in a fixed order.
        $(#[$cfg])*
        impl ExactLinearBack<$format> for Backend {}
    };
}

linear_back!(Dense);
linear_back!(
    #[cfg(feature = "quant-mlx")]
    Affine
);

impl LinearGrad<Running> for Backend {
    type Fold = Fold;

    fn fold(&self, outputs: usize, inputs: usize) -> Result<Fold> {
        if outputs == 0 || inputs == 0 {
            return Err(Error::mismatch(GradientError::Matrix { outputs, inputs }));
        }
        let sum = self.alloc(&TensorDesc::new(DType::F32, [outputs, inputs]))?;
        Ok(Fold {
            sum,
            outputs,
            inputs,
        })
    }

    fn sizes(&self, fold: &Fold) -> [usize; 2] {
        [fold.outputs, fold.inputs]
    }

    fn linear_grad(
        &self,
        batch: &mut Batch,
        dtype: DType,
        x: &Buffer,
        dy: &Buffer,
        fold: &mut Fold,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let rows = t.rows(x, fold.inputs)?;
        TensorDesc::new(DType::F32, [rows, fold.outputs]).check_bytes(dy.byte_len())?;
        batch.run(
            Command::Back(Op::LinearGrad {
                t,
                outputs: fold.outputs,
                inputs: fold.inputs,
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                sum: fold.sum.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn finish(&self, _: &mut Batch, fold: Fold) -> Result<Buffer> {
        Ok(fold.sum)
    }
}

impl AddGradient for Backend {
    fn add_gradient(&self, batch: &mut Batch, part: &Buffer, sum: &mut Buffer) -> Result<()> {
        contribute(batch, part, &mut Contribution::added(sum))
    }
}

/// Encodes `part`, an `f32` gradient, as a contribution of the same size.
pub fn contribute(
    batch: &mut Batch,
    part: &Buffer,
    out: &mut Contribution<'_, Backend>,
) -> Result<()> {
    let mut uses = Uses::default();
    same_size(Element::F32, &[part, out.out])?;
    batch.run(
        Command::Back(Op::Contribute {
            part: part.read_by(&mut uses),
            out: Out::new(out, &mut uses),
        }),
        uses,
    );
    Ok(())
}

/// Checks the rows of a norm's backward.
fn norm_rows(params: &NormParams, x: &Buffer, dy: &Buffer, dx: &Buffer) -> Result<Element> {
    let t = Element::new(params.dtype)?;
    let rows = t.rows(x, params.width)?;
    let gradients = TensorDesc::new(DType::F32, [rows, params.width]);
    gradients.check_bytes(dy.byte_len())?;
    gradients.check_bytes(dx.byte_len())?;
    Ok(t)
}

impl RmsNormBack for Backend {
    fn rms_norm_back(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        x: &Buffer,
        dy: &Buffer,
        mut dx: Contribution<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = norm_rows(params, x, dy, dx.out)?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        batch.run(
            Command::Back(Op::RmsNorm {
                t,
                params: *params,
                weight: Some(weight.read_by(&mut uses)),
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                dx: Out::new(&mut dx, &mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl RmsNormOnceBack for Backend {
    fn rms_norm_once_back(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: Option<&Buffer>,
        x: &Buffer,
        dy: &Buffer,
        mut dx: Contribution<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = norm_rows(params, x, dy, dx.out)?;
        if let Some(weight) = weight {
            let groups = Element::F32.rows(weight, params.width)?;
            if !t.rows(x, params.width)?.is_multiple_of(groups) {
                return Err(Error::mismatch(GradientError::Groups {
                    groups,
                    bytes: x.byte_len(),
                }));
            }
        }
        batch.run(
            Command::Back(Op::RmsNorm {
                t,
                params: *params,
                weight: weight.map(|b| b.read_by(&mut uses)),
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                dx: Out::new(&mut dx, &mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Checks that `x` holds values of type `t`, and `dy` and every gradient a value, `f32`, for each.
fn same_count(t: Element, x: &Buffer, dy: &Buffer, gradients: &[&Buffer]) -> Result<()> {
    let count = t.rows(x, 1)?;
    let desc = TensorDesc::new(DType::F32, [count]);
    for gradient in iter::once(&dy).chain(gradients) {
        desc.check_bytes(gradient.byte_len())?;
    }
    Ok(())
}

impl ElementwiseBack for Backend {
    fn unary_back(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Unary,
        x: &Buffer,
        dy: &Buffer,
        mut dx: Contribution<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        same_count(t, x, dy, &[dx.out])?;
        batch.run(
            Command::Back(Op::Unary {
                t,
                op,
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                dx: Out::new(&mut dx, &mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn binary_back(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Binary,
        [a, b]: [&Buffer; 2],
        dy: &Buffer,
        gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        same_size(t, &[a, b])?;
        let outs: Vec<&Buffer> = gradients.iter().flatten().map(|g| &*g.out).collect();
        same_count(t, a, dy, &outs)?;
        batch.run(
            Command::Back(Op::Binary {
                t,
                op,
                a: a.read_by(&mut uses),
                b: b.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                gradients: gradients.map(|mut g| g.as_mut().map(|c| Out::new(c, &mut uses))),
            }),
            uses,
        );
        Ok(())
    }

    fn scale_rows_back(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        [scales, x]: [&Buffer; 2],
        dy: &Buffer,
        gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let rows = t.rows(x, width)?;
        TensorDesc::new(dtype, [rows]).check_bytes(scales.byte_len())?;
        let [dx, dscales] = &gradients;
        same_count(t, x, dy, &dx.iter().map(|g| &*g.out).collect::<Vec<_>>())?;
        if let Some(dscales) = dscales {
            TensorDesc::new(DType::F32, [rows]).check_bytes(dscales.out.byte_len())?;
        }
        batch.run(
            Command::Back(Op::ScaleRows {
                t,
                width,
                scales: scales.read_by(&mut uses),
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                gradients: gradients.map(|mut g| g.as_mut().map(|c| Out::new(c, &mut uses))),
            }),
            uses,
        );
        Ok(())
    }
}

impl AdamStep for Backend {
    fn adam_step(
        &self,
        batch: &mut Batch,
        params: &AdamParams,
        inputs: [&Buffer; 4],
        next: [&mut Buffer; 3],
    ) -> Result<()> {
        let mut uses = Uses::default();
        let [param, grad, m, v] = inputs.map(Buffer::byte_len);
        let [next_m, next_v, next_param] = next.each_ref().map(|output| output.byte_len());
        let sizes = [param, grad, m, v, next_m, next_v, next_param];

        if !param.is_multiple_of(4) || sizes.into_iter().any(|other| other != param) {
            return Err(Error::mismatch(GradientError::Adam { bytes: sizes }));
        }
        batch.run(
            Command::Back(Op::Adam {
                params: *params,
                inputs: inputs.map(|b| b.read_by(&mut uses)),
                next: next.map(|b| b.written_by(&mut uses)),
            }),
            uses,
        );
        Ok(())
    }
}

/// Adam's step of each element, as `torch.optim.Adam`'s single-tensor path computes it on the CPU.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the step's scalars are made in f64 and rounded to f32 once, as the reference does"
)]
fn adam(params: &AdamParams, inputs: &[Buffer; 4], next: &[Buffer; 3]) -> Result<()> {
    let [param, grad, m, v] = inputs.each_ref().map(|b| Element::F32.read(b));
    let step = f64::from(params.step);
    let [beta1, beta2] = params.betas;
    let weight = (1.0 - beta1) as f32;
    let (decay, keep) = (beta2 as f32, (1.0 - beta2) as f32);
    let size = (params.rate / (1.0 - beta1.powf(step))) as f32;
    let root = (1.0 - beta2.powf(step)).sqrt() as f32;
    let eps = params.eps as f32;
    let len = param.len();
    let (mut next_m, mut next_v, mut next_p) = (
        Vec::with_capacity(len),
        Vec::with_capacity(len),
        Vec::with_capacity(len),
    );
    for (((&p, &g), &m), &v) in param.iter().zip(&grad).zip(&m).zip(&v) {
        // `lerp`'s two forms, as the reference picks them by the weight.
        let m = if weight < 0.5 {
            m + weight * (g - m)
        } else {
            g - (g - m) * (1.0 - weight)
        };
        let v = v * decay + keep * g * g;
        let denom = v.sqrt() / root + eps;
        next_m.push(m);
        next_v.push(v);
        // As the reference's `addcdiv`: the value scaled, then divided.
        next_p.push(p + -size * m / denom);
    }
    let [m_out, v_out, p_out] = next;
    Element::F32.write(m_out, &next_m)?;
    Element::F32.write(v_out, &next_v)?;
    Element::F32.write(p_out, &next_p)
}
