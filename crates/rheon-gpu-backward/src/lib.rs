//! Operand checks and kernels shared by device backends. Only the backend binds allocations and records launches.

use rheon_core::{Backend, Batch as _, DType, DeviceBuffer as _, Error, Result, TensorDesc};
use rheon_layers::{
    attn::{RotateParams, Span, Unrotate},
    base::{
        AdamParams, AddGradient, Binary, Contribution, LowRankOuts, LowRankStacked, NormParams,
        Unary,
    },
    ffn::{SwigluParams, SwigluRounding},
};

pub mod attention;
mod bindings;
pub mod moe;

/// Source shared by the Metal template compiler and the CUDA translation unit.
pub const SOURCE: &str = include_str!("backward.h");

/// A checked call. Buffer bindings precede integer dimensions and scalar coefficients.
pub struct Call<'a, B: Backend> {
    name: &'static str,
    count: usize,
    inputs: &'a [&'a B::Buffer],
    outputs: &'a [&'a B::Buffer],
    sizes: &'a [usize],
    scalars: &'a [f32],
}

impl<'a, B: Backend> Call<'a, B> {
    /// Entry point and number of independent threads.
    pub const fn grid(&self) -> (&'static str, usize) {
        (self.name, self.count)
    }

    /// Read-only buffers followed by buffers the operation writes.
    pub fn buffers(&self) -> impl Iterator<Item = (&'a B::Buffer, bool)> {
        self.inputs
            .iter()
            .map(|&b| (b, false))
            .chain(self.outputs.iter().map(|&b| (b, true)))
    }

    /// Integer dimensions and flags, then floating-point coefficients.
    pub const fn constants(&self) -> (&[usize], &[f32]) {
        (self.sizes, self.scalars)
    }
}

/// Recording on the backend's own queue.
pub trait Dispatch: Backend + Sized {
    /// Size of a saved attention normalization scalar.
    const NORM_BYTES: usize;

    /// Retain the call's buffers through completion and bind each with its declared access.
    fn dispatch(&self, batch: &mut Self::Batch, call: Call<'_, Self>) -> Result<()>;

    /// Record each row's forward inverse RMS when the forward uses a different reduction.
    fn norm_inverses(
        &self,
        _: &mut Self::Batch,
        _: &NormParams,
        _: &Self::Buffer,
    ) -> Result<Option<Self::Buffer>> {
        Ok(None)
    }

    /// Check and copy the target ids in the batch before a kernel consumes them.
    fn targets(
        &self,
        batch: &mut Self::Batch,
        ids: &Self::Buffer,
        width: usize,
    ) -> Result<Self::Buffer>;
}

/// Incorrect training operands.
#[derive(Debug, thiserror::Error)]
pub enum Invalid {
    /// The score-step table cannot address another per-head value.
    #[error("too many per-head score steps")]
    Steps,
    /// The attention workspace cannot be addressed.
    #[error("attention workspace size overflow")]
    Workspace,
    /// Unsupported activation type.
    #[error("gradient of activations of type {0:?}")]
    Type(DType),
    /// A matrix has no cells.
    #[error("gradient of an empty matrix")]
    Empty,
    /// A requested row or its exclusive span end cannot be addressed.
    #[error("row index or boundary {row} is out of range for {held} rows")]
    Row {
        /// Requested row or boundary.
        row: usize,
        /// Number of available rows.
        held: usize,
    },
    /// The number of weights must divide the number of rows.
    #[error("{0} rows do not form groups of {1}")]
    Groups(usize, usize),
    /// Every down projection needs a destination.
    #[error("{0} low-rank factors and {1} outputs")]
    Factors(usize, usize),
}

/// The kernel ABI names f32 with zero and bf16 with one.
fn kind(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(0),
        DType::BF16 => Ok(1),
        _ => Err(Error::capability(Invalid::Type(dtype))),
    }
}

/// Check the gradient buffers of a tensor of the given shape.
fn gradients<B: Backend>(shape: [usize; 2], buffers: &[&B::Buffer]) -> Result<()> {
    let desc = TensorDesc::new(DType::F32, shape);
    for buffer in buffers {
        desc.check_bytes(buffer.byte_len())?;
    }
    Ok(())
}

/// Running row-ordered matrix gradient.
pub struct Fold<B: Backend> {
    shape: [usize; 2],
    sum: B::Buffer,
}

impl<B: Dispatch> Fold<B> {
    /// Start an empty sum.
    pub fn new(b: &B, outputs: usize, inputs: usize) -> Result<Self> {
        let shape = [outputs, inputs];
        if shape.contains(&0) {
            return Err(Error::mismatch(Invalid::Empty));
        }
        Ok(Self {
            shape,
            sum: b.alloc(&TensorDesc::new(DType::F32, shape))?,
        })
    }

    /// Output and input widths.
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Continue one sum per matrix element across this call's rows.
    pub fn extend(
        &mut self,
        b: &B,
        batch: &mut B::Batch,
        dtype: DType,
        x: &B::Buffer,
        dy: &B::Buffer,
    ) -> Result<()> {
        let [outputs, inputs] = self.shape;
        let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
        gradients::<B>([rows, outputs], &[dy])?;
        b.dispatch(
            batch,
            Call {
                name: "grad_fold",
                count: self.sum.byte_len() / 4,
                inputs: &[x, dy],
                outputs: &[&self.sum],
                sizes: &[rows, inputs, outputs, kind(dtype)?],
                scalars: &[],
            },
        )
    }

    /// Take the accumulated gradient.
    pub fn finish(self) -> B::Buffer {
        self.sum
    }
}

/// Write or add a complete gradient.
pub fn contribute<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    part: &B::Buffer,
    Contribution { out, add }: Contribution<'_, B>,
) -> Result<()> {
    let count = TensorDesc::count_rows(DType::F32, 1, part.byte_len())?;
    gradients::<B>([1, count], &[out])?;
    b.dispatch(
        batch,
        Call {
            name: "grad_add",
            count,
            inputs: &[part],
            outputs: &[out],
            sizes: &[add.into()],
            scalars: &[],
        },
    )
}

/// Clear a gradient that has no incoming contribution.
pub fn clear<B: Dispatch>(b: &B, batch: &mut B::Batch, out: &mut B::Buffer) -> Result<()> {
    b.dispatch(
        batch,
        Call {
            name: "grad_zero",
            count: TensorDesc::count_rows(DType::F32, 1, out.byte_len())?,
            inputs: &[],
            outputs: &[out],
            sizes: &[],
            scalars: &[],
        },
    )
}

/// Adam uses the same host-rounded coefficients as the CPU.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the step coefficients round once to f32"
)]
pub fn adam<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    p: &AdamParams,
    inputs: [&B::Buffer; 4],
    next: [&mut B::Buffer; 3],
) -> Result<()> {
    let count = TensorDesc::count_rows(DType::F32, 1, inputs[0].byte_len())?;
    gradients::<B>([1, count], &inputs)?;
    let outputs = next.map(|x| &*x);
    gradients::<B>([1, count], &outputs)?;

    let [first, second] = p.betas;
    let step = f64::from(p.step);
    let size = p.rate / (1.0 - first.powf(step));
    let root = (1.0 - second.powf(step)).sqrt();
    let coefficients = [1.0 - first, second, 1.0 - second, size, root, p.eps].map(|v| v as f32);
    b.dispatch(
        batch,
        Call {
            name: "grad_adam",
            count,
            inputs: &inputs,
            outputs: &outputs,
            sizes: &[],
            scalars: &coefficients,
        },
    )
}

/// The two forward rounding forms pass gradients through rounding alike.
pub fn norm<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    p: &NormParams,
    weight: Option<&B::Buffer>,
    x: &B::Buffer,
    dy: &B::Buffer,
    Contribution { out, add }: Contribution<'_, B>,
) -> Result<()> {
    let rows = TensorDesc::count_rows(p.dtype, p.width, x.byte_len())?;
    gradients::<B>([rows, p.width], &[dy, out])?;
    let groups = if let Some(w) = weight {
        let n = TensorDesc::count_rows(DType::F32, p.width, w.byte_len())?;
        if !rows.is_multiple_of(n) {
            return Err(Error::mismatch(Invalid::Groups(rows, n)));
        }
        n
    } else {
        0
    };
    let kind = kind(p.dtype)?;
    let weight = weight.unwrap_or(dy);
    let sizes = [p.width, groups, kind, add.into()];
    batch.atomically(|batch| {
        if let Some(inverses) = b.norm_inverses(batch, p, x)? {
            TensorDesc::new(DType::F32, [rows]).check_bytes(inverses.byte_len())?;
            b.dispatch(
                batch,
                Call {
                    name: "grad_norm_with_inverse",
                    count: rows,
                    inputs: &[x, weight, dy, &inverses],
                    outputs: &[out],
                    sizes: &sizes,
                    scalars: &[],
                },
            )
        } else {
            b.dispatch(
                batch,
                Call {
                    name: "grad_norm",
                    count: rows,
                    inputs: &[x, weight, dy],
                    outputs: &[out],
                    sizes: &sizes,
                    scalars: &[p.eps],
                },
            )
        }
    })
}

/// The operation and its scalar operands. The clamp's two low bits mark its present bounds.
fn unary_args(op: Unary) -> (u32, [f32; 2]) {
    let id = match op {
        Unary::Copy => 0,
        Unary::Silu => 1,
        Unary::Sigmoid => 2,
        Unary::Relu => 3,
        Unary::Square => 4,
        Unary::Tanh => 5,
        Unary::Scale(by) => return (6, [by, 0.0]),
        Unary::Offset(by) => return (7, [by, 0.0]),
        Unary::Clamp { low, high } => {
            return (
                8 + u32::from(low.is_some()) + 2 * u32::from(high.is_some()),
                [low.unwrap_or_default(), high.unwrap_or_default()],
            );
        }
    };
    (id, [0.0; 2])
}

/// Apply an elementwise derivative, including a clamp's rounded boundaries.
pub fn unary<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    op: Unary,
    x: &B::Buffer,
    dy: &B::Buffer,
    Contribution { out, add }: Contribution<'_, B>,
) -> Result<()> {
    let count = TensorDesc::count_rows(dtype, 1, x.byte_len())?;
    gradients::<B>([1, count], &[dy, out])?;
    let (op, args) = unary_args(op);
    b.dispatch(
        batch,
        Call {
            name: "grad_unary",
            count,
            inputs: &[x, dy],
            outputs: &[out],
            sizes: &[kind(dtype)?, add.into(), op as usize],
            scalars: &args,
        },
    )
}

/// The two sides of an elementwise operation are independently optional.
pub fn binary<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    op: Binary,
    [a, c]: [&B::Buffer; 2],
    dy: &B::Buffer,
    outs: [Option<Contribution<'_, B>>; 2],
) -> Result<()> {
    let count = TensorDesc::count_rows(dtype, 1, a.byte_len())?;
    TensorDesc::new(dtype, [count]).check_bytes(c.byte_len())?;
    gradients::<B>([1, count], &[dy])?;
    let t = kind(dtype)?;
    batch.atomically(|batch| {
        for (other, out) in [c, a].into_iter().zip(outs) {
            let Some(dx) = out else { continue };
            gradients::<B>([1, count], &[dx.out])?;
            match op {
                Binary::Add => contribute(b, batch, dy, dx)?,
                Binary::Multiply => b.dispatch(
                    batch,
                    Call {
                        name: "grad_scale",
                        count,
                        inputs: &[other, dy],
                        outputs: &[dx.out],
                        sizes: &[t, dx.add.into(), 1],
                        scalars: &[],
                    },
                )?,
            }
        }
        Ok(())
    })
}

/// Write the row and scale contributions in the order requested by the layer.
pub fn scale<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    width: usize,
    [s, x]: [&B::Buffer; 2],
    dy: &B::Buffer,
    [dx, ds]: [Option<Contribution<'_, B>>; 2],
) -> Result<()> {
    let t = kind(dtype)?;
    let rows = TensorDesc::count_rows(dtype, width, x.byte_len())?;
    TensorDesc::new(dtype, [rows]).check_bytes(s.byte_len())?;
    gradients::<B>([rows, width], &[dy])?;
    batch.atomically(|batch| {
        for (out, input, name, count) in [
            (dx, s, "grad_scale", rows * width),
            (ds, x, "grad_dot", rows),
        ] {
            if let Some(out) = out {
                gradients::<B>([1, count], &[out.out])?;
                b.dispatch(
                    batch,
                    Call {
                        name,
                        count,
                        inputs: &[input, dy],
                        outputs: &[out.out],
                        sizes: &[t, out.add.into(), width],
                        scalars: &[],
                    },
                )?;
            }
        }
        Ok(())
    })
}

/// Both halves of a gated activation share the gate, limit and output gradient.
pub fn swiglu<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    p: &SwigluParams,
    [g, u]: [&B::Buffer; 2],
    dy: &B::Buffer,
    [dg, du]: [Contribution<'_, B>; 2],
) -> Result<()> {
    let rows = TensorDesc::count_rows(p.dtype, p.intermediate, g.byte_len())?;
    p.inner(rows).check_bytes(u.byte_len())?;
    gradients::<B>([rows, p.intermediate], &[dy, dg.out, du.out])?;
    let twice = p.arithmetic.rounding == SwigluRounding::Twice;
    b.dispatch(
        batch,
        Call {
            name: "grad_swiglu",
            count: rows * p.intermediate,
            inputs: &[g, u, dy],
            outputs: &[dg.out, du.out],
            sizes: &[
                kind(p.dtype)?,
                dg.add.into(),
                du.add.into(),
                twice.into(),
                p.clamp.is_some().into(),
            ],
            scalars: &[p.clamp.unwrap_or_default()],
        },
    )
}

/// Rotate gradients by the opposite angles in f32, adding the complete contribution once.
pub fn rotate<B: Dispatch + Unrotate + AddGradient>(
    b: &B,
    batch: &mut B::Batch,
    p: &RotateParams,
    freq: &B::Buffer,
    spans: &[Span],
    dy: &B::Buffer,
    Contribution { out, add }: Contribution<'_, B>,
) -> Result<()> {
    let p = RotateParams {
        dtype: DType::F32,
        ..*p
    };
    batch.atomically(|batch| {
        if add {
            let mut part = b.alloc_unset(&TensorDesc::new(DType::U8, [out.byte_len()]))?;
            b.unrotate(batch, &p, freq, spans, dy, &mut part)?;
            b.add_gradient(batch, &part, out)
        } else {
            b.unrotate(batch, &p, freq, spans, dy, out)
        }
    })
}

/// Run a projection whose factors are f32 and whose input uses the forward type.
fn project<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    [x, w]: [&B::Buffer; 2],
    inputs: usize,
    scale: f32,
    out: &mut B::Buffer,
) -> Result<()> {
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    let outputs = TensorDesc::count_rows(DType::F32, inputs, w.byte_len())?;
    gradients::<B>([rows, outputs], &[out])?;
    b.dispatch(
        batch,
        Call {
            name: "grad_project",
            count: rows * outputs,
            inputs: &[x, w],
            outputs: &[out],
            sizes: &[inputs, outputs, kind(dtype)?],
            scalars: &[scale],
        },
    )
}

/// Down projections that share their input.
pub fn down<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    x: &B::Buffer,
    factors: &[(&B::Buffer, usize)],
    outs: &mut [&mut B::Buffer],
) -> Result<()> {
    if factors.len() != outs.len() {
        return Err(Error::mismatch(Invalid::Factors(factors.len(), outs.len())));
    }
    let Some(&(a, rank)) = factors.first() else {
        return Ok(());
    };
    let inputs = TensorDesc::count_rows(DType::F32, rank, a.byte_len())?;
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    let element = kind(dtype)?;
    for (&(a, rank), out) in factors.iter().zip(outs.iter()) {
        if rank == 0 {
            return Err(Error::mismatch(Invalid::Empty));
        }
        gradients::<B>([rank, inputs], &[a])?;
        gradients::<B>([rows, rank], &[out])?;
    }

    // Share each activation load across a projection triple or pair. Larger sets use
    // consecutive groups, with the ordinary product for any single remaining term.
    batch.atomically(|batch| {
        for (group, dest) in factors.chunks(3).zip(outs.chunks_mut(3)) {
            let (a, ra) = group[0];
            match dest {
                [ya] => project(b, batch, dtype, [x, a], inputs, 1.0, ya)?,
                [ya, yb] => {
                    let (w, rb) = group[1];
                    b.dispatch(
                        batch,
                        Call {
                            name: "grad_pair",
                            count: rows * ra.max(rb),
                            inputs: &[x, a, w],
                            outputs: &[ya, yb],
                            sizes: &[inputs, element, ra, rb],
                            scalars: &[],
                        },
                    )?;
                }
                [ya, yb, yc] => {
                    let (w, rb) = group[1];
                    let (last, rc) = group[2];
                    b.dispatch(
                        batch,
                        Call {
                            name: "grad_triple",
                            count: rows * ra.max(rb).max(rc),
                            inputs: &[x, a, w, last],
                            outputs: &[ya, yb, yc],
                            sizes: &[inputs, element, ra, rb, rc],
                            scalars: &[],
                        },
                    )?;
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    })
}

/// Project the saved adapter rows through B and scale the result once.
pub fn up<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    h: &B::Buffer,
    w: &B::Buffer,
    (rank, scale): (usize, f32),
    out: &mut B::Buffer,
) -> Result<()> {
    project(b, batch, DType::F32, [h, w], rank, scale, out)
}

/// Compute only the requested factors' inputs and activation gradient.
pub fn low_rank<B: Dispatch + LowRankStacked>(
    backend: &B,
    batch: &mut B::Batch,
    dtype: DType,
    [x, dy]: [&B::Buffer; 2],
    [a, w]: [&B::Buffer; 2],
    (rank, scale): (usize, f32),
    outs: LowRankOuts<'_, B>,
) -> Result<()> {
    kind(dtype)?;
    let inputs = TensorDesc::count_rows(DType::F32, rank, a.byte_len())?;
    let outputs = TensorDesc::count_rows(DType::F32, rank, w.byte_len())?;
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    gradients::<B>([rows, outputs], &[dy])?;

    batch.atomically(|batch| {
        if let Some(h) = outs.h {
            backend.low_rank_down(batch, dtype, x, &[(a, rank)], &mut [h])?;
        }

        let mut scratch;
        let (g, dh) = if let Some([g, dh]) = outs.folds {
            gradients::<B>([rows, outputs], &[g])?;
            gradients::<B>([rows, rank], &[dh])?;
            unary(
                backend,
                batch,
                DType::F32,
                Unary::Scale(scale),
                dy,
                dy,
                Contribution::written(g),
            )?;
            (Some(&*g), dh)
        } else if outs.dx.is_some() {
            scratch = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, rank]))?;
            (None, &mut scratch)
        } else {
            return Ok(());
        };
        backend.dispatch(
            batch,
            Call {
                name: "grad_rank",
                count: rows * rank,
                inputs: &[g.unwrap_or(dy), w],
                outputs: &[dh],
                sizes: &[rank, outputs, 0],
                scalars: &[if g.is_some() { 1.0 } else { scale }],
            },
        )?;

        if let Some(dx) = outs.dx {
            gradients::<B>([rows, inputs], &[dx.out])?;
            backend.dispatch(
                batch,
                Call {
                    name: "grad_rank",
                    count: rows * inputs,
                    inputs: &[dh, a],
                    outputs: &[dx.out],
                    sizes: &[inputs, rank, dx.add.into()],
                    scalars: &[1.0],
                },
            )?;
        }
        Ok(())
    })
}

/// Compute token statistics or their seeded gradient using validated target ids.
pub fn stats<B: Dispatch>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    width: usize,
    [scores, ids]: [&B::Buffer; 2],
    seeds: Option<&B::Buffer>,
    Contribution { out, add }: Contribution<'_, B>,
) -> Result<()> {
    let t = kind(dtype)?;
    let rows = TensorDesc::count_rows(dtype, width, scores.byte_len())?;
    TensorDesc::new(DType::U32, [rows]).check_bytes(ids.byte_len())?;
    if let Some(seeds) = seeds {
        gradients::<B>([rows, 2], &[seeds])?;
    }
    gradients::<B>([rows, if seeds.is_some() { width } else { 2 }], &[out])?;
    batch.atomically(|batch| {
        let checked = b.targets(batch, ids, width)?;
        b.dispatch(
            batch,
            Call {
                name: "grad_stats",
                count: rows,
                inputs: &[scores, &checked, seeds.unwrap_or(&checked)],
                outputs: &[out],
                sizes: &[width, t, seeds.is_some().into(), add.into()],
                scalars: &[],
            },
        )
    })
}
