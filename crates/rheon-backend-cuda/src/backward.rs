//! Bind shared gradient kernels to the CUDA stream.
use std::{ops::Range, sync::Arc};

use rheon_core::{
    Backend as _, Batch as _, DType, DeviceBuffer as _, Result, TensorDesc, WeightArithmetic,
};
use rheon_gpu_backward::{Call, Dispatch};
use rheon_layers::{
    base::{Contribution, NormParams, Operation, Usage},
    ffn::FeedForwardBack,
};

use crate::{
    Backend, Batch, Buffer, Candidate,
    attn::normalized,
    base::{Check, Element, Tokens, kernel, record, stored_escaped, u64_of, warp_norm_inverses},
    kernels::{Arg, Launch},
    matrix::{self, Matrix, Values},
    queue::Step,
};

rheon_gpu_backward::backward!();

impl Dispatch for Backend {
    const NORM_BYTES: usize = 8;

    fn dispatch(&self, batch: &mut Batch, call: Call<'_, Self>) -> Result<()> {
        let (name, count) = call.grid();
        let (sizes, scalars) = call.constants();
        let mut args: Vec<_> = call
            .buffers()
            .map(|(buffer, write)| {
                if write {
                    Arg::output(buffer)
                } else {
                    Arg::input(buffer)
                }
            })
            .collect();
        args.extend(sizes.iter().map(|&n| Arg::U64(u64_of(n))));
        args.extend(scalars.iter().copied().map(Arg::F32));
        args.push(Arg::U64(u64_of(count)));
        record(
            batch,
            Launch::over(&self.device, kernel(self, name)?, u64_of(count), args)?,
        );
        Ok(())
    }

    fn norm_inverses(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        x: &Buffer,
    ) -> Result<Option<Buffer>> {
        if self.candidate == Candidate::Reductions {
            warp_norm_inverses(self, batch, params, x).map(Some)
        } else {
            Ok(None)
        }
    }

    fn targets(&self, batch: &mut Batch, ids: &Buffer, width: usize) -> Result<Buffer> {
        let checked = self.alloc_unset(&TensorDesc::new(DType::U8, [ids.byte_len()]))?;
        batch.steps.push(Step::Check(Check::Tokens(Tokens {
            written: Arc::clone(&ids.0),
            checked: Arc::clone(&checked.0),
            limit: width,
        })));
        Ok(checked)
    }
}

rheon_gpu_backward::linear_backward!(rheon_core::Dense, linear);
#[cfg(feature = "quant-mlx")]
rheon_gpu_backward::linear_backward!(rheon_quant_mlx::Affine, linear);

/// Read weights by the forward layout, with an independent float gradient type.
fn linear(
    b: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    dy: &Buffer,
    Contribution { out, add }: Contribution<'_, Backend>,
) -> Result<()> {
    let (outputs, inputs) = (matrix.rows(), matrix.cols());
    let rows = TensorDesc::count_rows(DType::F32, outputs, dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows, inputs]).check_bytes(out.byte_len())?;
    linear_rows(
        b,
        batch,
        (dtype, arithmetic),
        matrix,
        0..rows,
        dy,
        Contribution { out, add },
    )
}

/// Apply a frozen projection to consecutive rows within existing gradients.
pub fn linear_rows(
    b: &Backend,
    batch: &mut Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &Matrix,
    range: Range<usize>,
    dy: &Buffer,
    Contribution { out, add }: Contribution<'_, Backend>,
) -> Result<()> {
    let (outputs, inputs) = (matrix.rows(), matrix.cols());
    Element::new(dtype)?;
    rheon_gpu_backward::moe::check_transpose_rows(
        [outputs, inputs],
        [dy.byte_len(), out.byte_len()],
        &range,
    )?;
    let rows = range.len();
    let usage = Usage::new(Operation::LinearBack, dtype, arithmetic);
    batch.atomically(|batch| {
        let read = matrix::read(b, batch, usage, matrix)?;
        let at = range.start * size_of::<f32>();
        let ends = [
            Arg::input(dy).shifted(at * outputs),
            Arg::output(out).shifted(at * inputs),
        ];
        let dims = [outputs, inputs, usize::from(add)].map(|n| Arg::U64(u64_of(n)));
        let (name, args) = match read.values() {
            Values::Dense { weight, kind } => {
                let mut args = vec![weight.arg()];
                args.extend(ends);
                args.push(Arg::U64(*kind as u64));
                args.extend(dims);
                ("grad_dense", args)
            }
            #[cfg(feature = "quant-mlx")]
            Values::Affine(packed) => {
                let mut args: Vec<_> = packed.args()?.into();
                args.extend(ends);
                args.extend(packed.layout());
                args.extend(dims);
                args.push(Arg::U64(u64::from(arithmetic == WeightArithmetic::Rounded)));
                ("grad_affine", args)
            }
            Values::Escaped(_) => return Err(stored_escaped()),
            #[cfg(feature = "quant-fp")]
            Values::Blocks(_) => return Err(crate::fp::refused(Operation::LinearBack)),
        };
        let mut args = args;
        let n = u64_of(rows * inputs);
        args.push(Arg::U64(n));
        record(batch, Launch::over(&b.device, kernel(b, name)?, n, args)?);
        Ok(())
    })
}

impl FeedForwardBack<rheon_core::Dense> for Backend {}
#[cfg(feature = "quant-mlx")]
impl FeedForwardBack<rheon_quant_mlx::Affine> for Backend {}

impl rheon_layers::moe::FixedRouteBack for Backend {
    fn fixed_route_back(
        &self,
        batch: &mut Batch,
        experts: usize,
        route: &rheon_core::Routing,
        derivatives: rheon_layers::moe::RouteDerivatives<'_, Self>,
        dy: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::fixed_route_back(self, batch, experts, route, derivatives, dy, out)
    }

    fn router_product_back(
        &self,
        batch: &mut Batch,
        hidden: usize,
        matrix: &Buffer,
        dy: &Buffer,
        dx: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::router_product_back(self, batch, hidden, matrix, dy, dx)
    }
}
