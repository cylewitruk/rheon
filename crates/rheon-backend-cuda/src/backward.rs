//! Bind shared gradient kernels to the CUDA stream.
use std::sync::Arc;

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
    Element::new(dtype)?;
    let (outputs, inputs) = (matrix.rows(), matrix.cols());
    let rows = TensorDesc::count_rows(DType::F32, outputs, dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows, inputs]).check_bytes(out.byte_len())?;
    let usage = Usage::new(Operation::LinearBack, dtype, arithmetic);
    batch.atomically(|batch| {
        let read = matrix::read(b, batch, usage, matrix)?;
        let ends = [Arg::input(dy), Arg::output(out)];
        let dims = [outputs, inputs, usize::from(add)].map(|n| Arg::U64(u64_of(n)));
        let (name, args) = match read.values() {
            Values::Dense { weight, kind } => {
                let mut args = vec![weight.arg()];
                args.extend(ends);
                args.push(kind.arg());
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
