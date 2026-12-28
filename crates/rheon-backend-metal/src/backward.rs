//! Bind shared gradient kernels to the Metal queue.
use std::sync::Arc;

use rheon_core::{Backend as _, DType, DeviceBuffer as _, Result, TensorDesc};
use rheon_gpu_backward::{Call, Dispatch};
use rheon_layers::{base::NormParams, ffn::FeedForwardBack};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    attend::normalized,
    base::{Scalar, constant, flat_norm, launch, values, view},
    dispatch::Arguments,
    kernels::{Family, Kernel},
    queue::{Check, Step},
};

rheon_gpu_backward::backward!();

impl Dispatch for Backend {
    const NORM_BYTES: usize = 4;

    fn dispatch(&self, batch: &mut Batch, call: Call<'_, Self>) -> Result<()> {
        let (name, count) = call.grid();
        let kernel = Kernel::new(Family::Backward, name, &["0".into()]);
        let mut args = Arguments::default();
        let mut at = 0;
        for (buffer, write) in call.buffers() {
            args = args.buffer(at, view(buffer), if write { Use::Write } else { Use::Read });
            at += 1;
        }
        let (sizes, scalars) = call.constants();
        for &size in sizes {
            args = args.constant(at, (size as u64).to_ne_bytes());
            at += 1;
        }
        for &value in scalars {
            args = args.constant(at, value.to_ne_bytes());
            at += 1;
        }
        // SAFETY: Call can only be built by the checked operations paired with this shader source.
        unsafe { values(self, batch, kernel, [count, 1], args) }
    }

    fn norm_inverses(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        x: &Buffer,
    ) -> Result<Option<Buffer>> {
        /// The function constant that makes the flat norm write only the inverse for each row.
        const INVERSE_ONLY: usize = 378;
        let scalar = Scalar::new(params.dtype)?;
        let rows = TensorDesc::count_rows(params.dtype, params.width, x.byte_len())?;
        let inverses = self.alloc_unset(&TensorDesc::new(DType::F32, [rows]))?;
        let mut launched = flat_norm(scalar, params.width, rows);
        launched.kernel = launched.kernel.with_constants(&[(INVERSE_ONLY, true)]);
        let args = Arguments::default()
            .buffer(0, view(x), Use::Read)
            .buffer(1, view(&inverses), Use::Write)
            .constant(2, params.eps.to_ne_bytes())
            .constant(3, constant(params.width)?.to_ne_bytes());
        // SAFETY: Each group reads one checked row and writes its independent inverse scalar.
        unsafe { launch(self, batch, &launched, args)? };
        Ok(Some(inverses))
    }

    fn targets(&self, batch: &mut Batch, ids: &Buffer, width: usize) -> Result<Buffer> {
        let checked = self.alloc_unset(&TensorDesc::new(DType::U8, [ids.byte_len()]))?;
        batch.steps.push(Step::Check(Check::new(
            Arc::clone(&ids.0),
            Arc::clone(&checked.0),
            width,
        )));
        Ok(checked)
    }
}

rheon_gpu_backward::linear_backward!(
    rheon_core::Dense,
    crate::base::linear_back::<rheon_core::Dense>
);
#[cfg(feature = "quant-mlx")]
rheon_gpu_backward::linear_backward!(
    rheon_quant_mlx::Affine,
    crate::base::linear_back::<rheon_quant_mlx::Affine>
);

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
