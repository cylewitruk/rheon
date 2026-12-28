//! Bind the shared training operations to the ordinary Vulkan command stream.
use std::slice;

use rheon_core::{Backend as _, Batch as _, DType, Dense, Result, TensorDesc, WeightArithmetic};
use rheon_gpu_backward::{Call, Dispatch};
use rheon_layers::{
    base::{AddTerm, Contribution, LowRankProduct, LowRankStacked as _, Operation, Usage},
    ffn::FeedForwardBack,
};
use rheon_quant_mlx::Affine;
use rheon_queue::access::Use;

use crate::{
    Backend, Batch, Buffer,
    attn::normalized,
    base::{self, Addend, Matrix},
    dispatch::{
        Kernel, activation, checked_tokens, dispatch, indirect, mismatch, read, table, word, write,
    },
    matrix,
};

rheon_gpu_backward::backward!();
rheon_gpu_backward::linear_backward!(native Dense, linear);
rheon_gpu_backward::linear_backward!(native Affine, linear);

impl FeedForwardBack<Dense> for Backend {}
impl FeedForwardBack<Affine> for Backend {}

impl Dispatch for Backend {
    const NORM_BYTES: usize = size_of::<f32>();

    fn dispatch(&self, batch: &mut Batch, call: Call<'_, Self>) -> Result<()> {
        let (name, count) = call.grid();
        let (sizes, scalars) = call.constants();
        // Sequence has ten addresses, twenty dimensions and the scale bits.
        // Keep these transient arguments on the stack until the queue owns the bindings.
        let mut slots = [None; 10];
        let mut len = 0;
        for (buffer, output) in call.buffers() {
            slots[len] = if output { write(buffer) } else { read(buffer) };
            len += 1;
        }
        if name == "grad_attention" {
            let mut words = [0; 31];
            for (dst, (buffer, _)) in words[..10].iter_mut().zip(call.buffers()) {
                *dst = buffer.0.address();
            }
            for (dst, &n) in words[10..30].iter_mut().zip(sizes) {
                *dst = n as u64;
            }
            words[30] = u64::from(scalars[0].to_bits());
            let params = table(self, &words)?;
            return indirect(
                self,
                batch,
                Kernel::AttentionBack,
                count,
                0,
                &[read(&params)],
                &[],
                &slots,
            );
        }

        // Operation numbers and the trailing scalar arguments match training.comp.
        let op = match name {
            "grad_zero" => 0,
            "grad_add" => 1,
            "grad_fold" => 2,
            "grad_adam" => 3,
            "grad_norm" => 4,
            "grad_unary" => 5,
            "grad_scale" => 6,
            "grad_dot" => 7,
            "grad_swiglu" => {
                // Slot 5 uses the forward BF16 SiLU table.
                slots[len] = Some((&self.silu, Use::Read));
                len += 1;
                8
            }
            "grad_project" => 9,
            "grad_pair" => 10,
            "grad_triple" => 11,
            "grad_rank" => 12,
            "grad_stats" => 13,
            "grad_route" => 15,
            "grad_dense" => 16,
            "grad_activation_weight" => {
                slots[len] = Some((&self.silu, Use::Read));
                len += 1;
                17
            }
            "grad_gather" => 18,
            _ => return Err(mismatch("training operation")),
        };
        let mut args = [0; 12];
        for (slot, &n) in args.iter_mut().zip(sizes) {
            *slot = word(n)?;
        }
        for (slot, value) in args[sizes.len()..].iter_mut().zip(scalars) {
            *slot = value.to_bits();
        }
        dispatch(
            self,
            batch,
            Kernel::Training,
            count,
            op,
            &slots[..len],
            &args,
        )
    }

    fn targets(&self, batch: &mut Batch, ids: &Buffer, width: usize) -> Result<Buffer> {
        checked_tokens(self, batch, ids, width)
    }
}

impl LowRankProduct for Backend {
    fn low_rank(
        &self,
        batch: &mut Batch,
        dtype: DType,
        x: &Buffer,
        [a, b]: [&Buffer; 2],
        (rank, scale): (usize, f32),
        out: &mut Buffer,
    ) -> Result<()> {
        activation(dtype)?;
        let inputs = TensorDesc::count_rows(DType::F32, rank, a.0.len)?;
        let outputs = TensorDesc::count_rows(DType::F32, rank, b.0.len)?;
        let rows = TensorDesc::count_rows(dtype, inputs, x.0.len)?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.0.len)?;

        batch.atomically(|batch| {
            let mut hidden = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, rank]))?;
            self.low_rank_down(batch, dtype, x, &[(a, rank)], &mut [&mut hidden])?;
            self.low_rank_up(batch, &hidden, b, (rank, scale), out)
        })
    }
}

impl AddTerm for Backend {
    fn add_term(
        &self,
        batch: &mut Batch,
        dtype: DType,
        term: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let n = TensorDesc::count_rows(dtype, 1, out.0.len)?;
        TensorDesc::new(DType::F32, [n]).check_bytes(term.0.len)?;
        dispatch(
            self,
            batch,
            Kernel::Training,
            n,
            14,
            &[read(term), write(out)],
            &[activation(dtype)?],
        )
    }
}

/// Reuse the forward weight readers and add only the completed transposed product.
fn linear(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    dy: &Buffer,
    Contribution { out, add }: Contribution<'_, Backend>,
) -> Result<()> {
    activation(dtype)?;
    let addend = add.then_some(Addend::Gradient);
    if matrix.packed.is_some() {
        // Rounded packed weights use the forward dtype while dy stays wide.
        let usage = Usage::new(Operation::LinearBack, dtype, arithmetic);
        matrix::products(
            backend,
            batch,
            usage,
            slice::from_ref(matrix),
            addend,
            dy,
            out,
            DType::F32,
        )
    } else {
        base::product(
            backend,
            batch,
            DType::F32,
            arithmetic,
            true,
            matrix,
            addend,
            [dy, out],
            DType::F32,
        )
    }
}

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
