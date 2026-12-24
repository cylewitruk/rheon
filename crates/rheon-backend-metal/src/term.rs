//! What terms run: low-rank products, and their addition to a product's output.

use rheon_core::{
    DType, Result, TensorDesc, backend::Backend as _, backend::Batch as _,
    backend::DeviceBuffer as _,
};
use rheon_layers::base::{AddTerm, LowRankProduct};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{Scalar, constant, values, view},
    dispatch::Arguments,
    kernels::{Family, Kernel},
};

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
        let scalar = Scalar::new(dtype)?;
        let inputs = TensorDesc::count_rows(DType::F32, rank, a.byte_len())?;
        let outputs = TensorDesc::count_rows(DType::F32, rank, b.byte_len())?;
        let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
        let low = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, rank]))?;
        let down = Kernel::new(Family::Elementwise, "low_rank_down", &[scalar.to_string()]);
        let up = Kernel::new(Family::Elementwise, "low_rank_up", &["float".to_string()]);
        let into_low = [
            (view(x), Use::Read),
            (view(a), Use::Read),
            (view(&low), Use::Write),
        ];
        let into_low = Arguments::in_order(into_low, [constant(inputs)?, constant(rank)?]);
        let into_out = [
            (view(&low), Use::Read),
            (view(b), Use::Read),
            (view(out), Use::Write),
        ];
        let into_out = Arguments::in_order(into_out, [constant(rank)?, constant(outputs)?])
            .constant(5, scale.to_ne_bytes());
        batch.atomically(|batch| {
            // SAFETY: a thread reads its row of `x` and of `a`, `inputs` each, and writes one value of `low`, which holds
            // `rows · rank`.
            unsafe { values(self, batch, down, [rank, rows], into_low) }?;
            // SAFETY: a thread reads its row of `low` and of `b`, `rank` each, and writes one value of `out`, which holds
            // `rows · outputs`.
            unsafe { values(self, batch, up, [outputs, rows], into_out) }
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
        let scalar = Scalar::new(dtype)?;
        let len = TensorDesc::count_rows(dtype, 1, out.byte_len())?;
        TensorDesc::new(DType::F32, [len]).check_bytes(term.byte_len())?;
        let kernel = Kernel::new(Family::Elementwise, "add_term", &[scalar.to_string()]);
        let buffers = [(view(term), Use::Read), (view(out), Use::Write)];
        // SAFETY: a thread reads one value of `term` and reads and writes one of `out`, which both hold `len`.
        unsafe {
            values(
                self,
                batch,
                kernel,
                [len, 1],
                Arguments::in_order(buffers, []),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Backend as _, Completion as _, DType, Error, Queue as _, TensorDesc};
    use rheon_layers::base::LowRankProduct as _;

    use crate::Backend;

    #[test]
    fn a_low_rank_product_whose_second_launch_fails_leaves_its_batch_as_it_was() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let f32s = |shape: [usize; 2]| backend.alloc(&TensorDesc::new(DType::F32, shape)).unwrap();
        let (x, a, b, mut out) = (f32s([2, 4]), f32s([1, 4]), f32s([3, 1]), f32s([2, 3]));
        let mut low_rank =
            |batch: &mut _| backend.low_rank(batch, DType::F32, &x, [&a, &b], (1, 1.0), &mut out);
        low_rank(&mut batch).unwrap();
        let held = batch.steps.len();
        backend.kernels.break_kernel("low_rank_up");
        assert_matches!(low_rank(&mut batch), Err(Error::Operation(_)));
        assert_eq!(batch.steps.len(), held);
        queue.commit(batch).wait_host().unwrap();
    }
}
