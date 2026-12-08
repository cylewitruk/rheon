//! Dense feed-forward layers.

use rheon_core::{
    Batch as _, DeviceBuffer as _, Error, Result, TensorDesc, WeightArithmetic,
    backend::Backend as _,
};
use rheon_layers_base::{Linear, Term};
use rheon_layers_ffn::{FeedForward, SwigluActivation, SwigluParams, SwigluTerms, SwigluWeights};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// Records the activation of `values` values.
///
/// # Safety
///
/// The views must hold that many values of type `params.dtype`.
pub unsafe fn activation(
    backend: &Backend,
    batch: &mut Batch,
    params: &SwigluParams,
    values: usize,
    [gate, up, out]: [View; 3],
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let launch = Launch {
        kernel: Kernel::new(Family::Ffn, "swiglu", &[scalar.to_string()]),
        grid: Grid::Threads([values, 1, 1]),
        group: [values.min(32), 1, 1],
    };
    let limit = params.clamp.unwrap_or(f32::INFINITY);
    let arguments = Arguments::default()
        .buffer(0, gate, Use::Read)
        .buffer(1, up, Use::Read)
        .buffer(2, out, Use::Write)
        .constant(3, limit.to_ne_bytes());
    // SAFETY: the kernel uses one value of each buffer per thread.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl SwigluActivation for Backend {
    fn swiglu(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        gate: &Buffer,
        up: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let len = gate.byte_len();
        let rows = TensorDesc::count_rows(params.dtype, params.intermediate, len)?;
        let inner = params.inner(rows);
        inner.check_bytes(up.byte_len())?;
        inner.check_bytes(out.byte_len())?;
        // SAFETY: all three hold the values of `inner`.
        unsafe {
            activation(
                self,
                batch,
                params,
                inner.numel(),
                [view(gate), view(up), view(out)],
            )
        }
    }
}

/// The projections and the activation, one by one. A stack of gate and up only changes how their terms are grouped.
impl<Q: Format> FeedForward<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    /// Without terms, the fused form. Terms aren't taken yet: they would change its grouping of gate and up.
    fn feed_forward_with<T: Term<Self>>(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        terms: &SwigluTerms<'_, T::Record>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        if terms.gate.is_some() || terms.up.is_some() || terms.down.is_some() {
            return Err(Error::Unsupported("terms on a feed-forward layer on Metal"));
        }
        self.feed_forward(batch, params, weights, arithmetic, x, out)
    }

    fn feed_forward(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        for matrix in [&weights.gate, &weights.up, &weights.down] {
            Q::check(matrix)?;
        }
        let inner = params.inner(rows);
        let [gate, up, act] = [
            self.alloc(&inner)?,
            self.alloc(&inner)?,
            self.alloc(&inner)?,
        ];
        let (hidden, width) = (params.hidden, params.intermediate);
        let size = |inputs, outputs, together| Size {
            rows,
            inputs,
            outputs,
            together,
        };
        let together = if params.stacked {
            width.saturating_mul(2)
        } else {
            width
        };
        let wide = size(hidden, width, together);
        let products = [
            (&weights.gate, arithmetic.gate, x, &gate, wide),
            (&weights.up, arithmetic.up, x, &up, wide),
            (
                &weights.down,
                arithmetic.down,
                &act,
                &*out,
                size(width, hidden, hidden),
            ),
        ];
        let dtype = params.dtype;
        let product = |batch: &mut Batch, matrix, arithmetic, x, out, size| {
            // SAFETY: the buffers hold the rows of `size`, and a layer's matrices aren't a record's.
            unsafe { base::product(self, batch, dtype, arithmetic, false, matrix, x, out, size) }
        };
        batch.atomically(|batch| {
            let [first, second, last] = products;
            for (matrix, arithmetic, x, out, size) in [first, second] {
                let (x, out) = (view(x), view(out));
                product(batch, matrix, arithmetic, x, out, size)?;
            }
            let views = [view(&gate), view(&up), view(&act)];
            // SAFETY: all three hold the values of `inner`.
            unsafe { activation(self, batch, params, inner.numel(), views) }?;
            let (matrix, arithmetic, x, out, size) = last;
            let (x, out) = (view(x), view(out));
            product(batch, matrix, arithmetic, x, out, size)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{
        Backend as _, DType, Dense, DenseMatrix, Error, Queue as _, TensorView,
        WeightArithmetic::Stored,
    };
    use rheon_layers_base::Linear;

    use crate::buffer;

    use super::{
        Backend, FeedForward, Matrix, SwigluParams, SwigluWeights, TensorDesc, Use,
        WeightArithmetic,
    };

    fn params(dtype: DType) -> SwigluParams {
        SwigluParams {
            dtype,
            hidden: 4,
            intermediate: 2,
            clamp: None,
            stacked: true,
        }
    }

    /// A matrix of zeros.
    fn matrix(backend: &Backend, dtype: DType, shape: [usize; 2]) -> Matrix {
        let desc = TensorDesc::new(dtype, shape);
        let bytes = vec![0; desc.byte_len()];
        let matrix = DenseMatrix::new(TensorView::new(desc, &bytes).unwrap()).unwrap();
        Linear::<Dense>::matrix(backend, &matrix).unwrap()
    }

    fn weights(backend: &Backend, [gate, up, down]: [DType; 3]) -> SwigluWeights<Matrix> {
        SwigluWeights {
            gate: matrix(backend, gate, [2, 4]),
            up: matrix(backend, up, [2, 4]),
            down: matrix(backend, down, [4, 2]),
        }
    }

    const STORED: SwigluWeights<WeightArithmetic> = SwigluWeights {
        gate: Stored,
        up: Stored,
        down: Stored,
    };

    #[test]
    fn launches_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        let dtype = DType::BF16;
        let weights = weights(&backend, [dtype; 3]);
        let x = buffer(&backend, dtype, [3, 4]);
        let mut out = buffer(&backend, dtype, [3, 4]);
        let mut batch = backend.new_queue().unwrap().batch();
        let params = params(dtype);
        FeedForward::<Dense>::feed_forward(
            &backend, &mut batch, &params, &weights, &STORED, &x, &mut out,
        )
        .unwrap();
        let launches = batch.launches();
        let [(0, gate), (0, up), (0, act), (0, down)] = &launches[..] else {
            panic!("{launches:?}")
        };
        let (x, out) = ((x.0.id(), Use::Read), (out.0.id(), Use::Write));
        assert_eq!([gate[1], up[1], down[2]], [x, x, out]);
        let read = |(id, _): (u64, Use)| (id, Use::Read);
        assert_eq!(act[..2], [read(gate[2]), read(up[2])]);
        assert_eq!(down[1], read(act[2]));
        assert!([gate[2], up[2], act[2]].iter().all(|w| w.1 == Use::Write));
        assert_ne!(gate[2], up[2]);
        assert_ne!(gate[0], up[0]);
    }

    /// Whichever part fails.
    #[test]
    fn layers_that_fail_record_nothing() {
        let backend = Backend::new().unwrap();
        let (f32s, bf16s) = (DType::F32, DType::BF16);
        let x = buffer(&backend, f32s, [3, 4]);
        let mut out = buffer(&backend, f32s, [3, 4]);
        for (types, fails) in [
            ([f32s; 3], false),
            ([bf16s, f32s, f32s], true),
            ([f32s, bf16s, f32s], true),
            ([f32s, f32s, bf16s], true),
        ] {
            let weights = weights(&backend, types);
            let mut batch = backend.new_queue().unwrap().batch();
            let got = FeedForward::<Dense>::feed_forward(
                &backend,
                &mut batch,
                &params(f32s),
                &weights,
                &STORED,
                &x,
                &mut out,
            );
            if fails {
                assert_matches!(got, Err(Error::Unsupported(_)), "{types:?}");
                assert!(batch.steps.is_empty(), "{types:?}");
            } else {
                got.unwrap();
            }
        }
    }
}
