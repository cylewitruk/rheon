//! Dense feed-forward layers.

use rheon_core::{
    Batch as _, Dense, DeviceBuffer as _, Error, Result, TensorDesc, WeightArithmetic,
    backend::Backend as _,
};
use rheon_layers::{
    base::{AddAt, Linear, NoTerm, Term, TermUse},
    ffn::{
        ExactFeedForward, FeedForward, SwigluActivation, SwigluParams, SwigluRounding, SwigluTerms,
        SwigluWeights, check_weights,
    },
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// A feed-forward launch cannot use the supplied operands.
#[derive(Debug, thiserror::Error)]
pub enum FeedForwardError {
    /// Each row needs a weight.
    #[error("{actual} weights for {rows} rows of an activation")]
    Weights {
        /// Observed value.
        actual: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Only the rounded product accepts an additional term.
    #[error("a term inside a product's rounding on Metal")]
    Rounding,
}

/// The kernel's constants: whether the activation rounds once, and whether rows' weights multiply it.
const SWIGLU_ONCE: usize = 372;
const SWIGLU_WEIGHTED: usize = 373;

/// Records the activation of `values` values, rounded as `params` say. Each row's weight, if `weights` gives one for each row of
/// `params.intermediate` values, multiplies it before its last rounding.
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
    weights: Option<&[f32]>,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let rounding = params.arithmetic.rounding;
    if let Some(weights) = weights {
        let rows = values.checked_div(params.intermediate).unwrap_or(0);
        if weights.len() != rows {
            return Err(Error::mismatch(FeedForwardError::Weights {
                actual: weights.len(),
                rows,
            }));
        }
    }
    let constants = [
        (SWIGLU_ONCE, rounding == SwigluRounding::Once),
        (SWIGLU_WEIGHTED, weights.is_some()),
    ];
    let launch = Launch {
        kernel: Kernel::new(Family::Ffn, "swiglu", &[scalar.to_string()])
            .with_constants(&constants),
        grid: Grid::Threads([values, 1, 1]),
        group: [values.min(32), 1, 1],
    };
    let limit = params.clamp.unwrap_or(f32::INFINITY);
    let mut arguments = Arguments::default()
        .buffer(0, gate, Use::Read)
        .buffer(1, up, Use::Read)
        .buffer(2, out, Use::Write)
        .constant(3, limit.to_ne_bytes());
    if let Some(weights) = weights {
        let bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_ne_bytes()).collect();
        arguments = arguments
            .table(backend, 4, bytes)?
            .constant(5, base::constant(params.intermediate)?.to_ne_bytes());
    }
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
                None,
            )
        }
    }
}

/// The projections and the activation, one by one. A stack of gate and up only changes how their terms are grouped.
impl<Q: Format> FeedForward<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    /// The fused form's grouping of gate and up, each product's term added after it.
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
        check_weights::<Self, Q>(self, params, weights)?;
        grouped::<Q, T>(self, batch, (params, weights, arithmetic), terms, x, out)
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
        let none = SwigluWeights::default();
        grouped::<Q, NoTerm>(self, batch, (params, weights, arithmetic), &none, x, out)
    }
}

/// Its products are [`ExactLinear<Dense>`](rheon_layers::base::ExactLinear)'s, each row's reduction order kept whichever kernel
/// the row count picks, a stack's width included, and its activation is each value's own.
impl ExactFeedForward<Dense> for Backend {}

/// A feed-forward layer of `layer` (its settings, weights and each product's arithmetic) in the fused form's grouping, gate and up
/// apart, each with the width of both where the layer is stacked, and each product's term from `terms` added after it.
fn grouped<Q: Format, T: Term<Backend>>(
    backend: &Backend,
    batch: &mut Batch,
    (params, weights, arithmetic): (
        &SwigluParams,
        &SwigluWeights<Matrix>,
        &SwigluWeights<WeightArithmetic>,
    ),
    terms: &SwigluTerms<'_, T::Record>,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()>
where
    Backend: Linear<Q, Matrix = Matrix>,
{
    let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
    params.rows(rows).check_bytes(out.byte_len())?;
    for matrix in [&weights.gate, &weights.up, &weights.down] {
        Q::check(matrix)?;
    }
    let inner = params.inner(rows);
    let [mut gate, mut up, act] = [
        backend.alloc(&inner)?,
        backend.alloc(&inner)?,
        backend.alloc(&inner)?,
    ];
    let (hidden, width, dtype) = (params.hidden, params.intermediate, params.dtype);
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
    // A product of `size`, then its term, if it has one.
    let product = |batch: &mut Batch,
                   (matrix, arithmetic, size): (&Matrix, WeightArithmetic, Size),
                   term: Option<(&T::Record, AddAt)>,
                   x: &Buffer,
                   out: &mut Buffer| {
        // SAFETY: the buffers hold the rows of `size`, and a layer's matrices aren't a record's.
        unsafe {
            base::product(
                backend,
                batch,
                dtype,
                arithmetic,
                false,
                matrix,
                view(x),
                view(out),
                size,
            )
        }?;
        let Some((record, at)) = term else {
            return Ok(());
        };
        if at != AddAt::Rounded {
            return Err(Error::capability(FeedForwardError::Rounding));
        }
        let usage = TermUse {
            dtype,
            arithmetic,
            at,
            inputs: size.inputs,
            outputs: size.outputs,
        };
        T::add(backend, batch, usage, record, x, out)
    };
    batch.atomically(|batch| {
        let wide = size(hidden, width, together);
        product(
            batch,
            (&weights.gate, arithmetic.gate, wide),
            terms.gate,
            x,
            &mut gate,
        )?;
        product(
            batch,
            (&weights.up, arithmetic.up, wide),
            terms.up,
            x,
            &mut up,
        )?;
        let views = [view(&gate), view(&up), view(&act)];
        // SAFETY: all three hold the values of `inner`.
        unsafe { activation(backend, batch, params, inner.numel(), views, None) }?;
        let down = (&weights.down, arithmetic.down, size(width, hidden, hidden));
        product(batch, down, terms.down, &act, out)
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{
        Backend as _, DType, Dense, DenseMatrix, Error, Queue as _, TensorView,
        WeightArithmetic::Stored,
    };
    use rheon_layers::{base::Linear, ffn::SwigluArithmetic};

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
            arithmetic: SwigluArithmetic::DEFAULT,
        }
    }

    /// A matrix of zeros.
    fn matrix(backend: &Backend, dtype: DType, shape: [usize; 2]) -> Matrix {
        let desc = TensorDesc::new(dtype, shape);
        let bytes = vec![0; desc.byte_len()];
        let matrix = DenseMatrix::new(TensorView::new(desc, &bytes).unwrap()).unwrap();
        Linear::<Dense>::matrix(backend, &matrix.into()).unwrap()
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
                assert_matches!(got, Err(Error::Capability(_)), "{types:?}");
                assert!(batch.steps.is_empty(), "{types:?}");
            } else {
                got.unwrap();
            }
        }
    }
}
