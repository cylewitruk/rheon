//! Delta attention.

use rheon_core::{Batch as _, Dense, Profile, Result, TensorDesc, backend::Backend as _};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights,
        ExactDeltaAttention, check_delta,
    },
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// One sequence's part of a step's rows, as views.
struct Rows {
    q: View,
    k: View,
    v: View,
    decays: View,
    gates: View,
    strengths: View,
    out: View,
}

/// Records one sequence's rows: its outputs, then its window and state.
///
/// # Safety
///
/// The views must hold the sequence's rows, and the call must have been checked.
unsafe fn sequence(
    backend: &Backend,
    batch: &mut Batch,
    params: &DeltaParams,
    weights: &DeltaWeights<Matrix, Backend>,
    profile: Profile,
    state: &DeltaState<'_, Backend>,
    rows: Rows,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let unit = match profile {
        Profile::Native => Scalar::F32,
        Profile::Replay => scalar,
    };
    let (heads, dim, taps) = (params.heads, params.dim, params.taps);
    let width = params.width();
    #[expect(clippy::cast_precision_loss, reason = "head widths are far below 2^52")]
    let root = (dim as f64).sqrt().recip();
    #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
    let root = root as f32;
    let [heads_, rows_, taps_, width_] = [heads, state.rows, taps, width].map(constant);
    let (heads_, rows_, taps_, width_) = (heads_?, rows_?, taps_?, width_?);
    let delta = Launch {
        kernel: Kernel::new(
            Family::Ssm,
            "delta",
            &[scalar.to_string(), unit.to_string(), dim.to_string()],
        ),
        grid: Grid::Groups([heads, 1, 1]),
        group: [32, 32, 1],
    };
    let inputs = [
        rows.q.clone(),
        rows.k.clone(),
        rows.v.clone(),
        rows.decays,
        rows.gates,
        rows.strengths,
        view(state.window).skip(params.dtype, state.slot * params.window().numel()),
        view(&weights.conv),
        view(&weights.decay),
        view(&weights.bias),
        view(&weights.norm),
        view(state.state).skip(rheon_core::DType::F32, state.slot * params.state().numel()),
    ];
    let mut arguments = Arguments::default();
    for (index, input) in inputs.into_iter().enumerate() {
        arguments = arguments.buffer(index, input, Use::Read);
    }
    let arguments = arguments
        .buffer(12, rows.out, Use::Write)
        .buffer(13, view(state.next_state), Use::Write)
        .constant(14, heads_.to_ne_bytes())
        .constant(15, rows_.to_ne_bytes())
        .constant(16, taps_.to_ne_bytes())
        .constant(17, params.bound.to_ne_bytes())
        .constant(18, params.norm_eps.to_ne_bytes())
        .constant(19, root.to_ne_bytes())
        .constant(20, i32::from(state.every_row).to_ne_bytes());
    // SAFETY: as for this function; the kernel writes the sequence's rows of `out` and its next state.
    unsafe { base::launch(backend, batch, &delta, arguments) }?;

    if taps == 1 {
        return Ok(());
    }
    let advance = Launch {
        kernel: Kernel::new(Family::Ssm, "advance", &[scalar.to_string()]),
        grid: Grid::Threads([3 * width, taps - 1, state.slots()]),
        group: [(3 * width).min(32), 1, 1],
    };
    let arguments = Arguments::in_order(
        [
            (rows.q, Use::Read),
            (rows.k, Use::Read),
            (rows.v, Use::Read),
            (
                view(state.window).skip(params.dtype, state.slot * params.window().numel()),
                Use::Read,
            ),
            (view(state.next_window), Use::Write),
        ],
        [width_, rows_, taps_, i32::from(state.every_row)],
    );
    // SAFETY: as for this function; both windows hold `taps - 1` rows.
    unsafe { base::launch(backend, batch, &advance, arguments) }
}

impl<Q: Format> DeltaAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn delta_attention(
        &self,
        batch: &mut Batch,
        params: &DeltaParams,
        weights: &DeltaWeights<Matrix, Self>,
        arithmetic: &DeltaArithmetic,
        x: &Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let dtype = params.dtype;
        Scalar::new(dtype)?;
        let rows = check_delta(params, weights, x, sequences, out)?;
        let w = weights;
        for matrix in [&w.q, &w.k, &w.v, &w.f_a, &w.f_b, &w.g_a, &w.g_b, &w.b, &w.o] {
            Q::check(matrix)?;
        }
        let width = params.width();
        let alloc = |width| self.alloc(&TensorDesc::new(dtype, [rows, width]));
        let ([f_rank, _], [g_rank, _]) = (w.f_a.shape(), w.g_a.shape());
        let [q, k, v, decays, gates, y] = [(); 6].map(|()| alloc(width));
        let (q, k, v, decays, gates, y) = (q?, k?, v?, decays?, gates?, y?);
        let (f, g, strengths) = (alloc(f_rank)?, alloc(g_rank)?, alloc(params.heads)?);
        let a = arithmetic;
        let products = [
            (&w.q, a.q, x, &q, [width, params.hidden]),
            (&w.k, a.k, x, &k, [width, params.hidden]),
            (&w.v, a.v, x, &v, [width, params.hidden]),
            (&w.f_a, a.f_a, x, &f, [f_rank, params.hidden]),
            (&w.g_a, a.g_a, x, &g, [g_rank, params.hidden]),
            (&w.b, a.b, x, &strengths, [params.heads, params.hidden]),
            (&w.f_b, a.f_b, &f, &decays, [width, f_rank]),
            (&w.g_b, a.g_b, &g, &gates, [width, g_rank]),
        ];
        let product = |batch: &mut Batch, matrix: &Matrix, arithmetic, x, out, shape| {
            matrix.check_shape(shape)?;
            base::whole_product(self, batch, dtype, arithmetic, false, matrix, x, out)
        };
        batch.atomically(|batch| {
            for (matrix, arithmetic, x, out, shape) in products {
                product(batch, matrix, arithmetic, x, out, shape)?;
            }
            let mut at = 0;
            for state in &*sequences {
                // No rows are at the end of the buffers, which can't be an offset.
                let at_row = if state.rows == 0 { 0 } else { at };
                let part = |buffer: &Buffer, width| view(buffer).skip(dtype, at_row * width);
                let rows = Rows {
                    q: part(&q, width),
                    k: part(&k, width),
                    v: part(&v, width),
                    decays: part(&decays, width),
                    gates: part(&gates, width),
                    strengths: part(&strengths, params.heads),
                    out: part(&y, width),
                };
                // SAFETY: the buffers hold the rows of all sequences, and the call is checked.
                unsafe { sequence(self, batch, params, weights, a.profile, state, rows) }?;
                at += state.rows;
            }
            product(batch, &w.o, a.o, &y, &*out, [params.hidden, width])
        })
    }
}

/// Rows are run in order, one sequence apart from another.
impl ExactDeltaAttention<Dense> for Backend {}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Backend as _, DType, DenseMatrix, Error, Queue as _, TensorView};

    use crate::buffer;

    use super::{
        Backend, Batch, Buffer, DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState,
        DeltaWeights, Dense, Linear, Matrix, Result, TensorDesc, Use,
    };

    const PARAMS: DeltaParams = DeltaParams {
        dtype: DType::F32,
        hidden: 4,
        heads: 2,
        dim: 3,
        taps: 2,
        bound: -1.0,
        norm_eps: 1e-5,
    };

    fn matrix(backend: &Backend, shape: [usize; 2]) -> Matrix {
        let desc = TensorDesc::new(DType::F32, shape);
        let bytes = vec![0; desc.byte_len()];
        let matrix = DenseMatrix::new(TensorView::new(desc, &bytes).unwrap()).unwrap();
        Linear::<Dense>::matrix(backend, &matrix.into()).unwrap()
    }

    /// The layer's buffers and what a call records. `o` is the shape of its last matrix.
    struct Call {
        weights: DeltaWeights<Matrix, Backend>,
        x: Buffer,
        out: Buffer,
        /// Window, state, and what comes after them, for each of two sequences.
        memory: [[Buffer; 4]; 2],
        batch: Batch,
        done: Result<()>,
    }

    fn call(o: [usize; 2]) -> Call {
        let backend = Backend::new().unwrap();
        let weights = DeltaWeights {
            q: matrix(&backend, [6, 4]),
            k: matrix(&backend, [6, 4]),
            v: matrix(&backend, [6, 4]),
            f_a: matrix(&backend, [5, 4]),
            f_b: matrix(&backend, [6, 5]),
            g_a: matrix(&backend, [7, 4]),
            g_b: matrix(&backend, [6, 7]),
            b: matrix(&backend, [2, 4]),
            o: matrix(&backend, o),
            conv: buffer(&backend, DType::F32, [36]),
            decay: buffer(&backend, DType::F32, [2]),
            bias: buffer(&backend, DType::F32, [6]),
            norm: buffer(&backend, DType::F32, [3]),
        };
        let x = buffer(&backend, DType::F32, [3, 4]);
        let mut out = buffer(&backend, DType::F32, [3, 4]);
        let mut memory =
            [(); 2].map(|()| [18, 18, 18, 18].map(|len| buffer(&backend, DType::F32, [len])));
        let mut batch = backend.new_queue().unwrap().batch();
        let mut sequences: Vec<_> = memory
            .iter_mut()
            .zip([1, 2])
            .map(
                |([window, state, next_window, next_state], rows)| DeltaState {
                    slot: 0,
                    every_row: false,
                    rows,
                    window,
                    state,
                    next_window,
                    next_state,
                },
            )
            .collect();
        let done = DeltaAttention::<Dense>::delta_attention(
            &backend,
            &mut batch,
            &PARAMS,
            &weights,
            &DeltaArithmetic::default(),
            &x,
            &mut sequences,
            &mut out,
        );
        Call {
            weights,
            x,
            out,
            memory,
            batch,
            done,
        }
    }

    #[test]
    fn launches_say_what_they_read_and_write() {
        let call = call([4, 6]);
        call.done.unwrap();
        let launches = call.batch.launches();
        // Eight products, two launches per sequence, and the output's product.
        assert_eq!(launches.len(), 13);
        let written = |at: usize| -> Vec<u64> {
            let (_, uses) = &launches[at];
            let uses = uses.iter().filter(|(_, mode)| *mode == Use::Write);
            uses.map(|(id, _)| *id).collect()
        };
        let reads = |at: usize, id: u64| launches[at].1.contains(&(id, Use::Read));
        let x = call.x.0.id();
        assert!((0..6).all(|at| reads(at, x)));
        // The decays and the gates read the two low-rank inputs.
        assert!(reads(6, written(3)[0]) && reads(7, written(4)[0]));
        let y = written(8)[0];
        for (sequence, at) in call.memory.iter().zip([8, 10]) {
            let [window, state, next_window, next_state] = sequence.each_ref().map(|b| b.0.id());
            assert_eq!(written(at), [y, next_state]);
            assert_eq!(written(at + 1), [next_window]);
            assert!(reads(at, window) && reads(at, state) && reads(at + 1, window));
            for product in [0, 1, 2, 5, 6, 7] {
                assert!(reads(at, written(product)[0]), "{product}");
            }
            for product in 0..3 {
                assert!(reads(at + 1, written(product)[0]), "{product}");
            }
            let w = &call.weights;
            assert!(
                [&w.conv, &w.decay, &w.bias, &w.norm]
                    .iter()
                    .all(|b| reads(at, b.0.id()))
            );
        }
        assert!(reads(12, y));
        assert_eq!(written(12), [call.out.0.id()]);
    }

    /// Also when it is the last product that fails.
    #[test]
    fn layers_that_fail_record_nothing() {
        let call = call([4, 7]);
        assert_matches!(call.done, Err(Error::Mismatch(_)));
        assert!(call.batch.steps.is_empty());
        assert_eq!(call.batch.launches(), []);
    }
}
