//! Gated delta attention.

use rheon_core::{Batch as _, DType, Dense, Profile, Result, TensorDesc, backend::Backend as _};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaState, ExactGatedDelta, GatedDelta, GatedDeltaArithmetic, GatedDeltaParams,
        GatedDeltaWeights, OutputGate, check_gated_delta,
    },
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, constant, view},
    conv::{Windows, kept_rows},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// One sequence's part of the step's products, as views.
struct Rows {
    qkv: View,
    z: View,
    strengths: View,
    inputs: View,
    out: View,
}

/// The unit vectors' factors: `√D`, then `q`'s and `k`'s scale, as the kernel takes them.
fn factors(params: &GatedDeltaParams, profile: Profile) -> [f32; 4] {
    #[expect(clippy::cast_precision_loss, reason = "head widths are far below 2^24")]
    let root = (params.key_dim as f32).sqrt();
    let scale = root.recip();
    match profile {
        Profile::Native => [root, scale, 1.0, 0.0],
        Profile::Replay => {
            let t = params.dtype;
            [root, t.round(scale / root), t.round(1.0 / root), 0.0]
        }
    }
}

/// Records one sequence's rows: its outputs and state, then its window.
///
/// # Safety
///
/// The views must hold the sequence's rows, and the call must have been checked.
unsafe fn sequence(
    backend: &Backend,
    batch: &mut Batch,
    params: &GatedDeltaParams,
    weights: &GatedDeltaWeights<Matrix, Backend>,
    profile: Profile,
    state: &DeltaState<'_, Backend>,
    rows: Rows,
) -> Result<()> {
    let p = params;
    let scalar = Scalar::new(p.dtype)?;
    let (channels, reach) = (p.channels(), p.taps - 1);
    let launch = Launch {
        kernel: Kernel::new(
            Family::Ssm,
            "gated_delta",
            &[
                scalar.to_string(),
                p.key_dim.to_string(),
                p.value_dim.to_string(),
            ],
        ),
        grid: Grid::Groups([p.value_heads, 1, 1]),
        group: [32, 32, 1],
    };
    let window = view(state.window).skip(p.dtype, state.slot * p.window().numel());
    let inputs = [
        rows.qkv.clone(),
        rows.z,
        rows.strengths,
        rows.inputs,
        window.clone(),
        view(&weights.conv),
        view(&weights.decay),
        view(&weights.bias),
        view(&weights.norm),
        view(state.state).skip(DType::F32, state.slot * p.state().numel()),
    ];
    let mut arguments = Arguments::default();
    for (index, input) in inputs.into_iter().enumerate() {
        arguments = arguments.buffer(index, input, Use::Read);
    }
    let sizes = [p.key_heads, p.value_heads, state.rows, p.taps].map(constant);
    let [key_heads, value_heads, count, taps] = sizes;
    let factors: Vec<u8> = factors(p, profile)
        .iter()
        .flat_map(|f| f.to_ne_bytes())
        .collect();
    let arguments = arguments
        .buffer(10, rows.out, Use::Write)
        .buffer(11, view(state.next_state), Use::Write)
        .constant(12, key_heads?.to_ne_bytes())
        .constant(13, value_heads?.to_ne_bytes())
        .constant(14, count?.to_ne_bytes())
        .constant(15, taps?.to_ne_bytes())
        .constant(16, p.norm_eps.to_ne_bytes())
        .constant(17, i32::from(state.every_row).to_ne_bytes())
        .constant(18, i32::from(profile == Profile::Replay).to_ne_bytes())
        .constant(19, i32::from(p.gate == OutputGate::Sigmoid).to_ne_bytes())
        .bytes(20, factors);
    // SAFETY: as for this function; the kernel writes the sequence's rows of `out` and its next states.
    unsafe { base::launch(backend, batch, &launch, arguments) }?;
    let windows = Windows {
        window,
        rows: rows.qkv,
        next: view(state.next_window),
        count: state.rows,
        every_row: state.every_row,
    };
    // SAFETY: as for this function: the window holds `taps - 1` rows of `q | k | v`, as does each slot of the next.
    unsafe { kept_rows(backend, batch, p.dtype, [channels, reach], windows) }
}

impl<Q: Format> GatedDelta<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn gated_delta(
        &self,
        batch: &mut Batch,
        params: &GatedDeltaParams,
        weights: &GatedDeltaWeights<Matrix, Self>,
        arithmetic: &GatedDeltaArithmetic,
        x: &Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let p = params;
        let dtype = p.dtype;
        Scalar::new(dtype)?;
        let rows = check_gated_delta(p, weights, x, sequences, out)?;
        let w = weights;
        for matrix in [&w.qkv, &w.z, &w.b, &w.a, &w.o] {
            Q::check(matrix)?;
        }
        let alloc = |width| self.alloc(&TensorDesc::new(dtype, [rows, width]));
        let (qkv, z, strengths, inputs, y) = (
            alloc(p.channels())?,
            alloc(p.values())?,
            alloc(p.value_heads)?,
            alloc(p.value_heads)?,
            alloc(p.values())?,
        );
        let a = arithmetic;
        let products = [
            (&w.qkv, a.qkv, x, &qkv, [p.channels(), p.hidden]),
            (&w.z, a.z, x, &z, [p.values(), p.hidden]),
            (&w.b, a.b, x, &strengths, [p.value_heads, p.hidden]),
            (&w.a, a.a, x, &inputs, [p.value_heads, p.hidden]),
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
                    qkv: part(&qkv, p.channels()),
                    z: part(&z, p.values()),
                    strengths: part(&strengths, p.value_heads),
                    inputs: part(&inputs, p.value_heads),
                    out: part(&y, p.values()),
                };
                // SAFETY: the buffers hold the rows of all sequences, and the call is checked.
                unsafe { sequence(self, batch, p, w, a.profile, state, rows) }?;
                at += state.rows;
            }
            product(batch, &w.o, a.o, &y, &*out, [p.hidden, p.values()])
        })
    }
}

/// Rows are run in order, one sequence apart from another, and dense products of a row don't depend on the others.
impl ExactGatedDelta<Dense> for Backend {}
