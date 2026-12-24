//! Recurrent layers, delta attention (KDA) and gated delta attention: the projections as products over every row, then for each
//! sequence a convolution over its rows in order and the recurrence over them, then the output projection. Native arithmetic only.

use std::sync::Arc;

use rheon_core::{
    Error, QuantFormat, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::{
    base::{KeptTensor, Linear},
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights,
        ExactDeltaAttention, ExactGatedDelta, GatedDelta, GatedDeltaArithmetic, GatedDeltaParams,
        GatedDeltaWeights, OutputGate, ShortConv, ShortConvParams, check_delta, check_gated_delta,
        check_short_conv,
    },
};

use crate::{
    Backend, Batch, Buffer,
    base::{
        Element, Family, OperandError, kernel, launch_over, native, product_launch, project,
        record, u64_of,
    },
    kernels::{Arg, Launch},
    matrix::Matrix,
    queue::copy,
};

const CONV: Family = Family::new("conv_f32", "conv_bf16");
const DELTA: Family = Family::new("delta_f32", "delta_bf16");
const GATED: Family = Family::new("gated_f32", "gated_bf16");

/// The recurrent head sizes exceed the CUDA kernel width.
#[derive(Debug, thiserror::Error)]
pub enum RecurrentError {
    /// The delta head is too wide.
    #[error("delta head width {width} exceeds 512")]
    Delta {
        /// Row width.
        width: usize,
    },
    /// The key or value head is too wide.
    #[error("gated delta head widths {key} and {value} exceed the limit of 512")]
    Gated {
        /// Key head width.
        key: usize,
        /// Value head width.
        value: usize,
    },
}

/// The widest head the recurrence kernels hold.
const MAX_DIM: usize = 512;

/// What a recurrent layer's sequences share: the parts of the projection, `widths` wide each, as buffers of every row.
struct Parts<'a> {
    t: Element,
    buffers: [Option<&'a Buffer>; 3],
    widths: [usize; 3],
    channels: usize,
    taps: usize,
    round_sum: bool,
}

impl Backend {
    /// The convolution of one sequence's `rows` rows, from row `first` of every row: the window from its slot, kept in `window` and
    /// written to the next windows, the convolved rows into `mixed`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a step")]
    fn convolve(
        &self,
        batch: &mut Batch,
        parts: &Parts<'_>,
        weights: &Buffer,
        sequence: &DeltaState<'_, Self>,
        window_desc: &TensorDesc,
        first: usize,
        mixed: &Buffer,
    ) -> Result<Buffer> {
        let (t, size) = (parts.t, parts.t.dtype().size_bytes());
        let window_len = window_desc.checked_byte_len().unwrap_or(0);
        let window = self.alloc_unset(window_desc)?;
        copy(
            &mut batch.steps,
            sequence.window,
            sequence.slot * window_len,
            &window,
            0,
            window_len,
        );
        let mut args: Vec<Arg> = parts
            .buffers
            .iter()
            .zip(parts.widths)
            .map(|(buffer, width)| match buffer {
                Some(buffer) => Arg::At(Arc::clone(&buffer.0), first * width * size),
                None => Arg::Null,
            })
            .collect();
        args.extend(parts.widths.map(|w| Arg::U64(u64_of(w))));
        args.extend([
            Arg::In(Arc::clone(&weights.0)),
            Arg::Out(Arc::clone(&window.0)),
            if sequence.every_row {
                Arg::Out(Arc::clone(&sequence.next_window.0))
            } else {
                Arg::Null
            },
            Arg::OutAt(Arc::clone(&mixed.0), first * parts.channels * size),
            Arg::U64(u64_of(sequence.rows)),
            Arg::U64(u64_of(parts.channels)),
            Arg::U64(u64_of(parts.taps)),
            Arg::U32(u32::from(parts.round_sum)),
            Arg::U32(u32::from(sequence.every_row)),
        ]);
        let launch = Launch::over(
            &self.device,
            kernel(self, t.kernel(CONV))?,
            u64_of(parts.channels),
            args,
        )?;
        record(batch, launch);
        Ok(window)
    }

    /// The state of one sequence, from its slot, to be kept in place.
    fn working_state(
        &self,
        batch: &mut Batch,
        sequence: &DeltaState<'_, Self>,
        state_desc: &TensorDesc,
    ) -> Result<Buffer> {
        let len = state_desc.checked_byte_len().unwrap_or(0);
        let state = self.alloc_unset(state_desc)?;
        copy(
            &mut batch.steps,
            sequence.state,
            sequence.slot * len,
            &state,
            0,
            len,
        );
        Ok(state)
    }

    /// After a sequence's rows: the window and state in slot 0 of the next ones, unless every row wrote its own.
    fn keep_last(
        batch: &mut Batch,
        sequence: &DeltaState<'_, Self>,
        [window, state]: [&Buffer; 2],
        [window_len, state_len]: [usize; 2],
    ) {
        if !sequence.every_row {
            copy(
                &mut batch.steps,
                window,
                0,
                sequence.next_window,
                0,
                window_len,
            );
            copy(
                &mut batch.steps,
                state,
                0,
                sequence.next_state,
                0,
                state_len,
            );
        }
    }
}

impl<Q: QuantFormat> DeltaAttention<Q> for Backend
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
        let t = Element::new(params.dtype)?;
        let rows = check_delta(params, weights, x, sequences, out)?;
        native(arithmetic.profile, OperandError::ReplayRecurrent)?;
        let (p, w, a) = (params, weights, arithmetic);
        let width = p.width();
        for m in [&w.q, &w.k, &w.v] {
            m.check(width, p.hidden)?;
        }
        w.b.check(p.heads, p.hidden)?;
        w.o.check(p.hidden, width)?;
        for (low, up) in [(&w.f_a, &w.f_b), (&w.g_a, &w.g_b)] {
            low.check(low.rows(), p.hidden)?;
            up.check(width, low.rows())?;
        }
        if p.dim > MAX_DIM {
            return Err(Error::capability(RecurrentError::Delta { width: p.dim }));
        }
        let (window_desc, state_desc) = (p.window(), p.state());
        let lens = [&window_desc, &state_desc].map(|d| d.checked_byte_len().unwrap_or(0));
        batch.atomically(|batch| {
            let q = project(self, batch, t, a.q, &w.q, x, rows)?;
            let k = project(self, batch, t, a.k, &w.k, x, rows)?;
            let v = project(self, batch, t, a.v, &w.v, x, rows)?;
            let f_a = project(self, batch, t, a.f_a, &w.f_a, x, rows)?;
            let g_a = project(self, batch, t, a.g_a, &w.g_a, x, rows)?;
            let b = project(self, batch, t, a.b, &w.b, x, rows)?;
            let decays = project(self, batch, t, a.f_b, &w.f_b, &f_a, rows)?;
            let gates = project(self, batch, t, a.g_b, &w.g_b, &g_a, rows)?;
            let mixed = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, 3 * width]))?;
            let normed = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, width]))?;
            let parts = Parts {
                t,
                buffers: [Some(&q), Some(&k), Some(&v)],
                widths: [width; 3],
                channels: 3 * width,
                taps: p.taps,
                round_sum: false,
            };
            let size = t.dtype().size_bytes();
            let mut first = 0;
            for sequence in sequences.iter() {
                let window = self.convolve(
                    batch,
                    &parts,
                    &w.conv,
                    sequence,
                    &window_desc,
                    first,
                    &mixed,
                )?;
                let state = self.working_state(batch, sequence, &state_desc)?;
                let at = |width: usize| first * width * size;
                let launch = Launch::blocks(
                    &self.device,
                    kernel(self, t.kernel(DELTA))?,
                    u64_of(p.heads),
                    u32::try_from(p.dim).unwrap_or(u32::MAX),
                    vec![
                        Arg::At(Arc::clone(&mixed.0), at(3 * width)),
                        Arg::At(Arc::clone(&decays.0), at(width)),
                        Arg::At(Arc::clone(&gates.0), at(width)),
                        Arg::At(Arc::clone(&b.0), at(p.heads)),
                        Arg::In(Arc::clone(&w.decay.0)),
                        Arg::In(Arc::clone(&w.bias.0)),
                        Arg::In(Arc::clone(&w.norm.0)),
                        Arg::Out(Arc::clone(&state.0)),
                        if sequence.every_row {
                            Arg::Out(Arc::clone(&sequence.next_state.0))
                        } else {
                            Arg::Null
                        },
                        Arg::OutAt(Arc::clone(&normed.0), at(width)),
                        Arg::U64(u64_of(sequence.rows)),
                        Arg::U64(u64_of(p.heads)),
                        Arg::U64(u64_of(p.dim)),
                        Arg::F32(p.bound),
                        Arg::F32(p.norm_eps),
                        Arg::U32(u32::from(sequence.every_row)),
                    ],
                )?;
                record(batch, launch);
                Self::keep_last(batch, sequence, [&window, &state], lens);
                first += sequence.rows;
            }
            let args = [Arg::In(Arc::clone(&normed.0)), Arg::Out(Arc::clone(&out.0))];
            let launch = product_launch(self, batch, t, a.o, false, &w.o, None, args, rows)?;
            record(batch, launch);
            Ok(())
        })
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactDeltaAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

impl<Q: QuantFormat> GatedDelta<Q> for Backend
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
        let t = Element::new(params.dtype)?;
        let rows = check_gated_delta(params, weights, x, sequences, out)?;
        native(arithmetic.profile, OperandError::ReplayRecurrent)?;
        let (p, w, a) = (params, weights, arithmetic);
        for (m, height, width) in [
            (&w.qkv, p.channels(), p.hidden),
            (&w.z, p.values(), p.hidden),
            (&w.b, p.value_heads, p.hidden),
            (&w.a, p.value_heads, p.hidden),
            (&w.o, p.hidden, p.values()),
        ] {
            m.check(height, width)?;
        }
        if p.key_dim > MAX_DIM || p.value_dim > MAX_DIM {
            return Err(Error::capability(RecurrentError::Gated {
                key: p.key_dim,
                value: p.value_dim,
            }));
        }
        let (window_desc, state_desc) = (p.window(), p.state());
        let lens = [&window_desc, &state_desc].map(|d| d.checked_byte_len().unwrap_or(0));
        batch.atomically(|batch| {
            let qkv = project(self, batch, t, a.qkv, &w.qkv, x, rows)?;
            let z = project(self, batch, t, a.z, &w.z, x, rows)?;
            let strengths = project(self, batch, t, a.b, &w.b, x, rows)?;
            let inputs = project(self, batch, t, a.a, &w.a, x, rows)?;
            let mixed = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, p.channels()]))?;
            let gated = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, p.values()]))?;
            let parts = Parts {
                t,
                buffers: [Some(&qkv), None, None],
                widths: [p.channels(), 0, 0],
                channels: p.channels(),
                taps: p.taps,
                round_sum: true,
            };
            let size = t.dtype().size_bytes();
            let mut first = 0;
            for sequence in sequences.iter() {
                let window = self.convolve(
                    batch,
                    &parts,
                    &w.conv,
                    sequence,
                    &window_desc,
                    first,
                    &mixed,
                )?;
                let state = self.working_state(batch, sequence, &state_desc)?;
                let at = |width: usize| first * width * size;
                let launch = Launch::blocks(
                    &self.device,
                    kernel(self, t.kernel(GATED))?,
                    u64_of(p.value_heads),
                    u32::try_from(p.value_dim).unwrap_or(u32::MAX),
                    vec![
                        Arg::At(Arc::clone(&mixed.0), at(p.channels())),
                        Arg::At(Arc::clone(&z.0), at(p.values())),
                        Arg::At(Arc::clone(&strengths.0), at(p.value_heads)),
                        Arg::At(Arc::clone(&inputs.0), at(p.value_heads)),
                        Arg::In(Arc::clone(&w.decay.0)),
                        Arg::In(Arc::clone(&w.bias.0)),
                        Arg::In(Arc::clone(&w.norm.0)),
                        Arg::Out(Arc::clone(&state.0)),
                        if sequence.every_row {
                            Arg::Out(Arc::clone(&sequence.next_state.0))
                        } else {
                            Arg::Null
                        },
                        Arg::OutAt(Arc::clone(&gated.0), at(p.values())),
                        Arg::U64(u64_of(sequence.rows)),
                        Arg::U64(u64_of(p.key_heads)),
                        Arg::U64(u64_of(p.value_heads)),
                        Arg::U64(u64_of(p.key_dim)),
                        Arg::U64(u64_of(p.value_dim)),
                        Arg::F32(p.norm_eps),
                        Arg::U32(u32::from(sequence.every_row)),
                        Arg::U32(u32::from(p.gate == OutputGate::Sigmoid)),
                    ],
                )?;
                record(batch, launch);
                Self::keep_last(batch, sequence, [&window, &state], lens);
                first += sequence.rows;
            }
            let args = [Arg::In(Arc::clone(&gated.0)), Arg::Out(Arc::clone(&out.0))];
            let launch = product_launch(self, batch, t, a.o, false, &w.o, None, args, rows)?;
            record(batch, launch);
            Ok(())
        })
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactGatedDelta<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

impl ShortConv for Backend {
    fn short_conv(
        &self,
        batch: &mut Batch,
        p: &ShortConvParams,
        weight: &Buffer,
        x: &Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        check_short_conv::<Self>(p, weight, x, sequences, out)?;
        let t = Element::new(p.dtype)?;
        let size = p.channels * p.dtype.size_bytes();
        let reach = p.reach()?;
        let family = Family::new("short_conv_f32", "short_conv_bf16");
        batch.atomically(|batch| {
            let mut offset = 0;
            for s in sequences {
                let mut args = vec![
                    Arg::input(weight),
                    Arg::input(x).shifted(offset),
                    Arg::input(s.kept).shifted(s.slot * reach * size),
                    Arg::output(s.next),
                    Arg::output(out).shifted(offset),
                ];
                args.extend(
                    [s.rows, p.channels, p.taps, p.dilation, reach].map(|n| Arg::U64(u64_of(n))),
                );
                args.push(Arg::U32(u32::from(s.every_row)));
                record(batch, launch_over(self, t, family, p.channels, args)?);
                offset += s.rows * size;
            }
            Ok(())
        })
    }
}
