//! Delta attention.

use std::array;

use rheon_core::{Profile, QuantFormat, Result};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights,
        ExactDeltaAttention, check_delta,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    base::Matrix,
    element::Element,
    math::{dot, inverse_rms, sigmoid, silu},
};

pub struct Op {
    t: Element,
    params: DeltaParams,
    weights: Weights,
    arithmetic: DeltaArithmetic,
    x: Buffer,
    sequences: Vec<Sequence>,
    out: Buffer,
}

struct Weights {
    inputs: [Matrix; 6],
    f_b: Matrix,
    g_b: Matrix,
    o: Matrix,
    conv: Buffer,
    decay: Buffer,
    bias: Buffer,
    norm: Buffer,
}

/// The `f32` weights, read once per command.
struct Loaded {
    conv: Vec<f32>,
    decay: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
}

impl Op {
    pub fn run(self) -> Result<()> {
        let loaded = Loaded {
            conv: self.weights.conv.f32s(),
            decay: self.weights.decay.f32s(),
            bias: self.weights.bias.f32s(),
            norm: self.weights.norm.f32s(),
        };
        let sizes = (self.params.window().numel(), self.params.state().numel());
        let rows = Rows {
            t: self.t,
            hidden: self.params.hidden,
            x: &self.x,
            out: &self.out,
        };
        rows.through(&self.sequences, sizes, |x, window, state| {
            self.row(&loaded, x, window, state)
        })
    }

    /// One row through the layer, advancing its sequence's window and state.
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn row(&self, w: &Loaded, x: &[f32], window: &mut Vec<f32>, state: &mut [f32]) -> Vec<f32> {
        let (t, p, a) = (self.t, &self.params, &self.arithmetic);
        let width = p.width();
        let choices = [a.q, a.k, a.v, a.f_a, a.g_a, a.b];
        let [q, k, v, f_a, g_a, b] =
            array::from_fn(|at| self.weights.inputs[at].product(t, choices[at], x));

        // The window, then this row, through the convolution in tap order.
        window.extend([q, k, v].concat());
        let mixed: Vec<f32> = (0..3 * width)
            .map(|c| {
                let sum = (0..p.taps)
                    .map(|tap| window[tap * 3 * width + c] * w.conv[tap * 3 * width + c])
                    .reduce(|a, b| a + b);
                t.round(silu(sum.unwrap_or(0.0)))
            })
            .collect();
        window.drain(..3 * width);

        let decays = self.weights.f_b.product(t, a.f_b, &f_a);
        let gates = self.weights.g_b.product(t, a.g_b, &g_a);
        #[expect(clippy::cast_precision_loss, reason = "head widths are far below 2^24")]
        let dim = p.dim as f32;
        let mut out = Vec::with_capacity(width);
        for h in 0..p.heads {
            let head = |part: usize| &mixed[part * width + h * p.dim..][..p.dim];
            let unit = |x: &[f32], scale: f32| -> Vec<f32> {
                let inverse = (dot(x, x) + 1e-6).sqrt().recip();
                let round = |v| match a.profile {
                    Profile::Native => v,
                    Profile::Replay => t.round(v),
                };
                x.iter().map(|x| round((x * inverse) * scale)).collect()
            };
            let (q, k, v) = (
                unit(head(0), dim.sqrt().recip()),
                unit(head(1), 1.0),
                head(2),
            );
            let decay: Vec<f32> = (0..p.dim)
                .map(|i| {
                    let sum = decays[h * p.dim + i] + w.bias[h * p.dim + i];
                    (p.bound * sigmoid(w.decay[h] * sum)).exp()
                })
                .collect();
            let beta = t.round(sigmoid(b[h]));
            let state = &mut state[h * p.dim * p.dim..][..p.dim * p.dim];
            let y: Vec<f32> = state
                .chunks_exact_mut(p.dim)
                .zip(v)
                .map(|(row, v)| {
                    let mut stored = 0.0_f32;
                    for ((s, g), k) in row.iter_mut().zip(&decay).zip(&k) {
                        *s *= g;
                        stored += *s * k;
                    }
                    let error = (v - stored) * beta;
                    let mut y = 0.0_f32;
                    for ((s, k), q) in row.iter_mut().zip(&k).zip(&q) {
                        *s += k * error;
                        y += *s * q;
                    }
                    t.round(y)
                })
                .collect();
            let inverse = inverse_rms(&y, p.norm_eps);
            out.extend(y.iter().enumerate().map(|(i, y)| {
                t.round((w.norm[i] * (y * inverse)) * sigmoid(gates[h * p.dim + i]))
            }));
        }
        self.weights.o.product(t, a.o, &out)
    }
}

impl<Q: QuantFormat> DeltaAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_delta(params, weights, x, sequences, out)?;
        let (hidden, heads, width) = (params.hidden, params.heads, params.width());
        let w = weights;
        for m in [&w.q, &w.k, &w.v] {
            m.check(width, hidden)?;
        }
        w.b.check(heads, hidden)?;
        w.o.check(hidden, width)?;
        for (a, b) in [(&w.f_a, &w.f_b), (&w.g_a, &w.g_b)] {
            let rank = a.rows();
            a.check(rank, hidden)?;
            b.check(width, rank)?;
        }
        let a = arithmetic;
        for (m, choice) in [
            (&w.q, a.q),
            (&w.k, a.k),
            (&w.v, a.v),
            (&w.f_a, a.f_a),
            (&w.f_b, a.f_b),
            (&w.g_a, a.g_a),
            (&w.g_b, a.g_b),
            (&w.b, a.b),
            (&w.o, a.o),
        ] {
            m.check_arithmetic(t, choice)?;
        }
        batch.run(
            Command::Ssm(Box::new(Op {
                t,
                params: *params,
                weights: Weights {
                    inputs: [&w.q, &w.k, &w.v, &w.f_a, &w.g_a, &w.b].map(Matrix::clone),
                    f_b: w.f_b.clone(),
                    g_b: w.g_b.clone(),
                    o: w.o.clone(),
                    conv: w.conv.read_by(&mut uses),
                    decay: w.decay.read_by(&mut uses),
                    bias: w.bias.read_by(&mut uses),
                    norm: w.norm.read_by(&mut uses),
                },
                arithmetic: *arithmetic,
                x: x.read_by(&mut uses),
                sequences: (sequences.iter_mut())
                    .map(|s| Sequence::new(s, &mut uses))
                    .collect(),
                out: out.written_by(&mut uses),
            })),
            uses,
        );
        Ok(())
    }
}

/// A sequence's part of a step, as [`DeltaState`] says.
pub struct Sequence {
    rows: usize,
    window: Buffer,
    state: Buffer,
    slot: usize,
    next_window: Buffer,
    next_state: Buffer,
    every_row: bool,
}

impl Sequence {
    /// `s`, for a command that reads its window and state and writes the next ones: recorded in `uses`.
    pub fn new(s: &mut DeltaState<'_, Backend>, uses: &mut Uses) -> Self {
        Self {
            rows: s.rows,
            window: s.window.read_by(uses),
            state: s.state.read_by(uses),
            slot: s.slot,
            next_window: s.next_window.written_by(uses),
            next_state: s.next_state.written_by(uses),
            every_row: s.every_row,
        }
    }
}

/// A step's rows of activations in type `t`, `hidden` wide, and where their outputs go.
pub struct Rows<'a> {
    pub t: Element,
    pub hidden: usize,
    pub x: &'a Buffer,
    pub out: &'a Buffer,
}

impl Rows<'_> {
    /// Runs each sequence's rows in order through `row`, which advances the window and state, `sizes` long; writes the outputs and
    /// each sequence's next window and state.
    pub fn through(
        &self,
        sequences: &[Sequence],
        (window_len, state_len): (usize, usize),
        mut row: impl FnMut(&[f32], &mut Vec<f32>, &mut [f32]) -> Vec<f32>,
    ) -> Result<()> {
        let x = self.t.read(self.x);
        let mut rows = x.chunks_exact(self.hidden);
        let mut out = Vec::with_capacity(x.len());
        for sequence in sequences {
            let slot = |len: usize| sequence.slot * len..(sequence.slot + 1) * len;
            let mut window = self.t.read_part(&sequence.window, slot(window_len));
            let mut state = Element::F32.read_part(&sequence.state, slot(state_len));
            let (mut windows, mut states) = (Vec::new(), Vec::new());
            for x in rows.by_ref().take(sequence.rows) {
                out.extend(row(x, &mut window, &mut state));
                if sequence.every_row {
                    windows.extend_from_slice(&window);
                    states.extend_from_slice(&state);
                }
            }
            if !sequence.every_row {
                (windows, states) = (window, state);
            }
            self.t.write(&sequence.next_window, &windows)?;
            Element::F32.write(&sequence.next_state, &states)?;
        }
        self.t.write(self.out, &out)
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactDeltaAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
