//! Delta attention.

use std::array;

use rheon_core::{DType, Error, QuantFormat, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_base::Linear;
use rheon_layers_ssm::{
    DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, ExactDeltaAttention,
};

use crate::{
    Backend, Batch, Buffer, Command,
    base::Matrix,
    element::Element,
    math::{inverse_rms, sigmoid, silu},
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

struct Sequence {
    rows: usize,
    window: Buffer,
    state: Buffer,
    next_window: Buffer,
    next_state: Buffer,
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
            conv: self.weights.conv.to_f32s(),
            decay: self.weights.decay.to_f32s(),
            bias: self.weights.bias.to_f32s(),
            norm: self.weights.norm.to_f32s(),
        };
        let x = self.t.read(&self.x);
        let mut rows = x.chunks_exact(self.params.hidden);
        let mut out = Vec::with_capacity(x.len());
        for sequence in &self.sequences {
            let mut window = self.t.read(&sequence.window);
            let mut state = sequence.state.to_f32s();
            for x in rows.by_ref().take(sequence.rows) {
                out.extend(self.row(&loaded, x, &mut window, &mut state));
            }
            self.t.write(&sequence.next_window, &window)?;
            Element::F32.write(&sequence.next_state, &state)?;
        }
        self.t.write(&self.out, &out)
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
                let inverse = inverse_rms(x, 1e-6 / dim);
                x.iter().map(|x| t.round((x * inverse) * scale)).collect()
            };
            let (q, k, v) = (
                unit(head(0), 1.0 / dim),
                unit(head(1), dim.sqrt().recip()),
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
        let t = Element::new(params.dtype)?;
        let (hidden, heads, dim, width) = (params.hidden, params.heads, params.dim, params.width());
        if width == 0 || params.taps == 0 {
            return Err(Error::Shape(format!("delta attention of {params:?}")));
        }
        let rows = t.rows(x, hidden)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        if sequences.iter().map(|s| s.rows).sum::<usize>() != rows {
            return Err(Error::Shape(format!(
                "sequences don't have {rows} rows in all"
            )));
        }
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
        for (buffer, len) in [
            (&w.conv, params.taps * 3 * width),
            (&w.decay, heads),
            (&w.bias, width),
            (&w.norm, dim),
        ] {
            TensorDesc::new(DType::F32, [len]).check_bytes(buffer.byte_len())?;
        }
        for s in &*sequences {
            for buffer in [s.window, &*s.next_window] {
                params.window().check_bytes(buffer.byte_len())?;
            }
            for buffer in [s.state, &*s.next_state] {
                params.state().check_bytes(buffer.byte_len())?;
            }
        }
        batch.run(Command::Ssm(Box::new(Op {
            t,
            params: *params,
            weights: Weights {
                inputs: [&w.q, &w.k, &w.v, &w.f_a, &w.g_a, &w.b].map(Matrix::clone),
                f_b: w.f_b.clone(),
                g_b: w.g_b.clone(),
                o: w.o.clone(),
                conv: w.conv.alias(),
                decay: w.decay.alias(),
                bias: w.bias.alias(),
                norm: w.norm.alias(),
            },
            arithmetic: *arithmetic,
            x: x.alias(),
            sequences: sequences
                .iter()
                .map(|s| Sequence {
                    rows: s.rows,
                    window: s.window.alias(),
                    state: s.state.alias(),
                    next_window: s.next_window.alias(),
                    next_state: s.next_state.alias(),
                })
                .collect(),
            out: out.alias(),
        })));
        Ok(())
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactDeltaAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
