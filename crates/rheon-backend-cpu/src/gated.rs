//! Gated delta attention.

use rheon_core::{Profile, QuantFormat, Result};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaState, ExactGatedDelta, GatedDelta, GatedDeltaArithmetic, GatedDeltaParams,
        GatedDeltaWeights, OutputGate, check_gated_delta,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    base::Matrix,
    element::Element,
    math::{dot, inverse_rms, rms_norm, sigmoid, silu, softplus},
    ssm::{Rows, Sequence},
};

pub struct Op {
    t: Element,
    params: GatedDeltaParams,
    weights: Weights,
    arithmetic: GatedDeltaArithmetic,
    x: Buffer,
    sequences: Vec<Sequence>,
    out: Buffer,
}

struct Weights {
    qkv: Matrix,
    z: Matrix,
    b: Matrix,
    a: Matrix,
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
        let (keys, channels) = (p.keys(), p.channels());
        let qkv = self.weights.qkv.product(t, a.qkv, x);
        let z = self.weights.z.product(t, a.z, x);
        let strengths = self.weights.b.product(t, a.b, x);
        let inputs = self.weights.a.product(t, a.a, x);
        let replay = |v: f32| match a.profile {
            Profile::Native => v,
            Profile::Replay => t.round(v),
        };

        // The window, then this row, through the convolution in tap order.
        window.extend(qkv);
        let mixed: Vec<f32> = (0..channels)
            .map(|c| {
                let sum = (0..p.taps)
                    .map(|tap| window[tap * channels + c] * w.conv[tap * channels + c])
                    .reduce(|a, b| a + b);
                t.round(silu(t.round(sum.unwrap_or(0.0))))
            })
            .collect();
        window.drain(..channels);

        // Each key head's q and k, divided by their length. Replay rounds as MLX does: the RMS norm, then the scale.
        #[expect(clippy::cast_precision_loss, reason = "head widths are far below 2^24")]
        let root = (p.key_dim as f32).sqrt();
        let unit = |x: &[f32], scale: f32| -> Vec<f32> {
            let inverse = (dot(x, x) + 1e-6).sqrt().recip();
            let unit = |x: f32| match a.profile {
                Profile::Native => (x * inverse) * scale,
                Profile::Replay => t.round(t.round(x * inverse * root) * t.round(scale / root)),
            };
            x.iter().map(|&x| unit(x)).collect()
        };
        let scale = root.recip();
        let heads = |part: usize, scale: f32| -> Vec<Vec<f32>> {
            (mixed[part * keys..][..keys].chunks_exact(p.key_dim))
                .map(|head| unit(head, scale))
                .collect()
        };
        let (q, k) = (heads(0, scale), heads(1, 1.0));
        let v = &mixed[2 * keys..];
        let group = p.value_heads / p.key_heads;

        let mut out = Vec::with_capacity(p.values());
        for h in 0..p.value_heads {
            let (q, k) = (&q[h / group], &k[h / group]);
            let v = &v[h * p.value_dim..][..p.value_dim];
            let decay = (-w.decay[h].exp() * replay(softplus(replay(inputs[h] + w.bias[h])))).exp();
            let beta = t.round(sigmoid(strengths[h]));
            let state = &mut state[h * p.value_dim * p.key_dim..][..p.value_dim * p.key_dim];
            let y: Vec<f32> = state
                .chunks_exact_mut(p.key_dim)
                .zip(v)
                .map(|(row, v)| {
                    let mut stored = 0.0_f32;
                    for (s, k) in row.iter_mut().zip(k) {
                        *s *= decay;
                        stored += *s * k;
                    }
                    let error = (v - stored) * beta;
                    let mut y = 0.0_f32;
                    for ((s, k), q) in row.iter_mut().zip(k).zip(q) {
                        *s += k * error;
                        y += *s * q;
                    }
                    t.round(y)
                })
                .collect();
            let normed = match a.profile {
                Profile::Native => rms_norm(t, &y, &w.norm, p.norm_eps),
                Profile::Replay => {
                    let inverse = inverse_rms(&y, p.norm_eps);
                    y.iter()
                        .zip(&w.norm)
                        .map(|(y, w)| t.round(w * (y * inverse)))
                        .collect()
                }
            };
            let z = &z[h * p.value_dim..][..p.value_dim];
            let gate = |z: f32| match p.gate {
                OutputGate::Silu => silu(z),
                OutputGate::Sigmoid => sigmoid(z),
            };
            out.extend(normed.iter().zip(z).map(|(n, z)| t.round(gate(*z) * n)));
        }
        self.weights.o.product(t, a.o, &out)
    }
}

impl<Q: QuantFormat> GatedDelta<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_gated_delta(params, weights, x, sequences, out)?;
        let (sizes, w, a) = (params, weights, arithmetic);
        for (m, rows, cols, choice) in [
            (&w.qkv, sizes.channels(), sizes.hidden, a.qkv),
            (&w.z, sizes.values(), sizes.hidden, a.z),
            (&w.b, sizes.value_heads, sizes.hidden, a.b),
            (&w.a, sizes.value_heads, sizes.hidden, a.a),
            (&w.o, sizes.hidden, sizes.values(), a.o),
        ] {
            m.check(rows, cols)?;
            m.check_arithmetic(t, choice)?;
        }
        batch.run(
            Command::GatedDelta(Box::new(Op {
                t,
                params: *params,
                weights: Weights {
                    qkv: w.qkv.clone(),
                    z: w.z.clone(),
                    b: w.b.clone(),
                    a: w.a.clone(),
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

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactGatedDelta<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
