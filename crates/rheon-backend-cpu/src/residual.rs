//! Residuals.

use rheon_core::{DType, Error, Result, TensorDesc, backend::DeviceBuffer as _, ir::Mix};
use rheon_layers_base::Add as _;
use rheon_layers_residual::{
    ExactResidual, HyperConnections, HyperParams, HyperWeights, Plain, PlainParams, PlainWeights,
    Residual, Streams,
};

use crate::{
    Backend, Batch, Buffer, Command,
    element::Element,
    math::{dot, inverse_rms, rms_norm, sigmoid, softmax},
};

pub enum Op {
    Start {
        t: Element,
        hidden: usize,
        streams: usize,
        x: Buffer,
        out: Buffer,
    },
    /// A plain sublayer's input: the normalized row.
    Norm {
        t: Element,
        eps: f32,
        weight: Buffer,
        x: Buffer,
        out: Buffer,
    },
    Split(Split),
    Expand(Expand),
    Merge {
        t: Element,
        params: HyperParams,
        weight: Buffer,
        streams: Buffer,
        out: Buffer,
    },
}

pub struct Split {
    t: Element,
    params: HyperParams,
    norm: Buffer,
    mix: Buffer,
    base: Buffer,
    scale: Buffer,
    streams: Buffer,
    input: Buffer,
    post: Buffer,
    comb: Buffer,
}

pub struct Expand {
    t: Element,
    params: HyperParams,
    streams: Buffer,
    output: Buffer,
    post: Buffer,
    comb: Buffer,
    next: Buffer,
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Start {
                t,
                hidden,
                streams,
                x,
                out,
            } => {
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(hidden)
                    .flat_map(|row| row.repeat(streams))
                    .collect();
                t.write(&out, &values)
            }
            Self::Norm {
                t,
                eps,
                weight,
                x,
                out,
            } => {
                let weight = weight.to_f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(weight.len())
                    .flat_map(|x| rms_norm(t, x, &weight, eps))
                    .collect();
                t.write(&out, &values)
            }
            Self::Split(split) => split.run(),
            Self::Expand(expand) => expand.run(),
            Self::Merge {
                t,
                params,
                weight,
                streams,
                out,
            } => {
                let weight = weight.to_f32s();
                #[expect(clippy::cast_precision_loss, reason = "a handful of streams")]
                let share = 1.0 / params.streams as f32;
                let (streams, width) = (t.read(&streams), params.streams * params.hidden);
                let values: Vec<f32> = streams
                    .chunks_exact(width)
                    .flat_map(|row| {
                        let merged: Vec<f32> = (0..params.hidden)
                            .map(|i| {
                                let column = row.iter().skip(i).step_by(params.hidden);
                                let sum = column.copied().reduce(|a, b| a + b).unwrap_or(0.0);
                                t.round(sum * share)
                            })
                            .collect();
                        rms_norm(t, &merged, &weight, params.norm_eps)
                    })
                    .collect();
                t.write(&out, &values)
            }
        }
    }
}

impl Split {
    fn run(self) -> Result<()> {
        let HyperParams {
            hidden,
            streams: s,
            norm_eps,
            mix_eps: eps,
            rounds,
            ..
        } = self.params;
        let norm = self.norm.to_f32s();
        let (mix, base, scale) = (
            self.mix.to_f32s(),
            self.base.to_f32s(),
            self.scale.to_f32s(),
        );
        let width = s * hidden;
        let (mut input, mut post, mut comb) = (Vec::new(), Vec::new(), Vec::new());
        for row in self.t.read(&self.streams).chunks_exact(width) {
            let inverse = inverse_rms(row, norm_eps);
            let z: Vec<f32> = row.iter().map(|x| x * inverse).collect();
            let mixes: Vec<f32> = mix
                .chunks_exact(width)
                .zip(&base)
                .enumerate()
                .map(|(i, (w, base))| dot(w, &z) * scale[(i / s).min(2)] + base)
                .collect();
            let pre: Vec<f32> = mixes[..s].iter().map(|&m| sigmoid(m) + eps).collect();
            post.extend(mixes[s..2 * s].iter().map(|&m| 2.0 * sigmoid(m)));
            comb.extend(balance(&mixes[2 * s..], s, eps, rounds));
            let collapsed: Vec<f32> = (0..hidden)
                .map(|i| {
                    let sum = pre
                        .iter()
                        .enumerate()
                        .map(|(s, pre)| pre * row[s * hidden + i])
                        .reduce(|a, b| a + b);
                    self.t.round(sum.unwrap_or(0.0))
                })
                .collect();
            input.extend(rms_norm(self.t, &collapsed, &norm, norm_eps));
        }
        self.t.write(&self.input, &input)?;
        Element::F32.write(&self.post, &post)?;
        Element::F32.write(&self.comb, &comb)
    }
}

/// The mixing matrix of one row: a softmax over each row, balanced by dividing columns, then rows and columns in
/// turn.
fn balance(mixes: &[f32], s: usize, eps: f32, rounds: usize) -> Vec<f32> {
    let mut comb: Vec<f32> = mixes
        .chunks_exact(s)
        .flat_map(|row| softmax(row).into_iter().map(|v| v + eps))
        .collect();
    let columns = |comb: &mut [f32]| {
        for j in 0..s {
            let sum: f32 = (0..s).map(|i| comb[i * s + j]).sum();
            for i in 0..s {
                comb[i * s + j] /= sum + eps;
            }
        }
    };
    columns(&mut comb);
    for _ in 1..rounds {
        for row in comb.chunks_exact_mut(s) {
            let sum: f32 = row.iter().sum();
            for v in row {
                *v /= sum + eps;
            }
        }
        columns(&mut comb);
    }
    comb
}

impl Expand {
    fn run(self) -> Result<()> {
        let (t, hidden, s) = (self.t, self.params.hidden, self.params.streams);
        let (streams, output) = (t.read(&self.streams), t.read(&self.output));
        let (post, comb) = (self.post.to_f32s(), self.comb.to_f32s());
        let mut next = Vec::with_capacity(streams.len());
        for (row, old) in streams.chunks_exact(s * hidden).enumerate() {
            let output = &output[row * hidden..][..hidden];
            let post = &post[row * s..][..s];
            let comb = &comb[row * s * s..][..s * s];
            for stream in 0..s {
                let weight = t.round(post[stream]);
                for i in 0..hidden {
                    let mixed = (0..s)
                        .map(|from| t.round(comb[from * s + stream]) * old[from * hidden + i])
                        .reduce(|a, b| a + b)
                        .unwrap_or(0.0);
                    next.push(t.round(t.round(weight * output[i]) + t.round(mixed)));
                }
            }
        }
        t.write(&self.next, &next)
    }
}

/// Checks that `buffer` holds `len` values of `f32`.
fn check_f32s(buffer: &Buffer, len: usize) -> Result<()> {
    TensorDesc::new(DType::F32, [len]).check_bytes(buffer.byte_len())
}

fn start(batch: &mut Batch, params: &impl Streams, x: &Buffer, streams: &Buffer) -> Result<()> {
    let t = Element::new(params.dtype())?;
    let rows = t.rows(x, params.hidden())?;
    params.streams(rows).check_bytes(streams.byte_len())?;
    batch.run(Command::Residual(Op::Start {
        t,
        hidden: params.hidden(),
        streams: params.count(),
        x: x.alias(),
        out: streams.alias(),
    }));
    Ok(())
}

impl Residual<Plain> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        weights: &PlainWeights<Self>,
        streams: &Buffer,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        Residual::<Plain>::merge(self, batch, params, &weights.norm, streams, input)?;
        Ok(Mix::Unit)
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let Mix::Unit = mix else {
            return Err(Error::Shape("a plain residual has no mix".into()));
        };
        let rows = params.rows(params.stream_rows(streams)?);
        rows.check_bytes(output.byte_len())?;
        self.add(batch, params.dtype, streams, output, next)
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        norm: &Buffer,
        streams: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        t.rows(streams, params.hidden)?;
        params
            .rows(params.stream_rows(streams)?)
            .check_bytes(out.byte_len())?;
        check_f32s(norm, params.hidden)?;
        batch.run(Command::Residual(Op::Norm {
            t,
            eps: params.norm_eps,
            weight: norm.alias(),
            x: streams.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<Plain> for Backend {}

impl Residual<HyperConnections> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        weights: &HyperWeights<Self>,
        streams: &Buffer,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(streams, params.streams * params.hidden)?;
        params.rows(rows).check_bytes(input.byte_len())?;
        check_f32s(&weights.norm, params.hidden)?;
        check_f32s(
            &weights.mix,
            params.mixes() * params.streams * params.hidden,
        )?;
        check_f32s(&weights.base, params.mixes())?;
        check_f32s(&weights.scale, 3)?;
        let post = rheon_core::Backend::alloc(self, &params.post(rows))?;
        let comb = rheon_core::Backend::alloc(self, &params.comb(rows))?;
        batch.run(Command::Residual(Op::Split(Split {
            t,
            params: *params,
            norm: weights.norm.alias(),
            mix: weights.mix.alias(),
            base: weights.base.alias(),
            scale: weights.scale.alias(),
            streams: streams.alias(),
            input: input.alias(),
            post: post.alias(),
            comb: comb.alias(),
        })));
        Ok(Mix::Buffers(vec![post, comb]))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(streams, params.streams * params.hidden)?;
        params.rows(rows).check_bytes(output.byte_len())?;
        params.streams(rows).check_bytes(next.byte_len())?;
        let Mix::Buffers(mix) = mix else {
            return Err(Error::Shape("a hyper-connection needs its mix".into()));
        };
        let [post, comb] = &mix[..] else {
            return Err(Error::Shape("a mix is its post and comb buffers".into()));
        };
        params.post(rows).check_bytes(post.byte_len())?;
        params.comb(rows).check_bytes(comb.byte_len())?;
        batch.run(Command::Residual(Op::Expand(Expand {
            t,
            params: *params,
            streams: streams.alias(),
            output: output.alias(),
            post: post.alias(),
            comb: comb.alias(),
            next: next.alias(),
        })));
        Ok(())
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(streams, params.streams * params.hidden)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        check_f32s(norm, params.hidden)?;
        batch.run(Command::Residual(Op::Merge {
            t,
            params: *params,
            weight: norm.alias(),
            streams: streams.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<HyperConnections> for Backend {}
