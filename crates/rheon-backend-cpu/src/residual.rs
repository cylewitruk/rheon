//! Residuals.

use std::array;

use rheon_core::{DType, DeviceBuffer as _, Result, TensorDesc, ir::Mix};
use rheon_layers::{
    base::{Contribution, NormParams, RmsNormOnce as _, RmsNormOnceBack as _},
    residual::{
        ExactResidual, GatedParams, GatedStreams, GatedWeights, HyperConnections, HyperParams,
        HyperWeights, Merge, MixesFrom, NormRounding, Plain, PlainParams, PlainWeights, PreFrom,
        Residual, ResidualBack, Streams, WriteBack, check_enter, check_exit, check_gated,
        check_gated_exit, check_merge, check_start, check_unit, plain_exit, previous_pre,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    back::contribute,
    cores,
    element::Element,
    math::{dots, inverse_rms, rms_norm, rms_norm_once, sigmoid, silu, softmax},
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
    /// A [`GatedStreams`] mixer's rows, and how much of a sublayer's output each stream gets, if it injects.
    Mix(GatedMix),
    /// The streams after a [`GatedStreams`] sublayer.
    Inject {
        t: Element,
        params: GatedParams,
        streams: Buffer,
        output: Buffer,
        inject: Buffer,
        next: Buffer,
    },
    Merge {
        t: Element,
        params: HyperParams,
        weight: Buffer,
        streams: Buffer,
        /// The last sublayer's `pre`, if the streams join by it and there was one.
        pre: Option<Buffer>,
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
    /// Its own `pre`, which the next sublayer reads, if it reads the previous one's.
    pre: Option<Buffer>,
    /// The previous sublayer's `pre`, if it reads it and there was one.
    previous: Option<Buffer>,
}

pub struct GatedMix {
    t: Element,
    /// The type of the matrices.
    w: Element,
    params: GatedParams,
    norm: Buffer,
    down: Buffer,
    up: Buffer,
    inject: Option<(Buffer, Buffer)>,
    streams: Buffer,
    out: Buffer,
}

impl GatedMix {
    /// Each row's streams normed each on its own, `T(n · inverse RMS · w)`; the mean over streams of `T(T(sigmoid(up · T(silu(T(T(down ·
    /// n) / s))))) · n)`; and, if it injects, `T(2 · T(sigmoid(T(T(inject_k · n) / s))))` for each stream `k`. Products sum in `f32`, in
    /// order.
    fn run(self) -> Result<()> {
        let Self {
            t, w, params: p, ..
        } = self;
        let (norm, down, up) = (self.norm.f32s(), w.read(&self.down), w.read(&self.up));
        let inject = self.inject.as_ref().map(|(weights, _)| w.read(weights));
        let width = p.streams * p.hidden;
        #[expect(clippy::cast_precision_loss, reason = "a handful of streams")]
        let count = p.streams as f32;
        let (mut out, mut injected) = (Vec::new(), Vec::new());
        for row in t.read(&self.streams).chunks_exact(width) {
            let normed: Vec<f32> = (row.chunks_exact(p.hidden).zip(norm.chunks_exact(p.hidden)))
                .flat_map(|(x, w)| {
                    let inverse = inverse_rms(x, p.norm_eps);
                    x.iter().zip(w).map(move |(x, w)| t.round(x * inverse * w))
                })
                .collect();
            let low: Vec<f32> = (dots(down.chunks_exact(width), &normed).into_iter())
                .map(|v| t.round(silu(t.round(t.round(v) / count))))
                .collect();
            let gated: Vec<f32> = (dots(up.chunks_exact(p.rank), &low).into_iter())
                .zip(&normed)
                .map(|(v, n)| t.round(t.round(sigmoid(t.round(v))) * n))
                .collect();
            out.extend((0..p.hidden).map(|c| {
                let column = gated.iter().skip(c).step_by(p.hidden).copied();
                t.round(column.reduce(|a, b| a + b).unwrap_or(0.0) / count)
            }));
            if let Some(inject) = &inject {
                let products = dots(inject.chunks_exact(width), &normed);
                injected.extend(products.into_iter().map(|v| {
                    let k = t.round(sigmoid(t.round(t.round(v) / count)));
                    t.round(2.0 * k)
                }));
            }
        }
        t.write(&self.out, &out)?;
        match self.inject {
            Some((_, buffer)) => t.write(&buffer, &injected),
            None => Ok(()),
        }
    }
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
                let weight = weight.f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(weight.len())
                    .flat_map(|x| rms_norm(t, x, &weight, eps))
                    .collect();
                t.write(&out, &values)
            }
            Self::Split(split) => split.run(),
            Self::Expand(expand) => expand.run(),
            Self::Mix(mix) => mix.run(),
            Self::Inject {
                t,
                params,
                streams,
                output,
                inject,
                next,
            } => {
                let (streams, output, inject) =
                    (t.read(&streams), t.read(&output), t.read(&inject));
                let width = params.streams * params.hidden;
                let rows = streams
                    .chunks_exact(width)
                    .zip(output.chunks_exact(params.hidden));
                let values: Vec<f32> = rows
                    .zip(inject.chunks_exact(params.streams))
                    .flat_map(|((row, y), w)| {
                        let streams = row.chunks_exact(params.hidden).zip(w);
                        streams.flat_map(move |(stream, &w)| {
                            stream
                                .iter()
                                .zip(y)
                                .map(move |(x, y)| t.round(x + t.round(y * w)))
                        })
                    })
                    .collect();
                t.write(&next, &values)
            }
            Self::Merge {
                t,
                params,
                weight,
                streams,
                pre,
                out,
            } => merge(t, &params, &weight, &streams, pre.as_ref(), &out),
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
            arithmetic,
            ..
        } = self.params;
        let norm = self.norm.f32s();
        let (mix, base, scale) = (self.mix.f32s(), self.base.f32s(), self.scale.f32s());
        let previous = self.previous.as_ref().map(Buffer::f32s);
        let width = s * hidden;
        let streams = self.t.read(&self.streams);
        let rows: Vec<_> = streams.chunks_exact(width).enumerate().collect();
        let split = cores::flat_map(&rows, mix.len(), |(r, row)| {
            let inverse = inverse_rms(row, norm_eps);
            let z: Vec<f32> = row.iter().map(|x| x * inverse).collect();
            let from = match arithmetic.mixes {
                MixesFrom::Normed => &z[..],
                MixesFrom::Raw => row,
            };
            let mixes: Vec<f32> = dots(mix.chunks_exact(width), from)
                .into_iter()
                .zip(&base)
                .enumerate()
                .map(|(i, (product, base))| {
                    let mixed = match arithmetic.mixes {
                        MixesFrom::Normed => product,
                        MixesFrom::Raw => product * inverse,
                    };
                    mixed * scale[(i / s).min(2)] + base
                })
                .collect();
            let pre: Vec<f32> = mixes[..s].iter().map(|&m| sigmoid(m) + eps).collect();
            let post: Vec<f32> = mixes[s..2 * s].iter().map(|&m| 2.0 * sigmoid(m)).collect();
            let comb = balance(&mixes[2 * s..], s, eps, rounds);
            let reads = match (arithmetic.pre, &previous) {
                (PreFrom::Own, _) => pre.clone(),
                (PreFrom::Previous, Some(previous)) => previous[r * s..][..s].to_vec(),
                (PreFrom::Previous, None) => first_pre(s),
            };
            let collapsed = collapsed(self.t, row, &reads, hidden);
            let input = match arithmetic.norm {
                NormRounding::Twice => rms_norm(self.t, &collapsed, &norm, norm_eps),
                NormRounding::Once => rms_norm_once(self.t, &collapsed, &norm, norm_eps),
            };
            [[input, post, comb, pre]]
        });
        let [input, post, comb, own]: [Vec<f32>; 4] =
            array::from_fn(|at| split.iter().flat_map(|row| &row[at]).copied().collect());
        self.t.write(&self.input, &input)?;
        Element::F32.write(&self.post, &post)?;
        Element::F32.write(&self.comb, &comb)?;
        match &self.pre {
            Some(pre) => Element::F32.write(pre, &own),
            None => Ok(()),
        }
    }
}

/// Encodes into `out` the rows the head reads, joined from `streams` as `params` say, by the last sublayer's `pre` if they join by
/// it, then normed by `weight`.
fn merge(
    t: Element,
    params: &HyperParams,
    weight: &Buffer,
    streams: &Buffer,
    pre: Option<&Buffer>,
    out: &Buffer,
) -> Result<()> {
    let (weight, pre) = (weight.f32s(), pre.map(Buffer::f32s));
    #[expect(clippy::cast_precision_loss, reason = "a handful of streams")]
    let share = 1.0 / params.streams as f32;
    let (streams, width) = (t.read(streams), params.streams * params.hidden);
    let values: Vec<f32> = (streams.chunks_exact(width).enumerate())
        .flat_map(|(r, row)| {
            let merged: Vec<f32> = match (params.arithmetic.merge, &pre) {
                (Merge::Mean, _) => (0..params.hidden)
                    .map(|i| {
                        let column = row.iter().skip(i).step_by(params.hidden);
                        let sum = column.copied().reduce(|a, b| a + b).unwrap_or(0.0);
                        t.round(sum * share)
                    })
                    .collect(),
                (Merge::ByPre, Some(pre)) => {
                    let pre = &pre[r * params.streams..][..params.streams];
                    collapsed(t, row, pre, params.hidden)
                }
                (Merge::ByPre, None) => {
                    collapsed(t, row, &first_pre(params.streams), params.hidden)
                }
            };
            match params.arithmetic.norm {
                NormRounding::Twice => rms_norm(t, &merged, &weight, params.norm_eps),
                NormRounding::Once => rms_norm_once(t, &merged, &weight, params.norm_eps),
            }
        })
        .collect();
    t.write(out, &values)
}

/// The `pre` of a sublayer that reads the previous one's and comes first: `[1, 0, …, 0]` of `s` streams.
fn first_pre(s: usize) -> Vec<f32> {
    (0..s).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect()
}

/// `T(Σ pre[s] · stream[s])` of each of a row's `hidden` channels, in stream order, in `f32`.
fn collapsed(t: Element, row: &[f32], pre: &[f32], hidden: usize) -> Vec<f32> {
    (0..hidden)
        .map(|i| {
            let sum = (pre.iter().enumerate())
                .map(|(s, pre)| pre * row[s * hidden + i])
                .reduce(|a, b| a + b);
            t.round(sum.unwrap_or(0.0))
        })
        .collect()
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
        let (post, comb) = (self.post.f32s(), self.comb.f32s());
        let rows: Vec<_> = streams.chunks_exact(s * hidden).enumerate().collect();
        let next = cores::flat_map(
            &rows,
            s.saturating_mul(s).saturating_mul(hidden),
            |(row, old)| {
                let mut next = Vec::with_capacity(old.len());
                let output = &output[row * hidden..][..hidden];
                let post = &post[row * s..][..s];
                let comb = &comb[row * s * s..][..s * s];
                let once = self.params.arithmetic.write_back == WriteBack::Once;
                // Rounded to `T` unless the write-back rounds once.
                let part = |v: f32| if once { v } else { t.round(v) };
                for stream in 0..s {
                    let weight = part(post[stream]);
                    for i in 0..hidden {
                        let mixed = (0..s)
                            .map(|from| part(comb[from * s + stream]) * old[from * hidden + i])
                            .reduce(|a, b| a + b)
                            .unwrap_or(0.0);
                        next.push(t.round(part(weight * output[i]) + part(mixed)));
                    }
                }
                next
            },
        );
        t.write(&self.next, &next)
    }
}

fn start(batch: &mut Batch, params: &impl Streams, x: &Buffer, streams: &mut Buffer) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(params.dtype())?;
    check_start(params, x, streams)?;
    batch.run(
        Command::Residual(Op::Start {
            t,
            hidden: params.hidden(),
            streams: params.count(),
            x: x.read_by(&mut uses),
            out: streams.written_by(&mut uses),
        }),
        uses,
    );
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
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        Residual::<Plain>::merge(self, batch, params, &weights.norm, streams, None, input)?;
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
        plain_exit(self, batch, params, [streams, output], mix, next)
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        norm: &Buffer,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        check_merge(params, norm, streams, out)?;
        if params.rounding == NormRounding::Once {
            let norms = NormParams {
                dtype: params.dtype,
                width: params.hidden,
                eps: params.norm_eps,
            };
            return self.rms_norm_once(batch, &norms, Some(norm), streams, out);
        }
        let t = Element::new(params.dtype)?;
        batch.run(
            Command::Residual(Op::Norm {
                t,
                eps: params.norm_eps,
                weight: norm.read_by(&mut uses),
                x: streams.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<Plain> for Backend {}

impl ResidualBack<Plain> for Backend {
    fn start_back(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        dstreams: &Buffer,
        mut dx: Contribution<'_, Self>,
    ) -> Result<()> {
        // One stream: its gradient is the row's.
        TensorDesc::count_rows(DType::F32, params.hidden, dstreams.byte_len())?;
        contribute(batch, dstreams, &mut dx)
    }

    fn enter_back(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        weights: &PlainWeights<Self>,
        streams: &Buffer,
        dinput: Option<&Buffer>,
        dmix: Option<&Mix<Self>>,
        dstreams: Contribution<'_, Self>,
    ) -> Result<()> {
        dmix.map_or(Ok(()), check_unit)?;
        if let Some(dinput) = dinput {
            return self.merge_back(batch, params, &weights.norm, streams, dinput, dstreams);
        }
        // Nothing reached its input: a zero, which adds nothing.
        if dstreams.add {
            return Ok(());
        }
        let rows = params.stream_rows(streams)?;
        batch.write_f32s(dstreams.out, vec![0.0; rows * params.hidden])
    }

    fn exit_back(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        _: [Option<&Buffer>; 2],
        mix: &Mix<Self>,
        dnext: &Buffer,
        mut gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<Mix<Self>> {
        check_unit(mix)?;
        TensorDesc::count_rows(DType::F32, params.hidden, dnext.byte_len())?;
        // The next streams are the sum of both.
        for gradient in gradients.iter_mut().flatten() {
            contribute(batch, dnext, gradient)?;
        }
        Ok(Mix::Unit)
    }

    /// Either rounding's backward is the norm's, which passes rounding through.
    fn merge_back(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        norm: &Buffer,
        streams: &Buffer,
        dout: &Buffer,
        dstreams: Contribution<'_, Self>,
    ) -> Result<()> {
        let norms = NormParams {
            dtype: params.dtype,
            width: params.hidden,
            eps: params.norm_eps,
        };
        TensorDesc::new(DType::F32, [params.hidden]).check_bytes(norm.byte_len())?;
        self.rms_norm_once_back(batch, &norms, Some(norm), streams, dout, dstreams)
    }
}

impl Residual<GatedStreams> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        start(batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        weights: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let rows = check_gated(params, weights, true, streams, input)?;
        let mut inject = rheon_core::Backend::alloc_unset(self, &params.inject(rows))?;
        mix(batch, params, weights, streams, input, Some(&mut inject))?;
        Ok(Mix::Buffers(vec![inject]))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let (_, inject) = check_gated_exit::<Self>(params, streams, output, mix, next)?;
        batch.run(
            Command::Residual(Op::Inject {
                t,
                params: *params,
                streams: streams.read_by(&mut uses),
                output: output.read_by(&mut uses),
                inject: inject.read_by(&mut uses),
                next: next.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &GatedParams,
        last: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_gated(params, last, false, streams, out)?;
        mix(batch, params, last, streams, out, None)
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<GatedStreams> for Backend {}

/// Encodes a [`GatedStreams`] mixer, whose sizes are checked, and how much each stream gets into `inject`, if given.
fn mix(
    batch: &mut Batch,
    params: &GatedParams,
    weights: &GatedWeights<Backend>,
    streams: &Buffer,
    out: &mut Buffer,
    inject: Option<&mut Buffer>,
) -> Result<()> {
    let mut uses = Uses::default();
    let (t, w) = (Element::new(params.dtype)?, Element::new(weights.stored)?);
    let inject = weights.inject.as_ref().zip(inject);
    batch.run(
        Command::Residual(Op::Mix(GatedMix {
            t,
            w,
            params: *params,
            norm: weights.norm.read_by(&mut uses),
            down: weights.down.read_by(&mut uses),
            up: weights.up.read_by(&mut uses),
            inject: inject
                .map(|(weights, out)| (weights.read_by(&mut uses), out.written_by(&mut uses))),
            streams: streams.read_by(&mut uses),
            out: out.written_by(&mut uses),
        })),
        uses,
    );
    Ok(())
}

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
        previous: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = check_enter(params, weights, streams, input)?;
        let reads = params.arithmetic.pre == PreFrom::Previous;
        let previous = if reads {
            previous_pre(params, rows, previous)?
        } else {
            None
        };
        let carries = params.arithmetic.carries_pre();
        let mut post = rheon_core::Backend::alloc(self, &params.post(rows))?;
        let mut comb = rheon_core::Backend::alloc(self, &params.comb(rows))?;
        let mut pre = carries
            .then(|| rheon_core::Backend::alloc(self, &params.post(rows)))
            .transpose()?;
        batch.run(
            Command::Residual(Op::Split(Split {
                t,
                params: *params,
                norm: weights.norm.read_by(&mut uses),
                mix: weights.mix.read_by(&mut uses),
                base: weights.base.read_by(&mut uses),
                scale: weights.scale.read_by(&mut uses),
                streams: streams.read_by(&mut uses),
                input: input.written_by(&mut uses),
                post: post.written_by(&mut uses),
                comb: comb.written_by(&mut uses),
                pre: pre.as_mut().map(|pre| pre.written_by(&mut uses)),
                previous: previous.map(|previous| previous.read_by(&mut uses)),
            })),
            uses,
        );
        Ok(Mix::Buffers([post, comb].into_iter().chain(pre).collect()))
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let (_, [post, comb]) = check_exit(params, streams, output, mix, next)?;
        batch.run(
            Command::Residual(Op::Expand(Expand {
                t,
                params: *params,
                streams: streams.read_by(&mut uses),
                output: output.read_by(&mut uses),
                post: post.read_by(&mut uses),
                comb: comb.read_by(&mut uses),
                next: next.written_by(&mut uses),
            })),
            uses,
        );
        Ok(())
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        previous: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = check_merge(params, norm, streams, out)?;
        let by_pre = params.arithmetic.merge == Merge::ByPre;
        let pre = if by_pre {
            previous_pre(params, rows, previous)?
        } else {
            None
        };
        batch.run(
            Command::Residual(Op::Merge {
                t,
                params: *params,
                weight: norm.read_by(&mut uses),
                streams: streams.read_by(&mut uses),
                pre: pre.map(|pre| pre.read_by(&mut uses)),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<HyperConnections> for Backend {}
