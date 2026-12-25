//! Hashed n-gram ids, and each stream gated by a key of its own.

use std::sync::Arc;

use rheon_core::{
    DType, Result, TensorDesc,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
};
use rheon_layers::{
    base::KeptTensor,
    embed::{
        GateParams, KeyedGate, KeyedParams, NGramHash, NGramIds, StreamGate, check_keyed_gate,
        check_ngram_ids, check_stream_gate,
    },
};

use crate::{
    Backend, Batch, Buffer,
    dispatch::{Check, Kernel, activation, dispatch, kind, owns, read, table, word, write},
};
use rheon_core::ir::Mix;
use rheon_layers::{
    base::{NormParams, RmsNorm as _, RmsNormOnce as _},
    residual::{
        GatedParams, GatedStreams, GatedWeights, HyperConnections, HyperParams, HyperWeights,
        Merge, MixesFrom, NormRounding, PreFrom, Residual, Streams, WriteBack, check_enter,
        check_exit, check_gated, check_gated_exit, check_merge, check_start, previous_pre,
    },
};

impl NGramIds for Backend {
    fn ngram_ids(
        &self,
        batch: &mut Batch,
        hash: &NGramHash,
        tokens: &Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        map: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_ngram_ids::<Self>(hash, tokens, sequences, map, out)?;
        let context = hash.n - 1;
        let words: Vec<_> = hash
            .multipliers
            .iter()
            .chain(&hash.sizes)
            .chain(&hash.offsets)
            .copied()
            .collect();
        let hash_table = table(self, &words)?;
        batch.atomically(|batch| {
            let checked;
            let ids = if let Some(map) = map {
                owns(self, &tokens.0)?;
                checked =
                    self.alloc_unset(&TensorDesc::new(DType::U32, [tokens.byte_len() / 4]))?;
                batch.check(Check::Tokens {
                    source: Arc::clone(&tokens.0),
                    checked: Arc::clone(&checked.0),
                    limit: map.byte_len() / 4,
                });
                &checked
            } else {
                tokens
            };
            let mut first = 0;
            for state in sequences {
                let args = [
                    word(first)?,
                    word(context)?,
                    word(state.start.min(context))?,
                    word(state.slot)?,
                    word(state.rows)?,
                    u32::from(state.every_row),
                    word(hash.tables)?,
                    hash.fill,
                    hash.stop.unwrap_or(0),
                    u32::from(hash.stop.is_some()),
                ];
                let mut inputs = [
                    write(out),
                    read(ids),
                    read(state.kept),
                    map.and_then(read),
                    read(&hash_table),
                ];
                dispatch(self, batch, Kernel::Streams, state.rows, 0, &inputs, &args)?;
                inputs[0] = write(state.next);
                dispatch(
                    self,
                    batch,
                    Kernel::Streams,
                    state.slots() * context,
                    1,
                    &inputs,
                    &args,
                )?;
                first += state.rows;
            }
            Ok(())
        })
    }
}
impl KeyedGate for Backend {
    fn keyed_gate(
        &self,
        batch: &mut Batch,
        params: &KeyedParams,
        weights: &Buffer,
        keyed: &Buffer,
        streams: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_keyed_gate::<Self>(params, weights, keyed, streams, out)?;
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "one rounding of the reciprocal square root"
        )]
        let scale = (params.width as f64).powf(-0.5) as f32;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            rows * params.streams,
            2,
            &[write(out), read(streams), read(keyed), read(weights)],
            &[
                activation(params.dtype)?,
                word(params.streams)?,
                word(params.width)?,
                params.eps.to_bits(),
                params.floor.to_bits(),
                scale.to_bits(),
            ],
        )
    }
}
impl StreamGate for Backend {
    fn stream_gate(
        &self,
        batch: &mut Batch,
        p: &GateParams,
        keys: &Buffer,
        streams: &Buffer,
        value: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        check_stream_gate::<Self>(p, keys, streams, value, out)?;
        let count = TensorDesc::count_rows(p.dtype, p.hidden, keys.byte_len())?;
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "one rounding of the square root"
        )]
        let divisor = (p.hidden as f64).sqrt() as f32;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            count,
            3,
            &[write(out), read(streams), read(keys), read(value)],
            &[
                activation(p.dtype)?,
                word(p.streams)?,
                word(p.hidden)?,
                0,
                1e-6f32.to_bits(),
                divisor.to_bits(),
            ],
        )
    }
}

impl Backend {
    /// Repeat each input row once per stream.
    fn repeated(
        &self,
        batch: &mut Batch,
        p: &impl Streams,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        let rows = check_start(p, x, out)?;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            rows * p.count() * p.hidden(),
            4,
            &[write(out), read(x)],
            &[activation(p.dtype())?, word(p.count())?, word(p.hidden())?],
        )
    }

    /// Collapse the streams with the current or carried coefficients, then normalize.
    #[expect(clippy::too_many_arguments, reason = "hyper-connection input and mix")]
    fn collapse(
        &self,
        batch: &mut Batch,
        p: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        pre: Option<&Buffer>,
        mean: bool,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = TensorDesc::count_rows(p.dtype, p.hidden * p.streams, streams.byte_len())?;
        let merged = self.alloc_unset(&p.rows(rows))?;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            rows * p.hidden,
            5,
            &[write(&merged), read(streams), pre.and_then(read)],
            &[
                activation(p.dtype)?,
                word(p.streams)?,
                word(p.hidden)?,
                u32::from(mean),
            ],
        )?;
        let params = NormParams {
            dtype: p.dtype,
            width: p.hidden,
            eps: p.norm_eps,
        };
        if p.arithmetic.norm == NormRounding::Twice {
            self.rms_norm(batch, &params, norm, &merged, out)
        } else {
            self.rms_norm_once(batch, &params, Some(norm), &merged, out)
        }
    }
}

impl Residual<HyperConnections> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        p: &HyperParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        self.repeated(batch, p, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        p: &HyperParams,
        w: &HyperWeights<Self>,
        streams: &Buffer,
        previous: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let rows = check_enter(p, w, streams, input)?;
        let pre = self.alloc_unset(&p.post(rows))?;
        let post = self.alloc_unset(&p.post(rows))?;
        let comb = self.alloc_unset(&p.comb(rows))?;
        let reads = match p.arithmetic.pre {
            PreFrom::Own => Some(&pre),
            PreFrom::Previous => previous_pre(p, rows, previous)?,
        };
        batch.atomically(|batch| {
            dispatch(
                self,
                batch,
                Kernel::Streams,
                rows,
                6,
                &[
                    write(&comb),
                    read(streams),
                    read(&w.mix),
                    read(&w.base),
                    read(&w.scale),
                    write(&pre),
                    write(&post),
                ],
                &[
                    activation(p.dtype)?,
                    word(p.streams)?,
                    word(p.hidden)?,
                    p.norm_eps.to_bits(),
                    p.mix_eps.to_bits(),
                    word(p.rounds)?,
                    u32::from(p.arithmetic.mixes == MixesFrom::Raw),
                ],
            )?;
            self.collapse(batch, p, &w.norm, streams, reads, false, input)
        })?;
        let carried = p.arithmetic.carries_pre().then_some(pre);
        Ok(Mix::Buffers(
            [post, comb].into_iter().chain(carried).collect(),
        ))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        p: &HyperParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let (rows, [post, comb]) = check_exit(p, streams, output, mix, next)?;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            rows * p.streams * p.hidden,
            7,
            &[
                write(next),
                read(streams),
                read(output),
                read(post),
                read(comb),
            ],
            &[
                activation(p.dtype)?,
                word(p.streams)?,
                word(p.hidden)?,
                u32::from(p.arithmetic.write_back == WriteBack::Once),
            ],
        )
    }

    fn merge(
        &self,
        batch: &mut Batch,
        p: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        previous: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_merge(p, norm, streams, out)?;
        let pre = match p.arithmetic.merge {
            Merge::Mean => None,
            Merge::ByPre => previous_pre(p, rows, previous)?,
        };
        batch.atomically(|batch| {
            self.collapse(
                batch,
                p,
                norm,
                streams,
                pre,
                p.arithmetic.merge == Merge::Mean,
                out,
            )
        })
    }
}
impl Residual<GatedStreams> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        p: &GatedParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        self.repeated(batch, p, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        p: &GatedParams,
        w: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let rows = check_gated(p, w, true, streams, input)?;
        let inject = self.alloc_unset(&p.inject(rows))?;
        self.gated_mix(batch, p, w, streams, input, Some(&inject))?;
        Ok(Mix::Buffers(vec![inject]))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        p: &GatedParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let (rows, inject) = check_gated_exit::<Self>(p, streams, output, mix, next)?;
        dispatch(
            self,
            batch,
            Kernel::Streams,
            rows * p.width()?,
            8,
            &[write(next), read(streams), read(output), read(inject)],
            &[activation(p.dtype)?, word(p.streams)?, word(p.hidden)?],
        )
    }
    fn merge(
        &self,
        batch: &mut Batch,
        p: &GatedParams,
        w: &GatedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_gated(p, w, false, streams, out)?;
        self.gated_mix(batch, p, w, streams, out, None)
    }
}

impl Backend {
    /// Normalize each stream, project the low-rank gates and optional injection, then average gated channels.
    fn gated_mix(
        &self,
        batch: &mut Batch,
        p: &GatedParams,
        w: &GatedWeights<Self>,
        streams: &Buffer,
        out: &mut Buffer,
        inject: Option<&Buffer>,
    ) -> Result<()> {
        let width = p.width()?;
        let rows = TensorDesc::count_rows(p.dtype, width, streams.byte_len())?;
        let norm = NormParams {
            dtype: p.dtype,
            width: p.hidden,
            eps: p.norm_eps,
        };
        let mut normed = self.alloc_unset(&TensorDesc::new(p.dtype, [rows, width]))?;
        let low = self.alloc_unset(&TensorDesc::new(p.dtype, [rows, p.rank]))?;
        let args = [
            activation(p.dtype)?,
            word(p.streams)?,
            word(p.hidden)?,
            word(p.rank)?,
            kind(w.stored)?,
        ];
        batch.atomically(|batch| {
            self.rms_norm_once(batch, &norm, Some(&w.norm), streams, &mut normed)?;
            dispatch(
                self,
                batch,
                Kernel::Streams,
                rows * p.rank,
                9,
                &[write(&low), read(&normed), read(&w.down)],
                &args,
            )?;
            if let (Some(output), Some(weights)) = (inject, &w.inject) {
                dispatch(
                    self,
                    batch,
                    Kernel::Streams,
                    rows * p.streams,
                    10,
                    &[write(output), read(&normed), read(weights)],
                    &args,
                )?;
            }
            dispatch(
                self,
                batch,
                Kernel::Streams,
                rows * p.hidden,
                11,
                &[write(out), read(&normed), read(&w.up), read(&low)],
                &args,
            )
        })
    }
}
