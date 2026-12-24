//! Hashed n-gram ids, and gates of a value per stream.

use rheon_core::{Error, Result};
use rheon_layers::{
    base::KeptTensor,
    embed::{
        GateParams, KeyedGate, KeyedParams, NGramHash, NGramIds, StreamGate, check_keyed_gate,
        check_ngram_ids, check_stream_gate,
    },
};

use crate::{
    Backend, Batch, Buffer, Command, RowsError, Uses,
    element::{Element, decode},
    kept::Carried,
    math::{maximum, sigmoid},
};

pub enum Op {
    Ids {
        hash: NGramHash,
        tokens: Buffer,
        /// What each token id is hashed and kept as, if anything.
        map: Option<Buffer>,
        /// Each sequence's first place, and its tokens.
        sequences: Vec<(usize, Carried)>,
        out: Buffer,
    },
    Gate {
        t: Element,
        params: GateParams,
        keys: Buffer,
        streams: Buffer,
        value: Buffer,
        out: Buffer,
    },
    Keyed {
        t: Element,
        params: KeyedParams,
        weights: Buffer,
        keyed: Buffer,
        streams: Buffer,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Ids {
                hash,
                tokens,
                map,
                sequences,
                out,
            } => {
                let mut tokens = decode(&tokens.lock(), u32::from_le_bytes);
                if let Some(map) = map {
                    let map = map.lock();
                    let (entries, _) = map.as_chunks::<4>();
                    for token in &mut tokens {
                        let entry = usize::try_from(*token).ok().and_then(|at| entries.get(at));
                        *token = u32::from_le_bytes(*entry.ok_or_else(|| {
                            Error::mismatch(RowsError::TokenMap {
                                token: *token,
                                entries: entries.len(),
                            })
                        })?);
                    }
                }
                let mut rows = tokens.iter().copied();
                let mut ids = Vec::with_capacity(tokens.len() * hash.ids());
                let context = hash.n - 1;
                for (start, s) in sequences {
                    // The kept tokens that are real, then the step's.
                    let kept = decode(&s.kept.lock()[s.slot(context * 4)], u32::from_le_bytes);
                    let real = start.min(context);
                    let mut history = kept[context - real..].to_vec();
                    history.extend(rows.by_ref().take(s.rows));
                    for at in real..history.len() {
                        hash.row_ids(&history, at, &mut ids);
                    }
                    // The last tokens after the step's first `k` rows; those before the first row are left as zeros.
                    let after = |k: usize| {
                        let end = real + k;
                        let mut last = vec![0; context.saturating_sub(end)];
                        last.extend(&history[end.saturating_sub(context)..end]);
                        last
                    };
                    let written: Vec<u8> = s
                        .written(after)
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    s.next.overwrite(&written)?;
                }
                let bytes: Vec<u8> = ids.into_iter().flat_map(u32::to_le_bytes).collect();
                out.overwrite(&bytes)
            }
            Self::Gate {
                t,
                params: p,
                keys,
                streams,
                value,
                out,
            } => {
                let (keys, streams, value) = (t.read(&keys), t.read(&streams), t.read(&value));
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "rounded"
                )]
                let root = (p.hidden as f64).sqrt() as f32;
                let width = p.streams * p.hidden;
                let rows = keys.chunks_exact(width).zip(streams.chunks_exact(width));
                let gated: Vec<f32> = (rows.zip(value.chunks_exact(p.hidden)))
                    .flat_map(|((keys, streams), value)| {
                        let each = keys
                            .chunks_exact(p.hidden)
                            .zip(streams.chunks_exact(p.hidden));
                        each.flat_map(move |(k, s)| {
                            let d = k.iter().zip(s).map(|(k, s)| k * s).sum::<f32>() / root;
                            let sign = if d == 0.0 { 0.0 } else { d.signum() };
                            let gate = sigmoid(sign * maximum(d.abs(), 1e-6).sqrt());
                            value.iter().map(move |v| gate * v)
                        })
                    })
                    .collect();
                t.write(&out, &gated)
            }
            Self::Keyed {
                t,
                params,
                weights,
                keyed: k,
                streams,
                out,
            } => keyed(t, &params, &weights, (&k, &streams), &out),
        }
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_keyed_gate::<Self>(params, weights, keyed, streams, out)?;
        batch.run(
            Command::Embed(Op::Keyed {
                t,
                params: *params,
                weights: weights.read_by(&mut uses),
                keyed: keyed.read_by(&mut uses),
                streams: streams.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Each stream plus the value, gated by its key, as [`KeyedGate::keyed_gate`] says.
fn keyed(
    t: Element,
    p: &KeyedParams,
    weights: &Buffer,
    (keyed, streams): (&Buffer, &Buffer),
    out: &Buffer,
) -> Result<()> {
    let weights = decode(&weights.lock(), f32::from_le_bytes);
    let (keyed, streams) = (t.read(keyed), t.read(streams));
    let width = p.streams * p.width;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "rounded"
    )]
    let (count, scale) = (p.width as f32, (p.width as f64).powf(-0.5) as f32);
    let rms = |v: &[f32]| 1.0 / (v.iter().map(|v| v * v).sum::<f32>() / count + p.eps).sqrt();
    let rows = keyed
        .chunks_exact(width + p.width)
        .zip(streams.chunks_exact(width));
    let gated: Vec<f32> = rows
        .flat_map(|(keyed, streams)| {
            let (keys, value) = keyed.split_at(width);
            let each = (streams.chunks_exact(p.width))
                .zip(keys.chunks_exact(p.width))
                .zip(weights.chunks_exact(p.width));
            each.flat_map(move |((s, key), w)| {
                let dot: f32 = (s.iter().zip(w).zip(key))
                    .map(|((s, w), k)| s * w * k)
                    .sum();
                let d = dot * (rms(s) * rms(key)) * scale;
                let gate = sigmoid(maximum(d.abs(), p.floor).sqrt().copysign(d));
                s.iter().zip(value).map(move |(s, v)| s + gate * v)
            })
        })
        .collect();
    t.write(out, &gated)
}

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
        let mut uses = Uses::default();
        check_ngram_ids::<Self>(hash, tokens, sequences, map, out)?;
        batch.run(
            Command::Embed(Op::Ids {
                hash: hash.clone(),
                tokens: tokens.read_by(&mut uses),
                map: map.map(|b| b.read_by(&mut uses)),
                sequences: (sequences.iter_mut())
                    .map(|s| (s.start, Carried::new(s, &mut uses)))
                    .collect(),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl StreamGate for Backend {
    fn stream_gate(
        &self,
        batch: &mut Batch,
        params: &GateParams,
        keys: &Buffer,
        streams: &Buffer,
        value: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_stream_gate::<Self>(params, keys, streams, value, out)?;
        batch.run(
            Command::Embed(Op::Gate {
                t,
                params: *params,
                keys: keys.read_by(&mut uses),
                streams: streams.read_by(&mut uses),
                value: value.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}
