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
    base::{Check, Element, Family, Tokens, kernel, launch_over, record, u64_of},
    kernels::{Arg, Launch},
    queue::Step,
    tables::table,
};

const KEYED_GATE: Family = Family::new("keyed_gate_f32", "keyed_gate_bf16");

/// Bytes of a token.
const TOKEN: usize = size_of::<u32>();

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
        let (context, ids) = (hash.n - 1, hash.ids());
        let words: Vec<u64> = (hash.multipliers.iter())
            .chain(&hash.sizes)
            .chain(&hash.offsets)
            .copied()
            .collect();
        let words = table(self, &words)?;
        // The step's tokens as the kernels read them: with a map, copies checked to be within it.
        let (read_tokens, map, check) = match map {
            None => (Arc::clone(&tokens.0), Arg::Null, None),
            Some(map) => {
                let rows = tokens.byte_len() / TOKEN;
                let checked = self.alloc_unset(&TensorDesc::new(DType::U32, [rows]))?;
                let check = Tokens {
                    written: Arc::clone(&tokens.0),
                    checked: Arc::clone(&checked.0),
                    limit: map.byte_len() / TOKEN,
                };
                (checked.0, Arg::In(Arc::clone(&map.0)), Some(check))
            }
        };
        let (fill, stop, stops) = (
            hash.fill,
            hash.stop.unwrap_or(0),
            u32::from(hash.stop.is_some()),
        );
        batch.atomically(|batch| {
            if let Some(check) = check {
                batch.steps.push(Step::Check(Check::Tokens(check)));
            }
            let mut first = 0;
            for state in &*sequences {
                let real = state.start.min(context);
                let own = Arg::At(Arc::clone(&read_tokens), first * TOKEN);
                let kept = Arg::At(Arc::clone(&state.kept.0), state.slot * context * TOKEN);
                if state.rows > 0 {
                    let mut args = vec![
                        own.clone(),
                        kept.clone(),
                        map.clone(),
                        Arg::In(Arc::clone(&words.0)),
                        Arg::OutAt(Arc::clone(&out.0), first * ids * TOKEN),
                    ];
                    let shape = [state.rows, hash.n, hash.tables, context, real];
                    args.extend(shape.map(|n| Arg::U64(u64_of(n))));
                    args.extend([fill, stop, stops].map(Arg::U32));
                    let function = kernel(self, "ngram_ids")?;
                    let rows = u64_of(state.rows);
                    record(batch, Launch::over(&self.device, function, rows, args)?);
                }
                let slots = state.slots();
                let mut args = vec![own, kept, map.clone(), Arg::Out(Arc::clone(&state.next.0))];
                args.extend([slots, context, real, state.rows].map(|n| Arg::U64(u64_of(n))));
                args.push(Arg::U32(u32::from(state.every_row)));
                let function = kernel(self, "ngram_kept")?;
                let n = u64_of(slots * context);
                record(batch, Launch::over(&self.device, function, n, args)?);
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
        let t = Element::new(params.dtype)?;
        let rows = check_keyed_gate::<Self>(params, weights, keyed, streams, out)?;
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "rounded, as the contract says"
        )]
        let scale = (params.width as f64).powf(-0.5) as f32;
        let mut args = vec![
            Arg::In(Arc::clone(&weights.0)),
            Arg::In(Arc::clone(&keyed.0)),
            Arg::In(Arc::clone(&streams.0)),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend([params.width, params.streams].map(|n| Arg::U64(u64_of(n))));
        args.extend([params.eps, params.floor, scale].map(Arg::F32));
        let function = kernel(self, t.kernel(KEYED_GATE))?;
        let blocks = u64_of(rows * params.streams);
        record(batch, Launch::rows(&self.device, function, blocks, args)?);
        Ok(())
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
        let t = Element::new(p.dtype)?;
        let count = t.rows(keys, p.hidden)?;
        let family = Family::new("stream_gate_f32", "stream_gate_bf16");
        let mut args = vec![
            Arg::input(keys),
            Arg::input(streams),
            Arg::input(value),
            Arg::output(out),
        ];
        args.extend([count, p.streams, p.hidden].map(|n| Arg::U64(u64_of(n))));
        record(batch, launch_over(self, t, family, count, args)?);
        Ok(())
    }
}
