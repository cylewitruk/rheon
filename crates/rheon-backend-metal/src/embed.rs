//! Hashed n-gram ids, and gates of a value per stream.

use rheon_core::{DType, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers::{
    base::KeptTensor,
    embed::{
        GateParams, KeyedGate, KeyedParams, NGramHash, NGramIds, StreamGate, check_keyed_gate,
        check_ngram_ids, check_stream_gate,
    },
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid, ValidationError},
    kernels::{Family, Kernel},
};

/// The kernels' constant: whether the step's tokens are hashed through a map.
const NGRAM_MAPPED: usize = 377;

/// The bytes of `values`.
fn longs(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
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
        check_ngram_ids::<Self>(hash, tokens, sequences, map, out)?;
        let (context, ids) = (hash.n - 1, hash.ids());
        let mapped = [(NGRAM_MAPPED, map.is_some())];
        let ends = (hash.stop.unwrap_or(0), i32::from(hash.stop.is_some()));
        // The map, if there is one, at `first` on: its ids, how many, and the flag a token past it raises.
        let mapping = |arguments: Arguments, first: usize| -> Result<Arguments> {
            let Some(map) = map else {
                return Ok(arguments);
            };
            arguments
                .buffer(first, view(map), Use::Read)
                .constant(first + 1, constant(map.byte_len() / 4)?.to_ne_bytes())
                .flag(self, first + 2, ValidationError::TokenMap)
        };
        let mut first = 0;
        for state in &*sequences {
            let real = state.start.min(context);
            let step = |buffer, width| {
                if state.rows == 0 {
                    // No rows are at the end of the buffer, which can't be an offset; the kernels then read none.
                    view(buffer)
                } else {
                    view(buffer).part(DType::U32, first * width, state.rows * width)
                }
            };
            let kept = view(state.kept).skip(DType::U32, state.slot * context);
            let [n, tables, context_, real_] = [hash.n, hash.tables, context, real].map(constant);
            let [n, tables, context_, real_] = [n?, tables?, context_?, real_?];
            if state.rows > 0 {
                let launch = Launch {
                    kernel: Kernel::new(Family::Elementwise, "ngram_ids", &["uint".into()])
                        .with_constants(&mapped),
                    grid: Grid::Threads([state.rows, 1, 1]),
                    group: [state.rows.min(32), 1, 1],
                };
                let arguments = Arguments::default()
                    .buffer(0, step(tokens, 1), Use::Read)
                    .buffer(1, kept.clone(), Use::Read)
                    .buffer(5, step(&*out, ids), Use::Write);
                let arguments = arguments.table(self, 2, longs(&hash.multipliers))?;
                let arguments = arguments.table(self, 3, longs(&hash.sizes))?;
                let arguments = arguments.table(self, 4, longs(&hash.offsets))?;
                let arguments = [n, tables, context_, real_]
                    .into_iter()
                    .enumerate()
                    .fold(arguments, |a, (i, v)| a.constant(6 + i, v.to_ne_bytes()))
                    .constant(10, hash.fill.to_ne_bytes())
                    .constant(11, ends.0.to_ne_bytes())
                    .constant(12, ends.1.to_ne_bytes());
                let arguments = mapping(arguments, 13)?;
                // SAFETY: the step's tokens and ids are the sequence's rows, its kept tokens `context` from its slot, and the hash is
                // checked: its ids fit in 32 bits.
                unsafe { base::launch(self, batch, &launch, arguments) }?;
            }
            let slots = state.slots();
            if context > 0 && slots > 0 {
                let launch = Launch {
                    kernel: Kernel::new(Family::Elementwise, "ngram_kept", &["uint".into()])
                        .with_constants(&mapped),
                    grid: Grid::Threads([context, slots, 1]),
                    group: [context.min(32), 1, 1],
                };
                let buffers = [
                    (step(tokens, 1), Use::Read),
                    (kept, Use::Read),
                    (view(state.next), Use::Write),
                ];
                let every_row = i32::from(state.every_row);
                let arguments = Arguments::in_order(
                    buffers,
                    [context_, real_, constant(state.rows)?, every_row],
                );
                let arguments = mapping(arguments, 7)?;
                // SAFETY: as above; each slot of `next` holds `context` tokens.
                unsafe { base::launch(self, batch, &launch, arguments) }?;
            }
            first += state.rows;
        }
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
        let scalar = Scalar::new(params.dtype)?;
        check_stream_gate::<Self>(params, keys, streams, value, out)?;
        let rows = TensorDesc::count_rows(
            params.dtype,
            params.streams * params.hidden,
            keys.byte_len(),
        )?;
        if rows == 0 {
            return Ok(());
        }
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "rounded, as the contract says"
        )]
        let root = (params.hidden as f64).sqrt() as f32;
        let launch = Launch {
            kernel: Kernel::new(Family::Elementwise, "stream_gate", &[scalar.to_string()]),
            grid: Grid::Groups([params.streams, rows, 1]),
            group: [32, 1, 1],
        };
        let buffers = [
            (view(keys), Use::Read),
            (view(streams), Use::Read),
            (view(value), Use::Read),
            (view(out), Use::Write),
        ];
        let arguments = Arguments::in_order(
            buffers,
            [constant(params.hidden)?, constant(params.streams)?],
        )
        .constant(6, root.to_ne_bytes());
        // SAFETY: the buffers hold `rows` rows of all streams, and of one value.
        unsafe { base::launch(self, batch, &launch, arguments) }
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
        let scalar = Scalar::new(params.dtype)?;
        let rows = check_keyed_gate::<Self>(params, weights, keyed, streams, out)?;
        if rows == 0 {
            return Ok(());
        }
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "rounded, as the contract says"
        )]
        let scale = (params.width as f64).powf(-0.5) as f32;
        let launch = Launch {
            kernel: Kernel::new(Family::Elementwise, "keyed_gate", &[scalar.to_string()]),
            grid: Grid::Groups([params.streams, rows, 1]),
            group: [32, 1, 1],
        };
        let buffers = [
            (view(weights), Use::Read),
            (view(keyed), Use::Read),
            (view(streams), Use::Read),
            (view(out), Use::Write),
        ];
        let arguments = Arguments::in_order(
            buffers,
            [constant(params.width)?, constant(params.streams)?],
        )
        .constant(6, params.eps.to_ne_bytes())
        .constant(7, params.floor.to_ne_bytes())
        .constant(8, scale.to_ne_bytes());
        // SAFETY: the buffers hold `rows` rows: of every stream, of each stream's key and the value, and the weights a stream's.
        unsafe { base::launch(self, batch, &launch, arguments) }
    }
}
