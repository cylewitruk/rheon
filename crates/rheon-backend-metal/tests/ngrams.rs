//! N-gram ids, gates of a value per stream, and short convolutions, against the CPU's.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_layers_base::KeptTensor;
use rheon_layers_embed::{GateParams, NGramHash, NGramIds, StreamGate};
use rheon_layers_ssm::{ShortConv, ShortConvParams};

use both::{Read, metal, output, upload, values};
use rows::{floats, gpu::near, same};

mod both;
mod rows;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// A sequence's part of a step: its first place, rows, the slot of its kept tensor, and whether it writes one after every row.
#[derive(Clone, Copy, Debug)]
struct Part {
    start: usize,
    rows: usize,
    slot: usize,
    every_row: bool,
}

const PARTS: [Part; 4] = [
    Part {
        start: 0,
        rows: 5,
        slot: 0,
        every_row: false,
    },
    Part {
        start: 1,
        rows: 1,
        slot: 1,
        every_row: true,
    },
    Part {
        start: 9,
        rows: 3,
        slot: 2,
        every_row: true,
    },
    Part {
        start: 40,
        rows: 0,
        slot: 0,
        every_row: false,
    },
];

fn hash() -> NGramHash {
    let (n, tables) = (3, 8);
    let sizes: Vec<u64> = (0..(n - 1) * tables)
        .map(|t| 10_000_019 + 2 * t as u64)
        .collect();
    let offsets = sizes
        .iter()
        .scan(0, |at, size| Some(std::mem::replace(at, *at + size)))
        .collect();
    NGramHash {
        n,
        tables,
        multipliers: vec![
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
        ],
        sizes,
        offsets,
        fill: 7,
        stop: Some(7),
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32s<B: Read>(backend: &B, values: &[u32]) -> B::Buffer {
    let bytes = words(values);
    backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [values.len()]), &bytes).unwrap())
        .unwrap()
}

/// Each part's kept tensor: 3 slots of `width` values; its next one; then the call.
fn ids<B: Read + NGramIds>(
    backend: &B,
    hash: &NGramHash,
    tokens: &[u32],
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let context = hash.n - 1;
    let tokens_buffer = u32s(backend, tokens);
    let kept: Vec<B::Buffer> = PARTS
        .iter()
        .enumerate()
        .map(|(i, _)| {
            u32s(
                backend,
                &(0..3 * context)
                    .map(|t| u32::try_from((t * 5 + i * 3) % 11).unwrap())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut next: Vec<B::Buffer> = PARTS
        .iter()
        .map(|p| {
            backend
                .alloc(&TensorDesc::new(
                    DType::U32,
                    [(if p.every_row { p.rows } else { 1 }) * context],
                ))
                .unwrap()
        })
        .collect();
    let rows = tokens.len();
    let out = output(
        backend,
        &TensorDesc::new(DType::U32, [rows, hash.ids()]),
        |batch, out| {
            let mut sequences: Vec<KeptTensor<'_, B>> = PARTS
                .iter()
                .zip(&kept)
                .zip(next.iter_mut())
                .map(|((p, kept), next)| KeptTensor {
                    start: p.start,
                    rows: p.rows,
                    kept,
                    slot: p.slot,
                    next,
                    every_row: p.every_row,
                })
                .collect();
            backend.ngram_ids(batch, hash, &tokens_buffer, &mut sequences, None, out)
        },
    )
    .unwrap();
    (out, next.iter().map(B::read).collect())
}

#[test]
fn ngram_ids_are_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let hash = hash();
    let rows: usize = PARTS.iter().map(|p| p.rows).sum();
    // End tokens among the others.
    let tokens: Vec<u32> = (0..u32::try_from(rows).unwrap())
        .map(|t| if t % 4 == 2 { 7 } else { 1000 + t * 7919 })
        .collect();
    let (got, got_next) = ids(&metal, &hash, &tokens);
    let (want, want_next) = ids(&cpu, &hash, &tokens);
    same("ids", &got, &want, DType::U32);
    for (i, (got, want)) in got_next.iter().zip(&want_next).enumerate() {
        same(&format!("kept tokens of part {i}"), got, want, DType::U32);
    }
}

#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn gated<B: Read + StreamGate>(backend: &B, p: &GateParams, rows: usize) -> Vec<u8> {
    let width = p.streams * p.hidden;
    let keys = upload(
        backend,
        p.dtype,
        &[rows, width],
        &values(rows * width, 1, 1.0),
    );
    let mut streams = values(rows * width, 2, 1.0);
    // A stream that the key doesn't see at all.
    streams[..p.hidden].iter_mut().for_each(|v| *v = 0.0);
    let streams = upload(backend, p.dtype, &[rows, width], &streams);
    let value = upload(
        backend,
        p.dtype,
        &[rows, p.hidden],
        &values(rows * p.hidden, 3, 2.0 + p.hidden as f32 / 1e4),
    );
    output(
        backend,
        &TensorDesc::new(p.dtype, [rows, width]),
        |batch, out| backend.stream_gate(batch, p, &keys, &streams, &value, out),
    )
    .unwrap()
}

#[test]
fn stream_gates_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for (streams, hidden) in [(4, 2048), (3, 37), (1, 64)] {
            for rows in [1, 6] {
                let p = GateParams {
                    dtype,
                    streams,
                    hidden,
                };
                let name = format!("{dtype:?}, {streams} streams of {hidden}, {rows} rows");
                let [got, want] =
                    [gated(&metal, &p, rows), gated(&cpu, &p, rows)].map(|b| floats(dtype, &b));
                near(
                    &name,
                    &got,
                    &want,
                    if dtype == DType::F32 {
                        1e-5
                    } else {
                        1.0 / 128.0
                    },
                );
            }
        }
    }
}

fn convolved<B: Read + ShortConv>(
    backend: &B,
    p: &ShortConvParams,
    x: &[f32],
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let reach = p.reach().unwrap();
    let rows = x.len() / p.channels;
    let weight = upload(
        backend,
        DType::F32,
        &[p.channels, p.taps],
        &values(p.channels * p.taps, 4, 0.7),
    );
    let x = upload(backend, p.dtype, &[rows, p.channels], x);
    let window = |i: usize| values(3 * reach.max(1) * p.channels, 10 + i, 1.5);
    let kept: Vec<B::Buffer> = PARTS
        .iter()
        .enumerate()
        .map(|(i, _)| {
            upload(
                backend,
                p.dtype,
                &[3 * reach.max(1), p.channels],
                &window(i),
            )
        })
        .collect();
    let mut next: Vec<B::Buffer> = PARTS
        .iter()
        .map(|part| {
            backend
                .alloc(&TensorDesc::new(
                    p.dtype,
                    [
                        (if part.every_row { part.rows } else { 1 }) * reach.max(1),
                        p.channels,
                    ],
                ))
                .unwrap()
        })
        .collect();
    let out = output(
        backend,
        &TensorDesc::new(p.dtype, [rows, p.channels]),
        |batch, out| {
            let mut sequences: Vec<KeptTensor<'_, B>> = PARTS
                .iter()
                .zip(&kept)
                .zip(next.iter_mut())
                .map(|((part, kept), next)| KeptTensor {
                    start: part.start,
                    rows: part.rows,
                    kept,
                    slot: part.slot,
                    next,
                    every_row: part.every_row,
                })
                .collect();
            backend.short_conv(batch, p, &weight, &x, &mut sequences, out)
        },
    )
    .unwrap();
    (out, next.iter().map(B::read).collect())
}

#[test]
fn short_convolutions_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let rows: usize = PARTS.iter().map(|p| p.rows).sum();
    for dtype in TYPES {
        for (channels, taps, dilation) in [(2048, 4, 1), (37, 3, 2), (64, 2, 3)] {
            let p = ShortConvParams {
                dtype,
                channels,
                taps,
                dilation,
            };
            let x = values(rows * channels, channels, 2.0);
            let name = format!("{dtype:?}, {channels} channels, {taps} taps, every {dilation}");
            let ((got, got_next), (want, want_next)) =
                (convolved(&metal, &p, &x), convolved(&cpu, &p, &x));
            near(
                &name,
                &floats(dtype, &got),
                &floats(dtype, &want),
                if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                },
            );
            for (i, (got, want)) in got_next.iter().zip(&want_next).enumerate() {
                same(&format!("{name}: window of part {i}"), got, want, dtype);
            }
        }
    }
}

fn gate_of<B: Read + StreamGate>(backend: &B, [keys, streams, value]: [&[f32]; 3]) -> Vec<u8> {
    let p = GateParams {
        dtype: DType::F32,
        streams: 1,
        hidden: keys.len(),
    };
    let [keys, streams, value] =
        [keys, streams, value].map(|x| upload(backend, DType::F32, &[1, x.len()], x));
    let desc = TensorDesc::new(DType::F32, [1, p.hidden]);
    output(backend, &desc, |batch, out| {
        backend.stream_gate(batch, &p, &keys, &streams, &value, out)
    })
    .unwrap()
}

#[test]
fn a_gates_sum_is_in_channel_order() {
    // In channel order the sum is zero: 2^26 + 1 rounds to 2^26. Over lanes it would be one.
    let inputs: [&[f32]; 3] = [
        &[67_108_864.0, 1.0, -67_108_864.0],
        &[1.0; 3],
        &[3.0, -2.0, 1.0],
    ];
    let (got, want) = (gate_of(&metal(), inputs), gate_of(&Cpu::new(), inputs));
    same("a sum that cancels", &got, &want, DType::F32);
    assert_eq!(floats(DType::F32, &got), [1.5, -1.0, 0.5]);
}
