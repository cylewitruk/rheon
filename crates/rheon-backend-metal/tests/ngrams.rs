//! N-gram ids, gates of a value per stream, and short convolutions, against the CPU's.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_layers_base::KeptTensor;
use rheon_layers_embed::{GateParams, KeyedGate, KeyedParams, NGramHash, NGramIds, StreamGate};
use rheon_layers_ssm::{ShortConv, ShortConvParams};
use rheon_testing::{
    device::{output, shaped as upload},
    values::{around as values, floats, near_largest as near, same},
};

use both::{Read, metal};

mod both;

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

/// Each part's kept tensor: 3 slots of `width` values; its next one; then the call, its tokens mapped by `map` if given.
fn ids<B: Read + NGramIds>(
    backend: &B,
    hash: &NGramHash,
    tokens: &[u32],
    map: Option<&[u32]>,
) -> rheon_core::Result<(Vec<u8>, Vec<Vec<u8>>)> {
    let context = hash.n - 1;
    let tokens_buffer = u32s(backend, tokens);
    let map = map.map(|map| u32s(backend, map));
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
            backend.ngram_ids(
                batch,
                hash,
                &tokens_buffer,
                &mut sequences,
                map.as_ref(),
                out,
            )
        },
    )?;
    Ok((out, next.iter().map(B::read).collect()))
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
    let (got, got_next) = ids(&metal, &hash, &tokens, None).unwrap();
    let (want, want_next) = ids(&cpu, &hash, &tokens, None).unwrap();
    same("ids", &got, &want, DType::U32);
    for (i, (got, want)) in got_next.iter().zip(&want_next).enumerate() {
        same(&format!("kept tokens of part {i}"), got, want, DType::U32);
    }
}

/// A map of 64 ids in which tokens 3 and 10 are one id, and token 12 is 5.
fn map() -> Vec<u32> {
    (0..64)
        .map(|t| match t {
            3 | 10 => 33,
            12 => 5,
            t => (t * 7) % 23 + 30,
        })
        .collect()
}

#[test]
fn ngram_ids_that_fill_apart_from_their_stop_or_map_their_tokens_are_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let rows: usize = PARTS.iter().map(|p| p.rows).sum();
    // Tokens 3 and 10, which map alike; 12, which maps to the stop; and 5, the stop itself.
    let tokens: Vec<u32> = (0..rows).map(|t| [3, 10, 12, 5, 40, 61][t % 6]).collect();
    let map = map();
    for (fill, stop) in [(2, None), (2, Some(5)), (5, Some(5)), (2, Some(40))] {
        for map in [None, Some(&map[..])] {
            let hash = NGramHash {
                fill,
                stop,
                ..hash()
            };
            let name = format!("fill {fill}, stop {stop:?}, mapped {}", map.is_some());
            let (got, got_next) = ids(&metal, &hash, &tokens, map).unwrap();
            let (want, want_next) = ids(&cpu, &hash, &tokens, map).unwrap();
            same(&name, &got, &want, DType::U32);
            for (i, (got, want)) in got_next.iter().zip(&want_next).enumerate() {
                same(
                    &format!("{name}: kept tokens of part {i}"),
                    got,
                    want,
                    DType::U32,
                );
            }
        }
    }
}

/// Two tokens that map to one id hash alike, and are kept alike.
#[test]
fn tokens_that_map_alike_hash_alike() {
    let rows: usize = PARTS.iter().map(|p| p.rows).sum();
    let tokens: Vec<u32> = (0..rows).map(|t| [3, 12, 40, 61][t % 4]).collect();
    let other: Vec<u32> = tokens
        .iter()
        .map(|&t| if t == 3 { 10 } else { t })
        .collect();
    let map = map();
    let hash = NGramHash {
        fill: 2,
        stop: Some(5),
        ..hash()
    };
    let metal = metal();
    let got = ids(&metal, &hash, &tokens, Some(&map)).unwrap();
    assert_eq!(got, ids(&metal, &hash, &other, Some(&map)).unwrap());
    let unmapped = |tokens| ids(&metal, &hash, tokens, None).unwrap();
    assert_ne!(unmapped(&tokens), unmapped(&other));
}

#[test]
fn a_token_past_the_map_fails_its_batch() {
    let rows: usize = PARTS.iter().map(|p| p.rows).sum();
    let tokens: Vec<u32> = (0..u32::try_from(rows).unwrap())
        .map(|t| if t == 4 { 64 } else { t })
        .collect();
    let map = map();
    let hash = NGramHash {
        fill: 2,
        stop: None,
        ..hash()
    };
    assert!(ids(&metal(), &hash, &tokens, Some(&map)).is_err());
    assert!(ids(&Cpu::new(), &hash, &tokens, Some(&map)).is_err());
}

/// Each stream of `rows` rows plus a value, gated by its key: streams and keys from `values` unless given.
fn keyed<B: Read + KeyedGate>(
    backend: &B,
    p: &KeyedParams,
    rows: usize,
    given: Option<[&[f32]; 3]>,
) -> Vec<u8> {
    let width = p.streams * p.width;
    let made = [
        values(p.streams * p.width, 4, 0.5),
        values(rows * (width + p.width), 5, 1.5),
        values(rows * width, 6, 2.0),
    ];
    let [weights, keyed, streams] = given.unwrap_or([&made[0], &made[1], &made[2]]);
    let weights = upload(backend, DType::F32, &[p.streams, p.width], weights);
    let keyed = upload(backend, p.dtype, &[rows, width + p.width], keyed);
    let streams = upload(backend, p.dtype, &[rows, width], streams);
    output(
        backend,
        &TensorDesc::new(p.dtype, [rows, width]),
        |batch, out| backend.keyed_gate(batch, p, &weights, &keyed, &streams, out),
    )
    .unwrap()
}

#[test]
fn keyed_gates_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for (streams, width) in [(4, 5120), (4, 2048), (3, 37), (1, 64)] {
            for rows in [1, 6] {
                let p = KeyedParams {
                    dtype,
                    streams,
                    width,
                    eps: 1e-20,
                    floor: 1e-6,
                };
                let name = format!("{dtype:?}, {streams} streams of {width}, {rows} rows");
                let [got, want] = [keyed(&metal, &p, rows, None), keyed(&cpu, &p, rows, None)]
                    .map(|b| floats(dtype, &b));
                let part = if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                };
                near(&name, &got, &want, part);
            }
        }
    }
}

/// A case's name, stream, key and weights.
type Case = (&'static str, [f32; 4], [f32; 4], [f32; 4]);

/// A zero stream, a zero key, and sums of `+0` and of `-0`, whose gates are `sigmoid(±sqrt(floor))`.
#[test]
fn a_keyed_gate_keeps_the_sign_of_a_zero() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = KeyedParams {
        dtype: DType::F32,
        streams: 1,
        width: 4,
        eps: 1e-20,
        floor: 1e-6,
    };
    let value = [1.0, 2.0, -3.0, 4.0];
    let key = [0.5, 1.0, 0.25, 2.0];
    let cases: [Case; 4] = [
        ("a zero stream, +0", [0.0; 4], key, [1.0; 4]),
        ("a zero stream, -0", [0.0; 4], key, [-1.0; 4]),
        ("a zero key", [0.5, -1.0, 2.0, 1.0], [0.0; 4], [1.0; 4]),
        ("a stream of -0", [-0.0; 4], key, [1.0; 4]),
    ];
    for (name, stream, key, weights) in cases {
        let keyed: Vec<f32> = key.iter().chain(&value).copied().collect();
        let given = [&weights[..], &keyed[..], &stream[..]];
        let [got, want] = [keyed_of(&metal, &p, given), keyed_of(&cpu, &p, given)];
        near(name, &got, &want, 1e-6);
    }
}

fn keyed_of<B: Read + KeyedGate>(backend: &B, p: &KeyedParams, given: [&[f32]; 3]) -> Vec<f32> {
    floats(p.dtype, &keyed(backend, p, 1, Some(given)))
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
