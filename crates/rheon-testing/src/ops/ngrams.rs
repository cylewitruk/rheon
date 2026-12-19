//! N-gram ids, gates keyed and per stream, and short convolutions, against the CPU's.

use std::mem;

use rheon_core::{DType, ReadBack, Result, TensorDesc};
use rheon_layers::{
    base::{KeptTensor, load},
    embed::{GateParams, KeyedGate, KeyedParams, NGramHash, NGramIds, StreamGate},
    ssm::{ShortConv, ShortConvParams},
};

use super::Pair;
use crate::{
    device::{noise, output, read_bytes as read, run, shaped as upload, upload_bytes},
    values::{TYPES, around, floats, near_largest as near, same, scaled},
};

/// Declares the tests of [`ops::ngrams`]($crate::ops::ngrams) of `NGramIds` on the [`Pair`]($crate::ops::Pair) an expression gives,
/// each with the attributes after it.
#[macro_export]
macro_rules! ngram_ids_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::ngrams]:
            ngram_ids_are_the_cpus,
            ngram_ids_carry_across_steps,
            ngram_ids_that_fill_apart_from_their_stop_or_map_their_tokens_are_the_cpus,
            tokens_that_map_alike_hash_alike,
            a_token_past_the_map_fails_its_batch,
        }
    };
}

/// Declares the tests of [`ops::ngrams`]($crate::ops::ngrams) of `KeyedGate` on the [`Pair`]($crate::ops::Pair) an expression gives,
/// each with the attributes after it.
#[macro_export]
macro_rules! keyed_gate_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::ngrams]:
            keyed_gates_agree_with_the_cpus,
            a_keyed_gate_keeps_the_sign_of_a_zero,
            a_keyed_gates_sum_is_in_channel_order,
        }
    };
}

/// Declares the tests of [`ops::ngrams`]($crate::ops::ngrams) of `StreamGate` on the [`Pair`]($crate::ops::Pair) an expression gives,
/// each with the attributes after it.
#[macro_export]
macro_rules! stream_gate_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::ngrams]:
            stream_gates_agree_with_the_cpus,
            a_gates_sum_is_in_channel_order,
        }
    };
}

/// Declares the tests of [`ops::ngrams`]($crate::ops::ngrams) of `ShortConv` on the [`Pair`]($crate::ops::Pair) an expression gives,
/// each with the attributes after it.
#[macro_export]
macro_rules! short_conv_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::ngrams]:
            short_convolutions_agree_with_the_cpus,
        }
    };
}

/// Bytes of a token.
const TOKEN: usize = size_of::<u32>();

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

/// Rows of all [`PARTS`].
const ROWS: usize = 9;

/// The tolerance, a part of the largest value, of a gate or convolution in `dtype`.
fn part_of(dtype: DType) -> f32 {
    if dtype == DType::F32 {
        1e-5
    } else {
        1.0 / 128.0
    }
}

fn hash() -> NGramHash {
    let (n, tables) = (3, 8);
    let sizes: Vec<u64> = (0..(n - 1) * tables)
        .map(|t| 10_000_019 + 2 * t as u64)
        .collect();
    let offsets = sizes
        .iter()
        .scan(0, |at, size| Some(mem::replace(at, *at + size)))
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

/// The ids of `tokens` and each part's kept tokens after them, from kept tokens of 3 slots each; the tokens mapped by `map` if given.
/// What isn't written reads as noise.
fn ids<B: ReadBack + NGramIds>(
    backend: &B,
    hash: &NGramHash,
    parts: &[Part],
    tokens: &[u32],
    map: Option<&[u32]>,
) -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
    let context = hash.n - 1;
    let tokens_buffer = load::u32s(backend, tokens)?;
    let map = map.map(|map| load::u32s(backend, map)).transpose()?;
    let kept: Vec<B::Buffer> = (0..parts.len())
        .map(|i| {
            let kept = (0..3 * context).map(|t| u32::try_from((t * 5 + i * 3) % 11).unwrap());
            load::u32s(backend, &kept.collect::<Vec<_>>())
        })
        .collect::<Result<_>>()?;
    let mut next: Vec<B::Buffer> = (parts.iter())
        .map(|p| {
            let rows = if p.every_row { p.rows } else { 1 };
            noise(backend, rows * context * TOKEN)
        })
        .collect();
    let mut out = noise(backend, tokens.len() * hash.ids() * TOKEN);

    run(backend, |batch| {
        let mut sequences: Vec<KeptTensor<'_, B>> = (parts.iter().zip(&kept))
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
            &mut out,
        )
    })?;
    let next = next.iter().map(|next| read(backend, next)).collect();
    Ok((read(backend, &out), next))
}

/// The device's ids and kept tokens are the CPU's bytes.
#[track_caller]
fn same_ids(name: &str, got: &(Vec<u8>, Vec<Vec<u8>>), want: &(Vec<u8>, Vec<Vec<u8>>)) {
    same(name, &got.0, &want.0, DType::U32);
    assert!(want.0.iter().any(|&byte| byte != 0), "{name}: some ids");
    for (i, (got, want)) in got.1.iter().zip(&want.1).enumerate() {
        same(
            &format!("{name}: kept tokens of part {i}"),
            got,
            want,
            DType::U32,
        );
    }
}

/// End tokens among others.
pub fn ngram_ids_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + NGramIds,
    C: ReadBack + NGramIds,
{
    let hash = hash();
    let tokens: Vec<u32> = (0..u32::try_from(ROWS).unwrap())
        .map(|t| if t % 4 == 2 { 7 } else { 1000 + t * 7919 })
        .collect();
    let got = ids(&pair.device, &hash, &PARTS, &tokens, None).unwrap();
    let want = ids(&pair.cpu, &hash, &PARTS, &tokens, None).unwrap();
    same_ids("ids", &got, &want);
}

/// A sequence's ids by `backend`, in one step and in two, the second hashing what the first kept.
fn split<B: ReadBack + NGramIds>(backend: &B, hash: &NGramHash, tokens: &[u32]) -> [Vec<u8>; 2] {
    let one = Part {
        start: 0,
        rows: tokens.len(),
        slot: 0,
        every_row: false,
    };
    let (whole, _) = ids(backend, hash, &[one], tokens, None).unwrap();
    let first = Part { rows: 5, ..one };
    let (mut parts, kept) = ids(backend, hash, &[first], &tokens[..5], None).unwrap();

    // The second step from the first's kept tokens, in slot 0 of a buffer of one slot.
    let second = Part {
        start: 5,
        rows: tokens.len() - 5,
        slot: 0,
        every_row: false,
    };
    let context = hash.n - 1;
    let tokens_buffer = load::u32s(backend, &tokens[5..]).unwrap();
    let kept = upload_bytes(backend, &kept[0]);
    let mut next = noise(backend, context * TOKEN);
    let mut out = noise(backend, second.rows * hash.ids() * TOKEN);
    run(backend, |batch| {
        let mut sequences = [KeptTensor {
            start: second.start,
            rows: second.rows,
            kept: &kept,
            slot: second.slot,
            next: &mut next,
            every_row: false,
        }];
        backend.ngram_ids(batch, hash, &tokens_buffer, &mut sequences, None, &mut out)
    })
    .unwrap();
    parts.extend(read(backend, &out));
    [whole, parts]
}

/// A sequence's ids are the same in one step as in two, the second hashing what the first kept, and the CPU's.
pub fn ngram_ids_carry_across_steps<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + NGramIds,
    C: ReadBack + NGramIds,
{
    let hash = NGramHash {
        fill: 2,
        stop: Some(5),
        ..hash()
    };
    let tokens = [11, 5, 12, 13, 14, 15, 5, 16];
    let [whole, steps] = split(&pair.device, &hash, &tokens);
    assert_eq!(whole, steps);
    let [want, _] = split(&pair.cpu, &hash, &tokens);
    assert_eq!(whole, want);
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

/// Tokens 3 and 10, which map alike; 12, which maps to the stop; and 5, the stop itself; filled apart from the stop or by it, mapped or
/// not.
pub fn ngram_ids_that_fill_apart_from_their_stop_or_map_their_tokens_are_the_cpus<D, C>(
    pair: &Pair<D, C>,
) where
    D: ReadBack + NGramIds,
    C: ReadBack + NGramIds,
{
    let tokens: Vec<u32> = (0..ROWS).map(|t| [3, 10, 12, 5, 40, 61][t % 6]).collect();
    let map = map();
    for (fill, stop) in [(2, None), (2, Some(5)), (5, Some(5)), (2, Some(40))] {
        for map in [None, Some(&map[..])] {
            let hash = NGramHash {
                fill,
                stop,
                ..hash()
            };
            let name = format!("fill {fill}, stop {stop:?}, mapped {}", map.is_some());
            let got = ids(&pair.device, &hash, &PARTS, &tokens, map).unwrap();
            let want = ids(&pair.cpu, &hash, &PARTS, &tokens, map).unwrap();
            same_ids(&name, &got, &want);
        }
    }
}

/// Two tokens that map to one id hash alike, and are kept alike, as the CPU hashes them; unmapped, they don't.
pub fn tokens_that_map_alike_hash_alike<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + NGramIds,
    C: ReadBack + NGramIds,
{
    let tokens: Vec<u32> = (0..ROWS).map(|t| [3, 12, 40, 61][t % 4]).collect();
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
    let device = &pair.device;
    let got = ids(device, &hash, &PARTS, &tokens, Some(&map)).unwrap();
    assert_eq!(got, ids(device, &hash, &PARTS, &other, Some(&map)).unwrap());
    same_ids(
        "mapped",
        &got,
        &ids(&pair.cpu, &hash, &PARTS, &tokens, Some(&map)).unwrap(),
    );
    let unmapped = |tokens| ids(device, &hash, &PARTS, tokens, None).unwrap();
    assert_ne!(unmapped(&tokens), unmapped(&other));
}

/// A token past the map fails its batch, on the device and the CPU; the same tokens within the map pass.
pub fn a_token_past_the_map_fails_its_batch<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + NGramIds,
    C: ReadBack + NGramIds,
{
    let tokens: Vec<u32> = (0..u32::try_from(ROWS).unwrap())
        .map(|t| if t == 4 { 64 } else { t })
        .collect();
    let map = map();
    let hash = NGramHash {
        fill: 2,
        stop: None,
        ..hash()
    };
    assert!(ids(&pair.device, &hash, &PARTS, &tokens, Some(&map)).is_err());
    assert!(ids(&pair.cpu, &hash, &PARTS, &tokens, Some(&map)).is_err());
    let within: Vec<u32> = tokens.iter().map(|&t| t % 64).collect();
    assert!(ids(&pair.device, &hash, &PARTS, &within, Some(&map)).is_ok());
}

/// Made-up weights, keyed rows and streams of a keyed gate.
type Made = fn(&KeyedParams, usize) -> [Vec<f32>; 3];

/// Values up to a few, around zero.
fn around_zero(p: &KeyedParams, rows: usize) -> [Vec<f32>; 3] {
    let width = p.streams * p.width;
    [
        around(width, 4, 0.5),
        around(rows * (width + p.width), 5, 1.5),
        around(rows * width, 6, 2.0),
    ]
}

/// Values under one, of a few scales.
fn scaled_down(p: &KeyedParams, rows: usize) -> [Vec<f32>; 3] {
    let width = p.streams * p.width;
    [
        scaled(width, 4, 196.0),
        scaled(rows * (width + p.width), 5, 65.0),
        scaled(rows * width, 6, 49.0),
    ]
}

/// Each stream of `rows` rows plus a value, gated by its key, of `[weights, keyed rows, streams]`.
fn keyed<B: ReadBack + KeyedGate>(
    backend: &B,
    p: &KeyedParams,
    rows: usize,
    [weights, keyed, streams]: [&[f32]; 3],
) -> Vec<f32> {
    let width = p.streams * p.width;
    let weights = upload(backend, DType::F32, &[p.streams, p.width], weights);
    let keyed = upload(backend, p.dtype, &[rows, width + p.width], keyed);
    let streams = upload(backend, p.dtype, &[rows, width], streams);
    let mut out = noise(backend, rows * width * p.dtype.size_bytes());
    run(backend, |batch| {
        backend.keyed_gate(batch, p, &weights, &keyed, &streams, &mut out)
    })
    .unwrap();
    floats(p.dtype, &read(backend, &out))
}

/// Near the CPU's: the gate's `sigmoid` takes the device's `exp`.
pub fn keyed_gates_agree_with_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + KeyedGate,
    C: ReadBack + KeyedGate,
{
    let made: [(&str, Made); 2] = [("around zero", around_zero), ("scaled", scaled_down)];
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
                for (values, make) in made {
                    let name = format!("{dtype:?}, {streams} of {width}, {rows} rows, {values}");
                    let inputs = make(&p, rows);
                    let inputs = [&inputs[0][..], &inputs[1][..], &inputs[2][..]];
                    let got = keyed(&pair.device, &p, rows, inputs);
                    let want = keyed(&pair.cpu, &p, rows, inputs);
                    near(&name, &got, &want, part_of(dtype));
                }
            }
        }
    }
}

/// A case's name, stream, key and weights.
type Case = (&'static str, [f32; 4], [f32; 4], [f32; 4]);

/// A zero stream, a zero key, and sums of `+0` and of `-0`, whose gates are `sigmoid(±sqrt(floor))`.
pub fn a_keyed_gate_keeps_the_sign_of_a_zero<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + KeyedGate,
    C: ReadBack + KeyedGate,
{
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
        let keyed_row: Vec<f32> = key.iter().chain(&value).copied().collect();
        let given = [&weights[..], &keyed_row[..], &stream[..]];
        let got = keyed(&pair.device, &p, 1, given);
        let want = keyed(&pair.cpu, &p, 1, given);
        near(name, &got, &want, 1e-6);
    }
}

/// The sum is in channel order: on a stream whose product cancels, the gate's sign is the sum's.
pub fn a_keyed_gates_sum_is_in_channel_order<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + KeyedGate,
    C: ReadBack + KeyedGate,
{
    let p = KeyedParams {
        dtype: DType::F32,
        streams: 1,
        width: 3,
        eps: 1e-20,
        floor: 1e-6,
    };
    // In channel order the products sum to `+0`: 2^26 - 1 rounds to 2^26. In another order they would sum to -1, and the gate fall
    // below a half.
    let stream = [67_108_864.0, 1.0, -67_108_864.0];
    let keyed_row = [1.0, -1.0, 1.0, 0.0, 4.0, 0.0];
    let given = [&[1.0; 3][..], &keyed_row[..], &stream[..]];
    let got = keyed(&pair.device, &p, 1, given);
    let want = keyed(&pair.cpu, &p, 1, given);
    assert!(want[1] > 3.0, "{want:?}");
    assert!(
        (got[1] - want[1]).abs() < 1e-5,
        "{got:?} instead of {want:?}"
    );
    assert_eq!([got[0], got[2]], [want[0], want[2]]);
}

#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn gated<B: ReadBack + StreamGate>(backend: &B, p: &GateParams, rows: usize) -> Vec<u8> {
    let width = p.streams * p.hidden;
    let keys = upload(
        backend,
        p.dtype,
        &[rows, width],
        &around(rows * width, 1, 1.0),
    );
    let mut streams = around(rows * width, 2, 1.0);
    // A stream that the key doesn't see at all.
    streams[..p.hidden].iter_mut().for_each(|v| *v = 0.0);
    let streams = upload(backend, p.dtype, &[rows, width], &streams);
    let value = upload(
        backend,
        p.dtype,
        &[rows, p.hidden],
        &around(rows * p.hidden, 3, 2.0 + p.hidden as f32 / 1e4),
    );
    output(
        backend,
        &TensorDesc::new(p.dtype, [rows, width]),
        |batch, out| backend.stream_gate(batch, p, &keys, &streams, &value, out),
    )
    .unwrap()
}

/// Gates of a value per stream, one of them a stream the key doesn't see: near the CPU's.
pub fn stream_gates_agree_with_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + StreamGate,
    C: ReadBack + StreamGate,
{
    for dtype in TYPES {
        for (streams, hidden) in [(4, 2048), (3, 37), (1, 64)] {
            for rows in [1, 6] {
                let p = GateParams {
                    dtype,
                    streams,
                    hidden,
                };
                let name = format!("{dtype:?}, {streams} streams of {hidden}, {rows} rows");
                let got = floats(dtype, &gated(&pair.device, &p, rows));
                let want = floats(dtype, &gated(&pair.cpu, &p, rows));
                near(&name, &got, &want, part_of(dtype));
            }
        }
    }
}

fn gate_of<B: ReadBack + StreamGate>(backend: &B, [keys, streams, value]: [&[f32]; 3]) -> Vec<u8> {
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

/// In channel order a gate's sum is zero: 2^26 + 1 rounds to 2^26. Over lanes it would be one.
pub fn a_gates_sum_is_in_channel_order<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + StreamGate,
    C: ReadBack + StreamGate,
{
    let inputs: [&[f32]; 3] = [
        &[67_108_864.0, 1.0, -67_108_864.0],
        &[1.0; 3],
        &[3.0, -2.0, 1.0],
    ];
    let (got, want) = (gate_of(&pair.device, inputs), gate_of(&pair.cpu, inputs));
    same("a sum that cancels", &got, &want, DType::F32);
    assert_eq!(floats(DType::F32, &got), [1.5, -1.0, 0.5]);
}

/// The short convolution of `x` by `backend` over [`PARTS`], and each part's window after it.
fn convolved<B: ReadBack + ShortConv>(
    backend: &B,
    p: &ShortConvParams,
    x: &[f32],
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let reach = p.reach().unwrap().max(1);
    let rows = x.len() / p.channels;
    let weight = upload(
        backend,
        DType::F32,
        &[p.channels, p.taps],
        &around(p.channels * p.taps, 4, 0.7),
    );
    let x = upload(backend, p.dtype, &[rows, p.channels], x);
    let kept: Vec<B::Buffer> = (0..PARTS.len())
        .map(|i| {
            let window = around(3 * reach * p.channels, 10 + i, 1.5);
            upload(backend, p.dtype, &[3 * reach, p.channels], &window)
        })
        .collect();
    let mut next: Vec<B::Buffer> = PARTS
        .iter()
        .map(|part| {
            let rows = if part.every_row { part.rows } else { 1 };
            let desc = TensorDesc::new(p.dtype, [rows * reach, p.channels]);
            backend.alloc(&desc).unwrap()
        })
        .collect();

    let out = output(
        backend,
        &TensorDesc::new(p.dtype, [rows, p.channels]),
        |batch, out| {
            let mut sequences: Vec<KeptTensor<'_, B>> = (PARTS.iter().zip(&kept))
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
    (out, next.iter().map(|next| read(backend, next)).collect())
}

/// Near the CPU's, and its windows after them in its bytes.
pub fn short_convolutions_agree_with_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + ShortConv,
    C: ReadBack + ShortConv,
{
    for dtype in TYPES {
        for (channels, taps, dilation) in [(2048, 4, 1), (37, 3, 2), (64, 2, 3)] {
            let p = ShortConvParams {
                dtype,
                channels,
                taps,
                dilation,
            };
            let x = around(ROWS * channels, channels, 2.0);
            let name = format!("{dtype:?}, {channels} channels, {taps} taps, every {dilation}");
            let (got, got_next) = convolved(&pair.device, &p, &x);
            let (want, want_next) = convolved(&pair.cpu, &p, &x);
            near(
                &name,
                &floats(dtype, &got),
                &floats(dtype, &want),
                part_of(dtype),
            );
            for (i, (got, want)) in got_next.iter().zip(&want_next).enumerate() {
                same(&format!("{name}: window of part {i}"), got, want, dtype);
            }
        }
    }
}
