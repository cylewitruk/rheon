//! N-gram ids and keyed gates, against the CPU's.

use rheon_core::{Backend, Completion as _, DType, Queue as _, ReadBack, Result};
use rheon_layers_base::KeptTensor;
use rheon_layers_embed::{KeyedGate, KeyedParams, NGramHash, NGramIds};
use values::{floats, near};

mod layers;
mod values;

use layers::{noise, read, upload, upload_bytes, values as made_up};

type Cpu = rheon_backend_cpu::Backend;
/// The device's backend, made only by [`device`].
type Device = rheon_backend_cuda::Backend;

fn device() -> Device {
    Device::new().unwrap()
}

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Bytes of a token.
const TOKEN: usize = size_of::<u32>();

/// A sequence's part of a step: its first place, rows, the slot of its kept tokens, and whether it keeps them after every row.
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

fn u32s<B: Backend>(backend: &B, values: &[u32]) -> B::Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(backend, &bytes)
}

/// Runs what `record` records.
fn run<B: Backend>(backend: &B, record: impl FnOnce(&mut B::Batch) -> Result<()>) -> Result<()> {
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    record(&mut batch)?;
    queue.commit(batch).wait_host()
}

/// The ids of `tokens` and each part's kept tokens after them, from kept tokens of 3 slots each; the tokens mapped by `map` if given.
fn ids<B: ReadBack + NGramIds>(
    backend: &B,
    hash: &NGramHash,
    parts: &[Part],
    tokens: &[u32],
    map: Option<&[u32]>,
) -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
    let context = hash.n - 1;
    let tokens_buffer = u32s(backend, tokens);
    let map = map.map(|map| u32s(backend, map));
    let kept: Vec<B::Buffer> = (0..parts.len())
        .map(|i| {
            let kept = (0..3 * context).map(|t| u32::try_from((t * 5 + i * 3) % 11).unwrap());
            u32s(backend, &kept.collect::<Vec<_>>())
        })
        .collect();
    let mut next: Vec<B::Buffer> = (parts.iter())
        .map(|p| {
            noise(
                backend,
                (if p.every_row { p.rows } else { 1 }) * context * TOKEN,
            )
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
    assert_eq!(got.0, want.0, "{name}: ids");
    assert!(want.0.iter().any(|&byte| byte != 0), "{name}: some ids");
    for (i, (got, want)) in got.1.iter().zip(&want.1).enumerate() {
        assert_eq!(got, want, "{name}: kept tokens of part {i}");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn ngram_ids_are_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    let hash = hash();
    // End tokens among the others.
    let tokens: Vec<u32> = (0..u32::try_from(ROWS).unwrap())
        .map(|t| if t % 4 == 2 { 7 } else { 1000 + t * 7919 })
        .collect();
    let got = ids(&cuda, &hash, &PARTS, &tokens, None).unwrap();
    let want = ids(&cpu, &hash, &PARTS, &tokens, None).unwrap();
    same_ids("ids", &got, &want);
}

/// A sequence's ids are the same in one step as in two, the second hashing what the first kept.
#[test]
#[ignore = "needs a CUDA device"]
fn ngram_ids_carry_across_steps() {
    fn split<B: ReadBack + NGramIds>(
        backend: &B,
        hash: &NGramHash,
        tokens: &[u32],
    ) -> [Vec<u8>; 2] {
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
        let tokens_buffer = u32s(backend, &tokens[5..]);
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
    let hash = NGramHash {
        fill: 2,
        stop: Some(5),
        ..hash()
    };
    let tokens = [11, 5, 12, 13, 14, 15, 5, 16];
    let [whole, steps] = split(&device(), &hash, &tokens);
    assert_eq!(whole, steps);
    let [want, _] = split(&Cpu::new(), &hash, &tokens);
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

#[test]
#[ignore = "needs a CUDA device"]
fn ngram_ids_that_fill_apart_from_their_stop_or_map_their_tokens_are_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    // Tokens 3 and 10, which map alike; 12, which maps to the stop; and 5, the stop itself.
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
            let got = ids(&cuda, &hash, &PARTS, &tokens, map).unwrap();
            let want = ids(&cpu, &hash, &PARTS, &tokens, map).unwrap();
            same_ids(&name, &got, &want);
        }
    }
}

/// Two tokens that map to one id hash alike, and are kept alike.
#[test]
#[ignore = "needs a CUDA device"]
fn tokens_that_map_alike_hash_alike() {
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
    let cuda = device();
    let got = ids(&cuda, &hash, &PARTS, &tokens, Some(&map)).unwrap();
    assert_eq!(got, ids(&cuda, &hash, &PARTS, &other, Some(&map)).unwrap());
    same_ids(
        "mapped",
        &got,
        &ids(&Cpu::new(), &hash, &PARTS, &tokens, Some(&map)).unwrap(),
    );
    let unmapped = |tokens| ids(&cuda, &hash, &PARTS, tokens, None).unwrap();
    assert_ne!(unmapped(&tokens), unmapped(&other));
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_token_past_the_map_fails_its_batch() {
    let tokens: Vec<u32> = (0..u32::try_from(ROWS).unwrap())
        .map(|t| if t == 4 { 64 } else { t })
        .collect();
    let map = map();
    let hash = NGramHash {
        fill: 2,
        stop: None,
        ..hash()
    };
    assert!(ids(&device(), &hash, &PARTS, &tokens, Some(&map)).is_err());
    assert!(ids(&Cpu::new(), &hash, &PARTS, &tokens, Some(&map)).is_err());
    // The same tokens within the map pass.
    let within: Vec<u32> = tokens.iter().map(|&t| t % 64).collect();
    assert!(ids(&device(), &hash, &PARTS, &within, Some(&map)).is_ok());
}

/// Each stream of `rows` rows plus a value, gated by its key: weights, keys and streams from made-up values unless given.
fn keyed<B: ReadBack + KeyedGate>(
    backend: &B,
    p: &KeyedParams,
    rows: usize,
    given: Option<[&[f32]; 3]>,
) -> Vec<u8> {
    let width = p.streams * p.width;
    let made = [
        made_up(p.streams * p.width, 4, 196.0),
        made_up(rows * (width + p.width), 5, 65.0),
        made_up(rows * width, 6, 49.0),
    ];
    let [weights, keyed, streams] = given.unwrap_or([&made[0], &made[1], &made[2]]);
    let weights = upload(backend, DType::F32, weights);
    let keyed = upload(backend, p.dtype, keyed);
    let streams = upload(backend, p.dtype, streams);
    let mut out = noise(backend, rows * width * p.dtype.size_bytes());
    run(backend, |batch| {
        backend.keyed_gate(batch, p, &weights, &keyed, &streams, &mut out)
    })
    .unwrap();
    read(backend, &out)
}

/// Near the CPU's: the gate's `sigmoid` takes the device's `exp`.
#[test]
#[ignore = "needs a CUDA device"]
fn keyed_gates_agree_with_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    for dtype in DTYPES {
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
                let [got, want] = [keyed(&cuda, &p, rows, None), keyed(&cpu, &p, rows, None)]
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
#[ignore = "needs a CUDA device"]
fn a_keyed_gate_keeps_the_sign_of_a_zero() {
    let (cuda, cpu) = (device(), Cpu::new());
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
        let [got, want] = [
            keyed(&cuda, &p, 1, Some(given)),
            keyed(&cpu, &p, 1, Some(given)),
        ]
        .map(|b| floats(p.dtype, &b));
        near(name, &got, &want, 1e-6);
    }
}

/// The sum is in channel order: on a stream whose product cancels, the gate's sign is the sum's.
#[test]
#[ignore = "needs a CUDA device"]
fn a_keyed_gates_sum_is_in_channel_order() {
    let (cuda, cpu) = (device(), Cpu::new());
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
    let [got, want] = [
        keyed(&cuda, &p, 1, Some(given)),
        keyed(&cpu, &p, 1, Some(given)),
    ]
    .map(|b| floats(DType::F32, &b));
    assert!(want[1] > 3.0, "{want:?}");
    assert!(
        (got[1] - want[1]).abs() < 1e-5,
        "{got:?} instead of {want:?}"
    );
    assert_eq!([got[0], got[2]], [want[0], want[2]]);
}
