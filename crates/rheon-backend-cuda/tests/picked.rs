//! Reads by picks of several sources, in one softmax, against the CPU's.

use std::assert_matches;

use rheon_core::{
    Backend, CacheRows, Completion as _, DType, Error, Profile, Queue as _, ReadBack, TensorDesc,
    TensorView,
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, Combining, KeyedRows, PickError, PickOrder, PickedReads,
        PickedSource, ScoreStep, UNPICKED, Weighting,
    },
    base::CopyRows,
};
use rheon_testing::{
    cause,
    device::upload_bytes,
    values::{bytes, function_limit, pattern, within_steps as same},
};

type Cpu = rheon_backend_cpu::Backend;
type Device = rheon_backend_cuda::Backend;

/// The backend under test.
fn device() -> Device {
    Device::new().unwrap()
}

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

const PARAMS: AttendParams = AttendParams {
    dtype: DType::F32,
    heads: 4,
    key_heads: 2,
    key: 8,
    value: 6,
    scale: 0.3,
};

/// Each sequence's first row's place and rows.
const SPANS: [(usize, usize); 2] = [(40, 6), (900, 1)];

/// How a source's keys and values are held: in two buffers, or in one as two adjacent segments.
#[derive(Clone, Copy, Debug)]
enum Held {
    Apart,
    Adjacent,
}

/// A source: of each sequence, its first key's place and keys; each row's picks, `width` of them; how its keys are held.
struct Source {
    sequences: Vec<(usize, usize)>,
    picks: Vec<u32>,
    width: usize,
    held: Held,
}

/// `picks`, then [`UNPICKED`] to `width`.
fn row(picks: impl IntoIterator<Item = usize>, width: usize) -> Vec<u32> {
    let mut row: Vec<u32> = picks
        .into_iter()
        .map(|p| u32::try_from(p).unwrap())
        .collect();
    assert!(row.len() <= width);
    row.resize(width, UNPICKED);
    row
}

/// Each row's place.
fn places() -> impl Iterator<Item = usize> {
    SPANS.iter().flat_map(|&(start, rows)| start..start + rows)
}

/// Sources as a model of a window and compressed entries reads them: a window of the last places, entries that start elsewhere, and
/// if `three`, between them a source that rows of the first sequence don't pick from, which holds none of its keys. The row at place 41
/// reads nothing at all.
fn sources(three: bool) -> Vec<Source> {
    let window = 8;
    let firsts = [30, 890];
    let picks = places()
        .flat_map(|place| {
            let first = firsts[usize::from(place >= 900)];
            let picks = place.saturating_sub(window - 1).max(first)..=place;
            row(picks.filter(|_| place != 41), window)
        })
        .collect();
    let mut all = vec![Source {
        sequences: vec![(30, 16), (890, 11)],
        picks,
        width: window,
        held: Held::Apart,
    }];
    if three {
        let picks = places()
            .flat_map(|place| {
                let picks = (7..30).step_by(4).filter(|_| place >= 900);
                row(picks, 10)
            })
            .collect();
        all.push(Source {
            sequences: vec![(0, 0), (7, 30)],
            picks,
            width: 10,
            held: Held::Adjacent,
        });
    }
    let picks = places()
        .flat_map(|place| {
            let picks: Vec<usize> = if place >= 900 {
                (100..150).step_by(3).take(6).collect()
            } else {
                (2..=(place / 4).min(21)).step_by(2).collect()
            };
            row(picks.into_iter().filter(|_| place != 41), 10)
        })
        .collect();
    all.push(Source {
        sequences: vec![(2, 20), (100, 50)],
        picks,
        width: 10,
        held: Held::Adjacent,
    });
    all
}

/// `held` rows in `buffers`: two segments of one buffer, or a segment of each of two.
fn segments<B: Backend>(buffers: &[B::Buffer], held: usize) -> Vec<CacheRows<'_, B>> {
    let half = held / 2;
    let rows = |buffer, start, rows| CacheRows {
        buffer,
        start,
        rows,
    };
    match buffers {
        [] => Vec::new(),
        [one] => vec![rows(one, 0, half), rows(one, half, held - half)],
        [a, b] => vec![rows(a, 0, half), rows(b, 0, held - half)],
        _ => unreachable!("one buffer or two"),
    }
}

/// The rows of the sequences, each reading its picks of every source of `sources` in one softmax, with a distance step if `distance`
/// and a sink if given.
fn read<B: AttendPicked + CopyRows + ReadBack>(
    backend: &B,
    p: &AttendParams,
    sources: &[Source],
    distance: bool,
    sink: Option<&[f32]>,
) -> Vec<u8> {
    let (done, out) = read_written(backend, p, (sources, None), distance, sink, Weighting::Wide);
    done.unwrap();
    out
}

/// The same, the picks of each source copied over by `written`'s in the same batch, before the read if given: the batch's outcome,
/// and the bytes of the output, which starts as `0xee`s.
#[expect(
    clippy::too_many_lines,
    reason = "a read's operands, and picks written over in its batch"
)]
fn read_written<B: AttendPicked + CopyRows + ReadBack>(
    backend: &B,
    p: &AttendParams,
    (sources, written): (&[Source], Option<&[Vec<u32>]>),
    distance: bool,
    sink: Option<&[f32]>,
    weighting: Weighting,
) -> (rheon_core::Result<()>, Vec<u8>) {
    let w = p.widths().unwrap();
    let rows: usize = SPANS.iter().map(|&(_, rows)| rows).sum();
    let upload = |dtype: DType, values: &[f32]| {
        let bytes = bytes(dtype, values);
        let desc = TensorDesc::new(DType::U8, [bytes.len()]);
        backend
            .upload(&TensorView::new(desc, &bytes).unwrap())
            .unwrap()
    };
    // Of each source and sequence, its keys' and values' buffers.
    let mut seed = 1;
    let buffers: Vec<Vec<[Vec<B::Buffer>; 2]>> = (sources.iter())
        .map(|source| {
            (source.sequences.iter())
                .map(|&(_, held)| {
                    [w.keys, w.values].map(|width| {
                        seed += 1;
                        let all = pattern(held * width, seed);
                        match source.held {
                            _ if held == 0 => Vec::new(),
                            Held::Adjacent => vec![upload(p.dtype, &all)],
                            Held::Apart => {
                                let (a, b) = all.split_at(held / 2 * width);
                                vec![upload(p.dtype, a), upload(p.dtype, b)]
                            }
                        }
                    })
                })
                .collect()
        })
        .collect();
    let keyed: Vec<Vec<KeyedRows<'_, B>>> = (sources.iter().zip(&buffers))
        .map(|(source, buffers)| {
            (source.sequences.iter().zip(buffers).zip(SPANS))
                .map(
                    |((&(first, held), [keys, values]), (start, rows))| KeyedRows {
                        start,
                        rows,
                        first,
                        keys: segments(keys, held),
                        values: segments(values, held),
                    },
                )
                .collect()
        })
        .collect();
    let upload_picks = |picks: &[u32], width: usize| {
        let bytes: Vec<u8> = picks.iter().flat_map(|w| w.to_le_bytes()).collect();
        let desc = TensorDesc::new(DType::U32, [rows, width]);
        backend
            .upload(&TensorView::new(desc, &bytes).unwrap())
            .unwrap()
    };
    let mut picks: Vec<B::Buffer> = (sources.iter())
        .map(|source| upload_picks(&source.picks, source.width))
        .collect();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    for ((source, picks), written) in sources
        .iter()
        .zip(&mut picks)
        .zip(written.into_iter().flatten())
    {
        let written = upload_picks(written, source.width);
        let from = CacheRows {
            buffer: &written,
            start: 0,
            rows: 1,
        };
        let width = rows * source.width * 4;
        backend
            .copy_rows(&mut batch, width, &[from], picks)
            .unwrap();
    }
    let picked: Vec<PickedSource<'_, B>> = (keyed.iter().zip(&picks).zip(sources))
        .map(|((keyed, picks), source)| PickedSource::ascending(keyed, (picks, source.width)))
        .collect();
    let queries = upload(p.dtype, &pattern(rows * w.queries, 99));
    let all_rows = CacheRows {
        buffer: &queries,
        start: 0,
        rows,
    };
    let by = upload(DType::F32, &[0.05, -0.1, 0.0, 0.2]);
    let sink = sink.map(|sink| upload(DType::F32, sink));
    let combining = Combining {
        steps: if distance {
            vec![ScoreStep::Distance(&by)]
        } else {
            Vec::new()
        },
        sink: sink.as_ref(),
        weighting,
    };
    let len = rows * w.read * p.dtype.size_bytes();
    let mut out = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U8, [len]), &vec![0xee; len]).unwrap())
        .unwrap();
    backend
        .attend_picked(&mut batch, p, &combining, &all_rows, &picked, &mut out)
        .unwrap();
    let done = queue.commit(batch).wait_host();
    (done, backend.read_back(&out).unwrap())
}

/// Two sources of different first places, and three with an empty one between, with a distance step or none, a sink or none, keys
/// in buffers apart and adjacent in one, a row that reads nothing: the CPU's, within the device's `exp`.
#[test]
#[ignore = "needs a CUDA device"]
fn reads_of_several_sources_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let sinks: [Option<&[f32]>; 2] = [None, Some(&[0.5, -1.0, 2.0, f32::NEG_INFINITY])];
    for dtype in DTYPES {
        let p = AttendParams { dtype, ..PARAMS };
        let row = p.widths().unwrap().read * dtype.size_bytes();
        for three in [false, true] {
            for distance in [false, true] {
                for sink in sinks {
                    let sources = sources(three);
                    let want = read(&cpu, &p, &sources, distance, sink);
                    let got = read(&device, &p, &sources, distance, sink);
                    let what = format!("{dtype:?}, three {three}, distance {distance}, {sink:?}");
                    same(dtype, &got, &want, function_limit(dtype), &what);
                    // The row at place 41 reads nothing: zeros. The others don't.
                    assert!(want[row..2 * row].iter().all(|&b| b == 0), "{what}");
                    assert!(want[..row].iter().any(|&b| b != 0), "{what}");
                }
            }
        }
    }
}

/// A sink that isn't a number makes the denominator, and so every weight, NaN; one of -∞ weighs nothing: the CPU's.
#[test]
#[ignore = "needs a CUDA device"]
fn sinks_that_are_not_finite_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let sink = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 1.0];
    for dtype in DTYPES {
        let p = AttendParams { dtype, ..PARAMS };
        let sources = sources(true);
        let want = read(&cpu, &p, &sources, true, Some(&sink));
        let got = read(&device, &p, &sources, true, Some(&sink));
        same(
            dtype,
            &got,
            &want,
            function_limit(dtype),
            &format!("{dtype:?}"),
        );
    }
}

/// A row of picks that names a place before its source's first, after the row, past the keys, twice, or after an [`UNPICKED`], of the
/// first source or a later one, of the first row or a later one, written in the batch over valid picks before the read: recorded, the
/// batch fails with the CPU's error for the pick, and the output is left as it was.
#[test]
#[ignore = "needs a CUDA device"]
fn a_wrong_pick_fails_its_batch() {
    wrong_picks(&device());
}

/// A second CPU queue exercises the same invalid rows without a CUDA installation.
#[test]
fn wrong_pick_reference() {
    wrong_picks(&Cpu::new());
}

/// Compare the exact bad row and reason across the reference and the tested backend.
fn wrong_picks<B: AttendPicked + CopyRows + ReadBack>(device: &B) {
    let cpu = Cpu::new();
    // Of the window's or the entries' source, a row, a slot and its pick. The row at place 44 (row 4) picks 37 to 44 of the window
    // (keys 30 to 45) and 2, 4, 6, 8, 10 of the entries (keys 2 to 21); the row at place 900, 100 to 115 by 3 of the entries.
    let wrong: [(&str, bool, usize, usize, u32); 7] = [
        ("before the first", true, 0, 0, 1),
        ("after the row", false, 4, 7, 45),
        ("past the keys", true, 4, 4, 22),
        ("twice", true, 4, 1, 2),
        ("not ascending", true, 4, 2, 3),
        ("after none", true, 4, 6, 12),
        ("past a later row's keys", true, 6, 5, 160),
    ];
    let sources = sources(true);
    let len = read(&cpu, &PARAMS, &sources, false, None).len();
    for (what, entries, row, slot, pick) in wrong {
        let mut written: Vec<Vec<u32>> = sources.iter().map(|s| s.picks.clone()).collect();
        let source = if entries { written.len() - 1 } else { 0 };
        written[source][row * sources[source].width + slot] = pick;
        let outcomes = [
            (
                "CPU",
                read_written(
                    &cpu,
                    &PARAMS,
                    (&sources, Some(&written)),
                    false,
                    None,
                    Weighting::Wide,
                ),
            ),
            (
                "device",
                read_written(
                    device,
                    &PARAMS,
                    (&sources, Some(&written)),
                    false,
                    None,
                    Weighting::Wide,
                ),
            ),
        ];
        let mut errors = Vec::new();
        for (backend, (done, out)) in outcomes {
            let Err(Error::Upstream(error)) = done else {
                panic!("{what}, {backend}: {done:?}");
            };
            assert_matches!(&*error, Error::Mismatch(_), "{what}, {backend}");
            assert_eq!(out, vec![0xee; len], "{what}, {backend}: the output");
            errors.push(error);
        }
        let reason = |i: usize| cause::<PickError>(&*errors[i]);
        assert_eq!(reason(0), reason(1), "{what}");
    }
}

rheon_testing::tests_on! {
    [#[ignore = "needs a CUDA device"]] device(), [rheon_testing::contract::picked]:
    wrong_picks_fail_their_batch,
    a_call_reads_its_rows_of_buffers_of_all,
    latent_rows_that_pick_nothing_read_zeros,
    latent_reads_refuse_what_they_cant_read,
    calls_past_their_buffers_are_refused,
    wide_ranges_read_as_their_places_listed,
    latent_ranges_read_as_their_places_listed,
    mixed_sources_read_ranges_as_listed,
    mixed_sources_in_blocks_read_ranges_as_listed,
    wrong_ranges_are_refused,
    an_oversized_row_is_read_or_refused,
}

/// Reads that replay another engine's rounding, a latent read staged or once in *Replay*, are refused.
#[test]
#[ignore = "needs a CUDA device"]
fn staged_and_once_replay_are_refused() {
    let device = device();
    let p = AttendParams {
        key_heads: 1,
        value: PARAMS.key,
        ..PARAMS
    };
    let keys = upload_bytes(&device, &[0; 4 * 8 * 4]);
    let cached = || {
        vec![CacheRows {
            buffer: &keys,
            start: 0,
            rows: 4,
        }]
    };
    let sequences = [KeyedRows {
        start: 3,
        rows: 1,
        first: 0,
        keys: cached(),
        values: cached(),
    }];
    let words: Vec<u8> = [0_u32, 1, 2, 3]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let picks = upload_bytes(&device, &words);
    let queries = device
        .alloc(&TensorDesc::new(DType::F32, [1, p.heads * p.key]))
        .unwrap();
    let queries = CacheRows {
        buffer: &queries,
        start: 0,
        rows: 1,
    };
    let mut out = device
        .alloc(&TensorDesc::new(DType::F32, [1, p.heads * p.value]))
        .unwrap();
    let lengths = [4];
    let refused = [
        (Weighting::Staged, Some(&lengths[..])),
        (
            Weighting::Once {
                profile: Profile::Replay,
            },
            None,
        ),
    ];
    for (weighting, lengths) in refused {
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        let sources = [PickedSource {
            sequences: &sequences,
            reads: PickedReads::Listed {
                picks: (&picks, 4),
                order: PickOrder::Ascending,
                lengths,
            },
        }];
        let queue = device.new_queue().unwrap();
        let mut batch = queue.batch();
        let result = device.attend_picked(&mut batch, &p, &combining, &queries, &sources, &mut out);
        assert_matches!(result, Err(Error::Capability(_)), "{weighting:?}");
    }
}

/// The middle source reserves ten slots even where it has no keys. With eleven
/// slots per block this changes the grouping of the final source's first picks.
fn blocked<B: AttendPicked + CopyRows + ReadBack>(backend: &B) {
    let cpu = Cpu::new();
    let all = sources(true);
    let sink = [0.5, -1., 2., f32::NEG_INFINITY];
    for dtype in DTYPES {
        let p = AttendParams { dtype, ..PARAMS };
        for (slots, rounded) in [
            (11, DType::BF16),
            (3, DType::BF16),
            (64, DType::BF16),
            (5, DType::F32),
        ] {
            let weighting = Weighting::Blocks { slots, rounded };
            let (ok, expected) = read_written(&cpu, &p, (&all, None), true, Some(&sink), weighting);
            ok.unwrap();
            let (ok, actual) =
                read_written(backend, &p, (&all, None), true, Some(&sink), weighting);
            ok.unwrap();
            same(
                dtype,
                &actual,
                &expected,
                function_limit(dtype),
                &format!("{dtype:?}, {weighting:?}"),
            );
            let n = p.widths().unwrap().read * dtype.size_bytes();
            assert_eq!(actual[n..2 * n], vec![0; n]);
        }
    }
}

#[test]
fn block_reference() {
    blocked(&Cpu::new());
    rheon_testing::contract::picked::mixed_sources_in_blocks_read_ranges_as_listed(&Cpu::new());
}

#[test]
#[ignore = "needs a CUDA device"]
fn block_reads_keep_empty_slots() {
    blocked(&device());
}
