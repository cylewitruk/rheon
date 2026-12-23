//! Reads by picks: each row's picks checked in their order before anything is read by them, a call's rows found among buffers of all
//! of a step's, what a latent read refuses, and ranges read as picks of their places are.

use std::{assert_matches, iter, ops::Range, slice};

use rheon_core::{
    Backend, CacheRows, DType, Error, Profile, Queue as _, ReadBack, Result, TensorDesc,
};
use rheon_layers::{
    attn::{
        Attend, AttendParams, AttendPicked, Combining, KeyedRows, PickOrder, PickedReads,
        PickedSource, ScoreStep, UNPICKED, Weighting, sources::All,
    },
    base::Unary,
};

use crate::{
    device::{noise, read_bytes, run, upload, upload_bytes},
    values,
};

/// A latent read's sizes: one key head, as wide as its values.
const PARAMS: AttendParams = AttendParams {
    dtype: DType::F32,
    heads: 2,
    key_heads: 1,
    key: 32,
    value: 32,
    scale: 0.5,
};

/// Keys held, the place of the first row and the rows, places of a block, and picks of a row.
const HELD: usize = 12;
const START: usize = 9;
const ROWS: usize = 3;
const BLOCK: usize = 4;
const WIDTH: usize = 12;

/// A latent read in *Native*.
const ONCE: Weighting = Weighting::Once {
    profile: Profile::Native,
};

/// Rows at places 9, 10 and 11: blocks 1 and 0 and the unfinished one; block 0 and the unfinished one; blocks 2 and 0.
fn picked(order: PickOrder) -> [Vec<u32>; ROWS] {
    let rows = [
        vec![4, 5, 6, 7, 0, 1, 2, 3, 8, 9],
        vec![0, 1, 2, 3, 8, 9, 10],
        vec![8, 9, 10, 11, 0, 1, 2, 3],
    ];
    rows.map(|mut row| {
        if order == PickOrder::Ascending {
            row.sort_unstable();
        }
        row
    })
}

/// Each row's count of picks.
fn lengths(rows: &[Vec<u32>]) -> Vec<usize> {
    let count = |row: &Vec<u32>| row.iter().take_while(|&&p| p != UNPICKED).count();
    rows.iter().map(count).collect()
}

/// A case's buffers: queries, keys in two segments (the first from its buffer's second row), and other keys as wide.
struct Held<B: Backend> {
    queries: B::Buffer,
    segments: [B::Buffer; 2],
    other: B::Buffer,
}

impl<B: Backend> Held<B> {
    fn new(backend: &B) -> Self {
        let (width, key) = (PARAMS.heads * PARAMS.key, PARAMS.key);
        let made = |count: usize, seed: u64| values::hashed(count, seed);
        Self {
            queries: upload(backend, PARAMS.dtype, &made(ROWS * width, 1)),
            segments: [
                upload(backend, PARAMS.dtype, &made(6 * key, 2)),
                upload(backend, PARAMS.dtype, &made(7 * key, 3)),
            ],
            other: upload(backend, PARAMS.dtype, &made(HELD * key, 4)),
        }
    }

    /// The keys, which are the values.
    fn keys(&self) -> Vec<CacheRows<'_, B>> {
        let [first, second] = &self.segments;
        vec![
            CacheRows {
                buffer: first,
                start: 1,
                rows: 5,
            },
            CacheRows {
                buffer: second,
                start: 0,
                rows: HELD - 5,
            },
        ]
    }

    /// The sequence's rows `rows` of the step, which read the keys from place `first`.
    fn sequence(&self, rows: (usize, usize), first: usize) -> KeyedRows<'_, B> {
        KeyedRows {
            start: START + rows.0,
            rows: rows.1,
            first,
            keys: self.keys(),
            values: self.keys(),
        }
    }

    /// Rows `rows` of the queries.
    const fn queries(&self, (start, rows): (usize, usize)) -> CacheRows<'_, B> {
        CacheRows {
            buffer: &self.queries,
            start,
            rows,
        }
    }
}

/// Rows of picks, each padded to [`WIDTH`].
fn words<B: Backend>(backend: &B, rows: &[Vec<u32>]) -> B::Buffer {
    let padded = rows.iter().flat_map(|row| {
        row.iter()
            .copied()
            .chain(iter::repeat(UNPICKED))
            .take(WIDTH)
    });
    let bytes: Vec<u8> = padded.flat_map(u32::to_le_bytes).collect();
    upload_bytes(backend, &bytes)
}

/// The read of `sequences`, the call's `queries`, by `picks` in `order`, weighed by `weighting`, with each row's `lengths` if staged,
/// into `out`.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
fn read<B: AttendPicked>(
    backend: &B,
    batch: &mut B::Batch,
    weighting: Weighting,
    queries: &CacheRows<'_, B>,
    sequences: &[KeyedRows<'_, B>],
    (picks, order): (&B::Buffer, PickOrder),
    lengths: &[usize],
    out: &mut B::Buffer,
) -> Result<()> {
    let combining = Combining {
        steps: Vec::new(),
        sink: None,
        weighting,
    };
    let sources = [PickedSource {
        sequences,
        reads: PickedReads::Listed {
            picks: (picks, WIDTH),
            order,
            lengths: (weighting == Weighting::Staged).then_some(lengths),
        },
    }];
    backend.attend_picked(batch, &PARAMS, &combining, queries, &sources, out)
}

/// The bytes of the step's rows, read in one call by rows of `picks` in `order`, or `Err` if the call or its batch fails.
fn read_all<B: AttendPicked + ReadBack>(
    backend: &B,
    held: &Held<B>,
    weighting: Weighting,
    (picks, order): (&[Vec<u32>], PickOrder),
    lengths: &[usize],
) -> Result<Vec<u8>> {
    let picks = words(backend, picks);
    let sequences = [held.sequence((0, ROWS), 0)];
    let mut out = noise(backend, ROWS * PARAMS.heads * PARAMS.value * 4);
    let queries = held.queries((0, ROWS));
    let order = (&picks, order);
    run(backend, |batch| {
        read(
            backend, batch, weighting, &queries, &sequences, order, lengths, &mut out,
        )
    })?;
    Ok(read_bytes(backend, &out))
}

/// A row of picks that names a place twice, isn't in its order, names a place after its row, or names one after its first
/// [`UNPICKED`], fails its batch, read `Wide` or `Once`.
pub fn wrong_picks_fail_their_batch<B: AttendPicked + ReadBack>(backend: &B) {
    wrong_picks(backend, &[Weighting::Wide, ONCE]);
}

/// As [`wrong_picks_fail_their_batch`], read `Staged`; so does a row whose length isn't its count of picks.
pub fn wrong_staged_picks_fail_their_batch<B: AttendPicked + ReadBack>(backend: &B) {
    wrong_picks(backend, &[Weighting::Staged]);
}

fn wrong_picks<B: AttendPicked + ReadBack>(backend: &B, weighings: &[Weighting]) {
    type Spoil = fn(&mut Vec<u32>);
    let held = Held::new(backend);
    let common: [(&str, Spoil); 2] = [
        ("after its row", |row| *row.last_mut().unwrap() = 10),
        ("after its end", |row| {
            row.resize(WIDTH, UNPICKED);
            row[WIDTH - 1] = 3;
        }),
    ];
    let ascending: [(&str, Spoil); 2] = [
        ("twice", |row| row[1] = row[0]),
        ("out of order", |row| row.swap(1, 2)),
    ];
    let blocks: [(&str, Spoil); 5] = [
        ("a block twice", |row| {
            row[4..8].copy_from_slice(&[4, 5, 6, 7]);
        }),
        ("a block from other than its first place", |row| {
            row[..4].copy_from_slice(&[5, 6, 7, 8]);
        }),
        ("a block's places out of order", |row| row.swap(1, 2)),
        ("the rest out of order", |row| row.swap(8, 9)),
        ("the rest before the unfinished block", |row| {
            row.truncate(9);
            row[8] = 7;
        }),
    ];
    let orders: [(PickOrder, &[(&str, Spoil)]); 2] = [
        (PickOrder::Ascending, &ascending),
        (PickOrder::Blocks { block: BLOCK }, &blocks),
    ];
    for &weighting in weighings {
        for (order, own) in orders {
            let good = picked(order);
            let read = |picks: &[Vec<u32>], lengths: &[usize]| {
                read_all(backend, &held, weighting, (picks, order), lengths)
            };
            read(&good, &lengths(&good)).unwrap();
            for (what, spoil) in common.iter().chain(own) {
                let mut picks = good.clone();
                spoil(&mut picks[0]);
                let result = read(&picks, &lengths(&good));
                assert!(result.is_err(), "{weighting:?}, {order:?}: {what}");
            }
            if weighting == Weighting::Staged {
                let result = read(&good, &[9, 7, 8]);
                assert!(result.is_err(), "{order:?}: a length other than its picks");
            }
        }
    }
}

/// A call of some of a step's rows reads and writes those rows of buffers of all of them: a call a row gives the bytes of one call,
/// read `Wide` or `Once`.
pub fn a_call_reads_its_rows_of_buffers_of_all<B: AttendPicked + ReadBack>(backend: &B) {
    rows_of_all(backend, &[Weighting::Wide, ONCE]);
}

/// As [`a_call_reads_its_rows_of_buffers_of_all`], read `Staged`.
pub fn a_staged_call_reads_its_rows_of_buffers_of_all<B: AttendPicked + ReadBack>(backend: &B) {
    rows_of_all(backend, &[Weighting::Staged]);
}

fn rows_of_all<B: AttendPicked + ReadBack>(backend: &B, weighings: &[Weighting]) {
    let held = Held::new(backend);
    let order = PickOrder::Blocks { block: BLOCK };
    let rows = picked(order);
    let counts = lengths(&rows);
    let picks = words(backend, &rows);
    for &weighting in weighings {
        let all = read_all(backend, &held, weighting, (&rows, order), &counts).unwrap();
        let mut out = noise(backend, all.len());
        for row in 0..ROWS {
            let sequences = [held.sequence((row, 1), 0)];
            let queries = held.queries((row, 1));
            let length = &counts[row..=row];
            run(backend, |batch| {
                let picks = (&picks, order);
                read(
                    backend, batch, weighting, &queries, &sequences, picks, length, &mut out,
                )
            })
            .unwrap();
        }
        assert_eq!(read_bytes(backend, &out), all, "{weighting:?}");
    }
}

/// A row of a latent read `Once` that picks nothing reads zeros.
pub fn latent_rows_that_pick_nothing_read_zeros<B: AttendPicked + ReadBack>(backend: &B) {
    rows_of_nothing(backend, ONCE);
}

/// As [`latent_rows_that_pick_nothing_read_zeros`], read `Staged`.
pub fn staged_rows_that_pick_nothing_read_zeros<B: AttendPicked + ReadBack>(backend: &B) {
    rows_of_nothing(backend, Weighting::Staged);
}

fn rows_of_nothing<B: AttendPicked + ReadBack>(backend: &B, weighting: Weighting) {
    let held = Held::new(backend);
    let order = PickOrder::Blocks { block: BLOCK };
    let [_, second, third] = picked(order);
    let rows = [Vec::new(), second, third];
    let width = PARAMS.heads * PARAMS.value;
    let got = read_all(backend, &held, weighting, (&rows, order), &lengths(&rows)).unwrap();
    let got = values::floats(DType::F32, &got);
    assert!(
        got[..width].iter().all(|&v| v.to_bits() == 0),
        "{weighting:?}"
    );
    assert!(got[width..].iter().any(|&v| v != 0.0), "{weighting:?}");
}

/// A latent read `Once` is refused, before anything is recorded, of other than one source of one key head whose keys are its values,
/// as wide, from the first place, without a sink or steps; so are its rows' lengths, and blocks of no places. Reads other than by picks
/// refuse its weights.
pub fn latent_reads_refuse_what_they_cant_read<B: AttendPicked + Attend<All> + ReadBack>(
    backend: &B,
) {
    refusals(backend, ONCE);
}

/// As [`latent_reads_refuse_what_they_cant_read`], read `Staged`, without its rows' lengths or with others.
pub fn staged_reads_refuse_what_they_cant_read<B: AttendPicked + Attend<All> + ReadBack>(
    backend: &B,
) {
    refusals(backend, Weighting::Staged);
}

#[expect(clippy::too_many_lines, reason = "a case of each refusal")]
fn refusals<B: AttendPicked + Attend<All> + ReadBack>(backend: &B, weighting: Weighting) {
    let held = Held::new(backend);
    let order = PickOrder::Blocks { block: BLOCK };
    let rows = picked(order);
    let counts = lengths(&rows);
    let picks = words(backend, &rows);
    let sink = upload(backend, DType::F32, &[0.0; 2]);
    let queries = held.queries((0, ROWS));
    let out_desc = TensorDesc::new(PARAMS.dtype, [ROWS, PARAMS.heads * PARAMS.value]);
    let mut out = backend.alloc(&out_desc).unwrap();
    let lengths = (weighting == Weighting::Staged).then_some(&counts[..]);
    let sequences = [held.sequence((0, ROWS), 0)];
    let source = |sequences, order, lengths| PickedSource {
        sequences,
        reads: PickedReads::Listed {
            picks: (&picks, WIDTH),
            order,
            lengths,
        },
    };
    let plain = Combining {
        steps: Vec::new(),
        sink: None,
        weighting,
    };
    recorded(
        backend,
        &PARAMS,
        &plain,
        (&queries, &[source(&sequences, order, lengths)]),
        &mut out,
    )
    .unwrap();

    // Other reads than a latent one's.
    let other_values = [KeyedRows {
        values: vec![CacheRows {
            buffer: &held.other,
            start: 0,
            rows: HELD,
        }],
        ..held.sequence((0, ROWS), 0)
    }];
    let later = [held.sequence((0, ROWS), 1)];
    let unsupported: [(&str, &[KeyedRows<'_, B>], AttendParams); 4] = [
        ("other values", &other_values, PARAMS),
        ("keys from place 1", &later, PARAMS),
        (
            "two key heads",
            &sequences,
            AttendParams {
                key_heads: 2,
                ..PARAMS
            },
        ),
        (
            "values of another width",
            &sequences,
            AttendParams {
                value: 16,
                ..PARAMS
            },
        ),
    ];
    for (what, sequences, params) in unsupported {
        let result = recorded(
            backend,
            &params,
            &plain,
            (&queries, &[source(sequences, order, lengths)]),
            &mut out,
        );
        assert_matches!(result, Err(Error::Capability(_)), "{weighting:?}: {what}");
    }
    let one = source(&sequences, order, lengths);
    let with_sink = Combining {
        steps: Vec::new(),
        sink: Some(&sink),
        weighting,
    };
    let stepped = Combining {
        steps: vec![ScoreStep::Each(Unary::Copy)],
        sink: None,
        weighting,
    };
    for (what, combining) in [("a sink", &with_sink), ("a step", &stepped)] {
        let result = recorded(
            backend,
            &PARAMS,
            combining,
            (&queries, slice::from_ref(&one)),
            &mut out,
        );
        assert_matches!(result, Err(Error::Capability(_)), "{weighting:?}: {what}");
    }
    let two = [
        source(&sequences, order, lengths),
        source(&sequences, order, lengths),
    ];
    let result = recorded(backend, &PARAMS, &plain, (&queries, &two), &mut out);
    assert_matches!(
        result,
        Err(Error::Capability(_)),
        "{weighting:?}: two sources"
    );

    // Lengths, and blocks.
    let lengths_of = match weighting {
        Weighting::Staged => [None, Some(&counts[..2])],
        _ => [Some(&counts[..]), Some(&counts[..])],
    };
    for lengths in lengths_of {
        let result = recorded(
            backend,
            &PARAMS,
            &plain,
            (&queries, &[source(&sequences, order, lengths)]),
            &mut out,
        );
        assert_matches!(
            result,
            Err(Error::Request(_) | Error::Mismatch(_)),
            "{weighting:?}: {lengths:?}"
        );
    }
    let none = PickOrder::Blocks { block: 0 };
    let result = recorded(
        backend,
        &PARAMS,
        &plain,
        (&queries, &[source(&sequences, none, lengths)]),
        &mut out,
    );
    assert_matches!(
        result,
        Err(Error::Request(_)),
        "{weighting:?}: blocks of none"
    );

    // Reads by ranges.
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut whole = backend.alloc(&out_desc).unwrap();
    let result = Attend::<All>::attend(
        backend,
        &mut batch,
        &PARAMS,
        &(),
        &plain,
        &held.queries,
        &sequences,
        &mut whole,
    );
    assert_matches!(
        result,
        Err(Error::Capability(_)),
        "{weighting:?}: a read by ranges"
    );
}

/// A call whose rows start past its buffers' is refused, though it has none.
pub fn calls_past_their_buffers_are_refused<B: AttendPicked + ReadBack>(backend: &B) {
    let held = Held::new(backend);
    let picks = words(backend, &picked(PickOrder::Ascending));
    let sequences = [held.sequence((0, 0), 0)];
    let queries = held.queries((ROWS + 1, 0));
    let plain = Combining {
        steps: Vec::new(),
        sink: None,
        weighting: Weighting::Wide,
    };
    let sources = [PickedSource::ascending(&sequences, (&picks, WIDTH))];
    let mut out = backend
        .alloc(&TensorDesc::new(
            PARAMS.dtype,
            [ROWS, PARAMS.heads * PARAMS.value],
        ))
        .unwrap();
    let result = recorded(backend, &PARAMS, &plain, (&queries, &sources), &mut out);
    assert_matches!(result, Err(Error::Mismatch(_)));
}

/// Staged rows of 32 heads 128 wide that read 32 and 33 keys, whose products split otherwise, give in one call what each gives alone;
/// rows that read nothing give zeros.
pub fn staged_rows_of_any_lengths_read_as_alone<B: AttendPicked + ReadBack>(backend: &B) {
    let params = AttendParams {
        heads: 32,
        key: 128,
        value: 128,
        ..PARAMS
    };
    let (held, start, width) = (40, 38, 40);
    let keys = upload(backend, params.dtype, &values::hashed(held * params.key, 5));
    let queries = upload(
        backend,
        params.dtype,
        &values::hashed(2 * params.heads * params.key, 6),
    );
    let row_width = params.heads * params.value;
    let cached = || {
        vec![CacheRows {
            buffer: &keys,
            start: 0,
            rows: held,
        }]
    };
    let staged = Combining {
        steps: Vec::new(),
        sink: None,
        weighting: Weighting::Staged,
    };
    // Rows `rows` of a step, each picking its first places, as many as its length, read in one call into `out`.
    let read = |rows: (usize, usize), lengths: &[usize], out: &mut B::Buffer| {
        let picks: Vec<Vec<u32>> = (lengths.iter())
            .map(|&length| (0..u32::try_from(length).unwrap()).collect())
            .collect();
        let padded = picks.iter().flat_map(|row| {
            let row = row.iter().copied().chain(iter::repeat(UNPICKED));
            row.take(width)
        });
        // The step's other rows pick nothing.
        let after = 2 - rows.0 - rows.1;
        let all = (iter::repeat_n(UNPICKED, rows.0 * width).chain(padded))
            .chain(iter::repeat_n(UNPICKED, after * width));
        let bytes: Vec<u8> = all.flat_map(u32::to_le_bytes).collect();
        let picks = upload_bytes(backend, &bytes);
        let sequences = [KeyedRows {
            start: start + rows.0,
            rows: rows.1,
            first: 0,
            keys: cached(),
            values: cached(),
        }];
        let queries = CacheRows {
            buffer: &queries,
            start: rows.0,
            rows: rows.1,
        };
        let sources = [PickedSource {
            sequences: &sequences,
            reads: PickedReads::Listed {
                picks: (&picks, width),
                order: PickOrder::Ascending,
                lengths: Some(lengths),
            },
        }];
        run(backend, |batch| {
            backend.attend_picked(batch, &params, &staged, &queries, &sources, out)
        })
        .unwrap();
    };
    let mut together = noise(backend, 2 * row_width * 4);
    read((0, 2), &[32, 33], &mut together);
    let mut alone = noise(backend, 2 * row_width * 4);
    read((0, 1), &[32], &mut alone);
    read((1, 1), &[33], &mut alone);
    assert_eq!(read_bytes(backend, &together), read_bytes(backend, &alone));

    let mut nothing = noise(backend, 2 * row_width * 4);
    read((0, 2), &[0, 0], &mut nothing);
    let got = values::floats(DType::F32, &read_bytes(backend, &nothing));
    assert!(got.iter().all(|&v| v.to_bits() == 0));
}

/// Rows of ascending picks of the places of `ranges`, each padded to `width`, after `before` rows that pick nothing.
fn range_words<B: Backend>(
    backend: &B,
    before: usize,
    ranges: &[Range<usize>],
    width: usize,
) -> B::Buffer {
    let place = |p: usize| u32::try_from(p).unwrap();
    let rows = ranges.iter().flat_map(|range| {
        let row = (place(range.start)..place(range.end)).chain(iter::repeat(UNPICKED));
        row.take(width)
    });
    let all = iter::repeat_n(UNPICKED, before * width).chain(rows);
    let bytes: Vec<u8> = all.flat_map(u32::to_le_bytes).collect();
    upload_bytes(backend, &bytes)
}

/// The read of `sources` by the call's `queries`, weighed by `weighting` with a sink if given, into `out`, in a batch of its own.
fn read_sources<B: AttendPicked>(
    backend: &B,
    (weighting, sink): (Weighting, Option<&B::Buffer>),
    params: &AttendParams,
    (queries, sources): (&CacheRows<'_, B>, &[PickedSource<'_, B>]),
    out: &mut B::Buffer,
) -> Result<()> {
    let combining = Combining {
        steps: Vec::new(),
        sink,
        weighting,
    };
    run(backend, |batch| {
        backend.attend_picked(batch, params, &combining, queries, sources, out)
    })
}

/// Rows read by one range each, `Wide`, give the bytes of rows that pick their places, ascending: prefixes, windows, one key, an
/// unfinished block, none, and none at the end of the keys held; in one call, and a call a row of buffers of all of them.
pub fn wide_ranges_read_as_their_places_listed<B: AttendPicked + ReadBack>(backend: &B) {
    ranges_as_listed(backend, Weighting::Wide);
}

/// As [`wide_ranges_read_as_their_places_listed`], a latent read `Once`.
pub fn latent_ranges_read_as_their_places_listed<B: AttendPicked + ReadBack>(backend: &B) {
    ranges_as_listed(backend, ONCE);
}

/// As [`wide_ranges_read_as_their_places_listed`], a latent read `Staged`, the picks given their lengths.
pub fn staged_ranges_read_as_their_places_listed<B: AttendPicked + ReadBack>(backend: &B) {
    ranges_as_listed(backend, Weighting::Staged);
}

fn ranges_as_listed<B: AttendPicked + ReadBack>(backend: &B, weighting: Weighting) {
    let held = Held::new(backend);
    let cases: [(&str, [Range<usize>; ROWS]); 4] = [
        ("prefixes", [0..10, 0..11, 0..12]),
        ("windows", [7..10, 8..11, 9..12]),
        (
            "one key, an unfinished block, none at the end",
            [5..6, 8..11, 12..12],
        ),
        ("none, then two that start alike", [0..0, 4..11, 4..12]),
    ];
    let out_len = ROWS * PARAMS.heads * PARAMS.value * 4;
    let staged = weighting == Weighting::Staged;
    for (what, ranges) in &cases {
        let lengths: Vec<usize> = ranges.iter().map(Range::len).collect();
        let picks = range_words(backend, 0, ranges, WIDTH);
        // Each row's places by its range, or by its picks.
        let reads = |rows: Range<usize>, ranged: bool| {
            if ranged {
                PickedReads::Ranges {
                    rows: &ranges[rows],
                    width: WIDTH,
                }
            } else {
                PickedReads::Listed {
                    picks: (&picks, WIDTH),
                    order: PickOrder::Ascending,
                    lengths: staged.then_some(&lengths[rows]),
                }
            }
        };
        // In one call, then a call a row.
        let all = |ranged: bool| {
            let mut out = noise(backend, out_len);
            let sequences = [held.sequence((0, ROWS), 0)];
            let sources = [PickedSource {
                sequences: &sequences,
                reads: reads(0..ROWS, ranged),
            }];
            let call = (&held.queries((0, ROWS)), &sources[..]);
            read_sources(backend, (weighting, None), &PARAMS, call, &mut out).unwrap();
            let mut apart = noise(backend, out_len);
            for row in 0..ROWS {
                let sequences = [held.sequence((row, 1), 0)];
                let sources = [PickedSource {
                    sequences: &sequences,
                    reads: reads(row..row + 1, ranged),
                }];
                let call = (&held.queries((row, 1)), &sources[..]);
                read_sources(backend, (weighting, None), &PARAMS, call, &mut apart).unwrap();
            }
            [read_bytes(backend, &out), read_bytes(backend, &apart)]
        };
        let want = all(false);
        assert_eq!(want[0], want[1], "{weighting:?}, {what}: picks");
        assert_eq!(all(true), want, "{weighting:?}, {what}");
    }
}

/// Keys and values of rows of a sequence, each in two segments of their buffer, from its second row.
struct Stored<B: Backend> {
    keys: B::Buffer,
    values: B::Buffer,
    held: usize,
}

impl<B: Backend> Stored<B> {
    fn new(backend: &B, held: usize, seed: u64) -> Self {
        let made = |seed| {
            upload(
                backend,
                PARAMS.dtype,
                &values::hashed((held + 1) * PARAMS.key, seed),
            )
        };
        Self {
            keys: made(seed),
            values: made(seed + 1),
            held,
        }
    }

    fn rows<'a>(&'a self, buffer: &'a B::Buffer) -> Vec<CacheRows<'a, B>> {
        let half = self.held / 2;
        vec![
            CacheRows {
                buffer,
                start: 1,
                rows: half,
            },
            CacheRows {
                buffer,
                start: 1 + half,
                rows: self.held - half,
            },
        ]
    }

    /// Rows `start..start + rows` of the step, which read them from place `first`.
    fn sequence(&self, (start, rows): (usize, usize), first: usize) -> KeyedRows<'_, B> {
        KeyedRows {
            start,
            rows,
            first,
            keys: self.rows(&self.keys),
            values: self.rows(&self.values),
        }
    }
}

/// Two sources of two sequences, one read by ranges and one by picks, in either order, `Wide` with a sink, give the bytes of both
/// read by picks: a call of the step's rows from its third, ranges past a sequence's first key and none at the end of its keys.
pub fn mixed_sources_read_ranges_as_listed<B: AttendPicked + ReadBack>(backend: &B) {
    mixed_sources(backend, Weighting::Wide);
}

/// As [`mixed_sources_read_ranges_as_listed`], in blocks of 64 slots, which a row's sources' 80 cross.
pub fn mixed_sources_in_blocks_read_ranges_as_listed<B: AttendPicked + ReadBack>(backend: &B) {
    let blocks = Weighting::Blocks {
        slots: 64,
        rounded: DType::BF16,
    };
    mixed_sources(backend, blocks);
}

fn mixed_sources<B: AttendPicked + ReadBack>(backend: &B, weighting: Weighting) {
    // The step's rows: two that the call doesn't read, then a sequence's 3 at places 44..47 and another's 2 at 38 and 39.
    let (before, rows, width) = (2, 5, 40);
    let spans = [(44, 3), (38, 2)];
    let queries = upload(
        backend,
        PARAMS.dtype,
        &values::hashed((before + rows) * PARAMS.heads * PARAMS.key, 7),
    );
    let queries = CacheRows {
        buffer: &queries,
        start: before,
        rows,
    };
    let sink = upload(backend, DType::F32, &[0.25, -0.5]);

    // A window of each row, of keys from place 4 and from place 0; the last row's none, at the end of its keys.
    let window = [Stored::new(backend, 43, 10), Stored::new(backend, 40, 12)];
    let firsts = [4, 0];
    let windowed = [5..45, 6..46, 7..47, 0..39, 40..40];
    let windows: Vec<KeyedRows<'_, B>> = (window.iter().zip(spans).zip(firsts))
        .map(|((keys, span), first)| keys.sequence(span, first))
        .collect();
    // Every other place through each row, of keys from place 0.
    let entry = [Stored::new(backend, 48, 14), Stored::new(backend, 40, 16)];
    let entries: Vec<KeyedRows<'_, B>> = (entry.iter().zip(spans))
        .map(|(keys, span)| keys.sequence(span, 0))
        .collect();
    let places = spans.iter().flat_map(|&(start, rows)| start..start + rows);
    let every_other: Vec<Vec<u32>> = places
        .map(|place| (0..=u32::try_from(place).unwrap()).step_by(2).collect())
        .collect();
    let padded = every_other.iter().flat_map(|row| {
        row.iter()
            .copied()
            .chain(iter::repeat(UNPICKED))
            .take(width)
    });
    let words: Vec<u8> = (iter::repeat_n(UNPICKED, before * width).chain(padded))
        .flat_map(u32::to_le_bytes)
        .collect();
    let entry_picks = upload_bytes(backend, &words);
    let window_picks = range_words(backend, before, &windowed, width);

    let ranged = PickedSource::ranges(&windows, &windowed, width);
    let listed = || PickedSource::ascending(&windows, (&window_picks, width));
    let picked = || PickedSource::ascending(&entries, (&entry_picks, width));
    let out_len = (before + rows) * PARAMS.heads * PARAMS.value * 4;
    let read = |sources: &[PickedSource<'_, B>]| {
        let mut out = noise(backend, out_len);
        let call = (&queries, sources);
        read_sources(backend, (weighting, Some(&sink)), &PARAMS, call, &mut out).unwrap();
        read_bytes(backend, &out)
    };
    let want = read(&[listed(), picked()]);
    assert_eq!(
        read(&[ranged, picked()]),
        want,
        "{weighting:?}: ranges first"
    );
    let want = read(&[picked(), listed()]);
    let ranged = PickedSource::ranges(&windows, &windowed, width);
    assert_eq!(
        read(&[picked(), ranged]),
        want,
        "{weighting:?}: ranges second"
    );
}

/// A case of wrong ranges: what is wrong, the sequences, their rows' ranges and their width.
type Wrong<'a, 'b, B> = (&'a str, &'a [KeyedRows<'b, B>], &'a [Range<usize>], usize);

/// Ranges are refused when called, read `Wide` or `Once`: other than one a row, reversed, after their row, before the sequence's first
/// key or past its last, longer than their width, of no width, or of widths in all past a size.
pub fn wrong_ranges_are_refused<B: AttendPicked + ReadBack>(backend: &B) {
    let held = Held::new(backend);
    let queries = held.queries((0, ROWS));
    let out_desc = TensorDesc::new(PARAMS.dtype, [ROWS, PARAMS.heads * PARAMS.value]);
    let mut out = backend.alloc(&out_desc).unwrap();
    let sequences = [held.sequence((0, ROWS), 0)];
    // Of the first 5 keys only.
    let five = [KeyedRows {
        keys: held.keys().into_iter().take(1).collect(),
        values: held.keys().into_iter().take(1).collect(),
        ..held.sequence((0, ROWS), 0)
    }];
    let from_one = [held.sequence((0, ROWS), 1)];
    let good = [0..10, 0..11, 0..12];
    #[expect(clippy::reversed_empty_ranges, reason = "a reversed range")]
    let reversed = [0..10, 5..4, 0..12];
    let wrong: [Wrong<'_, '_, B>; 6] = [
        ("one range short", &sequences, &good[..2], WIDTH),
        ("a reversed range", &sequences, &reversed, WIDTH),
        (
            "a range after its row",
            &sequences,
            &[0..10, 0..12, 0..12],
            WIDTH,
        ),
        ("a range past the keys", &five, &[0..5, 0..5, 4..6], WIDTH),
        ("a range longer than its width", &sequences, &good, 11),
        ("no width", &sequences, &[0..0, 0..0, 0..0], 0),
    ];
    // A latent read refuses keys from other than the first place before it looks at ranges.
    let before_first = (
        "a range before the first key",
        &from_one[..],
        &[1..10, 0..11, 1..12][..],
        WIDTH,
    );
    for weighting in [Weighting::Wide, ONCE] {
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        let source = |sequences, rows, width| [PickedSource::ranges(sequences, rows, width)];
        let call = (&queries, &source(&sequences, &good, WIDTH)[..]);
        recorded(backend, &PARAMS, &combining, call, &mut out).unwrap();
        let wide = (weighting == Weighting::Wide).then_some(before_first);
        for (what, sequences, rows, width) in wrong.into_iter().chain(wide) {
            let call = (&queries, &source(sequences, rows, width)[..]);
            let result = recorded(backend, &PARAMS, &combining, call, &mut out);
            assert_matches!(result, Err(Error::Mismatch(_)), "{weighting:?}: {what}");
        }
    }

    let combining = Combining {
        steps: Vec::new(),
        sink: None,
        weighting: Weighting::Wide,
    };

    // Widths whose sum is past a size, in a call of one row, whose slots in all are its own.
    let one = [held.sequence((0, 1), 0)];
    let first = 0..10;
    let past = usize::MAX / 2 + 1;
    let summed = [
        PickedSource::ranges(&one, slice::from_ref(&first), past),
        PickedSource::ranges(&one, slice::from_ref(&first), past),
    ];
    let result = recorded(
        backend,
        &PARAMS,
        &combining,
        (&held.queries((0, 1)), &summed),
        &mut out,
    );
    assert_matches!(
        result,
        Err(Error::Mismatch(_)),
        "widths whose sum is past a size"
    );

    // A width whose slots, of the call's three rows, are past a size, though it is one.
    let multiplied = [PickedSource::ranges(&sequences, &good, usize::MAX / 2)];
    let result = recorded(
        backend,
        &PARAMS,
        &combining,
        (&queries, &multiplied),
        &mut out,
    );
    assert_matches!(
        result,
        Err(Error::Mismatch(_)),
        "slots of the call's rows past a size"
    );
}

/// A row whose width is as large as a size, read `Wide`, gives what it gives at a width it fits, or is refused as more than the backend
/// can read; it never fails otherwise.
pub fn an_oversized_row_is_read_or_refused<B: AttendPicked + ReadBack>(backend: &B) {
    let held = Held::new(backend);
    let sequences = [held.sequence((0, 1), 0)];
    let row = 0..10;
    let queries = held.queries((0, 1));
    let out_len = ROWS * PARAMS.heads * PARAMS.value * 4;
    let read = |width: usize| {
        let mut out = noise(backend, out_len);
        let sources = [PickedSource::ranges(
            &sequences,
            slice::from_ref(&row),
            width,
        )];
        let read = (Weighting::Wide, None);
        read_sources(backend, read, &PARAMS, (&queries, &sources), &mut out)
            .map(|()| read_bytes(backend, &out))
    };
    let fits = read(WIDTH).unwrap();
    match read(usize::MAX) {
        Ok(got) => assert_eq!(got, fits),
        Err(error) => assert_matches!(
            error,
            Error::Capability(_) | Error::Mismatch(_) | Error::Unsupported(_) | Error::Shape(_)
        ),
    }
}

/// Records a read by picks of `queries` and `sources` in a batch of its own, which isn't committed.
fn recorded<B: AttendPicked>(
    backend: &B,
    params: &AttendParams,
    combining: &Combining<'_, B>,
    (queries, sources): (&CacheRows<'_, B>, &[PickedSource<'_, B>]),
    out: &mut B::Buffer,
) -> Result<()> {
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    backend.attend_picked(&mut batch, params, combining, queries, sources, out)
}
