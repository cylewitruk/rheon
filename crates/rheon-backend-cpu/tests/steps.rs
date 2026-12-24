//! Attention's steps against their authors' public code. `fixtures/generate_steps.py` records that.

mod common;

use std::{
    assert_matches,
    num::NonZeroUsize,
    ops::{Deref, Range},
    sync::mpsc,
    thread,
    time::Duration,
};

use common::{Case, NAMED_TYPES, TYPES, bits, buffer, empty, matrix, read, run, values};
use rheon_backend_cpu::{Backend, Batch, Buffer};
use rheon_core::{
    Backend as _, BufferWriter as _, Completion as _, DType, Dense, DeviceBuffer as _, Error,
    Queue as _, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    attn::{
        Attend, AttendParams, AttendPicked as _, CacheRows, Channels, Combine as _, Combining,
        Frequencies, KeyedRows, Pairs, PickedSource, Rotate as _, RotateParams, Scaling, ScoreStep,
        Sink, Softmax, Sources, Span, UNPICKED, Weighting, sources,
    },
    base::{BiasedLinear, CopyRows as _, NormParams, RmsNorm as _, RmsNormOnce as _, Unary},
};

/// A case of attention's steps.
struct Step(Case);

impl Deref for Step {
    type Target = Case;

    fn deref(&self) -> &Case {
        &self.0
    }
}

impl Step {
    fn new(case: &str, t: (&str, DType)) -> Self {
        Self(common::case("reference_steps", case, t))
    }

    fn exact(&self) -> Vec<f64> {
        self.floats("exact").into_iter().map(f64::from).collect()
    }

    fn places(&self) -> Vec<usize> {
        let places = self.ints("places").into_iter();
        places.map(|p| usize::try_from(p).unwrap()).collect()
    }

    fn f32s(&self, name: &str) -> Buffer {
        Buffer::from_f32s(&self.floats(name))
    }

    /// An output of the same size as theirs.
    fn out(&self) -> Buffer {
        empty(&TensorDesc::new(self.dtype, [self.exact().len()]))
    }

    /// Checks that `got` is near theirs in `f32`. In `bf16`, where theirs rounds more often, it must be as near to the exact values as
    /// one rounding allows, and no further from them than theirs.
    fn check(&self, got: &Buffer) {
        let (got, theirs, exact) = (read(self.dtype, got), self.floats("out"), self.exact());
        assert_eq!([got.len(), theirs.len()], [exact.len(); 2], "{}", self.key);
        let largest = exact.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
        let (mut ours_off, mut theirs_off) = (0.0, 0.0);
        for (at, exact) in exact.iter().enumerate() {
            let [ours, theirs] = [got[at], theirs[at]].map(f64::from);
            let blur = 3e-7 * largest + 1e-9;
            match self.dtype {
                DType::F32 => assert!(
                    (ours - theirs).abs() <= 4.0 * blur,
                    "{} {at}: {ours} {theirs}",
                    self.key
                ),
                _ => assert!(
                    (ours - exact).abs() <= exact.abs() / 256.0 + blur,
                    "{} {at}: {ours} {exact}",
                    self.key
                ),
            }
            ours_off += (ours - exact).powi(2);
            theirs_off += (theirs - exact).powi(2);
        }
        if self.dtype == DType::BF16 {
            assert!(
                ours_off <= theirs_off,
                "{}: {ours_off} {theirs_off}",
                self.key
            );
        }
    }
}

#[test]
fn biases_are_added_before_the_rounding() {
    for t in NAMED_TYPES {
        let case = Step::new("biased", t);
        let (weight, bias, x) = (
            matrix(10, 12, &case.floats("weight")),
            case.f32s("bias"),
            case.buffer(&Backend::new(), "x"),
        );
        let mut out = case.out();
        run(|b, batch| {
            BiasedLinear::<Dense>::matmul_biased(
                b,
                batch,
                case.dtype,
                WeightArithmetic::Stored,
                &weight,
                &bias,
                &x,
                &mut out,
            )
        });
        case.check(&out);
    }
}

#[test]
fn a_rows_biased_product_is_the_same_alone_and_among_rows_that_cores_share() {
    for t in NAMED_TYPES {
        let case = Step::new("biased", t);
        let (outputs, inputs) = (10, 12);
        let (weight, bias) = (
            matrix(outputs, inputs, &case.floats("weight")),
            case.f32s("bias"),
        );
        // Work for several cores, and a count that doesn't share out evenly.
        let rows = (1 << 21) / (outputs * inputs) + 3;
        let x = values(case.dtype, rows * inputs, 7);

        let product = |batch: &mut Batch, x: &[f32]| {
            let mut out = empty(&TensorDesc::new(case.dtype, [x.len() / inputs, outputs]));
            let x = buffer(case.dtype, x);
            let arithmetic = WeightArithmetic::Stored;
            BiasedLinear::<Dense>::matmul_biased(
                &Backend::new(),
                batch,
                case.dtype,
                arithmetic,
                &weight,
                &bias,
                &x,
                &mut out,
            )
            .map(|()| out)
        };
        let (together, alone) = run(|_, batch| {
            let together = product(batch, &x)?;
            let alone: Vec<Buffer> = (x.chunks_exact(inputs))
                .map(|row| product(batch, row))
                .collect::<Result<_>>()?;
            Ok((together, alone))
        });

        let alone: Vec<f32> = (alone.iter())
            .flat_map(|out| read(case.dtype, out))
            .collect();
        assert_eq!(bits(&read(case.dtype, &together)), bits(&alone), "{}", t.0);
    }
}

#[test]
fn norms_are_the_authors() {
    for t in NAMED_TYPES {
        let params = NormParams {
            dtype: t.1,
            width: 12,
            eps: 1e-5,
        };
        let case = Step::new("norm", t);
        let (x, weight, mut out) = (
            case.buffer(&Backend::new(), "x"),
            case.f32s("weight"),
            case.out(),
        );
        run(|b, batch| b.rms_norm(batch, &params, &weight, &x, &mut out));
        // It rounds where they do.
        if t.1 == DType::BF16 {
            let theirs = case.floats("out");
            let apart = read(t.1, &out)
                .into_iter()
                .zip(theirs)
                .filter(|(a, b)| a.to_bits() != b.to_bits());
            assert!(apart.count() < 5);
        } else {
            case.check(&out);
        }
        for (name, scaled) in [("norm_once", true), ("norm_bare", false)] {
            let case = Step::new(name, t);
            let (x, weight, mut out) = (
                case.buffer(&Backend::new(), "x"),
                case.f32s("weight"),
                case.out(),
            );
            run(|b, batch| {
                b.rms_norm_once(batch, &params, scaled.then_some(&weight), &x, &mut out)
            });
            case.check(&out);
        }
    }
}

const HEADS: usize = 3;
const DIM: usize = 16;

/// Spans that make up `places`.
fn spans(places: &[usize]) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    for &place in places {
        match spans.last_mut().filter(|s| s.start + s.rows == place) {
            Some(span) => span.rows += 1,
            None => spans.push(Span {
                start: place,
                rows: 1,
            }),
        }
    }
    spans
}

fn rotated(dtype: DType, frequencies: &Buffer, spans: &[Span], x: &Buffer) -> Result<Buffer> {
    let params = RotateParams {
        dtype,
        heads: HEADS,
        dim: DIM,
        rotated: DIM,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let mut out = Buffer::from_bytes(x.to_bytes());
    encoded(|b, batch| b.rotate(batch, &params, frequencies, spans, x, &mut out))?;
    Ok(out)
}

/// Like [`run`], for calls that may be refused.
fn encoded(encode: impl FnOnce(&Backend, &mut Batch) -> Result<()>) -> Result<()> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    encode(&backend, &mut queue.batch())?;
    Ok(())
}

#[test]
fn rotations_are_the_authors() {
    let llama3 = Scaling::Smoothed {
        factor: 8.0,
        low: 1.0,
        high: 4.0,
        original: 8192,
    };
    for t in NAMED_TYPES {
        for (name, theta, scaling) in [
            ("rotate", 1e4, Scaling::None),
            ("rotate_llama3", 5e5, llama3),
        ] {
            for part in ["q", "k"] {
                let case = Step::new(&format!("{name}.{part}"), t);
                let places = case.places();
                let spans = spans(&places);
                assert_eq!(spans.len(), 3);
                case.check(&rotate(&case, &case.f32s("frequencies"), &spans));
                // With our own table, whose last bits may differ, up to where that shows.
                let table = Frequencies {
                    dim: DIM,
                    theta,
                    scaling,
                }
                .table();
                let ours = rotate(&case, &Buffer::from_f32s(&table), &spans);
                let (ours, exact) = (read(t.1, &ours), case.exact());
                for (row, place) in places.iter().enumerate() {
                    #[expect(clippy::cast_precision_loss, reason = "small")]
                    let off = *place as f64 * 3e-7 + if t.1 == DType::F32 { 3e-6 } else { 0.02 };
                    let width = HEADS * DIM;
                    for (a, b) in ours[row * width..][..width]
                        .iter()
                        .zip(&exact[row * width..])
                    {
                        assert!((f64::from(*a) - b).abs() < off * 4.0, "{place}: {a} {b}");
                    }
                }
            }
        }
    }
}

fn rotate(case: &Step, frequencies: &Buffer, spans: &[Span]) -> Buffer {
    rotate_by(case, frequencies, spans, 1)
}

/// The same, with spans' rows `stride` places apart.
fn rotate_by(case: &Step, frequencies: &Buffer, spans: &[Span], stride: usize) -> Buffer {
    let params = RotateParams {
        dtype: case.dtype,
        heads: HEADS,
        dim: DIM,
        rotated: DIM,
        stride,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let (x, mut out) = (case.buffer(&Backend::new(), "x"), case.out());
    run(|b, batch| b.rotate(batch, &params, frequencies, spans, &x, &mut out));
    out
}

#[test]
fn a_rotation_depends_on_the_place_alone() {
    for t in NAMED_TYPES {
        let case = Step::new("rotate.q", t);
        let (places, table) = (case.places(), case.f32s("frequencies"));
        let whole = read(t.1, &rotate(&case, &table, &spans(&places)));
        // Each row as a span of its own.
        let alone: Vec<_> = places
            .iter()
            .map(|&start| Span { start, rows: 1 })
            .collect();
        assert_eq!(
            bits(&read(t.1, &rotate(&case, &table, &alone))),
            bits(&whole)
        );
        // Rows apart, as keys of blocks are.
        let rows = places.len();
        let apart = rotate_by(&case, &table, &[Span { start: 3, rows }], 5);
        let alone: Vec<_> = (0..rows)
            .map(|j| Span {
                start: 3 + 5 * j,
                rows: 1,
            })
            .collect();
        assert_eq!(
            bits(&read(t.1, &apart)),
            bits(&read(t.1, &rotate(&case, &table, &alone)))
        );
    }
}

const KEY: usize = 8;
const VALUE: usize = 6;
const PAST: usize = 5;
const FOUR: NonZeroUsize = NonZeroUsize::new(4).unwrap();
const NEW: usize = 6;

fn params(dtype: DType, key_heads: usize) -> AttendParams {
    AttendParams {
        dtype,
        heads: 4,
        key_heads,
        key: KEY,
        value: VALUE,
        scale: 8.0_f32.sqrt().recip(),
    }
}

/// Reads a case's rows, with its keys and values cut into buffers as `cuts` says, from row `first` on.
fn attend<S: Sources>(
    case: &Step,
    key_heads: usize,
    sources: &S::Params,
    first: usize,
    cuts: &[usize],
) -> Buffer {
    read_cut(
        case,
        key_heads,
        first,
        cuts,
        |b, batch, p, sequence, queries, out| {
            Attend::<S>::attend(b, batch, p, sources, &softmax(), queries, &[sequence], out)
        },
    )
    .unwrap()
}

/// The same, each row reading the places that `picks` gives it, padded to `width`.
fn attend_picked(
    case: &Step,
    key_heads: usize,
    (first, cuts): (usize, &[usize]),
    picks: impl Fn(usize) -> Vec<u32>,
    width: usize,
) -> Result<Buffer> {
    let words: Vec<u8> = (PAST..PAST + NEW)
        .flat_map(|place| {
            let mut row = picks(place);
            row.resize(width, UNPICKED);
            row
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    let picks = Buffer::from_bytes(words);
    read_cut(
        case,
        key_heads,
        first,
        cuts,
        |b, batch, p, sequence, queries, out| {
            let sequences = [sequence];
            let sources = [PickedSource::ascending(&sequences, (&picks, width))];
            let queries = CacheRows {
                buffer: queries,
                start: 0,
                rows: NEW,
            };
            b.attend_picked(batch, p, &softmax(), &queries, &sources, out)
        },
    )
}

/// Reads a case's rows by `read`, with its keys and values cut into buffers as `cuts` says, from row `first` on.
fn read_cut(
    case: &Step,
    key_heads: usize,
    first: usize,
    cuts: &[usize],
    read_with: impl FnOnce(
        &Backend,
        &mut Batch,
        &AttendParams,
        KeyedRows<'_, Backend>,
        &Buffer,
        &mut Buffer,
    ) -> Result<()>,
) -> Result<Buffer> {
    let p = params(case.dtype, key_heads);
    let cut = |name: &str, width: usize, cuts: &[usize]| -> Vec<(Buffer, usize)> {
        let all = read(case.dtype, &case.buffer(&Backend::new(), name));
        let ends = cuts.iter().copied().chain([PAST + NEW]);
        let starts = [first].into_iter().chain(cuts.iter().copied());
        starts
            .zip(ends)
            .map(|(from, to)| {
                let width = width * key_heads;
                // One more row before, which isn't used.
                let mut rows = vec![f32::NAN; width];
                rows.extend(&all[from * width..to * width]);
                (buffer(case.dtype, &rows), to - from)
            })
            .collect()
    };
    // Keys and values may be cut apart from each other.
    let held = cut("values", VALUE, &cuts[..cuts.len().min(1)]);
    let keys = cut("keys", KEY, cuts);
    let (queries, mut out) = (case.buffer(&Backend::new(), "queries"), case.out());
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    let sequence = KeyedRows {
        start: PAST,
        rows: NEW,
        first,
        keys: rows(&keys),
        values: rows(&held),
    };
    read_with(&backend, &mut batch, &p, sequence, &queries, &mut out)?;
    queue.commit(batch).wait_host()?;
    Ok(out)
}

fn rows(cut: &[(Buffer, usize)]) -> Vec<CacheRows<'_, Backend>> {
    cut.iter()
        .map(|(buffer, rows)| CacheRows {
            buffer,
            start: 1,
            rows: *rows,
        })
        .collect()
}

#[test]
fn reads_are_the_authors_however_keys_are_cut() {
    for t in NAMED_TYPES {
        for key_heads in [4, 2, 1] {
            let case = |name| Step::new(&format!("{name}.{key_heads}"), t);
            let same = |case: &Step, got: [Buffer; 3]| {
                let got = got.map(|b| read(case.dtype, &b));
                assert_eq!(bits(&got[0]), bits(&got[1]), "{}", case.key);
                assert_eq!(bits(&got[0]), bits(&got[2]), "{}", case.key);
            };
            let all = case("all");
            let cuts: [&[usize]; 3] = [&[], &[5], &[1, 2, 9]];
            let got = cuts.map(|cuts| attend::<sources::All>(&all, key_heads, &(), 0, cuts));
            all.check(&got[0]);
            same(&all, got);
            let window = case("window");
            let got = [(0, &[][..]), (3, &[5]), (0, &[4, 8])];
            let got = got.map(|(first, cuts)| {
                attend::<sources::Window>(&window, key_heads, &3, first, cuts)
            });
            window.check(&got[0]);
            same(&window, got);
            let chunk = case("chunk");
            let got = [(0, &[][..]), (4, &[5]), (2, &[7])];
            let got = got.map(|(first, cuts)| {
                attend::<sources::Chunk>(&chunk, key_heads, &FOUR, first, cuts)
            });
            chunk.check(&got[0]);
            same(&chunk, got);
        }
    }
}

/// A row reads itself first, and then the first row of its sequence.
struct SelfThenFirst;

impl Sources for SelfThenFirst {
    type Params = ();

    fn reads((): &(), place: usize, out: &mut Vec<Range<usize>>) {
        out.extend([place..place + 1, 0..1]);
    }

    fn window((): &()) -> Option<NonZeroUsize> {
        None
    }

    fn read_the_step((): &()) -> bool {
        true
    }
}

fn softmax<'a>() -> Combining<'a, Backend> {
    Softmax::combining(&(), &())
}

/// One row, or several, of one sequence.
struct Reading<'a> {
    start: usize,
    /// The place of its first key.
    first: usize,
    /// The row of that key among all.
    at: usize,
    held: usize,
    queries: &'a [f32],
}

const SMALL: AttendParams = AttendParams {
    dtype: DType::F32,
    heads: 2,
    key_heads: 1,
    key: 4,
    value: 3,
    scale: 0.5,
};

/// What `readings` read of `keys` and `values`, all in one call.
fn read_small<S: Sources>(
    sources: &S::Params,
    combining: &Combining<'_, Backend>,
    readings: &[Reading<'_>],
    keyed: [&Buffer; 2],
) -> Vec<f32> {
    let rows = readings.iter().map(|r| r.queries.len() / 8).sum();
    let out = empty(&TensorDesc::new(SMALL.dtype, [rows, 6]));
    read_small_by(readings, keyed, out, |b, batch, queries, sequences, out| {
        Attend::<S>::attend(
            b, batch, &SMALL, sources, combining, queries, sequences, out,
        )
    })
}

/// The same, by `read_with`, into `out`.
fn read_small_by(
    readings: &[Reading<'_>],
    [keys, values]: [&Buffer; 2],
    mut out: Buffer,
    read_with: impl FnOnce(
        &Backend,
        &mut Batch,
        &Buffer,
        &[KeyedRows<'_, Backend>],
        &mut Buffer,
    ) -> Result<()>,
) -> Vec<f32> {
    let t = SMALL.dtype;
    let queries: Vec<f32> = readings.iter().flat_map(|r| r.queries.to_vec()).collect();
    run(|b, batch| {
        let sequences: Vec<_> = readings
            .iter()
            .map(|r| {
                let cached = |buffer| {
                    vec![CacheRows {
                        buffer,
                        start: r.at,
                        rows: r.held,
                    }]
                };
                KeyedRows {
                    start: r.start,
                    rows: r.queries.len() / 8,
                    first: r.first,
                    keys: cached(keys),
                    values: cached(values),
                }
            })
            .collect();
        read_with(b, batch, &buffer(t, &queries), &sequences, &mut out)
    });
    read(t, &out)
}

/// What one row reads, from the formula. `score` is of a head, a score and a distance.
fn formula(
    q: &[f32],
    place: usize,
    reads: &[(usize, &[f32], &[f32])],
    score: impl Fn(usize, f32, f32) -> f32,
    sinks: Option<[f32; 2]>,
) -> Vec<f32> {
    q.chunks(4)
        .enumerate()
        .flat_map(|(head, q)| {
            let scores: Vec<f32> = reads
                .iter()
                .map(|(at, k, _)| {
                    #[expect(clippy::cast_precision_loss, reason = "small")]
                    let distance = (place - at) as f32;
                    score(head, 0.5 * common::dot(q, k), distance)
                })
                .collect();
            let sink = sinks.map_or(0.0, |s| s[head].exp());
            let total = scores.iter().map(|s| s.exp()).sum::<f32>() + sink;
            (0..3)
                .map(|c| {
                    let both = scores.iter().zip(reads);
                    both.map(|(s, (_, _, v))| s.exp() / total * v[c]).sum()
                })
                .collect::<Vec<f32>>()
        })
        .collect()
}

#[test]
fn sources_of_ones_own_steps_of_scores_and_unlike_sequences_in_a_call() {
    let t = SMALL.dtype;
    let mut queries = values(t, 3 * 8, 1);
    // Both heads ask the same, so only what is a head's own sets them apart.
    queries.copy_within(0..4, 4);
    let (k, v) = (values(t, 6 * 4, 2), values(t, 6 * 3, 3));
    let buffers = [&k, &v].map(|values| buffer(t, values));
    let [sinks, slopes, offsets] =
        [[0.25, 1.5], [-0.5, -0.125], [0.75, -1.0]].map(|of| (of, Buffer::from_f32s(&of)));
    // Two rows at 3 of one sequence, and one at 1 of another with other rows.
    let readings = [(3, 0, 5, 0..16), (1, 2, 3, 16..24)].map(|(start, at, held, own)| Reading {
        start,
        first: 0,
        at,
        held,
        queries: &queries[own],
    });
    let check = |combining, score: &dyn Fn(usize, f32, f32) -> f32, sinks| {
        let got =
            read_small::<SelfThenFirst>(&(), &combining, &readings, [&buffers[0], &buffers[1]]);
        let places = [(3, 0), (4, 0), (1, 2)];
        let want: Vec<f32> = places
            .iter()
            .zip(queries.chunks(8))
            .flat_map(|(&(place, at), q)| {
                let reads = [place, 0].map(|row| {
                    let held = at + row;
                    (row, &k[held * 4..][..4], &v[held * 3..][..3])
                });
                formula(q, place, &reads, score, sinks)
            })
            .collect();
        common::close(&got, &want, 1e-6);
        got
    };
    let plain = |_, score, _| score;
    let got = check(softmax(), &plain, None);
    assert_eq!(bits(&got[..3]), bits(&got[3..6]));
    let got = check(Sink::combining(&(), &sinks.1), &plain, Some(sinks.0));
    assert_ne!(bits(&got[..3]), bits(&got[3..6]));
    let combining = Combining {
        steps: vec![
            ScoreStep::Distance(&slopes.1),
            ScoreStep::Each(Unary::Scale(0.5)),
            ScoreStep::Each(Unary::Tanh),
            ScoreStep::Offset(&offsets.1),
        ],
        sink: Some(&sinks.1),
        weighting: Weighting::Wide,
    };
    let all = |head: usize, score: f32, distance: f32| {
        f32::midpoint(score, slopes.0[head] * distance).tanh() + offsets.0[head]
    };
    check(combining, &all, Some(sinks.0));
}

#[test]
fn a_row_is_the_same_in_one_call_in_steps_and_beside_others() {
    let t = SMALL.dtype;
    let (queries, k) = (values(t, 4 * 8, 1), values(t, 8 * 4, 2));
    let mut v = values(t, 8 * 3, 3);
    // Large values that nearly cancel, so that an order shows.
    for (at, value) in v.iter_mut().enumerate() {
        *value *= [1e7, 1.0, -1e7][(at / 3) % 3];
    }
    let buffers = [&k, &v].map(|values| buffer(t, values));
    let reading = |start, queries| Reading {
        start,
        first: 0,
        at: 0,
        held: 8,
        queries,
    };
    let of = |readings: &[Reading<'_>]| {
        read_small::<sources::All>(&(), &softmax(), readings, [&buffers[0], &buffers[1]])
    };
    let whole = of(&[reading(3, &queries)]);
    let rows: Vec<f32> = (0..4)
        .flat_map(|row| of(&[reading(3 + row, &queries[row * 8..][..8])]))
        .collect();
    assert_eq!(bits(&rows), bits(&whole));
    let beside = of(&[
        reading(7, &queries[..8]),
        reading(3, &queries[..16]),
        reading(5, &queries[16..]),
    ]);
    assert_eq!(bits(&beside[6..]), bits(&whole));
}

#[test]
fn many_small_weights_count_beside_a_large_one() {
    const ROWS: usize = 1 << 17;
    for t in TYPES {
        let one = |first, rest| {
            let mut all = vec![rest; ROWS];
            all[0] = first;
            buffer(t, &all)
        };
        let params = AttendParams {
            dtype: t,
            heads: 1,
            key_heads: 1,
            key: 1,
            value: 1,
            scale: 1.0,
        };
        let keys = one(0.0, -17.0);
        let small = f64::from((-17.0_f32).exp()) * f64::from(u32::try_from(ROWS - 1).unwrap());
        let large = 1.0 / (1.0 + small);
        for (values, want) in [(one(1.0, 0.0), large), (one(0.0, 1.0), 1.0 - large)] {
            let mut out = empty(&TensorDesc::new(t, [1, 1]));
            run(|b, batch| {
                let cached = |buffer| {
                    vec![CacheRows {
                        buffer,
                        start: 0,
                        rows: ROWS,
                    }]
                };
                let sequence = KeyedRows {
                    start: ROWS - 1,
                    rows: 1,
                    first: 0,
                    keys: cached(&keys),
                    values: cached(&values),
                };
                Attend::<sources::All>::attend(
                    b,
                    batch,
                    &params,
                    &(),
                    &softmax(),
                    &buffer(t, &[1.0]),
                    &[sequence],
                    &mut out,
                )
            });
            #[expect(clippy::cast_possible_truncation, reason = "rounded")]
            let want = common::round(t, want as f32);
            let got = read(t, &out)[0];
            assert!((got - want).abs() <= want * 1e-6, "{t:?}: {got} {want}");
        }
    }
}

/// What one head reads of `values`, whose keys are all `1` and the first of which is at `first`.
fn read_one(t: DType, values: &[f32], first: usize, combining: &Combining<'_, Backend>) -> f32 {
    let params = AttendParams {
        dtype: t,
        heads: 1,
        key_heads: 1,
        key: 1,
        value: 1,
        scale: 1.0,
    };
    let keys = buffer(t, &vec![1.0; values.len()]);
    let held = buffer(t, values);
    let mut out = empty(&TensorDesc::new(t, [1, 1]));
    run(|b, batch| {
        let cached = |buffer| {
            vec![CacheRows {
                buffer,
                start: 0,
                rows: values.len(),
            }]
        };
        let sequence = KeyedRows {
            start: first + values.len() - 1,
            rows: 1,
            first,
            keys: cached(&keys),
            values: cached(&held),
        };
        let one = buffer(t, &[1.0]);
        let window = values.len();
        Attend::<sources::Window>::attend(
            b,
            batch,
            &params,
            &window,
            combining,
            &one,
            &[sequence],
            &mut out,
        )
    });
    read(t, &out)[0]
}

#[test]
fn a_sum_is_rounded_once() {
    let least = 2.0_f32.powi(-26);
    let got = read_one(DType::BF16, &[2.0, 1.015_625, 1.0, least], 0, &softmax());
    assert_eq!(got.to_bits(), 1.007_812_5_f32.to_bits());
}

#[test]
fn a_distance_is_exact_far_on() {
    // One place further away counts for `e` times less, wherever that is.
    let slope = Buffer::from_f32s(&[-1.0]);
    let combining = Combining {
        steps: vec![ScoreStep::Distance(&slope)],
        sink: None,
        weighting: Weighting::Wide,
    };
    let near = read_one(DType::F32, &[0.0, 1.0], 0, &combining);
    let far = read_one(DType::F32, &[0.0, 1.0], 1 << 24, &combining);
    common::close(&[near], &[1.0 / (1.0 + (-1.0_f32).exp())], 1e-6);
    assert_eq!(far.to_bits(), near.to_bits());
}

#[test]
fn calls_whose_sizes_dont_fit_are_refused() {
    let t = DType::F32;
    let x = buffer(t, &vec![0.0; 2 * HEADS * DIM]);
    let table = Buffer::from_f32s(&[1.0; DIM / 2]);
    let span = |start, rows| Span { start, rows };
    rotated(t, &table, &[span(0, 1), span(7, 1)], &x).unwrap();
    for (table, spans) in [
        (&table, vec![span(0, 1)]),
        (&table, vec![span(0, 3)]),
        (&table, vec![span(usize::MAX, 2)]),
        (&Buffer::from_f32s(&[1.0; DIM]), vec![span(0, 2)]),
    ] {
        let refused = rotated(t, table, &spans, &x);
        assert_matches!(
            refused,
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{spans:?}"
        );
    }

    let odd = RotateParams {
        dtype: t,
        heads: 2,
        dim: 3,
        rotated: 3,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let mut out = empty(&TensorDesc::new(t, [1, 6]));
    let refused = encoded(|b, batch| {
        let x = buffer(t, &[0.0; 6]);
        b.rotate(
            batch,
            &odd,
            &Buffer::from_f32s(&[1.0]),
            &[span(0, 1)],
            &x,
            &mut out,
        )
    });
    assert_matches!(refused, Err(Error::Mismatch(_)));
    let still = RotateParams {
        rotated: 2,
        stride: 0,
        ..odd
    };
    let refused = encoded(|b, batch| {
        let x = buffer(t, &[0.0; 6]);
        let one = Buffer::from_f32s(&[1.0]);
        b.rotate(batch, &still, &one, &[span(0, 1)], &x, &mut out)
    });
    assert_matches!(refused, Err(Error::Mismatch(_)));

    let mut out = empty(&TensorDesc::new(t, [1, 2]));
    for (biases, fits) in [(2, true), (1, false), (3, false)] {
        let added = encoded(|b, batch| {
            BiasedLinear::<Dense>::matmul_biased(
                b,
                batch,
                t,
                WeightArithmetic::Stored,
                &matrix(2, 2, &[0.0; 4]),
                &Buffer::from_f32s(&vec![0.0; biases]),
                &buffer(t, &[0.0; 2]),
                &mut out,
            )
        });
        assert_eq!(added.is_ok(), fits, "{biases}");
    }
}

#[test]
fn reads_whose_sizes_dont_fit_are_refused() {
    let t = DType::F32;
    let good = params(t, 2);
    let keyed = |p: AttendParams, first: usize, held: [usize; 2], rows: usize, window: usize| {
        let widths = [p.key_heads.max(1) * p.key, p.key_heads.max(1) * p.value];
        let [keys, values] = [0, 1].map(|i| buffer(t, &vec![0.0; held[i].max(1) * widths[i]]));
        let queries = buffer(t, &vec![0.0; 2 * 4 * KEY]);
        let mut out = empty(&TensorDesc::new(t, [2, 4 * VALUE]));
        encoded(|b, batch| {
            let cached = |buffer, rows| {
                vec![CacheRows {
                    buffer,
                    start: 0,
                    rows,
                }]
            };
            let sequence = KeyedRows {
                start: 5,
                rows,
                first,
                keys: cached(&keys, held[0]),
                values: cached(&values, held[1]),
            };
            Attend::<sources::Window>::attend(
                b,
                batch,
                &p,
                &window,
                &softmax(),
                &queries,
                &[sequence],
                &mut out,
            )
        })
    };
    keyed(good, 0, [7, 7], 2, 3).unwrap();
    keyed(good, 3, [4, 4], 2, 3).unwrap();
    for (p, first, held, rows, window) in [
        // A row that was dropped, one that isn't there yet, and other rows.
        (good, 4, [3, 3], 2, 3),
        (good, 0, [6, 6], 2, 3),
        (good, 0, [7, 6], 2, 3),
        (good, 0, [7, 7], 1, 3),
        (
            AttendParams {
                key_heads: 3,
                ..good
            },
            0,
            [7, 7],
            2,
            3,
        ),
        (
            AttendParams {
                key_heads: 0,
                ..good
            },
            0,
            [7, 7],
            2,
            3,
        ),
        (AttendParams { heads: 0, ..good }, 0, [7, 7], 2, 3),
        (AttendParams { value: 0, ..good }, 0, [7, 7], 2, 3),
    ] {
        let refused = keyed(p, first, held, rows, window);
        assert_matches!(refused, Err(Error::Mismatch(_)), "{p:?} {first} {held:?}");
    }
}

#[test]
fn reads_at_no_place_and_heads_without_a_value_are_refused() {
    let t = DType::F32;
    let (keys, values) = (buffer(t, &[0.0; 4]), buffer(t, &[0.0; 3]));
    let one = Buffer::from_f32s(&[1.0]);
    let two = Buffer::from_f32s(&[1.0, 2.0]);
    let steps = |step| Combining {
        steps: vec![step],
        sink: None,
        weighting: Weighting::Wide,
    };
    let mut out = empty(&TensorDesc::new(t, [1, 6]));
    let mut reads = |start: usize, rows: usize, combining: &Combining<'_, Backend>| {
        encoded(|b, batch| {
            let cached = |buffer| {
                vec![CacheRows {
                    buffer,
                    start: 0,
                    rows: 1,
                }]
            };
            let sequence = KeyedRows {
                start,
                rows,
                first: start,
                keys: cached(&keys),
                values: cached(&values),
            };
            let queries = buffer(t, &[0.0; 8]);
            let chunk = NonZeroUsize::MIN;
            Attend::<sources::Chunk>::attend(
                b,
                batch,
                &SMALL,
                &chunk,
                combining,
                &queries,
                &[sequence],
                &mut out,
            )
        })
    };
    reads(usize::MAX - 1, 1, &softmax()).unwrap();
    reads(0, 1, &steps(ScoreStep::Distance(&two))).unwrap();
    for (start, rows, combining) in [
        (usize::MAX, 1, softmax()),
        (0, usize::MAX, softmax()),
        (0, 1, steps(ScoreStep::Distance(&one))),
        (0, 1, steps(ScoreStep::Offset(&one))),
        (0, 1, Sink::combining(&(), &one)),
    ] {
        let refused = reads(start, rows, &combining);
        assert_matches!(
            refused,
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{start} {rows} {combining:?}"
        );
    }
}

#[test]
fn rows_are_copied_in_order_and_only_those_that_are_there() {
    let t = DType::F32;
    let [a, b] =
        [0.0, 10.0].map(|from| buffer(t, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|v| v + from)));
    // Rows of two values.
    let copied = |width, parts: &[(&Buffer, usize, usize)], values: usize| {
        let from: Vec<_> = parts
            .iter()
            .map(|&(buffer, start, rows)| CacheRows {
                buffer,
                start,
                rows,
            })
            .collect();
        let mut out = empty(&TensorDesc::new(t, [values]));
        let backend = Backend::new();
        let queue = backend.new_queue()?;
        let mut batch = queue.batch();
        backend.copy_rows(&mut batch, width, &from, &mut out)?;
        queue.commit(batch).wait_host()?;
        Result::Ok(read(t, &out))
    };
    let got = copied(8, &[(&b, 1, 2), (&a, 0, 1), (&b, 2, 0)], 6).unwrap();
    assert_eq!(bits(&got), bits(&[12.0, 13.0, 14.0, 15.0, 0.0, 1.0]));
    for (width, parts, values) in [
        (8, [(&a, 2, 2)], 4),
        (8, [(&a, 0, 2)], 5),
        (8, [(&a, 0, 2)], 3),
        (8, [(&a, usize::MAX, 1)], 2),
        (usize::MAX, [(&a, 1, 1)], 2),
    ] {
        let refused = copied(width, &parts, values);
        assert_matches!(refused, Err(Error::Shape(_)), "{width} {values}");
    }
}

/// Rows of 5 and 1 `bf16` values, whole elements but not whole words, are copied bit for bit, `-0` included.
#[test]
fn rows_of_odd_bf16_counts_are_copied_bit_for_bit() {
    let t = DType::BF16;
    for width in [5, 1] {
        let held: Vec<f32> = (0..4 * width)
            .map(|v| f32::from(u16::try_from(v).unwrap()) * -0.75)
            .collect();
        let held = read(t, &buffer(t, &held));
        let from = buffer(t, &held);
        let mut out = empty(&TensorDesc::new(t, [3, width]));
        let rows = |start, rows| CacheRows {
            buffer: &from,
            start,
            rows,
        };
        run(|b, batch| b.copy_rows(batch, 2 * width, &[rows(2, 2), rows(0, 1)], &mut out));
        let want = [&held[2 * width..], &held[..width]].concat();
        assert_eq!(bits(&read(t, &out)), bits(&want), "{width}");
    }
}

/// The places that sources `S` read from a row at `place`, as picks.
fn picks_of<S: Sources>(sources: &S::Params, place: usize) -> Vec<u32> {
    let mut reads = Vec::new();
    S::reads(sources, place, &mut reads);
    reads
        .into_iter()
        .flatten()
        .map(|p| u32::try_from(p).unwrap())
        .collect()
}

#[test]
fn picked_reads_are_those_of_the_rows_they_name() {
    for t in NAMED_TYPES {
        for key_heads in [4, 2, 1] {
            let case = |name| Step::new(&format!("{name}.{key_heads}"), t);
            let width = PAST + NEW + 2;
            let all = case("all");
            let want = attend::<sources::All>(&all, key_heads, &(), 0, &[]);
            let got = attend_picked(
                &all,
                key_heads,
                (0, &[5, 8]),
                |p| picks_of::<sources::All>(&(), p),
                width,
            );
            assert_eq!(
                bits(&read(t.1, &got.unwrap())),
                bits(&read(t.1, &want)),
                "{key_heads}"
            );
            let window = case("window");
            let want = attend::<sources::Window>(&window, key_heads, &3, 3, &[]);
            let got = attend_picked(
                &window,
                key_heads,
                (3, &[5, 9]),
                |p| picks_of::<sources::Window>(&3, p),
                3,
            );
            assert_eq!(
                bits(&read(t.1, &got.unwrap())),
                bits(&read(t.1, &want)),
                "{key_heads}"
            );
        }
    }
}

#[test]
fn picks_out_of_order_or_out_of_reach_fail() {
    let (t, key_heads) = (NAMED_TYPES[0], 2);
    let all = Step::new(&format!("all.{key_heads}"), t);
    let width = 4;
    for picks in [
        // After the row, before the first key, backwards, twice, and after the end.
        |p: usize| vec![u32::try_from(p + 1).unwrap()],
        |_| vec![0],
        |p: usize| vec![u32::try_from(p).unwrap(), 1],
        |_| vec![2, 2],
        |_| vec![1, UNPICKED, 2],
    ] {
        let first = 1;
        let got = attend_picked(&all, key_heads, (first, &[]), picks, width);
        // The batch that ran fails.
        assert_matches!(got.err(), Some(Error::Upstream(e)) if matches!(*e, Error::Shape(_)));
    }
}

#[test]
fn picks_in_runs_apart_of_unlike_sequences_read_those_rows_alone() {
    let t = SMALL.dtype;
    let (queries, k) = (values(t, 4 * 8, 1), values(t, 12 * 4, 2));
    let mut v = values(t, 12 * 3, 3);
    // Rows that no pick names, whose values would swamp the others'.
    v[3 * 3..6 * 3].fill(1e4);
    let (slopes, sinks) = ([-0.5, 0.25], [0.75, -0.5]);
    // Each row's first two keys and its own with the one before; the last row picks none.
    let rows = [(7, 0, 0), (8, 0, 0), (12, 4, 1)];
    let picks_of =
        |&(place, first, _): &(usize, usize, usize)| [first, first + 1, place - 1, place];
    let words: Vec<u8> = rows
        .iter()
        .flat_map(picks_of)
        .map(|p| u32::try_from(p).unwrap())
        .chain([UNPICKED; 4])
        .flat_map(u32::to_le_bytes)
        .collect();
    let (sent, done) = mpsc::channel();
    let (queries_, k_, v_) = (queries.clone(), k.clone(), v.clone());
    // The picks and the output share a memory, so a lock held on one while the other is taken would never end.
    thread::spawn(move || {
        let buffers = [&k_, &v_].map(|values| buffer(t, values));
        let backend = Backend::new();
        let room = TensorDesc::new(t, [4, 6]).byte_len();
        let words_desc = TensorDesc::new(DType::U8, [words.len()]);
        let mut picks = backend.alloc_with_room(&words_desc, room).unwrap();
        picks.writer().write(0, &words).unwrap();
        let out = backend.alloc_after(&picks, &TensorDesc::new(t, [4, 6]));
        // Two rows of a sequence whose keys are rows 0.. from place 0, and two of one whose keys are rows 1.. from place 4.
        let readings =
            [(7, 0, 0, 9, 0..16), (12, 4, 1, 10, 16..32)].map(|(start, first, at, held, own)| {
                Reading {
                    start,
                    first,
                    at,
                    held,
                    queries: &queries_[own],
                }
            });
        let [slopes, sinks] = [slopes, sinks].map(|of| Buffer::from_f32s(&of));
        let combining = Combining {
            steps: vec![ScoreStep::Distance(&slopes)],
            sink: Some(&sinks),
            weighting: Weighting::Wide,
        };
        let got = read_small_by(
            &readings,
            [&buffers[0], &buffers[1]],
            out.unwrap().unwrap(),
            |b, batch, queries, sequences, out| {
                let sources = [PickedSource::ascending(sequences, (&picks, 4))];
                let rows = sequences.iter().map(|s| s.rows).sum();
                let queries = CacheRows {
                    buffer: queries,
                    start: 0,
                    rows,
                };
                b.attend_picked(batch, &SMALL, &combining, &queries, &sources, out)
            },
        );
        sent.send(got).unwrap();
    });
    let got = done.recv_timeout(Duration::from_secs(10)).unwrap();
    let mut want: Vec<f32> = rows
        .iter()
        .zip(queries.chunks(8))
        .flat_map(|(row @ &(place, first, at), q)| {
            let reads = picks_of(row).map(|key| {
                let held = at + key - first;
                (key, &k[held * 4..][..4], &v[held * 3..][..3])
            });
            let score = |head: usize, score, distance| score + slopes[head] * distance;
            formula(q, place, &reads, score, Some(sinks))
        })
        .collect();
    want.extend([0.0; 6]);
    common::close(&got, &want, 1e-6);
}
