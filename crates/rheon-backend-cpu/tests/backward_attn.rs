//! The backward of the rotation and of attention's reads against the gradients of `torch`'s autograd and numerical ones, in `f32`.

mod common;

use common::{bits, buffer, empty, f32s, near, numerical, read, run, values, within};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{CacheRows, DType, TensorDesc};
use rheon_layers::{
    attn::{
        Attend, AttendBack, AttendGradients, AttendParams, Channels, Combining, KeyedGradients,
        KeyedRows, Pairs, Rotate as _, RotateBack as _, RotateParams, ScoreStep, Sources, Span,
        Weighting,
        sources::{All, Window},
    },
    base::{Contribution, Unary},
};

const F32: DType = DType::F32;

fn fixture(name: &str) -> Vec<f32> {
    common::fixture("reference_backward", name)
}

/// Autograd's gradients and ours differ in the order of their sums, and ours are in `f64`. Measured at most 2.4e-7 of the larger of a
/// value and one.
const AUTOGRAD: f32 = 1e-6;
/// Central differences of `f32` forwards. Measured at most 1.4e-5 of the larger of a gradient and one.
const NUMERICAL: f32 = 1e-4;
const STEP: f32 = 1e-2;

/// The rotation of the fixture: 2 heads of 8 channels, the first 6 turning, rows at places 5 to 7.
fn rotation() -> (RotateParams, Vec<Span>) {
    let params = RotateParams {
        dtype: F32,
        heads: 2,
        dim: 8,
        rotated: 6,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    (params, vec![Span { start: 5, rows: 3 }])
}

fn rotate((params, spans): &(RotateParams, Vec<Span>), x: &[f32], frequencies: &[f32]) -> Vec<f32> {
    let mut out = f32s(x.len());
    run(|b, batch| {
        b.rotate(
            batch,
            params,
            &buffer(F32, frequencies),
            spans,
            &buffer(F32, x),
            &mut out,
        )
    });
    read(F32, &out)
}

fn rotate_back(
    (params, spans): &(RotateParams, Vec<Span>),
    dy: &[f32],
    frequencies: &[f32],
) -> Vec<f32> {
    let mut dx = f32s(dy.len());
    run(|b, batch| {
        let frequencies = buffer(F32, frequencies);
        b.rotate_back(
            batch,
            params,
            &frequencies,
            spans,
            &buffer(F32, dy),
            Contribution::written(&mut dx),
        )
    });
    read(F32, &dx)
}

#[test]
fn a_rotations_gradient_is_the_opposite_turn() {
    let rotation = rotation();
    let frequencies = fixture("rotate.frequencies");
    let (x, dy) = (fixture("rotate.x"), fixture("rotate.dy"));
    near(
        &rotate_back(&rotation, &dy, &frequencies),
        &fixture("rotate.dx"),
        AUTOGRAD,
        "autograd",
    );
    let f = |x: &[f32]| rotate(&rotation, x, &frequencies);
    near(
        &rotate_back(&rotation, &dy, &frequencies),
        &numerical(&f, &x, &dy, STEP),
        NUMERICAL,
        "numerical",
    );
    // Turning back what was turned gives the rows again.
    near(
        &rotate_back(
            &rotation,
            &rotate(&rotation, &x, &frequencies),
            &frequencies,
        ),
        &x,
        1e-6,
        "inverse",
    );
}

#[test]
fn rotations_agree_with_numerical_gradients_at_several_shapes() {
    // Heads, channels and how many of them turn, which and how paired, the places between rows, and the spans.
    let shapes = [
        (1, 2, 2, Channels::First, Pairs::Halves, 1, vec![(0, 1)]),
        (
            3,
            6,
            4,
            Channels::First,
            Pairs::Halves,
            1,
            vec![(2, 2), (0, 3)],
        ),
        (2, 10, 10, Channels::First, Pairs::Adjacent, 1, vec![(7, 4)]),
        (
            2,
            7,
            4,
            Channels::Last,
            Pairs::Halves,
            4,
            vec![(1, 2), (9, 1)],
        ),
        (4, 5, 2, Channels::Last, Pairs::Adjacent, 2, vec![(3, 3)]),
    ];
    for (heads, dim, rotated, channels, pairs, stride, spans) in shapes {
        let params = RotateParams {
            dtype: F32,
            heads,
            dim,
            rotated,
            stride,
            channels,
            pairs,
        };
        let spans: Vec<Span> = (spans.into_iter())
            .map(|(start, rows)| Span { start, rows })
            .collect();
        let rows: usize = spans.iter().map(|s| s.rows).sum();
        let rotation = (params, spans);

        let (frequencies, x, dy) = (
            values(F32, rotated / 2, 3),
            values(F32, rows * heads * dim, 4),
            values(F32, rows * heads * dim, 5),
        );
        let f = |x: &[f32]| rotate(&rotation, x, &frequencies);
        let case = format!("{params:?}, {:?}", rotation.1);
        near(
            &rotate_back(&rotation, &dy, &frequencies),
            &numerical(&f, &x, &dy, STEP),
            NUMERICAL,
            &case,
        );
    }
}

/// Gradients of a sequence's keys and values, if asked for.
type Keyed = [Option<Vec<f32>>; 2];

/// One sequence's part of a read: its rows, and its keys and values.
struct Sequence {
    start: usize,
    rows: usize,
    first: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// A read: its sizes, its steps and sink, and its sequences.
struct Case {
    params: AttendParams,
    steps: Vec<Unary>,
    sink: Option<Vec<f32>>,
    sequences: Vec<Sequence>,
}

impl Case {
    /// Each sequence's own keys and values.
    fn keyed(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        let own = self.sequences.iter();
        own.map(|s| (s.keys.clone(), s.values.clone())).collect()
    }

    /// Runs `f` on the read's steps and sink, and its sequences with `keyed` keys and values, each cut into two cache rows, so
    /// that a read spans them.
    fn with<R>(
        &self,
        keyed: &[(Vec<f32>, Vec<f32>)],
        f: impl FnOnce(&Combining<'_, Backend>, &[KeyedRows<'_, Backend>]) -> R,
    ) -> R {
        let (p, t) = (&self.params, self.params.dtype);
        let w = p.widths().unwrap();
        let held: Vec<[Buffer; 2]> = keyed
            .iter()
            .map(|(k, v)| [buffer(t, k), buffer(t, v)])
            .collect();
        let cut = |buffer, width| {
            let rows = read(t, buffer).len() / width;
            let halves = [(0, rows / 2), (rows / 2, rows - rows / 2)].into_iter();
            let halves = halves.filter(|&(_, rows)| rows > 0);
            halves
                .map(|(start, rows)| CacheRows {
                    buffer,
                    start,
                    rows,
                })
                .collect()
        };
        let sequences: Vec<_> = (self.sequences.iter().zip(&held))
            .map(|(s, [keys, values])| KeyedRows {
                start: s.start,
                rows: s.rows,
                first: s.first,
                keys: cut(keys, w.keys),
                values: cut(values, w.values),
            })
            .collect();
        let sink = self.sink.as_ref().map(|sink| buffer(F32, sink));
        let combining = Combining {
            steps: self.steps.iter().map(|&op| ScoreStep::Each(op)).collect(),
            sink: sink.as_ref(),
            weighting: Weighting::Wide,
        };
        f(&combining, &sequences)
    }

    /// The read's output, and its norms' bytes if `normalized`, of `queries` and each sequence's `keyed` keys and values.
    fn read<S: Sources>(
        &self,
        sources: &S::Params,
        queries: &[f32],
        keyed: &[(Vec<f32>, Vec<f32>)],
        normalized: bool,
    ) -> (Vec<f32>, Vec<u8>) {
        let (p, t) = (&self.params, self.params.dtype);
        let rows = queries.len() / p.widths().unwrap().queries;
        let mut out = empty(&TensorDesc::new(t, [rows, p.widths().unwrap().read]));
        let mut norms = empty(&AttendBack::<S>::norms(&Backend::new(), p, rows));
        self.with(keyed, |combining, sequences| {
            run(|b, batch| {
                let queries = buffer(t, queries);
                if normalized {
                    AttendBack::<S>::attend_normalized(
                        b, batch, p, sources, combining, &queries, sequences, &mut out, &mut norms,
                    )
                } else {
                    Attend::<S>::attend(
                        b, batch, p, sources, combining, &queries, sequences, &mut out,
                    )
                }
            });
        });
        (read(t, &out), norms.to_bytes())
    }

    /// The gradients of `queries` and of each sequence's keys and values, from `dy`.
    fn back<S: Sources>(
        &self,
        sources: &S::Params,
        queries: &[f32],
        dy: &[f32],
    ) -> (Vec<f32>, Vec<[Vec<f32>; 2]>) {
        let (dq, dkeyed) = self.asked::<S>(sources, queries, dy, [true; 3]);
        let dkeyed = dkeyed.into_iter().map(|[k, v]| [k.unwrap(), v.unwrap()]);
        (dq.unwrap(), dkeyed.collect())
    }

    /// The gradients of `queries`, and of each sequence's keys and values, those `wanted` in that order, from `dy`.
    fn asked<S: Sources>(
        &self,
        sources: &S::Params,
        queries: &[f32],
        dy: &[f32],
        [want_queries, want_keys, want_values]: [bool; 3],
    ) -> (Option<Vec<f32>>, Vec<Keyed>) {
        let keyed = self.keyed();
        let (_, norms) = self.read::<S>(sources, queries, &keyed, true);
        let (p, t) = (&self.params, self.params.dtype);
        let mut dq = f32s(queries.len());
        let mut dkeyed: Vec<[Buffer; 2]> = keyed
            .iter()
            .map(|(k, v)| [f32s(k.len()), f32s(v.len())])
            .collect();
        self.with(&keyed, |combining, sequences| {
            run(|b, batch| {
                let gradients = AttendGradients {
                    queries: want_queries.then(|| Contribution::written(&mut dq)),
                    sequences: dkeyed
                        .iter_mut()
                        .map(|[k, v]| KeyedGradients {
                            keys: want_keys.then(|| Contribution::written(k)),
                            values: want_values.then(|| Contribution::written(v)),
                        })
                        .collect(),
                };
                let saved = [&buffer(t, queries), &Buffer::from_bytes(norms)];
                let dy = buffer(F32, dy);
                AttendBack::<S>::attend_back(
                    b, batch, p, sources, combining, saved, sequences, &dy, gradients,
                )
            });
        });
        let dkeyed = dkeyed.iter().map(|[k, v]| {
            [(k, want_keys), (v, want_values)].map(|(g, want)| want.then(|| read(F32, g)))
        });
        (want_queries.then(|| read(F32, &dq)), dkeyed.collect())
    }

    /// Checks the gradients of every operand against central differences of the forward, seeded by `dy`.
    fn check_numerically<S: Sources>(
        &self,
        sources: &S::Params,
        queries: &[f32],
        dy: &[f32],
        name: &str,
    ) {
        let keyed = self.keyed();
        let (dq, dkeyed) = self.back::<S>(sources, queries, dy);
        let by_queries = |q: &[f32]| self.read::<S>(sources, q, &keyed, false).0;
        near(
            &dq,
            &numerical(&by_queries, queries, dy, STEP),
            NUMERICAL,
            &format!("{name}, queries"),
        );
        for (n, [dk, dv]) in dkeyed.iter().enumerate() {
            let with = |part: usize, x: &[f32]| {
                let mut keyed = keyed.clone();
                if part == 0 {
                    keyed[n].0 = x.to_vec();
                } else {
                    keyed[n].1 = x.to_vec();
                }
                self.read::<S>(sources, queries, &keyed, false).0
            };
            let by_keys = |x: &[f32]| with(0, x);
            let by_values = |x: &[f32]| with(1, x);
            near(
                dk,
                &numerical(&by_keys, &keyed[n].0, dy, STEP),
                NUMERICAL,
                &format!("{name}, keys of {n}"),
            );
            near(
                dv,
                &numerical(&by_values, &keyed[n].1, dy, STEP),
                NUMERICAL,
                &format!("{name}, values of {n}"),
            );
        }
    }
}

/// The fixture's read: 3 rows at places 2 to 4, of 5 keys from the first, 4 query heads to 2 key heads.
fn fixture_case(name: &str) -> Case {
    let get = |part: &str| fixture(&format!("attend.{name}.{part}"));
    let params = AttendParams {
        dtype: F32,
        heads: 4,
        key_heads: 2,
        key: 8,
        value: 6,
        scale: 0.35,
    };
    Case {
        params,
        steps: if name == "softcap" {
            vec![Unary::Scale(0.1), Unary::Tanh, Unary::Scale(10.0)]
        } else {
            Vec::new()
        },
        sink: (name == "sink").then(|| get("sinks")),
        sequences: vec![Sequence {
            start: 2,
            rows: 3,
            first: 0,
            keys: get("keys"),
            values: get("values"),
        }],
    }
}

#[test]
fn reads_agree_with_autograd() {
    for name in ["plain", "sink", "softcap"] {
        let get = |part: &str| fixture(&format!("attend.{name}.{part}"));
        let case = fixture_case(name);
        let (dq, dkeyed) = case.back::<All>(&(), &get("queries"), &get("dy"));
        near(&dq, &get("dqueries"), AUTOGRAD, &format!("{name}, queries"));
        near(
            &dkeyed[0][0],
            &get("dkeys"),
            AUTOGRAD,
            &format!("{name}, keys"),
        );
        near(
            &dkeyed[0][1],
            &get("dvalues"),
            AUTOGRAD,
            &format!("{name}, values"),
        );
    }
    // The bound tells a read that leaves its sink out.
    let get = |part: &str| fixture(&format!("attend.sink.{part}"));
    let (dq, _) = fixture_case("plain").back::<All>(&(), &get("queries"), &get("dy"));
    let caught = dq
        .iter()
        .zip(get("dqueries"))
        .any(|(&g, w)| !within(g, w, AUTOGRAD));
    assert!(caught, "the bound lets a read without its sink through");
}

#[test]
fn a_training_read_gives_the_plain_reads_bytes() {
    for dtype in [F32, DType::BF16] {
        for name in ["plain", "sink", "softcap"] {
            let mut case = fixture_case(name);
            case.params.dtype = dtype;
            let round = |v: Vec<f32>| -> Vec<f32> { read(dtype, &buffer(dtype, &v)) };
            for s in &mut case.sequences {
                s.keys = round(s.keys.clone());
                s.values = round(s.values.clone());
            }
            let queries = round(fixture(&format!("attend.{name}.queries")));
            let keyed = case.keyed();
            let (plain, _) = case.read::<All>(&(), &queries, &keyed, false);
            let (normalized, norms) = case.read::<All>(&(), &queries, &keyed, true);
            assert_eq!(bits(&normalized), bits(&plain), "{name}, {dtype:?}");
            // A sum of terms each at most one, of which the largest is one.
            assert!(
                norms
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .all(|n| f64::from_le_bytes(n[8..].try_into().unwrap()) >= 1.0),
                "{name}, {dtype:?}: {norms:?}"
            );
        }
    }
}

#[test]
fn a_rows_read_is_the_same_alone_and_among_rows_that_cores_share() {
    let params = AttendParams {
        dtype: DType::BF16,
        heads: 4,
        key_heads: 2,
        key: 16,
        value: 8,
        scale: 0.25,
    };
    let w = params.widths().unwrap();
    // Two unlike sequences, each with work for several cores.
    let lengths = [(3, 197), (40, 130)];
    let sequence = |(at, (start, rows)): (u16, (usize, usize))| Sequence {
        start,
        rows,
        first: 0,
        keys: values(DType::BF16, (start + rows) * w.keys, 80 + at),
        values: values(DType::BF16, (start + rows) * w.values, 90 + at),
    };
    let case = |sequences| Case {
        params,
        steps: Vec::new(),
        sink: Some(values(F32, 4, 66)),
        sequences,
    };
    let both = case((0..).zip(lengths).map(sequence).collect());
    let rows: usize = lengths.iter().map(|&(_, rows)| rows).sum();
    let queries = values(DType::BF16, rows * w.queries, 70);
    let together = both.read::<All>(&(), &queries, &both.keyed(), true);

    let (mut alone, mut norms) = (Vec::new(), Vec::new());
    let mut queries = queries.chunks_exact(w.queries);
    for s in &both.sequences {
        for place in s.start..s.start + s.rows {
            let row = case(vec![Sequence {
                start: place,
                rows: 1,
                first: 0,
                keys: s.keys[..(place + 1) * w.keys].to_vec(),
                values: s.values[..(place + 1) * w.values].to_vec(),
            }]);
            let (read, norm) = row.read::<All>(&(), queries.next().unwrap(), &row.keyed(), true);
            alone.extend(read);
            norms.extend(norm);
        }
    }
    assert_eq!(bits(&together.0), bits(&alone));
    assert_eq!(together.1, norms);
}

#[test]
fn reads_agree_with_numerical_gradients_at_several_shapes() {
    let params = |heads, key_heads, key, value| AttendParams {
        dtype: F32,
        heads,
        key_heads,
        key,
        value,
        scale: 0.5,
    };
    let sequence = |start, rows, first, held, [k, v]: [usize; 2], seed| Sequence {
        start,
        rows,
        first,
        keys: values(F32, held * k, seed),
        values: values(F32, held * v, seed + 1),
    };
    // Two sequences in one call, one with rows before the step; a head to each key head.
    let two = Case {
        params: params(2, 2, 4, 3),
        steps: Vec::new(),
        sink: None,
        sequences: vec![
            sequence(3, 2, 0, 5, [8, 6], 60),
            sequence(0, 3, 0, 3, [8, 6], 62),
        ],
    };
    two.check_numerically::<All>(
        &(),
        &values(F32, 5 * 8, 64),
        &values(F32, 5 * 6, 65),
        "two sequences",
    );
    // Four heads to one key head, a window of two, a sink and a soft cap.
    let windowed = Case {
        params: params(4, 1, 3, 2),
        steps: vec![Unary::Scale(0.25), Unary::Tanh, Unary::Scale(4.0)],
        sink: Some(values(F32, 4, 66)),
        sequences: vec![sequence(2, 3, 0, 5, [3, 2], 67)],
    };
    windowed.check_numerically::<Window>(
        &2,
        &values(F32, 3 * 12, 69),
        &values(F32, 3 * 8, 70),
        "windowed",
    );
}

/// A read of one row of one head, `[1]` its query, scale one, through `steps`, over `keys` and `values` one wide.
fn one_head(steps: Vec<Unary>, sink: Option<f32>, keys: &[f32], values: &[f32]) -> Case {
    let held = keys.len();
    Case {
        params: AttendParams {
            dtype: F32,
            heads: 1,
            key_heads: 1,
            key: 1,
            value: 1,
            scale: 1.0,
        },
        steps,
        sink: sink.map(|sink| vec![sink]),
        sequences: vec![Sequence {
            start: held - 1,
            rows: 1,
            first: 0,
            keys: keys.to_vec(),
            values: values.to_vec(),
        }],
    }
}

#[test]
fn equal_values_give_scores_no_gradient_however_large() {
    // Weights that sum to one only in `f64`: one made again from a narrower sum would pass a gradient of about four.
    let case = one_head(Vec::new(), None, &[0.0, -17.0], &[1e8, 1e8]);
    let (dq, dkeyed) = case.back::<All>(&(), &[1.0], &[1.0]);
    assert!(dq[0].abs() < 1e-6, "{dq:?}");
    assert!(dkeyed[0][0].iter().all(|g| g.abs() < 1e-6), "{dkeyed:?}");
}

#[test]
fn a_step_that_stops_a_gradient_stops_a_nan_too() {
    // The first key's score is clamped, the second's isn't.
    let clamp = Unary::Clamp {
        low: None,
        high: Some(1.0),
    };
    let case = one_head(vec![clamp], None, &[2.0, 0.0], &[0.5, -0.5]);
    let (_, dkeyed) = case.back::<All>(&(), &[1.0], &[f32::NAN]);
    assert_eq!(dkeyed[0][0][0].to_bits(), 0.0_f32.to_bits(), "{dkeyed:?}");
    assert!(dkeyed[0][0][1].is_nan(), "{dkeyed:?}");
}

#[test]
fn a_read_of_nothing_reads_zeros_and_one_of_minus_infinity_reads_nan() {
    // A window of none: no weights.
    let case = one_head(Vec::new(), None, &[0.5, 1.0], &[2.0, 3.0]);
    let keyed = case.keyed();
    let (out, _) = case.read::<Window>(&0, &[1.0], &keyed, true);
    assert_eq!(out, [0.0]);
    let (dq, dkeyed) = case.back::<Window>(&0, &[1.0], &[1.0]);
    assert_eq!(
        (dq, dkeyed[0].clone()),
        (vec![0.0], [vec![0.0, 0.0], vec![0.0, 0.0]])
    );
    // Every score `-∞`: `NaN`, as the reference's softmax gives, unless a finite sink takes the weight.
    let minus_infinity = vec![Unary::Offset(f32::NEG_INFINITY)];
    let case = one_head(minus_infinity.clone(), None, &[0.5, 1.0], &[2.0, 3.0]);
    assert!(case.read::<All>(&(), &[1.0], &case.keyed(), true).0[0].is_nan());
    let (dq, dkeyed) = case.back::<All>(&(), &[1.0], &[1.0]);
    let gradients = dq.iter().chain(dkeyed[0].iter().flatten());
    assert!(
        gradients.into_iter().all(|g| g.is_nan()),
        "{dq:?} {dkeyed:?}"
    );
    let case = one_head(minus_infinity, Some(0.25), &[0.5, 1.0], &[2.0, 3.0]);
    assert_eq!(case.read::<All>(&(), &[1.0], &case.keyed(), true).0, [0.0]);
    let (dq, dkeyed) = case.back::<All>(&(), &[1.0], &[1.0]);
    assert_eq!(
        (dq, dkeyed[0].clone()),
        (vec![0.0], [vec![0.0, 0.0], vec![0.0, 0.0]])
    );
}

#[test]
fn a_bf16_reads_gradients_are_those_of_its_values_in_f32() {
    for name in ["plain", "sink", "softcap"] {
        let round = |v: Vec<f32>| -> Vec<f32> { read(DType::BF16, &buffer(DType::BF16, &v)) };
        let mut wide = fixture_case(name);
        for s in &mut wide.sequences {
            s.keys = round(s.keys.clone());
            s.values = round(s.values.clone());
        }
        let queries = round(fixture(&format!("attend.{name}.queries")));
        let dy = fixture(&format!("attend.{name}.dy"));
        let narrow = Case {
            params: AttendParams {
                dtype: DType::BF16,
                ..wide.params
            },
            steps: wide.steps.clone(),
            sink: wide.sink.clone(),
            sequences: wide
                .keyed()
                .into_iter()
                .zip(&wide.sequences)
                .map(|((keys, values), s)| Sequence { keys, values, ..*s })
                .collect(),
        };
        let (wide_q, wide_keyed) = wide.back::<All>(&(), &queries, &dy);
        let (narrow_q, narrow_keyed) = narrow.back::<All>(&(), &queries, &dy);
        assert_eq!(bits(&narrow_q), bits(&wide_q), "{name}");
        for ([a, b], [c, d]) in narrow_keyed.iter().zip(&wide_keyed) {
            assert_eq!((bits(a), bits(b)), (bits(c), bits(d)), "{name}");
        }
    }
}

#[test]
fn a_query_alone_has_the_gradient_it_has_with_the_rest() {
    let get = |part: &str| fixture(&format!("attend.sink.{part}"));
    let case = fixture_case("sink");
    let (queries, dy) = (get("queries"), get("dy"));
    let (all, keyed) = case.back::<All>(&(), &queries, &dy);
    let (alone, none) = case.asked::<All>(&(), &queries, &dy, [true, false, false]);
    assert_eq!(bits(&alone.unwrap()), bits(&all));
    assert!(none.iter().all(|[k, v]| k.is_none() && v.is_none()));
    // The values' alone, and the keys' alone, are the bytes they are with the rest.
    let (none, values) = case.asked::<All>(&(), &queries, &dy, [false, false, true]);
    assert!(none.is_none());
    assert_eq!(bits(values[0][1].as_ref().unwrap()), bits(&keyed[0][1]));
    let (_, keys) = case.asked::<All>(&(), &queries, &dy, [false, true, false]);
    assert_eq!(bits(keys[0][0].as_ref().unwrap()), bits(&keyed[0][0]));
}

#[test]
fn a_score_whose_gradient_is_zero_passes_none_through_however_steep_its_steps() {
    // Equal values: the scores' gradients are zero, and nine steps of slope 1e38 would overflow a product of slopes.
    let steep = vec![Unary::Scale(1e38); 9];
    let mut case = one_head(steep, None, &[0.0, 0.0], &[0.5, 0.5]);
    case.params.scale = 1.0;
    let (dq, dkeyed) = case.back::<All>(&(), &[0.0], &[1.0]);
    assert_eq!(dq, [0.0]);
    assert_eq!(dkeyed[0][0], [0.0, 0.0]);
}
