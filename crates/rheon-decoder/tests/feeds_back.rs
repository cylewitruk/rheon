//! The gated feed's backward with terms: against autograd of PEFT's forward in `torch` (`fixtures/generate_feed_back.py`) and
//! numerical gradients; without terms, `feed_forward_back`'s bytes; and what is asked of it.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, Queue as _, RecordArithmetic, Result,
    TensorDesc,
};
use rheon_decoder::{EitherError, Feed, FeedBack, FeedSlots, Gated, GatedWeights, NoFeed};
use rheon_layers::{
    base::{
        AddAt, Contribution, LowRank, LowRankGradient, LowRankRecord, Product, TermBack, TermSlot,
    },
    ffn::{FeedForwardBack, SwigluArithmetic, SwigluParams, SwigluWeights},
};
use rheon_mixers::{Either, Or};
use rheon_testing::{
    cause, device, fixtures,
    values::{bits, mixed as values, near, numerical, rounded},
};

/// A layer's terms' gradients in progress.
type Grads = SwigluWeights<TermSlot<<LowRank as TermBack<Backend>>::Grads>>;

/// A layer's sizes: rows, their width, the width between, and its terms' rank.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    hidden: usize,
    inner: usize,
    rank: usize,
}

/// The fixture's.
const FIXTURE: Shape = Shape {
    rows: 5,
    hidden: 8,
    inner: 12,
    rank: 3,
};

const PARTS: [&str; 3] = ["gate", "up", "down"];

/// A layer, its terms and its rows.
struct Layer {
    shape: Shape,
    params: SwigluParams,
    weights: GatedWeights<Matrix, Backend>,
    records: [LowRankRecord<Backend>; 3],
    x: Vec<f32>,
}

/// Each product's matrix, bias, `A` and `B`.
type Parts = [[Vec<f32>; 4]; 3];

impl Layer {
    /// A layer of `shape` and type `t`, of `parts`, biased if each has a bias, and its rows `x`.
    fn new(shape: Shape, t: DType, (parts, scale): (&Parts, f32), x: &[f32]) -> Self {
        let sizes = |n: usize| {
            if n == 2 {
                [shape.hidden, shape.inner]
            } else {
                [shape.inner, shape.hidden]
            }
        };
        let matrix = |n: usize| {
            let [rows, cols] = sizes(n);
            device::matrix(&Backend::new(), DType::F32, [rows, cols], &parts[n][0])
        };
        let biased = !parts[0][1].is_empty();
        let weights = if biased {
            let product = |n: usize| Product {
                matrix: matrix(n),
                bias: Some(Buffer::from_f32s(&parts[n][1])),
            };
            GatedWeights::Biased(SwigluWeights {
                gate: product(0),
                up: product(1),
                down: product(2),
            })
        } else {
            GatedWeights::Plain(SwigluWeights {
                gate: matrix(0),
                up: matrix(1),
                down: matrix(2),
            })
        };
        let record = |n: usize| LowRankRecord {
            a: Buffer::from_f32s(&parts[n][2]),
            b: Buffer::from_f32s(&parts[n][3]),
            rank: shape.rank,
            scale,
        };
        Self {
            shape,
            params: SwigluParams {
                dtype: t,
                hidden: shape.hidden,
                intermediate: shape.inner,
                clamp: None,
                stacked: false,
                arithmetic: SwigluArithmetic::DEFAULT,
            },
            weights,
            records: [record(0), record(1), record(2)],
            x: x.to_vec(),
        }
    }

    /// Its output with its terms.
    fn forward(&self) -> Vec<f32> {
        let t = self.params.dtype;
        let mut out = Backend::new()
            .alloc(&TensorDesc::new(t, [self.shape.rows, self.shape.hidden]))
            .unwrap();
        let terms = self.terms();
        let b = &Backend::new();
        device::run(b, |batch| {
            <Gated as Feed<Backend, Dense>>::encode::<LowRank>(
                b,
                batch,
                &self.params,
                &self.weights,
                &terms,
                &RecordArithmetic::default(),
                &device::upload(&Backend::new(), t, &self.x),
                (&mut out, None),
            )
        })
        .unwrap();
        device::read(&Backend::new(), t, &out)
    }

    fn terms(&self) -> SwigluWeights<TermSlot<&LowRankRecord<Backend>>> {
        let slot = |n: usize| Some((&self.records[n], AddAt::Rounded));
        SwigluWeights {
            gate: slot(0),
            up: slot(1),
            down: slot(2),
        }
    }

    /// Its backward from `dy`, its terms that `train` training: the rows' gradient, written or added to `onto`, if `dx` is asked
    /// for; and each training term's `A` and `B`'s, joined.
    fn back(&self, dy: &[f32], train: [bool; 3], dx: Dx<'_>) -> Result<Gradients> {
        let backend = Backend::new();
        let grads = |n: usize| -> Result<_> {
            let grads = LowRank::grads(&backend, &self.records[n])?;
            Ok(train[n].then_some((grads, AddAt::Rounded)))
        };
        let mut grads = SwigluWeights {
            gate: grads(0)?,
            up: grads(1)?,
            down: grads(2)?,
        };
        self.back_with(dy, &mut grads, dx)
    }

    /// Its backward from `dy`, with the gradients in progress `grads`, as [`back`](Self::back).
    fn back_with(&self, dy: &[f32], grads: &mut Grads, dx: Dx<'_>) -> Result<Gradients> {
        let t = self.params.dtype;
        let size = self.shape.rows * self.shape.hidden;
        let mut out = Buffer::from_f32s(&match dx {
            Dx::Added(onto) => onto.to_vec(),
            Dx::No | Dx::Written => vec![7.0; size],
        });
        let terms = self.terms();
        let backend = Backend::new();
        let queue = backend.new_queue()?;
        let mut batch = queue.batch();
        let encoded = {
            let (b, batch) = (&backend, &mut batch);
            let dx = match dx {
                Dx::No => None,
                Dx::Written => Some(Contribution::written(&mut out)),
                Dx::Added(_) => Some(Contribution::added(&mut out)),
            };
            let (x, dy) = (
                device::upload(&Backend::new(), t, &self.x),
                Buffer::from_f32s(dy),
            );
            <Gated as FeedBack<Backend, Dense>>::encode_back::<LowRank>(
                b,
                batch,
                &self.params,
                &self.weights,
                (&terms, grads, None),
                &RecordArithmetic::default(),
                [&x, &dy],
                dx,
            )?;
            let mut finished = Vec::new();
            for slot in [&mut grads.gate, &mut grads.up, &mut grads.down] {
                finished.push(match slot.take() {
                    Some((grads, _)) => Some(LowRank::finish(b, batch, grads)?),
                    None => None,
                });
            }
            Ok::<_, Error>(finished)
        };
        let finished = encoded?;
        queue.commit(batch).wait_host()?;
        let joined = |gradient: Option<LowRankGradient<Backend>>| {
            gradient.map(|g| [g.a.to_f32s(), g.b.to_f32s()].concat())
        };
        let mut terms = finished.into_iter().map(joined);
        Ok(Gradients {
            dx: out.to_f32s(),
            terms: [
                terms.next().flatten(),
                terms.next().flatten(),
                terms.next().flatten(),
            ],
        })
    }
}

/// What a backward is asked of the rows' gradient.
#[derive(Clone, Copy)]
enum Dx<'a> {
    No,
    Written,
    /// Added to these values.
    Added(&'a [f32]),
}

/// What a backward gave: the rows' gradient, and each training term's.
#[derive(Debug)]
struct Gradients {
    dx: Vec<f32>,
    terms: [Option<Vec<f32>>; 3],
}

/// The fixture's layer of `case`, its rows of type `t`; its `dy`, and autograd's gradients.
fn reference(case: &str, t: DType) -> (Layer, Vec<f32>, Gradients) {
    let floats = |name: &str| fixtures!("reference_feed_back", &format!("{case}.{name}"));
    let optional = |name: &str| {
        if case == "biased" {
            floats(name)
        } else {
            Vec::new()
        }
    };
    let part = |p: &str| {
        let name = |field: &str| format!("{p}.{field}");
        [
            floats(&name("w")),
            optional(&name("bias")),
            floats(&name("a")),
            floats(&name("b")),
        ]
    };
    let parts = [part(PARTS[0]), part(PARTS[1]), part(PARTS[2])];
    let layer = Layer::new(FIXTURE, t, (&parts, floats("scale")[0]), &floats("x"));
    let grads = |p: &str| Some([floats(&format!("{p}.da")), floats(&format!("{p}.db"))].concat());
    let want = Gradients {
        dx: floats("dx"),
        terms: [grads(PARTS[0]), grads(PARTS[1]), grads(PARTS[2])],
    };
    (layer, floats("dy"), want)
}

/// Made-up parts of a layer of `shape`, biased if `biased`.
fn parts(shape: Shape, biased: bool) -> Parts {
    // As spread as the fixture's, so that a layer's gradients stay near one.
    let small = |n: usize, seed: u16| {
        values(DType::F32, n, seed)
            .iter()
            .map(|v| v * 0.25)
            .collect::<Vec<_>>()
    };
    let part = |n: u16, [rows, cols]: [usize; 2]| {
        let bias = if biased {
            small(rows, 10 * n + 1)
        } else {
            Vec::new()
        };
        [
            small(rows * cols, 10 * n),
            bias,
            small(shape.rank * cols, 10 * n + 2),
            small(rows * shape.rank, 10 * n + 3),
        ]
    };
    let (between, back) = ([shape.inner, shape.hidden], [shape.hidden, shape.inner]);
    [part(1, between), part(2, between), part(3, back)]
}

#[test]
fn the_feeds_gradients_with_terms_are_autograds_of_pefts_forward() {
    for case in ["plain", "biased"] {
        let (layer, dy, want) = reference(case, DType::F32);
        let got = layer.back(&dy, [true; 3], Dx::Written).unwrap();
        // Measured: 2.4e-7 at most.
        near(&got.dx, &want.dx, 1e-5, &format!("{case}, dx"));
        for (n, (got, want)) in got.terms.iter().zip(&want.terms).enumerate() {
            let (got, want) = (got.as_ref().unwrap(), want.as_ref().unwrap());
            near(got, want, 1e-5, &format!("{case}, {}", PARTS[n]));
        }
        // The gate's term alone training, without the rows' gradient: the frozen products' backwards still run for it.
        let alone = layer.back(&dy, [true, false, false], Dx::No).unwrap();
        near(
            alone.terms[0].as_ref().unwrap(),
            want.terms[0].as_ref().unwrap(),
            1e-5,
            &format!("{case}, gate alone"),
        );
        assert!(
            alone.terms[1].is_none() && alone.terms[2].is_none(),
            "{case}"
        );
    }
}

#[test]
fn the_feeds_gradients_with_terms_in_bf16_are_near_autograds_in_f32() {
    for case in ["plain", "biased"] {
        let (layer, dy, want) = reference(case, DType::BF16);
        let got = layer.back(&dy, [true; 3], Dx::Written).unwrap();
        // The rows and what is between the products are rounded to `bf16`, autograd's aren't. Measured: 7.1e-3 at most.
        near(&got.dx, &want.dx, 2e-2, &format!("{case}, dx"));
        for (n, (got, want)) in got.terms.iter().zip(&want.terms).enumerate() {
            let (got, want) = (got.as_ref().unwrap(), want.as_ref().unwrap());
            near(got, want, 2e-2, &format!("{case}, {}", PARTS[n]));
        }

        // What is between the products is rounded too: not the bytes of the layer in `f32` given the same rounded rows.
        let (mut wide, _, _) = reference(case, DType::F32);
        wide.x = rounded(DType::BF16, &wide.x);
        let wide = wide.back(&dy, [true; 3], Dx::Written).unwrap();
        assert_ne!(bits(&got.dx), bits(&wide.dx), "{case}");
    }
}

#[test]
fn the_feeds_gradients_with_terms_agree_with_numerical_ones() {
    let shapes = [
        FIXTURE,
        Shape {
            rows: 3,
            hidden: 4,
            inner: 6,
            rank: 2,
        },
    ];
    for shape in shapes {
        for biased in [false, true] {
            let parts = parts(shape, biased);
            let x = values(DType::F32, shape.rows * shape.hidden, 4);
            let dy = values(DType::F32, shape.rows * shape.hidden, 5);
            let out = |parts: &Parts, x: &[f32]| {
                Layer::new(shape, DType::F32, (parts, 0.75), x).forward()
            };
            let got = Layer::new(shape, DType::F32, (&parts, 0.75), &x)
                .back(&dy, [true; 3], Dx::Written)
                .unwrap();
            let case = format!("{shape:?}, biased: {biased}");
            near(
                &got.dx,
                &numerical(&|x| out(&parts, x), &x, &dy, 1e-2),
                1e-3,
                &format!("{case}, dx"),
            );
            for n in 0..3 {
                let factor = |which: usize| {
                    let along = |v: &[f32]| {
                        let mut moved = parts.clone();
                        moved[n][which] = v.to_vec();
                        out(&moved, &x)
                    };
                    numerical(&along, &parts[n][which], &dy, 1e-2)
                };
                let want = [factor(2), factor(3)].concat();
                near(
                    got.terms[n].as_ref().unwrap(),
                    &want,
                    1e-3,
                    &format!("{case}, {}", PARTS[n]),
                );
            }
        }
    }
}

#[test]
fn without_terms_the_feeds_backward_is_feed_forward_backs() {
    for t in [DType::F32, DType::BF16] {
        let shape = FIXTURE;
        let parts = parts(shape, false);
        let layer = Layer::new(
            shape,
            t,
            (&parts, 0.75),
            &values(t, shape.rows * shape.hidden, 4),
        );
        let dy = values(DType::F32, shape.rows * shape.hidden, 5);
        let none = SwigluWeights::default();
        let mut grads = SwigluWeights::default();
        let mut got = device::f32s(&Backend::new(), shape.rows * shape.hidden);
        let mut want = device::f32s(&Backend::new(), shape.rows * shape.hidden);
        let GatedWeights::Plain(weights) = &layer.weights else {
            unreachable!("a plain layer");
        };
        let arithmetic = SwigluWeights::from(&RecordArithmetic::default());
        let b = &Backend::new();
        device::run(b, |batch| {
            let (x, dy) = (
                device::upload(&Backend::new(), t, &layer.x),
                Buffer::from_f32s(&dy),
            );
            let written = Some(Contribution::written(&mut got));
            FeedForwardBack::<Dense>::feed_forward_back_with::<LowRank>(
                b,
                batch,
                &layer.params,
                weights,
                &arithmetic,
                (&none, &mut grads, None),
                [&x, &dy],
                written,
            )?;
            let written = Contribution::written(&mut want);
            FeedForwardBack::<Dense>::feed_forward_back(
                b,
                batch,
                &layer.params,
                weights,
                &arithmetic,
                &x,
                &dy,
                written,
            )
        })
        .unwrap();
        assert_eq!(got.to_bytes(), want.to_bytes(), "{t:?}");
    }
}

#[test]
fn what_is_asked_of_the_feed_gives_the_same_bytes() {
    for t in [DType::F32, DType::BF16] {
        for biased in [false, true] {
            let shape = FIXTURE;
            let parts = parts(shape, biased);
            let layer = Layer::new(
                shape,
                t,
                (&parts, 0.75),
                &values(t, shape.rows * shape.hidden, 4),
            );
            let dy = values(DType::F32, shape.rows * shape.hidden, 5);
            let case = format!("{t:?}, biased: {biased}");
            let all = layer.back(&dy, [true; 3], Dx::Written).unwrap();
            // The terms' gradients without the rows': the same bytes.
            let without = layer.back(&dy, [true; 3], Dx::No).unwrap();
            for (got, want) in without.terms.iter().zip(&all.terms) {
                assert_eq!(
                    bits(got.as_ref().unwrap()),
                    bits(want.as_ref().unwrap()),
                    "{case}"
                );
            }
            // Added to a gradient already there: its whole, made first, added once.
            let before = values(DType::F32, shape.rows * shape.hidden, 6);
            let added = layer.back(&dy, [false; 3], Dx::Added(&before)).unwrap();
            let want: Vec<f32> = before.iter().zip(&all.dx).map(|(b, d)| b + d).collect();
            assert_eq!(bits(&added.dx), bits(&want), "{case}");
        }
    }
}

#[test]
fn a_gradient_for_a_product_without_a_term_is_refused() {
    let (mut layer, dy, _) = reference("plain", DType::F32);
    let backend = Backend::new();
    let mut grads: Grads = SwigluWeights {
        gate: Some((
            LowRank::grads(&backend, &layer.records[0]).unwrap(),
            AddAt::Rounded,
        )),
        up: None,
        down: None,
    };
    // The gate's term of another place, then none at all.
    let mut inside = grads.gate.take();
    if let Some((_, at)) = &mut inside {
        *at = AddAt::Inside;
    }
    grads.gate = inside;
    let refused = layer.back_with(&dy, &mut grads, Dx::Written);
    assert_matches!(refused, Err(Error::Contract(_)));
    layer.records.swap(0, 1);
    let mut grads: Grads = SwigluWeights {
        gate: None,
        up: None,
        down: Some((
            LowRank::grads(&backend, &layer.records[2]).unwrap(),
            AddAt::Rounded,
        )),
    };
    let without = Layer {
        records: layer.records,
        ..layer
    };
    let terms = SwigluWeights {
        gate: Some((&without.records[0], AddAt::Rounded)),
        up: None,
        down: None,
    };
    let mut dx = Buffer::from_f32s(&[7.0; FIXTURE.rows * FIXTURE.hidden]);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let refused = {
        let (x, dy) = (
            device::upload(&Backend::new(), DType::F32, &without.x),
            Buffer::from_f32s(&dy),
        );
        <Gated as FeedBack<Backend, Dense>>::encode_back::<LowRank>(
            &backend,
            &mut batch,
            &without.params,
            &without.weights,
            (&terms, &mut grads, None),
            &RecordArithmetic::default(),
            [&x, &dy],
            Some(Contribution::written(&mut dx)),
        )
    };
    assert_matches!(refused, Err(Error::Contract(_)));
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(dx.to_f32s(), vec![7.0; FIXTURE.rows * FIXTURE.hidden]);
}

/// Terms' gradients in progress of a feed `F`, and its terms.
type GradsOf<F> = <F as Feed<Backend, Dense>>::Terms<<LowRank as TermBack<Backend>>::Grads>;
type TermsOf<'r, F> = <F as Feed<Backend, Dense>>::Terms<&'r LowRankRecord<Backend>>;

/// The output of a layer of feed `F`, then the gradient of its rows `x` from `dy`, and its terms' into `grads`.
fn ran<F: FeedBack<Backend, Dense>>(
    (params, weights): (&F::Params, &F::Weights),
    (terms, grads): (&TermsOf<'_, F>, &mut GradsOf<F>),
    [x, dy]: [&[f32]; 2],
) -> Result<[Vec<u32>; 2]> {
    let b = &Backend::new();
    let arithmetic = RecordArithmetic::default();
    let [x, dy] = [x, dy].map(Buffer::from_f32s);
    let room = || Buffer::from_f32s(&[7.0; FIXTURE.rows * FIXTURE.hidden]);
    let (mut out, mut dx) = (room(), room());
    device::run(b, |batch| {
        let into = (&mut out, None);
        F::encode::<LowRank>(b, batch, params, weights, terms, &arithmetic, &x, into)?;
        let terms = (terms, grads, None);
        let dx = Some(Contribution::written(&mut dx));
        F::encode_back::<LowRank>(b, batch, params, weights, terms, &arithmetic, [&x, &dy], dx)
    })?;
    Ok([out, dx].map(|made| bits(&made.to_f32s())))
}

/// A layer of either of two kinds of feeds is what its kind is: its output, its gradients and its slots. One whose terms are the other
/// kind's is refused.
#[test]
fn a_feed_of_two_kinds_has_its_kinds_backward_and_slots() {
    type First = Either<Gated, NoFeed>;
    type Second = Either<NoFeed, Gated>;
    let (layer, dy, _) = reference("plain", DType::F32);
    let rows = [&layer.x[..], &dy];
    let grads = || {
        let of = |n: usize| {
            let grads = LowRank::grads(&Backend::new(), &layer.records[n]).unwrap();
            Some((grads, AddAt::Rounded))
        };
        SwigluWeights {
            gate: of(0),
            up: of(1),
            down: of(2),
        }
    };
    let finished = |grads: Grads| {
        [grads.gate, grads.up, grads.down].map(|slot| {
            let (b, mut made) = (Backend::new(), None);
            device::run(&b, |batch| {
                made = Some(LowRank::finish(&b, batch, slot.unwrap().0)?);
                Ok(())
            })
            .unwrap();
            let made = made.unwrap();
            [made.a, made.b].map(|made| bits(&made.to_f32s()))
        })
    };

    let mut own = grads();
    let plain = (&layer.params, &layer.weights);
    let want = ran::<Gated>(plain, (&layer.terms(), &mut own), rows).unwrap();
    let want_grads = finished(own);

    // The same layer, as each kind's.
    let Layer {
        params, weights, ..
    } = reference("plain", DType::F32).0;
    let terms = layer.terms();
    let weights: <First as Feed<Backend, Dense>>::Weights = Or::First(weights);
    let mut own = Some(Or::First(grads()));
    let first = (&Or::First(params), &weights);
    let made = ran::<First>(first, (&Some(Or::First(terms)), &mut own), rows).unwrap();
    assert_eq!(made, want);
    assert_eq!(finished(own.unwrap().first().unwrap()), want_grads);

    let mut slots = None;
    let mut named = Vec::new();
    let mut visit = |path: &[&str], slot: &mut TermSlot<u8>| {
        named.push(path.join("."));
        *slot = Some((0, AddAt::Rounded));
        Ok(())
    };
    <First as FeedSlots<Backend, Dense>>::slots(first, &mut slots, &mut visit).unwrap();
    assert_eq!(named, PARTS);
    assert!(
        slots
            .unwrap()
            .first()
            .is_some_and(|terms| terms.down.is_some())
    );

    // Terms, or their gradients alone, of the other kind; and settings of the other kind, without terms.
    let mixed = (&Some(Or::Second(())), &mut None);
    let refused = ran::<First>(first, mixed, rows).unwrap_err();
    assert_matches!(cause(&refused), EitherError::Kind);
    let mixed = (&Some(Or::First(layer.terms())), &mut Some(Or::Second(())));
    let refused = ran::<First>(first, mixed, rows).unwrap_err();
    assert_matches!(cause(&refused), EitherError::Kind);
    let (b, other) = (Backend::new(), Or::Second(params));
    let mixed = <Either<Gated, Gated> as Feed<Backend, Dense>>::check_terms::<LowRank>;
    let weights: <Either<Gated, Gated> as Feed<Backend, Dense>>::Weights =
        Or::First(weights.first().unwrap());
    let refused = mixed(&b, &other, &weights, &None).unwrap_err();
    assert_matches!(cause(&refused), EitherError::Kind);

    let weights = weights.first().unwrap();
    let mut own = Some(Or::Second(grads()));
    let second = (&Or::Second(params), &Or::Second(weights));
    let made = ran::<Second>(second, (&Some(Or::Second(terms)), &mut own), rows).unwrap();
    assert_eq!(made, want);
    assert_eq!(finished(own.unwrap().second().unwrap()), want_grads);
}
