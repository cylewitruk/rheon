//! A head's statistics against target tokens, and their gradients, in blocks of rows and on whole chunks.

use std::{assert_matches, convert::Infallible, num::NonZeroUsize, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _, Result,
    TensorDesc, TensorView,
};
use rheon_decoder::{
    Asked, AtOnce, Blocking, Blocks, Ends, EndsBack, EndsStats, Pass, Table, TableParams,
    TableWeights, Whole,
};
use rheon_layers_base::{
    AddAt, Contribution, ExactTerm, ExactTermBack, Linear, LinearGrad, LowRank, LowRankGradient,
    LowRankRecord, NoTerm, ProductGrads, Running, Term, TermBack, TermSlot, TokenStats as _,
    TokenStatsBack as _,
};

#[path = "../../rheon-backend-cpu/tests/common/grown.rs"]
mod grown;

use grown::Grown;

/// A head that takes blocks, and one that doesn't.
type Blocked = Table<Whole, Blocks>;
type AtOnceHead = Table<Whole, AtOnce>;

/// A chunk's sizes: rows, their width, and the vocabulary.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    hidden: usize,
    vocab: usize,
}

const SHAPES: [Shape; 2] = [
    Shape {
        rows: 7,
        hidden: 6,
        vocab: 11,
    },
    Shape {
        rows: 5,
        hidden: 3,
        vocab: 4,
    },
];

/// Values without a pattern, of type `t`.
fn values(t: DType, n: usize, seed: u16) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + usize::from(seed) * 101 + i * i * 7) % 97;
            round(t, f32::from(u16::try_from(v).unwrap()) / 29.0 - 1.6)
        })
        .collect()
}

fn round(t: DType, v: f32) -> f32 {
    if t == DType::BF16 {
        bf16::from_f32(v).to_f32()
    } else {
        v
    }
}

fn buffer(t: DType, values: &[f32]) -> Buffer {
    Buffer::from_bytes(match t {
        DType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    })
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn matrix(rows: usize, cols: usize, values: &[f32]) -> Matrix {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(DType::F32, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// A table head of `shape`, its rows of type `t`, of weights `head`.
fn head(shape: Shape, t: DType, head: &[f32]) -> (TableParams, TableWeights<Matrix>) {
    let table = Arc::new(matrix(shape.vocab, shape.hidden, head));
    let params = TableParams {
        dtype: t,
        vocab: shape.vocab,
        logits: None,
    };
    let weights = TableWeights {
        embedding: Arc::clone(&table),
        head: table,
    };
    (params, weights)
}

fn head_values(shape: Shape) -> Vec<f32> {
    values(DType::F32, shape.vocab * shape.hidden, 1)
}

fn targets(shape: Shape) -> Vec<u32> {
    let targets = (0..shape.rows).map(|r| (r * 5 + 3) % shape.vocab);
    targets.map(|t| u32::try_from(t).unwrap()).collect()
}

fn ids(targets: &[u32]) -> Buffer {
    Buffer::from_bytes(targets.iter().flat_map(|t| t.to_le_bytes()).collect())
}

fn run<V>(encode: impl FnOnce(&Backend, &mut Batch) -> Result<V>) -> Result<V> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    let out = encode(&backend, &mut batch)?;
    queue.commit(batch).wait_host()?;
    Ok(out)
}

fn f32s(len: usize) -> Buffer {
    Backend::new()
        .alloc(&TensorDesc::new(DType::F32, [len]))
        .unwrap()
}

/// The whole chunk's scores of rows `x`, from the head itself.
fn scores(shape: Shape, t: DType, x: &[f32]) -> Buffer {
    let (params, weights) = head(shape, t, &head_values(shape));
    let ends = |rows| <Blocked as Ends<Backend, Dense>>::scores(&params, rows);
    let mut scores = Backend::new().alloc(&ends(shape.rows)).unwrap();
    run(|b, batch| {
        <Blocked as Ends<Backend, Dense>>::score::<NoTerm>(
            b,
            batch,
            &params,
            (&weights, &None),
            &buffer(t, x),
            &mut scores,
        )
    })
    .unwrap();
    scores
}

/// The statistics of rows `x` against `shape`'s targets, scored by a head of `weights` as `E` does.
fn stats<E>(
    shape: Shape,
    t: DType,
    (x, weights): (&[f32], &[f32]),
    blocking: Blocking,
) -> Result<Vec<f32>>
where
    E: EndsStats<Backend, Dense, Params = TableParams, Weights = TableWeights<Matrix>>,
{
    let (params, weights) = head(shape, t, weights);
    let mut out = f32s(shape.rows * 2);
    run(|b, batch| {
        let inputs = [&buffer(t, x), &ids(&targets(shape))];
        let none = Default::default();
        let ends = (&weights, &none);
        E::score_stats(b, batch, &params, ends, blocking, inputs, &mut out)
    })?;
    Ok(out.to_f32s())
}

/// The rows' gradient, added to `before` if given, and the head's, from the statistics' gradient `dstats`.
fn back(
    shape: Shape,
    t: DType,
    (x, dstats): (&[f32], &[f32]),
    blocking: Blocking,
    before: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let (params, weights) = head(shape, t, &head_values(shape));
    let zeros = vec![0.0; shape.rows * shape.hidden];
    let mut dx = buffer(DType::F32, before.unwrap_or(&zeros));
    let head = run(|b, batch| {
        let mut fold = LinearGrad::<Running>::fold(b, shape.vocab, shape.hidden)?;
        let dx = if before.is_some() {
            Contribution::added(&mut dx)
        } else {
            Contribution::written(&mut dx)
        };
        let inputs = [&buffer(t, x), &ids(&targets(shape))];
        let dstats = buffer(DType::F32, dstats);
        let asked = ProductGrads {
            dx: Some(dx),
            fold: Some(&mut fold),
        };
        let ends = (&weights, &None, &mut None);
        <Blocked as EndsBack<Backend, Dense>>::score_stats_back(
            b, batch, &params, ends, blocking, inputs, &dstats, asked,
        )?;
        LinearGrad::<Running>::finish(b, batch, fold)
    })
    .unwrap();
    (dx.to_f32s(), head.to_f32s())
}

fn blockings() -> Vec<Blocking> {
    let mut all = vec![Blocking::Whole];
    all.extend([1, 2, 3, 7, 10].map(|n| Blocking::Rows(NonZeroUsize::new(n).unwrap())));
    all
}

#[test]
fn blocks_give_the_whole_chunks_statistics() {
    for shape in SHAPES {
        for t in [DType::F32, DType::BF16] {
            let (x, w) = (values(t, shape.rows * shape.hidden, 2), head_values(shape));
            let whole = stats::<Blocked>(shape, t, (&x, &w), Blocking::Whole).unwrap();
            // As the head's scores, then their statistics.
            let mut direct = f32s(shape.rows * 2);
            run(|b, batch| {
                let inputs = [&scores(shape, t, &x), &ids(&targets(shape))];
                b.token_stats(batch, t, shape.vocab, inputs, &mut direct)
            })
            .unwrap();
            assert_eq!(bits(&whole), bits(&direct.to_f32s()), "{shape:?}, {t:?}");
            for blocking in blockings() {
                let got = stats::<Blocked>(shape, t, (&x, &w), blocking).unwrap();
                assert_eq!(bits(&got), bits(&whole), "{shape:?}, {t:?}, {blocking:?}");
            }
        }
    }
}

/// A head term of rank 2 for `shape`'s head.
fn head_term(shape: Shape) -> LowRankRecord<Backend> {
    LowRankRecord {
        a: Buffer::from_f32s(&values(DType::F32, 2 * shape.hidden, 4)),
        b: Buffer::from_f32s(&values(DType::F32, shape.vocab * 2, 5)),
        rank: 2,
        scale: 0.5,
    }
}

#[test]
fn a_heads_term_scores_its_statistics_whole_or_in_blocks() {
    for shape in SHAPES {
        for t in [DType::F32, DType::BF16] {
            let (x, w) = (values(t, shape.rows * shape.hidden, 2), head_values(shape));
            let (params, weights) = head(shape, t, &w);
            let record = head_term(shape);
            let term = Some((&record, AddAt::Rounded));
            let inputs = [&buffer(t, &x), &ids(&targets(shape))];
            // As the head's scores with the term, then their statistics.
            let mut scores = Backend::new()
                .alloc(&<Blocked as Ends<Backend, Dense>>::scores(
                    &params, shape.rows,
                ))
                .unwrap();
            let mut direct = f32s(shape.rows * 2);
            run(|b, batch| {
                let head = (&weights, &term);
                <Blocked as Ends<Backend, Dense>>::score::<LowRank>(
                    b,
                    batch,
                    &params,
                    head,
                    inputs[0],
                    &mut scores,
                )?;
                b.token_stats(batch, t, shape.vocab, [&scores, inputs[1]], &mut direct)
            })
            .unwrap();
            let direct = direct.to_f32s();
            let plain = stats::<Blocked>(shape, t, (&x, &w), Blocking::Whole).unwrap();
            assert_ne!(bits(&direct), bits(&plain), "{shape:?}, {t:?}");
            let blocked = |blocking| {
                let mut out = f32s(shape.rows * 2);
                run(|b, batch| {
                    let head = (&weights, &term);
                    <Blocked as EndsStats<Backend, Dense, LowRank>>::score_stats(
                        b, batch, &params, head, blocking, inputs, &mut out,
                    )
                })
                .unwrap();
                out.to_f32s()
            };
            for blocking in blockings() {
                let got = blocked(blocking);
                assert_eq!(bits(&got), bits(&direct), "{shape:?}, {t:?}, {blocking:?}");
            }
        }
    }
}

#[test]
fn blocks_give_the_whole_chunks_gradients_and_the_heads() {
    for shape in SHAPES {
        for t in [DType::F32, DType::BF16] {
            let x = values(t, shape.rows * shape.hidden, 3);
            let dstats = values(DType::F32, shape.rows * 2, 4);
            let (dx, dhead) = back(shape, t, (&x, &dstats), Blocking::Whole, None);
            for blocking in blockings() {
                let (got, got_head) = back(shape, t, (&x, &dstats), blocking, None);
                let case = format!("{shape:?}, {t:?}, {blocking:?}");
                assert_eq!(bits(&got), bits(&dx), "{case}");
                assert_eq!(bits(&got_head), bits(&dhead), "{case}");
            }
            // Added to a gradient already there: each value that plus the contribution, once.
            let before = values(DType::F32, shape.rows * shape.hidden, 5);
            let want: Vec<f32> = before.iter().zip(&dx).map(|(b, d)| b + d).collect();
            let blocking = Blocking::Rows(NonZeroUsize::new(3).unwrap());
            let got = back(shape, t, (&x, &dstats), blocking, Some(&before)).0;
            assert_eq!(bits(&got), bits(&want), "{shape:?}, {t:?}");
        }
    }
}

/// Central differences of `loss` along each value of `at`, step `h`.
fn numerical(loss: &dyn Fn(&[f32]) -> f64, at: &[f32], h: f32) -> Vec<f32> {
    (0..at.len())
        .map(|n| {
            let moved = |by: f32| {
                let mut at = at.to_vec();
                at[n] += by;
                loss(&at)
            };
            #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
            let slope = ((moved(h) - moved(-h)) / f64::from(2.0 * h)) as f32;
            slope
        })
        .collect()
}

/// Within a part in a thousand of the larger of `want` and one, as central differences of `f32` forwards are.
fn near(got: &[f32], want: &[f32], case: &str) {
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-3 * w.abs().max(1.0),
            "{case}: value {n} is {g} instead of {w}"
        );
    }
}

#[test]
fn the_rows_and_the_heads_gradients_agree_with_numerical_ones() {
    let t = DType::F32;
    let blocking = Blocking::Rows(NonZeroUsize::new(3).unwrap());
    for shape in SHAPES {
        let (x, w) = (values(t, shape.rows * shape.hidden, 6), head_values(shape));
        let dstats = values(t, shape.rows * 2, 7);
        let (dx, dhead) = back(shape, t, (&x, &dstats), blocking, None);
        let loss = |x: &[f32], w: &[f32]| -> f64 {
            let s = stats::<Blocked>(shape, t, (x, w), blocking).unwrap();
            let seeded = s.iter().zip(&dstats);
            seeded.map(|(s, d)| f64::from(*s) * f64::from(*d)).sum()
        };
        let by_rows = numerical(&|x| loss(x, &w), &x, 1e-2);
        let by_head = numerical(&|w| loss(&x, w), &w, 1e-2);
        near(&dx, &by_rows, &format!("{shape:?}, rows"));
        near(&dhead, &by_head, &format!("{shape:?}, head"));
    }
}

#[test]
fn the_heads_gradient_folds_its_rows_in_order() {
    // Rows whose terms cancel, so that another order of their sum gives other bytes.
    let (shape, t) = (SHAPES[0], DType::F32);
    let mut x = values(t, shape.rows * shape.hidden, 8);
    for (n, v) in x.iter_mut().enumerate().take(2 * shape.hidden) {
        *v *= if n < shape.hidden { 1e7 } else { -1e7 };
    }
    let dstats = values(t, shape.rows * 2, 9);
    let two = Blocking::Rows(NonZeroUsize::new(2).unwrap());
    let (_, dhead) = back(shape, t, (&x, &dstats), two, None);
    // The whole chunk's scores' gradient, then `Σ dscoresᵀ · x`, a row at a time, on the host.
    let mut dscores = f32s(shape.rows * shape.vocab);
    run(|b, batch| {
        let saved = [&scores(shape, t, &x), &ids(&targets(shape))];
        let seeds = buffer(DType::F32, &dstats);
        let written = Contribution::written(&mut dscores);
        b.token_stats_back(batch, t, shape.vocab, saved, &seeds, written)
    })
    .unwrap();
    let dscores = dscores.to_f32s();
    let mut want = vec![0.0_f32; shape.vocab * shape.hidden];
    for (dy, x) in dscores.chunks(shape.vocab).zip(x.chunks(shape.hidden)) {
        for (row, dy) in want.chunks_mut(shape.hidden).zip(dy) {
            for (w, x) in row.iter_mut().zip(x) {
                *w += dy * x;
            }
        }
    }
    assert_eq!(bits(&dhead), bits(&want));
}

#[test]
fn the_path_takes_blocks_only_where_the_head_does_and_they_fit() {
    // A vocabulary far wider than a row, as a head's is.
    let shape = Shape {
        rows: 8,
        hidden: 2,
        vocab: 64,
    };
    let (backend, size) = (Backend::new(), [shape.rows, shape.hidden]);
    let (params, _) = head(shape, DType::F32, &head_values(shape));
    let two = Blocking::Rows(NonZeroUsize::new(2).unwrap());
    let room = |blocking, pass| {
        let room = <Blocked as EndsStats<Backend, Dense>>::room;
        room(&params, &None, size, blocking, pass).unwrap()
    };
    let asked = Asked {
        dx: Some(true),
        head: true,
        terms: false,
    };
    let (forward, added) = (Pass::Forward, Pass::Backward(asked));
    // Blocks of two: copied rows (8 bytes a row) and targets (4), and scores (256); in the backward seeds (8) and the scores'
    // gradient (256) too; and what the blocks give until joined, their statistics (8 a row), or their rows' gradient (8 a row) and
    // the whole one added.
    assert_eq!(room(two, forward), 2 * (8 + 4 + 256) + 8 * 8);
    assert_eq!(room(two, added), 2 * (8 + 4 + 256 + 8 + 256) + 2 * 8 * 8);
    // The chunk at once: its scores, and their gradient in the backward, with nothing copied or kept.
    assert_eq!(room(Blocking::Whole, forward), 8 * 256);
    assert_eq!(room(Blocking::Whole, added), 8 * 2 * 256);
    // A head's term holds its `f32` values of each block, which the batch keeps until it runs: 256 bytes a row.
    let record = head_term(shape);
    let term = Some((&record, AddAt::Rounded));
    let termed = |blocking| {
        let room = <Blocked as EndsStats<Backend, Dense, LowRank>>::room;
        room(&params, &term, size, blocking, forward).unwrap()
    };
    assert_eq!(termed(two), room(two, forward) + 8 * 256);
    assert_eq!(
        termed(Blocking::Whole),
        room(Blocking::Whole, forward) + 8 * 256
    );
    // A path with the term: blocks at their room, nothing a byte below it, where the whole chunk doesn't fit either.
    let path = <Blocked as EndsStats<Backend, Dense, LowRank>>::path;
    let with_term = (&params, &term);
    assert_eq!(
        path(&backend, with_term, size, two, termed(two)).unwrap(),
        two
    );
    let below = path(&backend, with_term, size, two, termed(two) - 1);
    assert_matches!(below, Err(Error::Unsupported(_)));
    // A budget between the paths takes the blocks, for statistics alone and for a training step.
    let budget = usize::midpoint(room(two, added), room(Blocking::Whole, added));
    let alone = <Blocked as EndsStats<Backend, Dense>>::path;
    let training = <Blocked as EndsBack<Backend, Dense>>::path;
    assert_eq!(
        alone(&backend, (&params, &None), size, two, budget).unwrap(),
        two
    );
    assert_eq!(
        training(&backend, (&params, &None), size, (two, budget), asked).unwrap(),
        two
    );
    // Statistics alone aren't charged the backward's room.
    let small = usize::midpoint(room(two, forward), room(two, added));
    assert_eq!(
        alone(&backend, (&params, &None), size, two, small).unwrap(),
        two
    );
    assert_matches!(
        training(&backend, (&params, &None), size, (two, small), asked),
        Err(Error::Unsupported(_))
    );
    // A head that doesn't take blocks: the whole chunk if it fits, else nothing; and blocks are refused.
    let at_once = <AtOnceHead as EndsBack<Backend, Dense>>::path;
    assert_matches!(
        at_once(&backend, (&params, &None), size, (two, budget), asked),
        Err(Error::Unsupported(_))
    );
    let whole = room(Blocking::Whole, added);
    assert_eq!(
        at_once(&backend, (&params, &None), size, (two, whole), asked).unwrap(),
        Blocking::Whole
    );
    let x = values(DType::F32, shape.rows * shape.hidden, 10);
    let refused = stats::<AtOnceHead>(shape, DType::F32, (&x, &head_values(shape)), two);
    assert_matches!(refused, Err(Error::Unsupported(_)));
}

/// A table head whose form holds less than its scores, as a tiled one would: its own room.
struct Lean;

impl Ends<Backend, Dense> for Lean {
    type Params = TableParams;
    type Weights = TableWeights<Matrix>;
    type Terms<R: Send + Sync> = TermSlot<R>;

    fn borrow<R: Send + Sync>(terms: &TermSlot<R>) -> TermSlot<&R> {
        <Blocked as Ends<Backend, Dense>>::borrow(terms)
    }

    fn check_terms<T: Term<Backend>>(
        backend: &Backend,
        params: &TableParams,
        weights: &Self::Weights,
        terms: &TermSlot<T::Record>,
    ) -> Result<()> {
        <Blocked as Ends<Backend, Dense>>::check_terms::<T>(backend, params, weights, terms)
    }

    fn scratch<T: Term<Backend>>(
        params: &TableParams,
        terms: &TermSlot<&T::Record>,
        shape: [usize; 2],
    ) -> Result<usize> {
        <Blocked as Ends<Backend, Dense>>::scratch::<T>(params, terms, shape)
    }

    fn embed(
        backend: &Backend,
        batch: &mut Batch,
        params: &TableParams,
        weights: &Self::Weights,
        tokens: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        <Blocked as Ends<Backend, Dense>>::embed(backend, batch, params, weights, tokens, out)
    }

    fn scores(params: &TableParams, rows: usize) -> TensorDesc {
        <Blocked as Ends<Backend, Dense>>::scores(params, rows)
    }

    fn score<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        params: &TableParams,
        ends: (&Self::Weights, &TermSlot<&T::Record>),
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        <Blocked as Ends<Backend, Dense>>::score::<T>(backend, batch, params, ends, x, out)
    }
}

impl EndsStats<Backend, Dense> for Lean {
    fn blocks() -> bool {
        true
    }

    fn room(
        _: &TableParams,
        _: &TermSlot<&Infallible>,
        _: [usize; 2],
        _: Blocking,
        _: Pass,
    ) -> Result<usize> {
        Ok(1)
    }
}

#[test]
fn the_path_takes_a_forms_own_room_and_refuses_sizes_past_a_number() {
    let shape = SHAPES[0];
    let (backend, size) = (Backend::new(), [shape.rows, shape.hidden]);
    let (params, _) = head(shape, DType::F32, &head_values(shape));
    let two = Blocking::Rows(NonZeroUsize::new(2).unwrap());
    let head = (&params, &None);
    let lean = <Lean as EndsStats<Backend, Dense>>::path(&backend, head, size, two, 1);
    assert_eq!(lean.unwrap(), two);
    let blocked = <Blocked as EndsStats<Backend, Dense>>::path(&backend, head, size, two, 1);
    assert_matches!(blocked, Err(Error::Unsupported(_)));
    // Rows too wide for a number of bytes: a shape error, before anything is made.
    let wide = [shape.rows, usize::MAX / 2];
    let asked = Asked {
        dx: Some(false),
        ..Asked::default()
    };
    let path = <Blocked as EndsBack<Backend, Dense>>::path(
        &backend,
        (&params, &None),
        wide,
        (two, usize::MAX),
        asked,
    );
    assert_matches!(path, Err(Error::Shape(_)));
}

/// The statistics of rows `x` against `shape`'s targets, scored by a head of weights `w` with term `record`, in blocks.
fn termed_stats<T: ExactTerm<Backend>>(
    shape: Shape,
    (x, w): (&[f32], &[f32]),
    record: &T::Record,
    blocking: Blocking,
) -> Vec<f32>
where
    Blocked: EndsStats<Backend, Dense, T>,
{
    let t = DType::F32;
    let (params, weights) = head(shape, t, w);
    let term = Some((record, AddAt::Rounded));
    let mut out = f32s(shape.rows * 2);
    run(|b, batch| {
        let inputs = [&buffer(t, x), &ids(&targets(shape))];
        let head = (&weights, &term);
        <Blocked as EndsStats<Backend, Dense, T>>::score_stats(
            b, batch, &params, head, blocking, inputs, &mut out,
        )
    })
    .unwrap();
    out.to_f32s()
}

/// What the backward of a head of weights `w` with term `record` gives from `dstats`, in blocks: the rows' gradient, if
/// `dx_asked`, else none; the head's; and the term's, as `read` reads it.
fn termed_back<T: ExactTermBack<Backend>>(
    (shape, t): (Shape, DType),
    (x, w, dstats): (&[f32], &[f32], &[f32]),
    (record, read): (&T::Record, Reader<T>),
    blocking: Blocking,
    dx_asked: bool,
) -> [Vec<f32>; 3]
where
    Blocked: EndsBack<Backend, Dense, T>,
{
    let (params, weights) = head(shape, t, w);
    let mut dx = f32s(shape.rows * shape.hidden);
    let (dhead, dterm) = run(|b, batch| {
        let mut fold = LinearGrad::<Running>::fold(b, shape.vocab, shape.hidden)?;
        let mut grads = Some((T::grads(b, record)?, AddAt::Rounded));
        let inputs = [&buffer(t, x), &ids(&targets(shape))];
        let dstats = buffer(DType::F32, dstats);
        let terms = Some((record, AddAt::Rounded));
        let asked = ProductGrads {
            dx: dx_asked.then(|| Contribution::written(&mut dx)),
            fold: Some(&mut fold),
        };
        let ends = (&weights, &terms, &mut grads);
        <Blocked as EndsBack<Backend, Dense, T>>::score_stats_back(
            b, batch, &params, ends, blocking, inputs, &dstats, asked,
        )?;
        let (grads, _) = grads.expect("a gradient given back");
        Ok((
            LinearGrad::<Running>::finish(b, batch, fold)?,
            T::finish(b, batch, grads)?,
        ))
    })
    .unwrap();
    let dx = if dx_asked { dx.to_f32s() } else { Vec::new() };
    [dx, dhead.to_f32s(), read(&dterm)]
}

/// How a test reads a term's gradient.
type Reader<T> = fn(&<T as TermBack<Backend>>::Gradient) -> Vec<f32>;

fn low_rank_gradient(gradient: &LowRankGradient<Backend>) -> Vec<f32> {
    let mut all = gradient.a.to_f32s();
    all.extend(gradient.b.to_f32s());
    all
}

fn grown_gradient(gradient: &Buffer) -> Vec<f32> {
    gradient.to_f32s()
}

#[test]
fn a_heads_terms_gradients_are_the_same_whole_or_in_blocks() {
    for shape in SHAPES {
        for t in [DType::F32, DType::BF16] {
            let (x, w) = (values(t, shape.rows * shape.hidden, 3), head_values(shape));
            let dstats = values(DType::F32, shape.rows * 2, 4);
            let operands = (&x[..], &w[..], &dstats[..]);
            let record = head_term(shape);
            let low_rank = |blocking, dx| {
                let term = (&record, low_rank_gradient as fn(&_) -> _);
                termed_back::<LowRank>((shape, t), operands, term, blocking, dx)
            };
            let grown = |blocking, dx| {
                let term = (&0.3_f32, grown_gradient as fn(&_) -> _);
                termed_back::<Grown>((shape, t), operands, term, blocking, dx)
            };
            for (name, back) in [
                ("low rank", &low_rank as &dyn Fn(_, _) -> _),
                ("grown", &grown),
            ] {
                let whole = back(Blocking::Whole, true);
                for blocking in blockings() {
                    let got = back(blocking, true);
                    let case = format!("{name}, {shape:?}, {t:?}, {blocking:?}");
                    for (got, want) in got.iter().zip(&whole) {
                        assert_eq!(bits(got), bits(want), "{case}");
                    }
                }
                // Without the rows' gradient: the head's and the term's, the same bytes.
                let without = back(Blocking::Rows(NonZeroUsize::new(3).unwrap()), false);
                assert_eq!(
                    bits(&without[1]),
                    bits(&whole[1]),
                    "{name}, {shape:?}, {t:?}"
                );
                assert_eq!(
                    bits(&without[2]),
                    bits(&whole[2]),
                    "{name}, {shape:?}, {t:?}"
                );
            }
        }
    }
}

#[test]
fn a_heads_terms_gradients_agree_with_numerical_ones() {
    let (dtype, blocking) = (DType::F32, Blocking::Rows(NonZeroUsize::new(3).unwrap()));
    for shape in SHAPES {
        let (x, w) = (
            values(dtype, shape.rows * shape.hidden, 6),
            head_values(shape),
        );
        let dstats = values(dtype, shape.rows * 2, 7);
        let seeded = |stats: Vec<f32>| -> f64 {
            let seeded = stats.iter().zip(&dstats);
            seeded.map(|(s, d)| f64::from(*s) * f64::from(*d)).sum()
        };
        let record = head_term(shape);
        let (factor_a, factor_b) = (record.a.to_f32s(), record.b.to_f32s());
        let low_rank = |x: &[f32], w: &[f32], a: &[f32], b: &[f32]| {
            let record = LowRankRecord {
                a: Buffer::from_f32s(a),
                b: Buffer::from_f32s(b),
                rank: 2,
                scale: 0.5,
            };
            seeded(termed_stats::<LowRank>(shape, (x, w), &record, blocking))
        };
        let term = (&record, low_rank_gradient as fn(&_) -> _);
        let [dx, dw, dab] =
            termed_back::<LowRank>((shape, dtype), (&x, &w, &dstats), term, blocking, true);
        near(
            &dx,
            &numerical(&|x| low_rank(x, &w, &factor_a, &factor_b), &x, 1e-2),
            &format!("{shape:?}, low rank, rows"),
        );
        near(
            &dw,
            &numerical(&|w| low_rank(&x, w, &factor_a, &factor_b), &w, 1e-2),
            &format!("{shape:?}, low rank, head"),
        );
        let da = numerical(&|a| low_rank(&x, &w, a, &factor_b), &factor_a, 1e-2);
        let db = numerical(&|b| low_rank(&x, &w, &factor_a, b), &factor_b, 1e-2);
        near(
            &dab,
            &[da, db].concat(),
            &format!("{shape:?}, low rank, term"),
        );
        // A term that reads the base output: the head's gradient is of the base output's whole gradient.
        let grow = 0.3_f32;
        let grown = |x: &[f32], w: &[f32], grow: f32| {
            seeded(termed_stats::<Grown>(shape, (x, w), &grow, blocking))
        };
        let term = (&grow, grown_gradient as fn(&_) -> _);
        let [dx, dw, dc] =
            termed_back::<Grown>((shape, dtype), (&x, &w, &dstats), term, blocking, true);
        near(
            &dx,
            &numerical(&|x| grown(x, &w, grow), &x, 1e-2),
            &format!("{shape:?}, grown, rows"),
        );
        near(
            &dw,
            &numerical(&|w| grown(&x, w, grow), &w, 1e-2),
            &format!("{shape:?}, grown, head"),
        );
        near(
            &dc,
            &numerical(&|g| grown(&x, &w, g[0]), &[grow], 1e-2),
            &format!("{shape:?}, grown, term"),
        );
    }
}

#[test]
fn a_backwards_room_counts_what_its_terms_hold() {
    let shape = Shape {
        rows: 8,
        hidden: 2,
        vocab: 64,
    };
    let (backend, size) = (Backend::new(), [shape.rows, shape.hidden]);
    let (params, _) = head(shape, DType::F32, &head_values(shape));
    let two = Blocking::Rows(NonZeroUsize::new(2).unwrap());
    let all = Asked {
        dx: Some(true),
        head: true,
        terms: true,
    };
    let plain = |blocking, asked| {
        let room = <Blocked as EndsBack<Backend, Dense>>::room_back;
        room(&params, &None, size, blocking, asked).unwrap()
    };
    let record = head_term(shape);
    let low_rank = Some((&record, AddAt::Rounded));
    let termed = |blocking, asked| {
        let room = <Blocked as EndsBack<Backend, Dense, LowRank>>::room_back;
        room(&params, &low_rank, size, blocking, asked).unwrap()
    };
    // Each block of two rows, which the batch keeps until it runs: its term's values, scored again (2 · 64 · 4 bytes), and its
    // backward's `h`, `g` and `dh` ((2 + 64 + 2) · 2 · 4), once. The chunk at once holds them for its eight rows, and the whole
    // `dx` it adds (8 · 2 · 4).
    let block = 2 * 64 * 4 + (2 + 64 + 2) * 2 * 4;
    assert_eq!(termed(two, all), plain(two, all) + 4 * block);
    assert_eq!(
        termed(Blocking::Whole, all),
        plain(Blocking::Whole, all) + 4 * block + 8 * 2 * 4
    );
    // Without the rows' gradient: no parts joined and nothing added, the term's backward still once a block.
    let terms_only = Asked {
        dx: None,
        head: false,
        terms: true,
    };
    assert_eq!(termed(two, terms_only), plain(two, terms_only) + 4 * block);
    // A frozen term, the rows' gradient written, in blocks of three: its values scored again (3 · 64 · 4 a block, 2 · 64 · 4 for
    // the last of two rows), and nothing for its backward, which makes only its share of `dx`.
    let three = Blocking::Rows(NonZeroUsize::new(3).unwrap());
    let frozen = Asked {
        dx: Some(false),
        head: false,
        terms: false,
    };
    assert_eq!(
        termed(three, frozen),
        plain(three, frozen) + 2 * 3 * 64 * 4 + 2 * 64 * 4
    );
    // A term that reads the base output, of each block: its grown values and their sum (2 · 2 · 64 · 4), the base output scored
    // again (2 · 64 · 4) and its gradient (2 · 64 · 4); its backward's calls write nothing of their own, its share of `dx` added.
    let grow = 0.3_f32;
    let grown = Some((&grow, AddAt::Rounded));
    let room = <Blocked as EndsBack<Backend, Dense, Grown>>::room_back;
    let grown_block = 2 * 2 * 64 * 4 + 2 * 64 * 4 + 2 * 64 * 4;
    assert_eq!(
        room(&params, &grown, size, two, all).unwrap(),
        plain(two, all) + 4 * grown_block
    );
    // A path takes blocks at their room, and nothing a byte below it, where the whole chunk doesn't fit either.
    let path = <Blocked as EndsBack<Backend, Dense, LowRank>>::path;
    let budget = termed(two, all).max(
        <Blocked as EndsStats<Backend, Dense, LowRank>>::room(
            &params,
            &low_rank,
            size,
            two,
            Pass::Forward,
        )
        .unwrap(),
    );
    assert_eq!(
        path(&backend, (&params, &low_rank), size, (two, budget), all).unwrap(),
        two
    );
    let below = path(&backend, (&params, &low_rank), size, (two, budget - 1), all);
    assert_matches!(below, Err(Error::Unsupported(_)));
}

#[test]
fn a_head_scores_in_its_rows_type_or_f32_and_takes_statistics_only_of_its_rows_type() {
    let shape = Shape {
        rows: 2,
        hidden: 4,
        vocab: 8,
    };
    let x = values(DType::BF16, shape.rows * shape.hidden, 3);
    let (mut params, weights) = head(shape, DType::BF16, &head_values(shape));
    let scored = |params: &TableParams| {
        let ends = <Blocked as Ends<Backend, Dense>>::scores(params, shape.rows);
        let mut scores = Backend::new().alloc(&ends).unwrap();
        run(|b, batch| {
            <Blocked as Ends<Backend, Dense>>::score::<NoTerm>(
                b,
                batch,
                params,
                (&weights, &None),
                &buffer(DType::BF16, &x),
                &mut scores,
            )
        })
        .map(|()| scores)
    };
    // Wide scores are the narrow ones before they round.
    let narrow = scored(&params).unwrap();
    params.logits = Some(DType::F32);
    let wide = scored(&params).unwrap().to_f32s();
    let rounded: Vec<u8> = (wide.iter())
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    assert_eq!(rounded, narrow.to_bytes());
    let room = <Blocked as EndsStats<Backend, Dense>>::room;
    let size = [shape.rows, shape.hidden];
    assert_matches!(
        room(&params, &None, size, Blocking::Whole, Pass::Forward),
        Err(Error::Unsupported(_))
    );
    // Nor does it take a term, from when the term is given.
    let term = Some((head_term(shape), AddAt::Rounded));
    let check = <Blocked as Ends<Backend, Dense>>::check_terms::<LowRank>;
    assert_matches!(
        check(&Backend::new(), &params, &weights, &term),
        Err(Error::Unsupported(_))
    );
    // No other type scores.
    params.logits = Some(DType::I32);
    assert_matches!(scored(&params), Err(Error::Unsupported(_)));
}
