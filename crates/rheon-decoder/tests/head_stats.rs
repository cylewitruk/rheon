//! A head's statistics against target tokens, and their gradients, in blocks of rows and on whole chunks.

use std::{assert_matches, convert::Infallible, num::NonZeroUsize, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _, Result,
    TensorDesc, TensorView,
};
use rheon_decoder::{
    AtOnce, Blocking, Blocks, Ends, EndsBack, EndsStats, Pass, Table, TableParams, TableWeights,
    Whole,
};
use rheon_layers_base::{
    AddAt, Contribution, Linear, LinearGrad, LowRank, LowRankRecord, NoTerm, Running, Term,
    TermSlot, TokenStats as _, TokenStatsBack as _,
};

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
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap()).unwrap()
}

/// A table head of `shape`, its rows of type `t`, of weights `head`.
fn head(shape: Shape, t: DType, head: &[f32]) -> (TableParams, TableWeights<Matrix>) {
    let table = Arc::new(matrix(shape.vocab, shape.hidden, head));
    let params = TableParams {
        dtype: t,
        vocab: shape.vocab,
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
        <Blocked as EndsBack<Backend, Dense>>::score_stats_back(
            b,
            batch,
            &params,
            &weights,
            blocking,
            inputs,
            &dstats,
            dx,
            Some(&mut fold),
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
    let (forward, added) = (Pass::Forward, Pass::Backward { added: true });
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
        training(&backend, &params, size, (two, budget), true).unwrap(),
        two
    );
    // Statistics alone aren't charged the backward's room.
    let small = usize::midpoint(room(two, forward), room(two, added));
    assert_eq!(
        alone(&backend, (&params, &None), size, two, small).unwrap(),
        two
    );
    assert_matches!(
        training(&backend, &params, size, (two, small), true),
        Err(Error::Unsupported(_))
    );
    // A head that doesn't take blocks: the whole chunk if it fits, else nothing; and blocks are refused.
    let at_once = <AtOnceHead as EndsBack<Backend, Dense>>::path;
    assert_matches!(
        at_once(&backend, &params, size, (two, budget), true),
        Err(Error::Unsupported(_))
    );
    let whole = room(Blocking::Whole, added);
    assert_eq!(
        at_once(&backend, &params, size, (two, whole), true).unwrap(),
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
    let path = <Blocked as EndsBack<Backend, Dense>>::path(
        &backend,
        &params,
        wide,
        (two, usize::MAX),
        true,
    );
    assert_matches!(path, Err(Error::Shape(_)));
}
