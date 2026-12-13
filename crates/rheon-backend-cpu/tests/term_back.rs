//! Terms' backwards: LoRA's against autograd of PEFT's forward and numerical gradients, its folds and what is asked of it, and a
//! product's backward with a term. A term that reads the base output is checked beside GLM-5's outside term.

mod common;

use std::assert_matches;

use common::{
    NAMED_TYPES, bits, buffer, empty, low_rank, matrix, near, numerical, read, round, rounded, run,
    term_usage, values,
};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{DType, Dense, Error, TensorDesc, WeightArithmetic};
use rheon_layers::base::{
    AddAt, AddTerm as _, Contribution, LinearBack, LinearGrad, LowRank, LowRankGradient,
    LowRankProduct as _, LowRankRecord, NoTerm, ProductGrads, Running, TermBack as _, TermGrads,
    TermRows, product_back_with,
};

const F32: DType = DType::F32;
const STORED: WeightArithmetic = WeightArithmetic::Stored;
/// Central differences' step and their bound, of the larger of a value and one. Each gradient here is of a function linear in what it
/// moves, so a wide step makes no error of its own and less of rounding: measured, at most 1.1e-5.
const STEP: f32 = 0.5;
const NUMERICAL: f32 = 1e-4;

fn fixture(name: &str) -> Vec<f32> {
    common::fixture("reference_terms", name)
}

/// What a test asks of a term's backward.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked {
    Both,
    Params,
    Dx,
}

/// `record`'s gradients for rows `x` of type `t` and `dy`, folded over `calls`, each a number of rows, in order, as `asked`: `dA`,
/// `dB` and the term's share of `dx`, each empty where not asked for.
fn low_rank_back(
    (t, shape): (DType, [usize; 2]),
    record: &LowRankRecord<Backend>,
    [x, dy]: [&[f32]; 2],
    calls: &[usize],
    asked: Asked,
) -> [Vec<f32>; 3] {
    let [outputs, inputs] = shape;
    let usage = term_usage(t, AddAt::Rounded, shape);
    let parts: Vec<Buffer> = calls
        .iter()
        .map(|&rows| empty(&TensorDesc::new(F32, [rows, inputs])))
        .collect();
    let mut parts = parts;
    let gradient = run(|b, batch| {
        let mut grads = LowRank::grads(b, record)?;
        let mut at = 0;
        for (&rows, part) in calls.iter().zip(&mut parts) {
            let (x, dy) = (
                buffer(t, &x[at * inputs..][..rows * inputs]),
                buffer(F32, &dy[at * outputs..][..rows * outputs]),
            );
            let rows_of = TermRows {
                x: &x,
                base: None,
                dy: &dy,
                kept: None,
            };
            let asked = TermGrads {
                params: (asked != Asked::Dx).then_some(&mut grads),
                dx: (asked != Asked::Params).then(|| Contribution::written(part)),
                dbase: None,
            };
            LowRank::back(b, batch, usage, record, rows_of, asked)?;
            at += rows;
        }
        LowRank::finish(b, batch, grads)
    });
    let LowRankGradient { a, b } = gradient;
    let (da, db) = match asked {
        Asked::Dx => (Vec::new(), Vec::new()),
        _ => (read(F32, &a), read(F32, &b)),
    };
    let dx = match asked {
        Asked::Params => Vec::new(),
        _ => parts.iter().flat_map(|part| read(F32, part)).collect(),
    };
    [da, db, dx]
}

/// The low-rank term alone, `f32`, of `f32` rows `x` of a product `[outputs, inputs]`.
fn term(record: &LowRankRecord<Backend>, [outputs, inputs]: [usize; 2], x: &[f32]) -> Vec<f32> {
    let t = F32;
    let mut out = empty(&TensorDesc::new(F32, [x.len() / inputs, outputs]));
    run(|b, batch| {
        let factors = [&record.a, &record.b];
        b.low_rank(
            batch,
            t,
            &buffer(t, x),
            factors,
            (record.rank, record.scale),
            &mut out,
        )
    });
    read(F32, &out)
}

/// Against autograd: `torch` sums in another order. Measured, of the larger of a value and one: at most 4.1e-7. Bound: 1e-5.
#[test]
fn low_rank_gradients_are_autograds_of_pefts_forward() {
    for (name, t) in NAMED_TYPES {
        let get = |part: &str| fixture(&format!("linear.{name}.{part}"));
        let back = |part: &str| fixture(&format!("back.{name}.{part}"));
        let record = low_rank(&get("a"), &get("b"), 4, get("scale")[0]);
        let x = rounded(t, &get("x"));
        let [da, db, dx] =
            low_rank_back((t, [9, 16]), &record, [&x, &back("dy")], &[5], Asked::Both);
        near(&da, &back("da"), 1e-5, &format!("{name}: dA"));
        near(&db, &back("db"), 1e-5, &format!("{name}: dB"));
        near(&dx, &back("dx"), 1e-5, &format!("{name}: dx"));
    }
}

#[test]
fn low_rank_gradients_agree_with_numerical_ones_at_several_shapes() {
    for (rows, [outputs, inputs], rank) in [(1, [3, 2], 1), (3, [5, 7], 2), (4, [16, 33], 4)] {
        let (x, dy) = (
            values(F32, rows * inputs, 1),
            values(F32, rows * outputs, 2),
        );
        let (a, b) = (
            values(F32, rank * inputs, 3),
            values(F32, outputs * rank, 4),
        );
        let scale = 0.75;
        let shape = [outputs, inputs];
        let record = low_rank(&a, &b, rank, scale);
        let [da, db, dx] = low_rank_back((F32, shape), &record, [&x, &dy], &[rows], Asked::Both);
        let case = format!("{rows} rows of {shape:?}, rank {rank}");
        let by_x = |x: &[f32]| term(&record, shape, x);
        near(
            &dx,
            &numerical(&by_x, &x, &dy, STEP),
            NUMERICAL,
            &format!("{case}: dx"),
        );
        let by_a = |a: &[f32]| term(&low_rank(a, &b, rank, scale), shape, &x);
        near(
            &da,
            &numerical(&by_a, &a, &dy, STEP),
            NUMERICAL,
            &format!("{case}: dA"),
        );
        let by_b = |b: &[f32]| term(&low_rank(&a, b, rank, scale), shape, &x);
        near(
            &db,
            &numerical(&by_b, &b, &dy, STEP),
            NUMERICAL,
            &format!("{case}: dB"),
        );
    }
}

#[test]
fn b_at_zero_gives_a_gradient_of_b() {
    let (x, dy, a) = (
        values(F32, 3 * 5, 1),
        values(F32, 3 * 4, 2),
        values(F32, 2 * 5, 3),
    );
    let record = low_rank(&a, &[0.0; 4 * 2], 2, 0.5);
    let [da, db, _] = low_rank_back((F32, [4, 5]), &record, [&x, &dy], &[3], Asked::Both);
    assert!(da.iter().all(|&v| v == 0.0), "dA with B zero: {da:?}");
    assert!(db.iter().any(|&v| v != 0.0), "dB with B zero: {db:?}");
}

#[test]
fn a_fold_over_several_calls_gives_one_calls_bytes() {
    for (name, t) in NAMED_TYPES {
        let (x, dy) = (rounded(t, &values(F32, 7 * 6, 1)), values(F32, 7 * 5, 2));
        let record = low_rank(&values(F32, 3 * 6, 3), &values(F32, 5 * 3, 4), 3, 0.5);
        let one = low_rank_back((t, [5, 6]), &record, [&x, &dy], &[7], Asked::Both);
        for calls in [[2, 5], [6, 1]] {
            let several = low_rank_back((t, [5, 6]), &record, [&x, &dy], &calls, Asked::Both);
            for (got, want) in several.iter().zip(&one) {
                assert_eq!(bits(got), bits(want), "{name}: calls of {calls:?}");
            }
        }
    }
}

#[test]
fn each_gradient_asked_for_alone_gives_the_bytes_it_gives_with_the_others() {
    let (x, dy) = (values(F32, 4 * 6, 1), values(F32, 4 * 5, 2));
    let record = low_rank(&values(F32, 3 * 6, 3), &values(F32, 5 * 3, 4), 3, 0.5);
    let shape = (F32, [5, 6]);
    let [da, db, dx] = low_rank_back(shape, &record, [&x, &dy], &[4], Asked::Both);
    let [params_a, params_b, no_dx] = low_rank_back(shape, &record, [&x, &dy], &[4], Asked::Params);
    assert_eq!((bits(&params_a), bits(&params_b)), (bits(&da), bits(&db)));
    assert_eq!(no_dx, Vec::<f32>::new());
    let [.., dx_only] = low_rank_back(shape, &record, [&x, &dy], &[4], Asked::Dx);
    assert_eq!(bits(&dx_only), bits(&dx));
}

/// The input gradient of a product of `w` with `slot`'s term, from rows `x` (of type `t`) and `dy`: written, or added to `onto`.
fn product_back(
    t: DType,
    (w, inputs): (&Matrix, usize),
    slot: Option<(&LowRankRecord<Backend>, AddAt)>,
    [x, dy]: [&[f32]; 2],
    onto: Option<&[f32]>,
) -> Vec<f32> {
    let rows = x.len() / inputs;
    let mut dx = onto.map_or_else(
        || empty(&TensorDesc::new(F32, [rows, inputs])),
        |v| buffer(F32, v),
    );
    let (x, dy) = (buffer(t, x), buffer(F32, dy));
    run(|b, batch| {
        let mut grads = slot
            .map(|(record, _)| LowRank::grads(b, record))
            .transpose()?;
        let slot = slot.map(|(record, at)| ((record, grads.as_mut()), at));
        let rows = TermRows {
            x: &x,
            base: None,
            dy: &dy,
            kept: None,
        };
        let dx = Some(if onto.is_some() {
            Contribution::added(&mut dx)
        } else {
            Contribution::written(&mut dx)
        });
        let asked = ProductGrads { dx, fold: None };
        product_back_with::<Backend, Dense, LowRank>(b, batch, (t, STORED), w, slot, rows, asked)
    });
    read(F32, &dx)
}

#[test]
fn a_products_backward_without_a_term_is_linear_backs() {
    let (w, x, dy) = (
        values(F32, 5 * 6, 1),
        values(F32, 3 * 6, 2),
        values(F32, 3 * 5, 3),
    );
    let w = matrix(5, 6, &w);
    let mut got = empty(&TensorDesc::new(F32, [3, 6]));
    let (xb, dyb) = (buffer(F32, &x), buffer(F32, &dy));
    run(|b, batch| {
        let rows = TermRows {
            x: &xb,
            base: None,
            dy: &dyb,
            kept: None,
        };
        let dx = Some(Contribution::written(&mut got));
        let asked = ProductGrads { dx, fold: None };
        product_back_with::<Backend, Dense, NoTerm>(b, batch, (F32, STORED), &w, None, rows, asked)
    });
    let mut want = empty(&TensorDesc::new(F32, [3, 6]));
    run(|b, batch| {
        LinearBack::<Dense>::linear_back(
            b,
            batch,
            F32,
            STORED,
            &w,
            &buffer(F32, &dy),
            Contribution::written(&mut want),
        )
    });
    assert_eq!(bits(&read(F32, &got)), bits(&read(F32, &want)));
}

/// In `bf16`, after the base's rounding and inside it, against a host program that passes the rounding through: `dx = dy · W`, then
/// the term's share added, `(s · dy · B) · A`, each sum in order, in `f32`; and `dy` is one `bf16` can't hold.
#[test]
fn a_products_backward_passes_its_rounding_through_wherever_its_term_was_added() {
    let [outputs, inputs, rank, rows] = [5, 6, 3, 4];
    let bf16 = DType::BF16;
    let weights = rounded(bf16, &values(F32, outputs * inputs, 1));
    let xs = rounded(bf16, &values(F32, rows * inputs, 2));
    let dy = values(F32, rows * outputs, 3);
    assert!(
        dy.iter().any(|&v| round(bf16, v).to_bits() != v.to_bits()),
        "a dy that bf16 holds"
    );
    let factors = [
        values(F32, rank * inputs, 4),
        values(F32, outputs * rank, 5),
    ];
    // Not a power of two, so that scaling before the sums differs from scaling after them.
    let scale = 0.3;
    let record = low_rank(&factors[0], &factors[1], rank, scale);
    let mut want = Vec::with_capacity(rows * inputs);
    for dy in dy.chunks_exact(outputs) {
        let scaled: Vec<f32> = dy.iter().map(|d| d * scale).collect();
        let dh: Vec<f32> = (0..rank)
            .map(|k| {
                scaled
                    .iter()
                    .zip(factors[1].chunks_exact(rank))
                    .map(|(g, b)| g * b[k])
                    .sum()
            })
            .collect();
        want.extend((0..inputs).map(|i| {
            let base: f32 = dy
                .iter()
                .zip(weights.chunks_exact(inputs))
                .map(|(d, w)| d * w[i])
                .sum();
            let share: f32 = dh
                .iter()
                .zip(factors[0].chunks_exact(inputs))
                .map(|(dh, a)| dh * a[i])
                .sum();
            base + share
        }));
    }
    let matrix = matrix(outputs, inputs, &weights);
    for at in [AddAt::Rounded, AddAt::Inside] {
        let slot = Some((&record, at));
        let got = product_back(bf16, (&matrix, inputs), slot, [&xs, &dy], None);
        assert_eq!(bits(&got), bits(&want), "added {at:?}");
    }
}

/// Its base's share and its term's cancel: added one after the other to a gradient of one, they would leave zero.
#[test]
fn a_products_input_gradient_is_added_whole() {
    let w = matrix(1, 1, &[1e20]);
    let record = low_rank(&[1.0], &[-1.0], 1, 1e20);
    let got = product_back(
        F32,
        (&w, 1),
        Some((&record, AddAt::Rounded)),
        [&[1.0], &[-1.0]],
        Some(&[1.0]),
    );
    assert_eq!(got, [1.0]);
}

#[test]
fn a_term_is_given_a_base_output_only_if_it_reads_it() {
    let record = low_rank(&[1.0; 2], &[1.0; 2], 1, 1.0);
    let ones = buffer(F32, &[1.0; 2]);
    let usage = term_usage(F32, AddAt::Rounded, [2, 2]);
    let back = |base: Option<&Buffer>, dbase: bool| {
        let rows = TermRows {
            x: &ones,
            base,
            dy: &ones,
            kept: None,
        };
        run(|b, batch| {
            let mut grads = LowRank::grads(b, &record)?;
            let mut out = empty(&TensorDesc::new(F32, [2]));
            let asked = TermGrads {
                params: Some(&mut grads),
                dx: None,
                dbase: dbase.then_some(&mut out),
            };
            Ok(LowRank::back(b, batch, usage, &record, rows, asked))
        })
    };
    assert_matches!(back(Some(&ones), false), Err(Error::InvalidConfig(_)));
    assert_matches!(back(None, true), Err(Error::InvalidConfig(_)));
    assert_matches!(back(None, false), Ok(()));
}

/// Gradients in progress for a record of other sizes but as many bytes a call: refused after the base's `dx` is encoded, so the batch
/// is left as it was, work before it included.
#[test]
fn a_refused_backward_leaves_its_batch_as_it_was() {
    let w = matrix(1, 1, &[2.0]);
    let (record, other) = (
        low_rank(&[1.0], &[1.0], 1, 1.0),
        low_rank(&[1.0; 4], &[1.0; 4], 2, 1.0),
    );
    let (xb, dyb) = (buffer(F32, &[1.0, 2.0]), buffer(F32, &[1.0, 1.0]));
    let (sentinel, earlier) = ([7.0, 7.0], [1.0, 2.0]);
    let (mut dx, mut before) = (buffer(F32, &sentinel), buffer(F32, &earlier));
    run(|b, batch| {
        b.add_term(batch, F32, &buffer(F32, &[0.5, 0.5]), &mut before)?;
        let mut grads = LowRank::grads(b, &other)?;
        let rows = TermRows {
            x: &xb,
            base: None,
            dy: &dyb,
            kept: None,
        };
        let slot = Some(((&record, Some(&mut grads)), AddAt::Rounded));
        let written = Some(Contribution::written(&mut dx));
        let refused = product_back_with::<Backend, Dense, LowRank>(
            b,
            batch,
            (F32, STORED),
            &w,
            slot,
            rows,
            ProductGrads::input(written),
        );
        assert_matches!(refused, Err(Error::Shape(_)));
        Ok(())
    });
    assert_eq!(read(F32, &before), [1.5, 2.5]);
    assert_eq!(bits(&read(F32, &dx)), bits(&sentinel));
}

#[test]
fn a_matrix_gradient_of_other_sizes_is_refused_with_nothing_encoded() {
    // A [2, 2] matrix's product of one row, and a fold of a [1, 1] matrix, whose bytes a row of four values would fit.
    let w = matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let record = low_rank(&[1.0, 1.0], &[1.0, 1.0], 1, 1.0);
    let (xb, dyb) = (buffer(F32, &[1.0, 2.0]), buffer(F32, &[1.0, 1.0]));
    let sentinel = [7.0, 7.0];
    let mut dx = buffer(F32, &sentinel);
    let sum = run(|b, batch| {
        let mut fold = LinearGrad::<Running>::fold(b, 1, 1)?;
        let mut grads = LowRank::grads(b, &record)?;
        let rows = TermRows {
            x: &xb,
            base: None,
            dy: &dyb,
            kept: None,
        };
        let slot = Some(((&record, Some(&mut grads)), AddAt::Rounded));
        let asked = ProductGrads {
            dx: Some(Contribution::written(&mut dx)),
            fold: Some(&mut fold),
        };
        let back = product_back_with::<Backend, Dense, LowRank>;
        let refused = back(b, batch, (F32, STORED), &w, slot, rows, asked);
        assert_matches!(refused, Err(Error::Shape(_)));
        LinearGrad::<Running>::finish(b, batch, fold)
    });
    assert_eq!(read(F32, &sum), [0.0]);
    assert_eq!(bits(&read(F32, &dx)), bits(&sentinel));
}
