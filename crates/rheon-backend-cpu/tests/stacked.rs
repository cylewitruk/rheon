//! Stacked `A`s: a low-rank product in two halves, a group's `A`s in one, and what a term keeps for its backward, each against
//! the products one by one, bitwise.

mod common;

use common::{
    NAMED_TYPES, bits, buffer, empty, f32s, low_rank, matrix, read, rounded, run, values,
};
use std::{assert_matches, cell::RefCell};

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix, low_rank_counts};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, QuantFormat, Queue as _, Result, TensorDesc,
};
use rheon_layers::{
    base::{
        AddAt, Contribution, Keep, Linear, LowRank, LowRankProduct as _, LowRankRecord,
        LowRankStacked as _, Stacked, Term, TermBack, TermSlot, TermUse,
    },
    ffn::{
        FeedForward, FeedForwardBack, SwigluArithmetic, SwigluParams, SwigluTerms, SwigluWeights,
    },
};

/// `A`s, their ranks unequal, of `inputs` values a row, and their `B`s of `outputs`.
fn factors(inputs: usize, outputs: usize) -> Vec<LowRankRecord<Backend>> {
    [1, 3, 2]
        .into_iter()
        .enumerate()
        .map(|(n, rank)| {
            let seed = u16::try_from(n).unwrap() * 2;
            let a = values(DType::F32, rank * inputs, 30 + seed);
            let b = values(DType::F32, outputs * rank, 31 + seed);
            low_rank(&a, &b, rank, 0.75)
        })
        .collect()
}

#[test]
fn a_low_rank_product_in_two_halves_is_the_whole_one_however_many_as_it_stacks() {
    for (_, t) in NAMED_TYPES {
        for (inputs, outputs, rows) in [(1, 1, 1), (5, 7, 3), (16, 9, 4)] {
            let records = factors(inputs, outputs);
            let x = buffer(t, &values(t, rows * inputs, 40));
            for stacked in 1..=records.len() {
                let group = &records[..stacked];
                let mut hs: Vec<Buffer> = group.iter().map(|r| f32s(rows * r.rank)).collect();
                let (mut whole, mut halves): (Vec<Buffer>, Vec<Buffer>) = group
                    .iter()
                    .map(|_| (f32s(rows * outputs), f32s(rows * outputs)))
                    .unzip();
                run(|b, batch| {
                    let all: Vec<(&Buffer, usize)> = group.iter().map(|r| (&r.a, r.rank)).collect();
                    let mut outs: Vec<&mut Buffer> = hs.iter_mut().collect();
                    b.low_rank_down(batch, t, &x, &all, &mut outs)?;
                    for ((record, h), (whole, half)) in
                        group.iter().zip(&hs).zip(whole.iter_mut().zip(&mut halves))
                    {
                        let factors = [&record.a, &record.b];
                        b.low_rank(batch, t, &x, factors, (record.rank, record.scale), whole)?;
                        b.low_rank_up(batch, h, &record.b, (record.rank, record.scale), half)?;
                    }
                    Ok(())
                });
                for (whole, half) in whole.iter().zip(&halves) {
                    assert_eq!(
                        half.to_bytes(),
                        whole.to_bytes(),
                        "{t:?} {inputs}x{outputs}, {stacked} stacked"
                    );
                }
            }
        }
    }
}

/// A SwiGLU of type `t`, `hidden` values a row and `inner` between, and its parameters.
fn swiglu(t: DType, [hidden, inner]: [usize; 2]) -> (SwigluParams, SwigluWeights<Matrix>) {
    let params = SwigluParams {
        dtype: t,
        hidden,
        intermediate: inner,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let weight = |rows, cols, seed| {
        matrix(
            rows,
            cols,
            &rounded(t, &values(DType::F32, rows * cols, seed)),
        )
    };
    let weights = SwigluWeights {
        gate: weight(inner, hidden, 12),
        up: weight(inner, hidden, 13),
        down: weight(hidden, inner, 14),
    };
    (params, weights)
}

/// Terms of ranks 2, 3 and 1 for a SwiGLU of `hidden` and `inner`, `B` zero if `identity`.
fn records([hidden, inner]: [usize; 2], identity: bool) -> [LowRankRecord<Backend>; 3] {
    let record = |cols: usize, rows: usize, rank: usize, seed| {
        let b = if identity {
            vec![0.0; rows * rank]
        } else {
            values(DType::F32, rows * rank, seed + 1)
        };
        low_rank(&values(DType::F32, rank * cols, seed), &b, rank, 0.75)
    };
    [
        record(hidden, inner, 2, 16),
        record(hidden, inner, 3, 18),
        record(inner, hidden, 1, 20),
    ]
}

/// The feed's forward with terms `T`, and what it kept where `keep` wants it.
fn forward<T: Term<Backend, Record = LowRankRecord<Backend>>>(
    (params, weights): &(SwigluParams, SwigluWeights<Matrix>),
    terms: &SwigluTerms<'_, LowRankRecord<Backend>>,
    x: &[f32],
    mut keep: Option<Keep<Backend>>,
) -> (Vec<u8>, Option<Keep<Backend>>) {
    let t = params.dtype;
    let mut out = empty(&TensorDesc::new(
        t,
        [x.len() / params.hidden, params.hidden],
    ));
    run(|b: &Backend, batch| {
        let arithmetic = SwigluWeights::default();
        let x = buffer(t, x);
        match keep.as_mut() {
            Some(keep) => FeedForward::<Dense>::feed_forward_kept::<T>(
                b,
                batch,
                params,
                weights,
                &arithmetic,
                terms,
                &x,
                (&mut out, keep),
            ),
            None => FeedForward::<Dense>::feed_forward_with::<T>(
                b,
                batch,
                params,
                weights,
                &arithmetic,
                terms,
                &x,
                &mut out,
            ),
        }
    });
    (out.to_bytes(), keep)
}

#[test]
fn a_feed_with_stacked_terms_is_the_one_with_its_terms_one_by_one() {
    for (_, t) in NAMED_TYPES {
        let sizes = [6, 10];
        let layer = swiglu(t, sizes);
        let x = values(t, 3 * sizes[0], 15);
        for identity in [false, true] {
            let records = records(sizes, identity);
            for [gate, up] in [
                [AddAt::Rounded, AddAt::Rounded],
                [AddAt::Inside, AddAt::Rounded],
                [AddAt::Rounded, AddAt::Inside],
            ] {
                let terms = SwigluWeights {
                    gate: Some((&records[0], gate)),
                    up: Some((&records[1], up)),
                    down: Some((&records[2], AddAt::Rounded)),
                };
                let before = low_rank_counts();
                let (stacked, _) = forward::<Stacked<LowRank>>(&layer, &terms, &x, None);
                let after = low_rank_counts();
                let (one_by_one, _) = forward::<LowRank>(&layer, &terms, &x, None);
                assert_eq!(stacked, one_by_one, "{t:?} {gate:?} {up:?}");
                // Only the terms added after their rounding go together.
                let together = [gate, up]
                    .iter()
                    .filter(|&&at| at == AddAt::Rounded)
                    .count();
                assert_eq!(
                    after.down[1] - before.down[1],
                    together,
                    "{t:?} {gate:?} {up:?}"
                );
            }
            if identity {
                let none = SwigluWeights::default();
                let (plain, _) = forward::<LowRank>(&layer, &none, &x, None);
                let rounded = SwigluWeights {
                    gate: Some((&records[0], AddAt::Rounded)),
                    up: Some((&records[1], AddAt::Rounded)),
                    down: Some((&records[2], AddAt::Rounded)),
                };
                let (stacked, _) = forward::<Stacked<LowRank>>(&layer, &rounded, &x, None);
                assert_eq!(stacked, plain, "{t:?} at the identity");
            }
        }
    }
}

/// A layer's terms' gradients in progress.
type Grads = SwigluWeights<TermSlot<<LowRank as TermBack<Backend>>::Grads>>;

#[test]
fn a_feeds_backward_from_kept_hs_is_the_one_making_them_again() {
    for (_, t) in NAMED_TYPES {
        let sizes = [6, 10];
        let (rows, hidden) = (3, sizes[0]);
        let layer = swiglu(t, sizes);
        let records = records(sizes, false);
        let x = values(t, rows * hidden, 15);
        let terms = SwigluWeights {
            gate: Some((&records[0], AddAt::Rounded)),
            up: Some((&records[1], AddAt::Rounded)),
            down: Some((&records[2], AddAt::Rounded)),
        };
        let wanted = Keep::wanting(["gate".to_owned(), "up".to_owned()]);
        let (out, keep) = forward::<Stacked<LowRank>>(&layer, &terms, &x, Some(wanted));
        let keep = keep.unwrap();
        assert!(
            keep.get("gate").is_some() && keep.get("up").is_some() && keep.get("down").is_none()
        );
        assert_eq!(out, forward::<LowRank>(&layer, &terms, &x, None).0);
        let dy = values(DType::F32, rows * hidden, 5);
        // Onto a destination that isn't zero, which the shares cancel in part.
        let start: Vec<f32> = values(DType::F32, rows * hidden, 6)
            .iter()
            .map(|v| -v)
            .collect();
        let backward = |kept: Option<&Keep<Backend>>| {
            let mut grads: Grads = SwigluWeights {
                gate: Some((
                    LowRank::grads(&Backend::new(), &records[0]).unwrap(),
                    AddAt::Rounded,
                )),
                up: Some((
                    LowRank::grads(&Backend::new(), &records[1]).unwrap(),
                    AddAt::Rounded,
                )),
                down: Some((
                    LowRank::grads(&Backend::new(), &records[2]).unwrap(),
                    AddAt::Rounded,
                )),
            };
            let mut dx = Buffer::from_f32s(&start);
            let before = low_rank_counts();
            run(|b, batch| {
                let (params, weights) = (&layer.0, &layer.1);
                let arithmetic = SwigluWeights::default();
                let (x, dy) = (buffer(t, &x), Buffer::from_f32s(&dy));
                FeedForwardBack::<Dense>::feed_forward_back_with::<Stacked<LowRank>>(
                    b,
                    batch,
                    params,
                    weights,
                    &arithmetic,
                    (&terms, &mut grads, kept),
                    [&x, &dy],
                    Some(Contribution::added(&mut dx)),
                )
            });
            let after = low_rank_counts();
            let gradients: Vec<Vec<u32>> = [grads.gate, grads.up, grads.down]
                .into_iter()
                .flat_map(|slot| {
                    let (grads, _) = slot.unwrap();
                    let gradient = run(|b, batch| LowRank::finish(b, batch, grads));
                    [bits(&gradient.a.to_f32s()), bits(&gradient.b.to_f32s())]
                })
                .collect();
            let made = [
                after.whole - before.whole,
                after.back_made - before.back_made,
            ];
            (gradients, bits(&read(DType::F32, &dx)), made)
        };
        let (kept_grads, kept_dx, kept_made) = backward(Some(&keep));
        let (again_grads, again_dx, again_made) = backward(None);
        assert_eq!(kept_grads, again_grads, "{t:?}");
        assert_eq!(kept_dx, again_dx, "{t:?}");
        // Kept, no `x · Aᵀ` of the gate or the up is made again, in their remakes or their backwards; the down's backward, whose
        // product isn't remade, makes its own.
        assert_eq!(kept_made, [0, 1], "{t:?}");
        assert_eq!(again_made, [2, 3], "{t:?}");
    }
}

thread_local! {
    /// Where each product of [`Noted`] was added, in the order its products ran.
    static NOTED: RefCell<Vec<AddAt>> = const { RefCell::new(Vec::new()) };
}

/// [`LowRank`] whose product notes where its term is added, and which runs no group.
struct Noted;

impl Term<Backend> for Noted {
    type Record = LowRankRecord<Backend>;

    fn fits(record: &Self::Record, shape: [usize; 2]) -> Result<()> {
        <LowRank as Term<Backend>>::fits(record, shape)
    }

    fn scratch(record: &Self::Record, usage: TermUse, rows: usize) -> Result<usize> {
        <LowRank as Term<Backend>>::scratch(record, usage, rows)
    }

    fn add(
        backend: &Backend,
        batch: &mut Batch,
        usage: TermUse,
        record: &Self::Record,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        <LowRank as Term<Backend>>::add(backend, batch, usage, record, x, out)
    }

    fn product<Q: QuantFormat>(
        backend: &Backend,
        batch: &mut Batch,
        usage: TermUse,
        matrix: &<Backend as Linear<Q>>::Matrix,
        record: &Self::Record,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()>
    where
        Backend: Linear<Q>,
    {
        NOTED.with_borrow_mut(|noted| noted.push(usage.at));
        <LowRank as Term<Backend>>::product::<Q>(backend, batch, usage, matrix, record, x, out)
    }
}

#[test]
fn a_group_its_term_kind_declines_runs_each_product_through_its_own_call_in_order() {
    let t = DType::F32;
    let sizes = [6, 10];
    let layer = swiglu(t, sizes);
    let records = records(sizes, false);
    let x = values(t, 3 * sizes[0], 15);
    // The gate added after its rounding, the up inside it: the gate's call comes first.
    let terms = SwigluWeights {
        gate: Some((&records[0], AddAt::Rounded)),
        up: Some((&records[1], AddAt::Inside)),
        down: Some((&records[2], AddAt::Rounded)),
    };
    NOTED.with_borrow_mut(Vec::clear);
    let (noted, _) = forward::<Noted>(&layer, &terms, &x, None);
    assert_eq!(
        NOTED.take(),
        [AddAt::Rounded, AddAt::Inside, AddAt::Rounded]
    );
    assert_eq!(noted, forward::<LowRank>(&layer, &terms, &x, None).0);
}

#[test]
fn a_feed_whose_keep_is_refused_changes_neither_its_keep_nor_its_batch() {
    let t = DType::F32;
    let sizes = [6, 10];
    let layer = swiglu(t, sizes);
    let records = records(sizes, false);
    let x = buffer(t, &values(t, 3 * sizes[0], 15));
    let terms = SwigluWeights {
        gate: Some((&records[0], AddAt::Rounded)),
        up: Some((&records[1], AddAt::Rounded)),
        down: Some((&records[2], AddAt::Rounded)),
    };
    // The gate's name is kept already: the layer's keeping is refused once all of it is encoded.
    let mut keep = Keep::wanting(["gate".to_owned(), "up".to_owned()]);
    keep.put("gate", Buffer::from_f32s(&[7.0])).unwrap();
    let sentinel = vec![3.5; 3 * sizes[0]];
    let mut out = Buffer::from_f32s(&sentinel);
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let got = FeedForward::<Dense>::feed_forward_kept::<Stacked<LowRank>>(
        &backend,
        &mut batch,
        &layer.0,
        &layer.1,
        &SwigluWeights::default(),
        &terms,
        &x,
        (&mut out, &mut keep),
    );
    assert_matches!(got, Err(Error::InvalidConfig(_)));
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(bits(&out.to_f32s()), bits(&sentinel));
    assert_eq!(keep.get("gate").unwrap().to_f32s(), [7.0]);
    assert!(keep.get("up").is_none());
}
