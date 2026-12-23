//! Terms on products: LoRA against PEFT's forward, its identity, where it is added, and what a refused term leaves.

mod common;

use rheon_testing::cause;
use std::{
    assert_matches,
    collections::BTreeMap,
    num::{IntErrorKind, ParseIntError},
};

use common::{
    NAMED_TYPES, bits, buffer, empty, low_rank, matrix, read, round, rounded, run, term_usage,
    values,
};
use rheon_backend_cpu::{Backend, Batch, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, Queue as _, Result, TensorDesc, TensorView,
};
use rheon_layers::{
    base::{AddAt, AddTerm as _, LowRank, NoTerm, Product, Term, TermFile as _, TermFileError},
    ffn::{
        FeedForward, SwigluActivation as _, SwigluArithmetic, SwigluParams, SwigluTerms,
        SwigluWeights,
    },
};

/// Invalid factor metadata keeps the key and the parser's original cause.
#[test]
fn malformed_factor_numbers_preserve_their_source() {
    let backend = Backend::new();
    let view = || TensorView::new(TensorDesc::new(DType::F32, [1, 1]), &[0; 4]).unwrap();
    let fields = BTreeMap::from([("a", view()), ("b", view())]);

    for key in ["rank", "scale"] {
        let mut metadata = BTreeMap::from([("rank", "1"), ("scale", "3f800000")]);
        metadata.insert(key, "?");
        let error = LowRank::read(&backend, &fields, &metadata)
            .map(drop)
            .unwrap_err();

        assert_matches!(
            cause::<TermFileError>(&error),
            TermFileError::Number { key: field, .. } if *field == key
        );
        assert_eq!(
            cause::<ParseIntError>(&error).kind(),
            &IntErrorKind::InvalidDigit
        );
    }
}

fn fixture(name: &str) -> Vec<f32> {
    common::fixture("reference_terms", name)
}

/// Encodes with `encode`, commits, and waits; fails as either does.
fn try_run(encode: impl FnOnce(&Backend, &mut Batch) -> Result<()>) -> Result<()> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    encode(&backend, &mut batch)?;
    queue.commit(batch).wait_host()
}

/// A product of `matrix`, with a bias if given, on rows `x` of type `t`, with term `T` added `at` if given.
fn product<T: Term<Backend>>(
    t: DType,
    (matrix, bias): (&Matrix, Option<&[f32]>),
    term: Option<(&T::Record, AddAt)>,
    x: &[f32],
) -> Result<Vec<f32>> {
    let shape = [matrix.rows(), matrix.cols()];
    product_as::<T>((t, shape), (matrix, bias), term, x)
}

/// As [`product`], the term told the product is `shape`, `[outputs, inputs]`, whatever the matrix is.
fn product_as<T: Term<Backend>>(
    (t, shape): (DType, [usize; 2]),
    (matrix, bias): (&Matrix, Option<&[f32]>),
    term: Option<(&T::Record, AddAt)>,
    x: &[f32],
) -> Result<Vec<f32>> {
    let product = Product::<Matrix, Backend> {
        matrix: matrix.clone(),
        bias: bias.map(|bias| buffer(DType::F32, bias)),
    };
    let rows = x.len() / matrix.cols();
    let mut out = empty(&TensorDesc::new(t, [rows, matrix.rows()]));
    let at = term.map_or(AddAt::Rounded, |(_, at)| at);
    let record = term.map(|(record, _)| record);
    try_run(|b, batch| {
        let usage = term_usage(t, at, shape);
        product.encode_with::<Dense, T>(b, batch, usage, record, &buffer(t, x), &mut out)
    })?;
    Ok(read(t, &out))
}

/// Against PEFT's forward: its base product sums in another order. Measured, of the larger of a value and one: in `f32` at most
/// 2.4e-7; in `bf16`, with the same weights, none. Bounds: 1e-6, and one rounding of `bf16` (2^-8), where a sum in another order
/// lands on the other side of one.
fn near(t: DType, got: &[f32], want: &[f32], case: &str) {
    let bound = if t == DType::BF16 { 1.0 / 256.0 } else { 1e-6 };
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= bound * w.abs().max(1.0),
            "{case}: value {n} is {g} instead of {w}"
        );
    }
}

#[test]
fn a_low_rank_term_is_peft_lora() {
    for (name, t) in NAMED_TYPES {
        let get = |part: &str| fixture(&format!("linear.{name}.{part}"));
        let (w, a, b, scale) = (rounded(t, &get("w")), get("a"), get("b"), get("scale")[0]);
        let record = low_rank(&a, &b, 4, scale);
        let term = Some((&record, AddAt::Rounded));
        let x = rounded(t, &get("x"));
        let got = product::<LowRank>(t, (&matrix(9, 16, &w), None), term, &x).unwrap();
        near(t, &got, &get("out"), name);
    }
}

/// The parts of a product and a term, on the host: the product's unrounded sums, and the term in `f32`.
struct Parts {
    sums: Vec<f32>,
    terms: Vec<f32>,
}

fn parts(
    x: &[f32],
    w: &[f32],
    [down, up]: [&[f32]; 2],
    [inputs, rank]: [usize; 2],
    scale: f32,
) -> Parts {
    let dot = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(p, q)| p * q).sum::<f32>();
    let sums = x
        .chunks(inputs)
        .flat_map(|x| w.chunks(inputs).map(move |w| dot(w, x)));
    let terms = x.chunks(inputs).flat_map(|x| {
        let low: Vec<f32> = down.chunks(inputs).map(|row| dot(row, x)).collect();
        up.chunks(rank)
            .map(move |row| dot(row, &low) * scale)
            .collect::<Vec<_>>()
    });
    Parts {
        sums: sums.collect(),
        terms: terms.collect(),
    }
}

#[test]
fn a_term_is_added_after_the_rounding_or_inside_it_where_its_product_says() {
    let bf16 = DType::BF16;
    let (rows, inputs, outputs, rank, scale) = (4, 8, 5, 2, 0.5);
    let x = values(bf16, rows * inputs, 1);
    let w = values(bf16, outputs * inputs, 2);
    let (down, up) = (
        values(DType::F32, rank * inputs, 3),
        values(DType::F32, outputs * rank, 4),
    );
    let record = low_rank(&down, &up, rank, scale);
    let base_matrix = matrix(outputs, inputs, &w);
    let Parts { sums, terms } = parts(&x, &w, [&down, &up], [inputs, rank], scale);
    let both = || sums.iter().zip(&terms);
    let after: Vec<f32> = both()
        .map(|(s, term)| round(bf16, round(bf16, *s) + term))
        .collect();
    let inside: Vec<f32> = both().map(|(s, term)| round(bf16, s + term)).collect();
    assert_ne!(bits(&inside), bits(&after));
    for (at, want) in [(AddAt::Rounded, &after), (AddAt::Inside, &inside)] {
        let term = Some((&record, at));
        let got = product::<LowRank>(bf16, (&base_matrix, None), term, &x).unwrap();
        assert_eq!(bits(&got), bits(want), "{at:?}");
    }
}

#[test]
fn a_biased_product_adds_its_bias_then_its_term() {
    let t = DType::F32;
    // A sum of 1, a term of 0.75 and a bias of 2^24, where `f32`'s values are 2 apart: `(1 + 2^24) + 0.75` rounds to 2^24, and
    // `(1 + 0.75) + 2^24` to 2^24 + 2.
    let bias = [16_777_216.0];
    let (m, record) = (matrix(1, 1, &[1.0]), low_rank(&[1.0], &[0.75], 1, 1.0));
    let term = Some((&record, AddAt::Rounded));
    let got = product::<LowRank>(t, (&m, Some(&bias)), term, &[1.0]).unwrap();
    let (want, swapped) = (
        (1.0_f32 + 16_777_216.0) + 0.75,
        (1.0_f32 + 0.75) + 16_777_216.0,
    );
    assert_ne!(want.to_bits(), swapped.to_bits());
    assert_eq!(bits(&got), bits(&[want]));
    // Inside a biased product's rounding isn't taken yet.
    let term = Some((&record, AddAt::Inside));
    let inside = product::<LowRank>(t, (&m, Some(&bias)), term, &[1.0]);
    assert_matches!(inside, Err(Error::Capability(_)));
}

#[test]
fn a_term_at_its_identity_leaves_every_bit() {
    for (_, t) in NAMED_TYPES {
        // A row of zeros: its outputs are +0 where the matrix's row is positive, -0 where it is negative.
        let (inputs, outputs, rank) = (3, 4, 2);
        let mut x = values(t, 2 * inputs, 5);
        x[..inputs].fill(0.0);
        let w = [
            0.5, 0.25, 1.0, -0.5, -0.25, -1.0, 0.75, -1.5, 0.5, -0.5, -0.5, -0.5,
        ];
        let m = matrix(outputs, inputs, &w);
        let base = product::<NoTerm>(t, (&m, None), None, &x).unwrap();
        assert!(
            base[..outputs]
                .iter()
                .any(|v| v.to_bits() == 0.0_f32.to_bits())
        );
        assert!(
            base[..outputs]
                .iter()
                .any(|v| v.to_bits() == (-0.0_f32).to_bits())
        );
        // `B` zero, as LoRA starts, added after the rounding or inside it.
        let record = low_rank(&values(DType::F32, rank * inputs, 6), &[0.0; 8], rank, 2.0);
        for at in [AddAt::Rounded, AddAt::Inside] {
            let got = product::<LowRank>(t, (&m, None), Some((&record, at)), &x).unwrap();
            assert_eq!(bits(&got), bits(&base), "{t:?}, {at:?}");
        }
    }
    // A zero added to anything but NaN leaves its bits.
    let before = [
        0.0,
        -0.0,
        1.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
    ];
    let mut out = buffer(DType::F32, &before);
    run(|b, batch| b.add_term(batch, DType::F32, &buffer(DType::F32, &[0.0; 6]), &mut out));
    assert_eq!(bits(&read(DType::F32, &out)), bits(&before));
}

#[test]
fn a_term_for_another_product_is_refused_whatever_its_bytes() {
    // Two rows of four inputs and six outputs; factors `[1, 2]` and `[3, 1]` would read four rows of two and write `[4, 3]`: as
    // many values.
    let t = DType::F32;
    let m = matrix(6, 4, &values(t, 24, 12));
    let record = low_rank(&[0.5, -0.5], &[1.0, 2.0, 3.0], 1, 1.0);
    let term = Some((&record, AddAt::Rounded));
    let got = product::<LowRank>(t, (&m, None), term, &values(t, 8, 13));
    assert_matches!(got, Err(Error::Mismatch(_)));
    // Told the product is `[3, 2]`, which those factors fit: the matrix says otherwise.
    let told = product_as::<LowRank>((t, [3, 2]), (&m, None), term, &values(t, 8, 13));
    assert_matches!(told, Err(Error::Mismatch(_)));
}

#[test]
fn a_refused_term_leaves_its_batch_as_it_was() {
    let t = DType::F32;
    let biased = Product::<Matrix, Backend> {
        matrix: matrix(3, 4, &values(t, 12, 14)),
        bias: Some(buffer(DType::F32, &[0.5, 0.25, 0.125])),
    };
    // Factors for another product: the base is encoded before they are found wrong.
    let record = low_rank(&values(t, 6, 15), &values(t, 6, 16), 2, 1.0);
    let (sentinel, earlier) = ([7.0; 6], [1.0, 2.0]);
    let (mut out, mut before) = (buffer(t, &sentinel), buffer(t, &earlier));
    try_run(|b, batch| {
        // Work before it stays.
        b.add_term(batch, t, &buffer(t, &[0.5, 0.5]), &mut before)?;
        let (usage, x) = (
            term_usage(t, AddAt::Rounded, [3, 4]),
            buffer(t, &values(t, 8, 17)),
        );
        let refused =
            biased.encode_with::<Dense, LowRank>(b, batch, usage, Some(&record), &x, &mut out);
        assert_matches!(refused, Err(Error::Mismatch(_)));
        Ok(())
    })
    .unwrap();
    assert_eq!(read(t, &before), [1.5, 2.5]);
    assert_eq!(bits(&read(t, &out)), bits(&sentinel));
}

/// A SwiGLU of `weights` (gate, up, down), rounded to `t`, and its parameters.
fn swiglu(
    t: DType,
    [gate, up, down]: [&[f32]; 3],
    [hidden, inner]: [usize; 2],
) -> (SwigluParams, SwigluWeights<Matrix>) {
    let params = SwigluParams {
        dtype: t,
        hidden,
        intermediate: inner,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let weights = SwigluWeights {
        gate: matrix(inner, hidden, &rounded(t, gate)),
        up: matrix(inner, hidden, &rounded(t, up)),
        down: matrix(hidden, inner, &rounded(t, down)),
    };
    (params, weights)
}

fn feed_forward_with<T: Term<Backend>>(
    (params, weights): &(SwigluParams, SwigluWeights<Matrix>),
    terms: &SwigluTerms<'_, T::Record>,
    x: &[f32],
) -> Vec<f32> {
    let t = params.dtype;
    let mut out = empty(&TensorDesc::new(
        t,
        [x.len() / params.hidden, params.hidden],
    ));
    run(|b: &Backend, batch: &mut Batch| {
        let arithmetic = SwigluWeights::default();
        FeedForward::<Dense>::feed_forward_with::<T>(
            b,
            batch,
            params,
            weights,
            &arithmetic,
            terms,
            &buffer(t, x),
            &mut out,
        )
    });
    read(t, &out)
}

#[test]
fn a_feed_forward_layers_terms_are_peft_loras() {
    for (name, t) in NAMED_TYPES {
        let get = |part: &str| fixture(&format!("feed_forward.{name}.{part}"));
        let scale = get("scale")[0];
        let [gate, up, down] = ["gate", "up", "down"].map(|p| get(&format!("{p}.w")));
        let layer = swiglu(t, [&gate, &up, &down], [8, 12]);
        let records = ["gate", "up", "down"]
            .map(|p| low_rank(&get(&format!("{p}.a")), &get(&format!("{p}.b")), 3, scale));
        let terms = SwigluWeights {
            gate: Some((&records[0], AddAt::Rounded)),
            up: Some((&records[1], AddAt::Rounded)),
            down: Some((&records[2], AddAt::Rounded)),
        };
        let x = rounded(t, &get("x"));
        let got = feed_forward_with::<LowRank>(&layer, &terms, &x);
        near(t, &got, &get("out"), name);
    }
}

#[test]
fn a_feed_forward_layer_without_terms_or_at_their_identity_is_the_plain_ones() {
    for (_, t) in NAMED_TYPES {
        let (hidden, inner, rank) = (6, 10, 2);
        let weights = [
            values(DType::F32, inner * hidden, 12),
            values(DType::F32, inner * hidden, 13),
            values(DType::F32, hidden * inner, 14),
        ];
        let layer = swiglu(t, [&weights[0], &weights[1], &weights[2]], [hidden, inner]);
        let x = values(t, 3 * hidden, 15);
        let mut plain = empty(&TensorDesc::new(t, [3, hidden]));
        run(|b, batch| {
            let arithmetic = SwigluWeights::default();
            let (params, weights) = (&layer.0, &layer.1);
            let x = buffer(t, &x);
            FeedForward::<Dense>::feed_forward(
                b,
                batch,
                params,
                weights,
                &arithmetic,
                &x,
                &mut plain,
            )
        });
        let plain = read(t, &plain);
        let none: SwigluTerms<'_, <NoTerm as Term<Backend>>::Record> = SwigluWeights::default();
        let got = feed_forward_with::<NoTerm>(&layer, &none, &x);
        assert_eq!(bits(&got), bits(&plain), "{t:?}");
        let zero = |cols: usize, rows: usize| {
            low_rank(
                &values(DType::F32, rank * cols, 16),
                &vec![0.0; rows * rank],
                rank,
                1.0,
            )
        };
        let records = [
            zero(hidden, inner),
            zero(hidden, inner),
            zero(inner, hidden),
        ];
        let identity = SwigluWeights {
            gate: Some((&records[0], AddAt::Rounded)),
            up: Some((&records[1], AddAt::Rounded)),
            down: Some((&records[2], AddAt::Rounded)),
        };
        let got = feed_forward_with::<LowRank>(&layer, &identity, &x);
        assert_eq!(bits(&got), bits(&plain), "{t:?}");
    }
}

#[test]
fn a_feed_forward_layer_adds_each_term_where_it_says() {
    let t = DType::BF16;
    let (hidden, inner, rank) = (6, 10, 2);
    let weights = [12, 13, 14].map(|seed| values(DType::F32, inner * hidden, seed));
    let layer = swiglu(t, weights.each_ref().map(Vec::as_slice), [hidden, inner]);
    let x = values(t, 3 * hidden, 15);
    let record = |cols: usize, rows: usize, seed| {
        let (down, up) = (
            values(DType::F32, rank * cols, seed),
            values(DType::F32, rows * rank, seed + 1),
        );
        low_rank(&down, &up, rank, 0.75)
    };
    let records = [
        record(hidden, inner, 16),
        record(hidden, inner, 18),
        record(inner, hidden, 20),
    ];
    let added = |at| {
        let terms = SwigluWeights {
            gate: Some((&records[0], at)),
            up: Some((&records[1], at)),
            down: Some((&records[2], at)),
        };
        let got = feed_forward_with::<LowRank>(&layer, &terms, &x);
        // Each product with its term, and the activation between.
        let (params, weights) = &layer;
        let one =
            |m: &Matrix, r, x: &[f32]| product::<LowRank>(t, (m, None), Some((r, at)), x).unwrap();
        let (gate, up) = (
            one(&weights.gate, &records[0], &x),
            one(&weights.up, &records[1], &x),
        );
        let mut act = empty(&TensorDesc::new(t, [3, inner]));
        run(|b, batch| b.swiglu(batch, params, &buffer(t, &gate), &buffer(t, &up), &mut act));
        let want = one(&weights.down, &records[2], &read(t, &act));
        assert_eq!(bits(&got), bits(&want), "{at:?}");
        got
    };
    assert_ne!(bits(&added(AddAt::Rounded)), bits(&added(AddAt::Inside)));
}
