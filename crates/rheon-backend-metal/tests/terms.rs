//! Terms on products and feed-forward layers against the CPU's, and at their identity against Metal's plain ones.

#![cfg(target_os = "macos")]

use std::assert_matches;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend as Metal;
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _, TensorDesc,
    TensorView, WeightArithmetic::Stored,
};
use rheon_layers::{
    base::{
        AddAt, AddTerm, BiasedLinear, Keep, Linear, LowRank, LowRankProduct, LowRankRecord,
        Product, TermUse,
    },
    ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights},
};
use rheon_testing::{
    device::{output, run as run_batch, shaped as upload},
    values::{around as values, bytes, floats, near_largest as near},
};

use both::{Read, metal};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// What a term or a layer needs of a backend.
trait Families: Read + BiasedLinear<Dense> + LowRankProduct + AddTerm + FeedForward<Dense> {}

impl<B> Families for B where
    B: Read + BiasedLinear<Dense> + LowRankProduct + AddTerm + FeedForward<Dense>
{
}

type MatrixOf<B> = <B as Linear<Dense>>::Matrix;

/// A matrix of `t`, `[outputs, inputs]`.
fn matrix<B: Families>(backend: &B, t: DType, shape: [usize; 2], w: &[f32]) -> MatrixOf<B> {
    let bytes = bytes(t, w);
    let view = TensorView::new(TensorDesc::new(t, shape), &bytes).unwrap();
    Linear::<Dense>::matrix(backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// A low-rank term's factors on the host: `a`, `[rank, inputs]`, and `b`, `[outputs, rank]`.
struct Factors {
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
    scale: f32,
}

impl Factors {
    /// Made-up factors for a product `[outputs, inputs]`; `b` zero if `zero`, as LoRA starts.
    fn new([outputs, inputs]: [usize; 2], rank: usize, seed: usize, zero: bool) -> Self {
        let b = if zero {
            vec![0.0; outputs * rank]
        } else {
            values(outputs * rank, seed + 1, 0.5)
        };
        Self {
            a: values(rank * inputs, seed, 0.5),
            b,
            rank,
            scale: 2.0,
        }
    }

    fn record<B: Families>(&self, backend: &B) -> LowRankRecord<B> {
        let rank = self.rank;
        LowRankRecord {
            a: upload(backend, DType::F32, &[rank, self.a.len() / rank], &self.a),
            b: upload(backend, DType::F32, &[self.b.len() / rank, rank], &self.b),
            rank,
            scale: self.scale,
        }
    }
}

/// The bytes of a product of `w`, `[outputs, inputs]`, on rows `x` of `t`, with a low-rank term added `at` if given.
fn product<B: Families>(
    backend: &B,
    (t, shape, w): (DType, [usize; 2], &[f32]),
    term: Option<(&Factors, AddAt)>,
    x: &[f32],
) -> Result<Vec<u8>, Error> {
    let product = Product::<MatrixOf<B>, B> {
        matrix: matrix(backend, t, shape, w),
        bias: None,
    };
    let [outputs, inputs] = shape;
    let rows = x.len() / inputs;
    let input = upload(backend, t, &[rows, inputs], x);
    let record = term.map(|(factors, _)| factors.record(backend));
    let usage = TermUse {
        dtype: t,
        arithmetic: Stored,
        at: term.map_or(AddAt::Rounded, |(_, at)| at),
        inputs,
        outputs,
    };
    output(
        backend,
        &TensorDesc::new(t, [rows, outputs]),
        |batch, out| {
            let record = record.as_ref();
            product.encode_with::<Dense, LowRank>(backend, batch, usage, record, &input, out)
        },
    )
}

/// The bytes of a feed-forward layer of `w` (gate, up, down) on rows `x`, with low-rank terms added `at` if given, else the plain
/// layer.
fn feed_forward<B: Families>(
    backend: &B,
    (params, w): (&SwigluParams, &[Vec<f32>; 3]),
    terms: Option<(&[Factors; 3], AddAt)>,
    x: &[f32],
) -> Result<Vec<u8>, Error> {
    let (t, hidden, inner) = (params.dtype, params.hidden, params.intermediate);
    let weights = SwigluWeights {
        gate: matrix(backend, t, [inner, hidden], &w[0]),
        up: matrix(backend, t, [inner, hidden], &w[1]),
        down: matrix(backend, t, [hidden, inner], &w[2]),
    };
    let rows = x.len() / hidden;
    let input = upload(backend, t, &[rows, hidden], x);
    let arithmetic = SwigluWeights::default();
    let records = terms.map(|(factors, at)| (factors.each_ref().map(|f| f.record(backend)), at));
    output(backend, &params.rows(rows), |batch, out| {
        let Some((records, at)) = &records else {
            return FeedForward::<Dense>::feed_forward(
                backend,
                batch,
                params,
                &weights,
                &arithmetic,
                &input,
                out,
            );
        };
        let terms = SwigluWeights {
            gate: Some((&records[0], *at)),
            up: Some((&records[1], *at)),
            down: Some((&records[2], *at)),
        };
        FeedForward::<Dense>::feed_forward_with::<LowRank>(
            backend,
            batch,
            params,
            &weights,
            &arithmetic,
            &terms,
            &input,
            out,
        )
    })
}

/// A layer's settings, its made-up weights, and rows of `hidden`.
fn layer(
    t: DType,
    [hidden, inner]: [usize; 2],
    stacked: bool,
    rows: usize,
) -> (SwigluParams, [Vec<f32>; 3], Vec<f32>) {
    let params = SwigluParams {
        dtype: t,
        hidden,
        intermediate: inner,
        clamp: None,
        stacked,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let most = 1.0 / f32::from(u16::try_from(hidden.max(inner)).unwrap()).sqrt();
    let w = [
        values(inner * hidden, 1, most * 4.0),
        values(inner * hidden, 2, most * 4.0),
        values(hidden * inner, 3, most * 4.0),
    ];
    (params, w, values(rows * hidden, 4, 1.0))
}

/// Metal's and the CPU's products sum in different orders. Measured, of the largest value: in `f32` at most 7.5e-7; in `bf16` 2.4e-3,
/// one rounding that lands on the other side. Bounds: 2e-6, and 2^-7.
fn bound(t: DType) -> f32 {
    if t == DType::BF16 { 1.0 / 128.0 } else { 2e-6 }
}

#[test]
fn a_low_rank_term_is_the_cpus() {
    let (metal, cpu) = (metal(), Cpu::new());
    // Rows of few inputs and of many, and widths that take different kernels.
    for (rows, shape, rank) in [(3, [24, 40], 4), (2, [600, 96], 8), (5, [130, 2048], 16)] {
        for t in TYPES {
            let w = values(shape[0] * shape[1], 5, 0.25);
            let x = values(rows * shape[1], 6, 1.0);
            let factors = Factors::new(shape, rank, 7, false);
            let term = Some((&factors, AddAt::Rounded));
            let got = product(&metal, (t, shape, &w), term, &x).unwrap();
            let want = product(&cpu, (t, shape, &w), term, &x).unwrap();
            let name = format!("{t:?}, {shape:?}");
            near(&name, &floats(t, &got), &floats(t, &want), bound(t));
        }
    }
}

/// The `f32` bytes of a low-rank product of `factors` on rows `x` of `t`.
fn low_rank<B: Families>(backend: &B, t: DType, factors: &Factors, x: &[f32]) -> Vec<u8> {
    let rank = factors.rank;
    let (inputs, outputs) = (factors.a.len() / rank, factors.b.len() / rank);
    let rows = x.len() / inputs;
    let record = factors.record(backend);
    let input = upload(backend, t, &[rows, inputs], x);
    let desc = TensorDesc::new(DType::F32, [rows, outputs]);
    output(backend, &desc, |batch, out| {
        let both = [&record.a, &record.b];
        backend.low_rank(batch, t, &input, both, (rank, record.scale), out)
    })
    .unwrap()
}

#[test]
fn a_low_rank_product_is_the_cpus() {
    let (metal, cpu) = (metal(), Cpu::new());
    let (rows, shape, rank) = (4, [70, 300], 8);
    for t in TYPES {
        let x = values(rows * shape[1], 8, 1.0);
        let factors = Factors::new(shape, rank, 9, false);
        let (got, want) = (
            low_rank(&metal, t, &factors, &x),
            low_rank(&cpu, t, &factors, &x),
        );
        near(
            &format!("{t:?}"),
            &floats(DType::F32, &got),
            &floats(DType::F32, &want),
            1e-6,
        );
    }
}

/// The bytes of `before`, of `t`, with `terms` added.
fn add_term<B: Families>(backend: &B, t: DType, before: &[f32], terms: &[f32]) -> Vec<u8> {
    let terms = upload(backend, DType::F32, &[terms.len()], terms);
    let mut out = upload(backend, t, &[before.len()], before);
    run_batch(backend, |batch| {
        backend.add_term(batch, t, &terms, &mut out)
    })
    .unwrap();
    B::read(&out)
}

#[test]
fn a_zero_term_leaves_every_bit_and_others_add_as_on_the_cpu() {
    let (metal, cpu) = (metal(), Cpu::new());
    let before = [
        0.0,
        -0.0,
        1.5,
        -2.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        3.0e38,
    ];
    // Subnormals of either sign, which a device that flushes them would lose in an addition.
    let subnormal = [
        1.0e-40,
        -1.0e-40,
        f32::MIN_POSITIVE / 2.0,
        -f32::MIN_POSITIVE / 4.0,
    ];
    let all: Vec<f32> = before.iter().chain(&subnormal).copied().collect();
    let zeros: Vec<f32> = (0..all.len())
        .map(|n| if n % 2 == 0 { 0.0 } else { -0.0 })
        .collect();
    for t in TYPES {
        let zero = add_term(&metal, t, &all, &zeros);
        assert_eq!(zero, bytes(t, &all), "{t:?}");
        // One addition, rounded once: the same bytes on either, for normal values. Metal flushes subnormals in an addition, so a
        // nonzero term isn't the CPU's where a subnormal takes part or comes out.
        let terms = values(8, 10, 3.0);
        let got = add_term(&metal, t, &before, &terms);
        assert_eq!(got, add_term(&cpu, t, &before, &terms), "{t:?}");
    }
}

#[test]
fn a_term_at_its_identity_leaves_metals_product() {
    let metal = metal();
    for t in TYPES {
        // A row of zeros among others: zeros, which a zero term leaves as they are, as it does the others.
        let (rows, shape) = (3, [40, 96]);
        let mut x = values(rows * shape[1], 11, 1.0);
        x[..shape[1]].fill(0.0);
        let w = values(shape[0] * shape[1], 12, 0.25);
        let plain = product(&metal, (t, shape, &w), None, &x).unwrap();
        let first = floats(t, &plain[..shape[0] * t.size_bytes()]);
        assert!(first.iter().all(|&v| v == 0.0), "{t:?}");
        let factors = Factors::new(shape, 4, 13, true);
        let got = product(&metal, (t, shape, &w), Some((&factors, AddAt::Rounded)), &x).unwrap();
        assert_eq!(got, plain, "{t:?}");
    }
}

/// Widths `[hidden, intermediate]` whose products take different kernels, alone or stacked: the last splits gate's and up's sums
/// alone, not stacked.
const WIDTHS: [[usize; 2]; 5] = [[64, 40], [96, 300], [128, 1100], [256, 2100], [2048, 100]];

#[test]
fn a_feed_forward_layer_at_its_terms_identity_is_metals_plain_one() {
    let metal = metal();
    let mut grouped = false;
    for [hidden, inner] in WIDTHS {
        for t in TYPES {
            let plain = [false, true].map(|stacked| {
                let (params, w, x) = layer(t, [hidden, inner], stacked, 3);
                let plain = feed_forward(&metal, (&params, &w), None, &x).unwrap();
                let factors = [
                    Factors::new([inner, hidden], 4, 14, true),
                    Factors::new([inner, hidden], 4, 15, true),
                    Factors::new([hidden, inner], 4, 16, true),
                ];
                let terms = Some((&factors, AddAt::Rounded));
                let got = feed_forward(&metal, (&params, &w), terms, &x).unwrap();
                assert_eq!(got, plain, "{t:?}, {hidden}, {inner}, stacked {stacked}");
                plain
            });
            grouped |= plain[0] != plain[1];
        }
    }
    // Where a stack changes the plain layer's bytes, its terms keep its grouping.
    assert!(grouped);
}

#[test]
fn a_feed_forward_layers_terms_are_the_cpus() {
    let (metal, cpu) = (metal(), Cpu::new());
    for [hidden, inner] in WIDTHS {
        for stacked in [false, true] {
            for t in TYPES {
                let (params, w, x) = layer(t, [hidden, inner], stacked, 3);
                let factors = [
                    Factors::new([inner, hidden], 4, 17, false),
                    Factors::new([inner, hidden], 4, 18, false),
                    Factors::new([hidden, inner], 4, 19, false),
                ];
                let terms = Some((&factors, AddAt::Rounded));
                let got = feed_forward(&metal, (&params, &w), terms, &x).unwrap();
                let want = feed_forward(&cpu, (&params, &w), terms, &x).unwrap();
                let name = format!("{t:?}, {hidden}, {inner}, stacked {stacked}");
                near(&name, &floats(t, &got), &floats(t, &want), bound(t));
            }
        }
    }
}

#[test]
fn a_term_inside_a_products_rounding_is_refused_on_metal() {
    let metal = metal();
    let (t, shape) = (DType::BF16, [24, 40]);
    let factors = Factors::new(shape, 4, 20, false);
    let (w, x) = (
        values(shape[0] * shape[1], 21, 0.25),
        values(2 * shape[1], 22, 1.0),
    );
    let got = product(&metal, (t, shape, &w), Some((&factors, AddAt::Inside)), &x);
    assert_matches!(got, Err(Error::Unsupported(_)));
    // In a layer, after its products have been encoded: the batch is left as it was.
    let (params, w, x) = layer(t, [64, 40], true, 2);
    let factors = [
        Factors::new([40, 64], 4, 23, false),
        Factors::new([40, 64], 4, 24, false),
        Factors::new([64, 40], 4, 25, false),
    ];
    let weights = SwigluWeights {
        gate: matrix(&metal, t, [40, 64], &w[0]),
        up: matrix(&metal, t, [40, 64], &w[1]),
        down: matrix(&metal, t, [64, 40], &w[2]),
    };
    let records = factors.each_ref().map(|f| f.record(&metal));
    let terms = SwigluWeights {
        gate: Some((&records[0], AddAt::Rounded)),
        up: Some((&records[1], AddAt::Rounded)),
        down: Some((&records[2], AddAt::Inside)),
    };
    let input = upload(&metal, t, &[2, 64], &x);
    let sentinel = vec![7.0; 2 * 64];
    let mut out = upload(&metal, t, &[2, 64], &sentinel);
    let queue = metal.new_queue().unwrap();
    let mut batch = queue.batch();
    let refused = FeedForward::<Dense>::feed_forward_with::<LowRank>(
        &metal,
        &mut batch,
        &params,
        &weights,
        &SwigluWeights::default(),
        &terms,
        &input,
        &mut out,
    );
    assert_matches!(refused, Err(Error::Unsupported(_)));
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(Metal::read(&out), bytes(t, &sentinel));
}

#[test]
fn a_feed_asked_to_keep_runs_metals_grouping_and_keeps_nothing() {
    let metal = metal();
    // Widths where stacking changes the layer's bytes, in one type at least.
    let (hidden, inner) = (2048, 100);
    let mut grouped = false;
    for t in TYPES {
        let factors = [
            Factors::new([inner, hidden], 4, 14, false),
            Factors::new([inner, hidden], 4, 15, false),
            Factors::new([hidden, inner], 4, 16, false),
        ];
        let [apart, want] = [false, true].map(|stacked| {
            let (params, w, x) = layer(t, [hidden, inner], stacked, 3);
            feed_forward(&metal, (&params, &w), Some((&factors, AddAt::Rounded)), &x).unwrap()
        });
        grouped |= apart != want;
        let (params, w, x) = layer(t, [hidden, inner], true, 3);
        let weights = SwigluWeights {
            gate: matrix(&metal, t, [inner, hidden], &w[0]),
            up: matrix(&metal, t, [inner, hidden], &w[1]),
            down: matrix(&metal, t, [hidden, inner], &w[2]),
        };
        let input = upload(&metal, t, &[3, hidden], &x);
        let records = factors.each_ref().map(|f| f.record(&metal));
        let terms = SwigluWeights {
            gate: Some((&records[0], AddAt::Rounded)),
            up: Some((&records[1], AddAt::Rounded)),
            down: Some((&records[2], AddAt::Rounded)),
        };
        let mut keep = Keep::wanting(["gate".to_owned(), "up".to_owned()]);
        let got = output(&metal, &params.rows(3), |batch, out| {
            FeedForward::<Dense>::feed_forward_kept::<LowRank>(
                &metal,
                batch,
                &params,
                &weights,
                &SwigluWeights::default(),
                &terms,
                &input,
                (out, &mut keep),
            )
        })
        .unwrap();
        assert_eq!(got, want, "{t:?}");
        assert!(keep.into_kept().is_empty(), "{t:?}");
    }
    assert!(grouped, "stacking changes nothing here");
}
