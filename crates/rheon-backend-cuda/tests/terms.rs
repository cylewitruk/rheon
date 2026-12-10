//! Terms on products and feed-forward layers against the CPU backend: its bytes, but where the device's `exp` differs.

use rheon_core::{
    Backend, Completion as _, DType, Dense, DenseMatrix, Queue as _, ReadBack, TensorDesc,
    TensorView, WeightArithmetic::Stored,
};
use rheon_layers_base::{
    AddAt, AddTerm, BiasedLinear, Linear, LowRank, LowRankProduct, LowRankRecord, Product, TermUse,
};
use rheon_layers_ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights};

mod values;

use values::{bytes, pattern, same};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// What a term or a layer needs of a backend.
trait Families:
    Backend + ReadBack + BiasedLinear<Dense> + LowRankProduct + AddTerm + FeedForward<Dense>
{
}

impl<B> Families for B where
    B: Backend + ReadBack + BiasedLinear<Dense> + LowRankProduct + AddTerm + FeedForward<Dense>
{
}

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

fn cuda() -> Cuda {
    Cuda::new().unwrap()
}

fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// Records what `record` records into `out`, waits, and returns `out`'s bytes.
fn run<B: Families>(
    backend: &B,
    mut out: B::Buffer,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer),
) -> Vec<u8> {
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    record(&mut batch, &mut out);
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

/// An `f32` matrix of `shape`.
fn matrix<B: Families>(backend: &B, shape: [usize; 2], seed: u32) -> <B as Linear<Dense>>::Matrix {
    let values = bytes(DType::F32, &pattern(shape[0] * shape[1], seed));
    let view = TensorView::new(TensorDesc::new(DType::F32, shape), &values).unwrap();
    Linear::<Dense>::matrix(backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// A low-rank term for a product `[outputs, inputs]`; `b` zero if `zero`, as LoRA starts.
fn record<B: Families>(
    backend: &B,
    [outputs, inputs]: [usize; 2],
    rank: usize,
    (seed, zero): (u32, bool),
) -> LowRankRecord<B> {
    let b = if zero {
        vec![0.0; outputs * rank]
    } else {
        pattern(outputs * rank, seed + 1)
    };
    LowRankRecord {
        a: upload(backend, DType::F32, &pattern(rank * inputs, seed)),
        b: upload(backend, DType::F32, &b),
        rank,
        scale: 0.75,
    }
}

/// The `f32` bytes of a low-rank product on `rows` of `t` for a product `[outputs, inputs]`.
fn low_rank<B: Families>(
    backend: &B,
    t: DType,
    rows: usize,
    shape: [usize; 2],
    rank: usize,
) -> Vec<u8> {
    let record = record(backend, shape, rank, (3, false));
    let x = upload(backend, t, &pattern(rows * shape[1], 5));
    let out = backend
        .alloc(&TensorDesc::new(DType::F32, [rows, shape[0]]))
        .unwrap();
    run(backend, out, |batch, out| {
        let factors = [&record.a, &record.b];
        backend
            .low_rank(batch, t, &x, factors, (rank, record.scale), out)
            .unwrap();
    })
}

/// The bytes of `before`, of `t`, with `terms` added.
fn add_term<B: Families>(backend: &B, t: DType, before: &[f32], terms: &[f32]) -> Vec<u8> {
    let terms = upload(backend, DType::F32, terms);
    run(backend, upload(backend, t, before), |batch, out| {
        backend.add_term(batch, t, &terms, out).unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn low_rank_products_and_their_additions_are_the_cpus_bytes() {
    let (cuda, cpu) = (cuda(), Cpu::new());
    for t in TYPES {
        for (rows, shape, rank) in [(1, [5, 7], 1), (3, [64, 33], 4), (2, [300, 96], 16)] {
            let got = low_rank(&cuda, t, rows, shape, rank);
            assert_eq!(
                got,
                low_rank(&cpu, t, rows, shape, rank),
                "{t:?}, {shape:?}"
            );
        }
        let mut before = pattern(16, 7);
        before[..10].copy_from_slice(&[
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            3.0e38,
            1.0e-40,
            -1.0e-40,
            f32::MIN_POSITIVE / 2.0,
            -f32::MIN_POSITIVE / 4.0,
        ]);
        // A zero term of either sign leaves every bit, subnormals included; others add as on the CPU.
        let zeros: Vec<f32> = (0..16)
            .map(|n| if n % 2 == 0 { 0.0 } else { -0.0 })
            .collect();
        assert_eq!(
            add_term(&cuda, t, &before, &zeros),
            bytes(t, &before),
            "{t:?}"
        );
        let terms = pattern(16, 8);
        let got = add_term(&cuda, t, &before, &terms);
        assert_eq!(got, add_term(&cpu, t, &before, &terms), "{t:?}");
    }
}

/// The bytes of a product `shape`, `[outputs, inputs]`, biased if `biased`, on `rows` of `t`, with a low-rank term if `term` is
/// given, its `b` zero if it is true.
fn product<B: Families>(
    backend: &B,
    (t, rows, shape): (DType, usize, [usize; 2]),
    biased: bool,
    term: Option<bool>,
) -> Vec<u8> {
    let [outputs, inputs] = shape;
    let product = Product::<<B as Linear<Dense>>::Matrix, B> {
        matrix: matrix(backend, shape, 9),
        bias: biased.then(|| upload(backend, DType::F32, &pattern(outputs, 10))),
    };
    let record = term.map(|zero| record(backend, shape, 4, (11, zero)));
    let x = upload(backend, t, &pattern(rows * inputs, 12));
    let usage = TermUse {
        dtype: t,
        arithmetic: Stored,
        at: AddAt::Rounded,
        inputs,
        outputs,
    };
    let out = backend.alloc(&TensorDesc::new(t, [rows, outputs])).unwrap();
    run(backend, out, |batch, out| {
        let record = record.as_ref();
        product
            .encode_with::<Dense, LowRank>(backend, batch, usage, record, &x, out)
            .unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn terms_on_products_are_the_cpus_bytes_and_at_their_identity_the_plain_ones() {
    let (cuda, cpu) = (cuda(), Cpu::new());
    for t in TYPES {
        for (rows, shape) in [(1, [5, 7]), (3, [64, 33]), (2, [300, 96])] {
            for biased in [false, true] {
                let call = (t, rows, shape);
                let name = format!("{t:?}, {shape:?}, biased {biased}");
                let got = product(&cuda, call, biased, Some(false));
                assert_eq!(got, product(&cpu, call, biased, Some(false)), "{name}");
                let plain = product(&cuda, call, biased, None);
                assert_eq!(product(&cuda, call, biased, Some(true)), plain, "{name}");
            }
        }
    }
}

/// The bytes of a feed-forward layer `[hidden, intermediate]` on `rows` of `t`, with low-rank terms if `terms` is given, their `b`
/// zero if it is true, else the plain layer.
fn feed_forward<B: Families>(
    backend: &B,
    (t, rows, [hidden, inner]): (DType, usize, [usize; 2]),
    terms: Option<bool>,
) -> Vec<u8> {
    let params = SwigluParams {
        dtype: t,
        hidden,
        intermediate: inner,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let weights = SwigluWeights {
        gate: matrix(backend, [inner, hidden], 13),
        up: matrix(backend, [inner, hidden], 14),
        down: matrix(backend, [hidden, inner], 15),
    };
    let records = terms.map(|zero| {
        [
            record(backend, [inner, hidden], 4, (16, zero)),
            record(backend, [inner, hidden], 4, (18, zero)),
            record(backend, [hidden, inner], 4, (20, zero)),
        ]
    });
    let x = upload(backend, t, &pattern(rows * hidden, 22));
    let arithmetic = SwigluWeights::default();
    let out = backend.alloc(&params.rows(rows)).unwrap();
    run(backend, out, |batch, out| {
        match &records {
            None => FeedForward::<Dense>::feed_forward(
                backend,
                batch,
                &params,
                &weights,
                &arithmetic,
                &x,
                out,
            ),
            Some([gate, up, down]) => {
                let terms = SwigluWeights {
                    gate: Some((gate, AddAt::Rounded)),
                    up: Some((up, AddAt::Rounded)),
                    down: Some((down, AddAt::Rounded)),
                };
                FeedForward::<Dense>::feed_forward_with::<LowRank>(
                    backend,
                    batch,
                    &params,
                    &weights,
                    &arithmetic,
                    &terms,
                    &x,
                    out,
                )
            }
        }
        .unwrap();
    })
}

/// Sums of products of the device's SwiGLU, whose `exp` isn't the CPU's: within the steps that sums carry, as for the experts
/// block. At the identity, every bit of CUDA's plain layer.
#[test]
#[ignore = "needs a CUDA device"]
fn a_feed_forward_layers_terms_agree_with_the_cpus_and_at_their_identity_are_the_plain_ones() {
    let (cuda, cpu) = (cuda(), Cpu::new());
    for t in TYPES {
        let limit = if t == DType::F32 { 64 } else { 2 };
        for (rows, widths) in [(1, [8, 12]), (3, [64, 96])] {
            let call = (t, rows, widths);
            let name = format!("{t:?}, {widths:?}");
            let got = feed_forward(&cuda, call, Some(false));
            same(
                t,
                &got,
                &feed_forward(&cpu, call, Some(false)),
                limit,
                &name,
            );
            let plain = feed_forward(&cuda, call, None);
            assert_eq!(feed_forward(&cuda, call, Some(true)), plain, "{name}");
        }
    }
}
