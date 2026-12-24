//! Matrices, embeddings, norms and functions of each value, against the CPU backend: its bytes where the kernels keep its order,
//! within a step of the type where the device's `exp` and `tanh` differ.

use std::assert_matches;

use rheon_core::{
    Backend, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _, ReadBack, TensorDesc,
    TensorView, WeightArithmetic,
};
use rheon_layers::base::{
    Add, BiasedLinear, Binary, Elementwise, Embedding, ExactGroupedLinear, GroupedLinearTransposed,
    LayerNorm, Linear, NormParams, RmsNorm, RmsNormOnce, Unary,
};
use rheon_testing::{
    device::upload,
    values::{bytes, floats, function_limit, pattern, within_steps as same},
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// What the families need of a backend here.
trait Families:
    Backend
    + ReadBack
    + Linear<Dense>
    + BiasedLinear<Dense>
    + GroupedLinearTransposed<Dense>
    + Embedding<Dense>
    + Add
    + Elementwise
    + RmsNorm
    + RmsNormOnce
    + LayerNorm
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + Linear<Dense>
        + BiasedLinear<Dense>
        + GroupedLinearTransposed<Dense>
        + Embedding<Dense>
        + Add
        + Elementwise
        + RmsNorm
        + RmsNormOnce
        + LayerNorm
{
}

fn zeros<B: Backend>(backend: &B, dtype: DType, n: usize) -> B::Buffer {
    backend.alloc(&TensorDesc::new(dtype, [n])).unwrap()
}

/// Runs what `record` records, and returns `out`'s bytes.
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

fn matrix<B: Families>(backend: &B, [rows, cols]: [usize; 2], seed: u32) -> B::Matrix {
    let values = bytes(DType::F32, &pattern(rows * cols, seed));
    let view = TensorView::new(TensorDesc::new(DType::F32, [rows, cols]), &values).unwrap();
    backend
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap()
}

/// Which product.
#[derive(Clone, Copy, Debug)]
enum Product {
    Plain,
    ByInputs,
    Transposed,
    Biased,
}

fn product<B: Families>(
    backend: &B,
    dtype: DType,
    kind: Product,
    rows: usize,
    shape: [usize; 2],
) -> Vec<u8> {
    let matrix = matrix(backend, shape, 7);
    let (from, to) = match kind {
        Product::Transposed => (shape[0], shape[1]),
        Product::Plain | Product::ByInputs | Product::Biased => (shape[1], shape[0]),
    };
    let x = upload(backend, dtype, &pattern(rows * from, 11));
    let bias = upload(backend, DType::F32, &pattern(shape[0], 13));
    let out = zeros(backend, dtype, rows * to);
    let arithmetic = WeightArithmetic::Stored;
    run(backend, out, |batch, out| {
        match kind {
            Product::Plain => backend.matmul(batch, dtype, arithmetic, &matrix, &x, out),
            Product::ByInputs => {
                backend.matmul_by_inputs(batch, dtype, arithmetic, &matrix, &x, out)
            }
            Product::Transposed => {
                backend.matmul_transposed(batch, dtype, arithmetic, &matrix, &x, out)
            }
            Product::Biased => {
                backend.matmul_biased(batch, dtype, arithmetic, &matrix, &bias, &x, out)
            }
        }
        .unwrap();
    })
}

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Rows and shapes of products.
const PRODUCTS: [(usize, [usize; 2]); 3] = [(1, [5, 7]), (3, [64, 33]), (2, [1, 300])];

#[test]
#[ignore = "needs a CUDA device"]
fn products_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        let kinds = [
            Product::Plain,
            Product::ByInputs,
            Product::Transposed,
            Product::Biased,
        ];
        for kind in kinds {
            for (rows, shape) in PRODUCTS {
                assert_eq!(
                    product(&cuda, dtype, kind, rows, shape),
                    product(&Cpu::new(), dtype, kind, rows, shape),
                    "{dtype:?} {kind:?} {rows} {shape:?}"
                );
            }
        }
    }
}

/// CUDA adds a product's terms in one order, so its products by inputs are its products.
#[test]
#[ignore = "needs a CUDA device"]
fn products_by_inputs_are_products() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        for (rows, shape) in PRODUCTS {
            assert_eq!(
                product(&cuda, dtype, Product::ByInputs, rows, shape),
                product(&cuda, dtype, Product::Plain, rows, shape),
                "{dtype:?} {rows} {shape:?}"
            );
        }
    }
}

/// Transposed products of `rows` rows of 3 groups, `[rows, groups, shape[0]]`, each with a matrix of its own, into `[rows, groups,
/// shape[1]]`.
fn grouped_transposed<B: Families>(
    backend: &B,
    dtype: DType,
    rows: usize,
    shape: [usize; 2],
) -> Vec<u8> {
    let matrices: Vec<_> = (0..3).map(|g| matrix(backend, shape, 7 + g)).collect();
    let groups = matrices.len();
    let x = upload(backend, dtype, &pattern(rows * groups * shape[0], 11));
    let out = zeros(backend, dtype, rows * groups * shape[1]);
    run(backend, out, |batch, out| {
        let stored = WeightArithmetic::Stored;
        backend
            .matmul_grouped_transposed(batch, dtype, stored, &matrices, &x, out)
            .unwrap();
    })
}

/// One row, whose groups are read in place, and several, whose groups' rows are swapped to follow each other and back.
#[test]
#[ignore = "needs a CUDA device"]
fn grouped_transposed_products_equal_the_cpus_bytes() {
    fn exact<B: ExactGroupedLinear<Dense>>(_: &B) {}
    let cuda = Cuda::new().unwrap();
    exact(&cuda);
    for dtype in TYPES {
        for (rows, shape) in [(1, [5, 7]), (3, [64, 33]), (2, [1, 300])] {
            assert_eq!(
                grouped_transposed(&cuda, dtype, rows, shape),
                grouped_transposed(&Cpu::new(), dtype, rows, shape),
                "{dtype:?} {rows} {shape:?}"
            );
        }
    }
}

fn embed<B: Families>(backend: &B, dtype: DType, tokens: &[u32]) -> Vec<u8> {
    let matrix = matrix(backend, [5, 9], 3);
    let ids: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(DType::U32, [tokens.len()]), &ids).unwrap();
    let ids = backend.upload(&view).unwrap();
    let out = zeros(backend, dtype, tokens.len() * 9);
    run(backend, out, |batch, out| {
        backend.embed(batch, dtype, &matrix, &ids, out).unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn embeddings_equal_the_cpus_bytes_and_unknown_tokens_fail() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        assert_eq!(
            embed(&cuda, dtype, &[2, 0, 4, 2]),
            embed(&Cpu::new(), dtype, &[2, 0, 4, 2])
        );
    }
    let matrix = matrix(&cuda, [5, 9], 3);
    let queue = cuda.new_queue().unwrap();
    let ids = cuda
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [1]), &5_u32.to_le_bytes()).unwrap())
        .unwrap();
    let mut out = zeros(&cuda, DType::F32, 9);
    let mut batch = queue.batch();
    Embedding::<Dense>::embed(&cuda, &mut batch, DType::F32, &matrix, &ids, &mut out).unwrap();
    assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Mismatch(_)));
    assert_eq!(floats(DType::F32, &cuda.read_back(&out).unwrap()), [0.0; 9]);
}

fn elementwise<B: Families>(
    backend: &B,
    dtype: DType,
    op: Option<Unary>,
    binary: Option<Binary>,
) -> Vec<u8> {
    let n = 257;
    let mut values = pattern(n, 5);
    values[3] = f32::NAN;
    values[4] = -0.0;
    let (a, b) = (
        upload(backend, dtype, &values),
        upload(backend, dtype, &pattern(n, 9)),
    );
    let out = zeros(backend, dtype, n);
    run(backend, out, |batch, out| {
        match (op, binary) {
            (Some(op), _) => backend.unary(batch, dtype, op, &a, out),
            (None, Some(binary)) => backend.binary(batch, dtype, binary, &a, &b, out),
            (None, None) => backend.add(batch, dtype, &a, &b, out),
        }
        .unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn functions_of_values_equal_the_cpus() {
    let cuda = Cuda::new().unwrap();
    let cpu = Cpu::new();
    let ops = [
        (Unary::Copy, true),
        (Unary::Relu, true),
        (Unary::Square, true),
        (Unary::Scale(0.37), true),
        (Unary::Offset(-2.5), true),
        (
            Unary::Clamp {
                low: Some(-0.3),
                high: Some(7.1),
            },
            true,
        ),
        (
            Unary::Clamp {
                low: None,
                high: Some(0.0),
            },
            true,
        ),
        (Unary::Silu, false),
        (Unary::Sigmoid, false),
        (Unary::Tanh, false),
    ];
    for dtype in TYPES {
        for (op, exact) in ops {
            let what = format!("{dtype:?} {op:?}");
            let limit = if exact { 0 } else { function_limit(dtype) };
            let got = elementwise(&cuda, dtype, Some(op), None);
            same(
                dtype,
                &got,
                &elementwise(&cpu, dtype, Some(op), None),
                limit,
                &what,
            );
        }
        for binary in [Binary::Add, Binary::Multiply] {
            let got = elementwise(&cuda, dtype, None, Some(binary));
            let want = elementwise(&cpu, dtype, None, Some(binary));
            same(dtype, &got, &want, 0, &format!("{dtype:?} {binary:?}"));
        }
        let got = elementwise(&cuda, dtype, None, None);
        same(
            dtype,
            &got,
            &elementwise(&cpu, dtype, None, None),
            0,
            &format!("{dtype:?} add"),
        );
    }
}

fn scaled<B: Families>(backend: &B, dtype: DType) -> Vec<u8> {
    let (rows, width) = (3, 50);
    let scales = upload(backend, dtype, &pattern(rows, 2));
    let x = upload(backend, dtype, &pattern(rows * width, 4));
    let out = zeros(backend, dtype, rows * width);
    run(backend, out, |batch, out| {
        backend
            .scale_rows(batch, dtype, width, &scales, &x, out)
            .unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn scaled_rows_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        assert_eq!(scaled(&cuda, dtype), scaled(&Cpu::new(), dtype));
    }
}

/// Six rows cover two cycles of three weight groups.
fn norm<B: Families>(
    backend: &B,
    dtype: DType,
    width: usize,
    groups: usize,
    twice: bool,
) -> Vec<u8> {
    let params = NormParams {
        dtype,
        width,
        eps: 1e-6,
    };
    let x = upload(backend, dtype, &pattern(6 * width, 6));
    let weight = (groups != 0).then(|| upload(backend, DType::F32, &pattern(groups * width, 8)));
    let out = zeros(backend, dtype, 6 * width);

    run(backend, out, |batch, out| {
        if twice {
            backend.rms_norm(batch, &params, weight.as_ref().unwrap(), &x, out)
        } else {
            backend.rms_norm_once(batch, &params, weight.as_ref(), &x, out)
        }
        .unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn norms_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        for (groups, twice) in [(1, true), (1, false), (3, false), (0, false)] {
            for width in [1, 64, 1000] {
                assert_eq!(
                    norm(&cuda, dtype, width, groups, twice),
                    norm(&Cpu::new(), dtype, width, groups, twice),
                    "{dtype:?} {width} {groups} groups, twice={twice}"
                );
            }
        }
    }
}

/// A layer norm of 3 rows, with a bias if `biased`.
fn layer_norm<B: Families>(backend: &B, dtype: DType, biased: bool, width: usize) -> Vec<u8> {
    let rows = 3;
    let params = NormParams {
        dtype,
        width,
        eps: 1e-6,
    };
    let x = upload(backend, dtype, &pattern(rows * width, 6));
    let weight = upload(backend, DType::F32, &pattern(width, 8));
    let bias = upload(backend, DType::F32, &pattern(width, 9));
    let out = zeros(backend, dtype, rows * width);
    run(backend, out, |batch, out| {
        let bias = biased.then_some(&bias);
        backend
            .layer_norm(batch, &params, &weight, bias, &x, out)
            .unwrap();
    })
}

#[test]
#[ignore = "needs a CUDA device"]
fn layer_norms_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    for dtype in TYPES {
        for biased in [true, false] {
            for width in [1, 64, 1000] {
                assert_eq!(
                    layer_norm(&cuda, dtype, biased, width),
                    layer_norm(&Cpu::new(), dtype, biased, width),
                    "{dtype:?} {biased} {width}"
                );
            }
        }
    }
}

/// Mean 1 and population variance 1, so epsilon 8 gives `±1/3`, then `±5/12` rounded once to `bf16`; rounding `±1/3` before the
/// weight would give `±0.41796875`.
#[test]
#[ignore = "needs a CUDA device"]
fn a_layer_norm_takes_its_epsilon_and_rounds_once() {
    let cuda = Cuda::new().unwrap();
    let params = NormParams {
        dtype: DType::BF16,
        width: 2,
        eps: 8.0,
    };
    let x = upload(&cuda, DType::BF16, &[0.0, 2.0]);
    let weight = upload(&cuda, DType::F32, &[1.25; 2]);
    let got = run(&cuda, zeros(&cuda, DType::BF16, 2), |batch, out| {
        cuda.layer_norm(batch, &params, &weight, None, &x, out)
            .unwrap();
    });
    assert_eq!(floats(DType::BF16, &got), [-0.416_015_63, 0.416_015_63]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn operations_check_their_types_and_sizes() {
    let cuda = Cuda::new().unwrap();
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    let (a, b) = (
        upload(&cuda, DType::F32, &[1.0; 4]),
        upload(&cuda, DType::F32, &[1.0; 3]),
    );
    let mut out = zeros(&cuda, DType::F32, 4);
    assert_matches!(
        cuda.add(&mut batch, DType::F32, &a, &b, &mut out),
        Err(Error::Mismatch(_))
    );
    assert_matches!(
        cuda.add(&mut batch, DType::F16, &a, &a, &mut out),
        Err(Error::Capability(_))
    );

    // A single rounding permits complete weight groups. Two roundings take one weight row.
    let norm = NormParams {
        dtype: DType::F32,
        width: 1,
        eps: 1e-6,
    };
    assert_matches!(
        cuda.rms_norm_once(&mut batch, &norm, Some(&b), &a, &mut out),
        Err(Error::Mismatch(_))
    );
    assert_matches!(
        cuda.rms_norm(&mut batch, &norm, &a, &a, &mut out),
        Err(Error::Mismatch(_))
    );

    let matrix = matrix(&cuda, [2, 3], 1);
    assert_matches!(
        Linear::<Dense>::matmul(
            &cuda,
            &mut batch,
            DType::F32,
            WeightArithmetic::Stored,
            &matrix,
            &a,
            &mut out
        ),
        Err(Error::Mismatch(_))
    );
    queue.commit(batch).wait_host().unwrap();
}

fn rows<B: Backend + ReadBack + rheon_layers::base::CopyRows>(backend: &B) -> Vec<u8> {
    let a = upload(backend, DType::F32, &pattern(12, 1));
    let b = upload(backend, DType::F32, &pattern(8, 2));
    let width = 4 * 4;
    let mut out = zeros(backend, DType::F32, 4 * 3);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let from = [
        rheon_core::CacheRows {
            buffer: &a,
            start: 1,
            rows: 2,
        },
        rheon_core::CacheRows {
            buffer: &b,
            start: 0,
            rows: 0,
        },
        rheon_core::CacheRows {
            buffer: &b,
            start: 1,
            rows: 1,
        },
    ];
    backend
        .copy_rows(&mut batch, width, &from, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

#[test]
#[ignore = "needs a CUDA device"]
fn copied_rows_equal_the_cpus() {
    assert_eq!(rows(&Cuda::new().unwrap()), rows(&Cpu::new()));
}
