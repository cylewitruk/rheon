//! Products and embeddings of matrices in MLX's affine format, against the CPU backend's bytes.

use rheon_core::{
    Backend, Completion as _, DType, Queue as _, ReadBack, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_layers_base::{BiasedLinear, Embedding, Linear};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};

mod values;

use values::bytes;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

trait Families: Backend + ReadBack + Linear<Affine> + BiasedLinear<Affine> + Embedding<Affine> {}

impl<B> Families for B where
    B: Backend + ReadBack + Linear<Affine> + BiasedLinear<Affine> + Embedding<Affine>
{
}

/// Bytes of a pattern, the same each time.
fn noise(n: usize, seed: u32) -> Vec<u32> {
    let mut state = seed.wrapping_mul(2_654_435_761) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}

fn floats(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "a pattern")]
    noise(n, seed)
        .into_iter()
        .map(|v| ((v % 20_001) as f32 / 10_000.0 - 1.0) * scale)
        .collect()
}

/// The host tensors of a `[rows, cols]` matrix at `bits` in groups of `group`, with scales of type `scales`.
struct Host {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    rows: usize,
    cols: usize,
    params: AffineParams,
    scale_type: DType,
}

impl Host {
    fn new(rows: usize, cols: usize, bits: u8, group: usize, scale_type: DType) -> Self {
        let words = rows * cols * usize::from(bits) / 32;
        let groups = rows * cols / group;
        Self {
            weight: noise(words, 3)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
            scales: bytes(scale_type, &floats(groups, 5, 0.05)),
            biases: bytes(scale_type, &floats(groups, 7, 0.5)),
            rows,
            cols,
            params: AffineParams::new(bits, group).unwrap(),
            scale_type,
        }
    }

    fn tensors(&self) -> AffineTensors<'_> {
        let groups = self.cols / self.params.group_size();
        AffineTensors::Quantized {
            shape: [self.rows, self.cols],
            weight: TensorView::new(
                TensorDesc::new(
                    DType::U32,
                    [self.rows, self.cols * usize::from(self.params.bits()) / 32],
                ),
                &self.weight,
            )
            .unwrap(),
            scales: TensorView::new(
                TensorDesc::new(self.scale_type, [self.rows, groups]),
                &self.scales,
            )
            .unwrap(),
            biases: TensorView::new(
                TensorDesc::new(self.scale_type, [self.rows, groups]),
                &self.biases,
            )
            .unwrap(),
            params: self.params,
        }
    }
}

fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    backend
        .upload(&TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap())
        .unwrap()
}

/// Which product: plain, transposed, or with a bias.
fn product<B: Families>(
    backend: &B,
    host: &Host,
    dtype: DType,
    arithmetic: WeightArithmetic,
    kind: u8,
) -> Vec<u8> {
    let matrix = backend.matrix(&host.tensors()).unwrap();
    let rows = 3;
    let (from, to) = if kind == 1 {
        (host.rows, host.cols)
    } else {
        (host.cols, host.rows)
    };
    let x = upload(backend, dtype, &floats(rows * from, 11, 2.0));
    let bias = upload(backend, DType::F32, &floats(host.rows, 13, 1.0));
    let mut out = backend.alloc(&TensorDesc::new(dtype, [rows * to])).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    match kind {
        0 => backend.matmul(&mut batch, dtype, arithmetic, &matrix, &x, &mut out),
        1 => backend.matmul_transposed(&mut batch, dtype, arithmetic, &matrix, &x, &mut out),
        _ => backend.matmul_biased(&mut batch, dtype, arithmetic, &matrix, &bias, &x, &mut out),
    }
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

fn embed<B: Families>(backend: &B, host: &Host, dtype: DType) -> Vec<u8> {
    let matrix = backend.matrix(&host.tensors()).unwrap();
    let tokens: Vec<u8> = [1_u32, 0, 3, 1]
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .collect();
    let ids = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [4]), &tokens).unwrap())
        .unwrap();
    let mut out = backend
        .alloc(&TensorDesc::new(dtype, [4 * host.cols]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .embed(&mut batch, dtype, &matrix, &ids, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

#[test]
#[ignore = "needs a CUDA device"]
fn products_and_embeddings_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    let cpu = Cpu::new();
    for bits in [1, 2, 4, 8] {
        for group in [32, 64, 128] {
            for scale_type in [DType::F32, DType::BF16, DType::F16] {
                let host = Host::new(4, 256, bits, group, scale_type);
                for dtype in [DType::F32, DType::BF16] {
                    let what =
                        format!("{bits} bits, groups of {group}, {scale_type:?} scales, {dtype:?}");
                    for kind in 0..3 {
                        assert_eq!(
                            product(&cuda, &host, dtype, WeightArithmetic::Stored, kind),
                            product(&cpu, &host, dtype, WeightArithmetic::Stored, kind),
                            "{what}, product {kind}"
                        );
                    }
                    if scale_type == DType::BF16 && dtype == DType::BF16 {
                        for kind in 0..3 {
                            assert_eq!(
                                product(&cuda, &host, dtype, WeightArithmetic::Rounded, kind),
                                product(&cpu, &host, dtype, WeightArithmetic::Rounded, kind),
                                "{what}, rounded product {kind}"
                            );
                        }
                    }
                    assert_eq!(
                        embed(&cuda, &host, dtype),
                        embed(&cpu, &host, dtype),
                        "{what}, embedding"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn rounded_weights_need_bf16_scales_and_activations() {
    let cuda = Cuda::new().unwrap();
    let host = Host::new(4, 64, 4, 64, DType::F32);
    let matrix = Linear::<Affine>::matrix(&cuda, &host.tensors()).unwrap();
    let x = upload(&cuda, DType::BF16, &[0.5; 64]);
    let mut out = cuda.alloc(&TensorDesc::new(DType::BF16, [4])).unwrap();
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    assert!(
        Linear::<Affine>::matmul(
            &cuda,
            &mut batch,
            DType::BF16,
            WeightArithmetic::Rounded,
            &matrix,
            &x,
            &mut out
        )
        .is_err()
    );
}

/// A matrix whose tensors hold another shape than the one it is said to have is refused.
#[test]
#[ignore = "needs a CUDA device"]
fn a_matrix_must_be_the_shape_it_says() {
    let cuda = Cuda::new().unwrap();
    let host = Host::new(4, 64, 4, 64, DType::BF16);
    let AffineTensors::Quantized {
        weight,
        scales,
        biases,
        params,
        ..
    } = host.tensors()
    else {
        unreachable!("quantized")
    };
    let wrong = AffineTensors::Quantized {
        shape: [4, 128],
        weight,
        scales,
        biases,
        params,
    };
    assert!(Linear::<Affine>::matrix(&cuda, &wrong).is_err());
}

/// Each row of a product is the same alone as with others.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_is_the_same_alone_and_with_others() {
    let cuda = Cuda::new().unwrap();
    let host = Host::new(8, 128, 4, 64, DType::BF16);
    let matrix = Linear::<Affine>::matrix(&cuda, &host.tensors()).unwrap();
    let x = floats(3 * 128, 21, 2.0);
    let run = |rows: &[f32]| {
        let input = upload(&cuda, DType::BF16, rows);
        let mut out = cuda
            .alloc(&TensorDesc::new(DType::BF16, [rows.len() / 128 * 8]))
            .unwrap();
        let queue = cuda.new_queue().unwrap();
        let mut batch = queue.batch();
        Linear::<Affine>::matmul(
            &cuda,
            &mut batch,
            DType::BF16,
            WeightArithmetic::Stored,
            &matrix,
            &input,
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        cuda.read_back(&out).unwrap()
    };
    let all = run(&x);
    for (at, row) in x.chunks(128).enumerate() {
        assert_eq!(run(row), all[at * 16..(at + 1) * 16], "row {at}");
    }
}
