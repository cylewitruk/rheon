//! Products and embeddings of matrices in MLX's affine format, against the CPU backend's bytes.

use crate::{Affine, AffineParams, AffineTensors};
use rheon_core::{
    Backend, Completion as _, DType, Queue as _, ReadBack, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_layers::base::{BiasedLinear, Embedding, GroupedLinear, GroupedLinearTransposed, Linear};
use rheon_testing::{
    device::{output, upload},
    values::{bytes, group_of},
};

/// Operations shared by the device and its reference.
pub trait Families:
    Backend
    + ReadBack
    + Linear<Affine>
    + BiasedLinear<Affine>
    + Embedding<Affine>
    + GroupedLinearTransposed<Affine>
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + Linear<Affine>
        + BiasedLinear<Affine>
        + Embedding<Affine>
        + GroupedLinearTransposed<Affine>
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
        Self::seeded(rows, cols, bits, group, scale_type, 0)
    }

    /// The same, of other values for each `seed`.
    fn seeded(
        rows: usize,
        cols: usize,
        bits: u8,
        group: usize,
        scale_type: DType,
        seed: u32,
    ) -> Self {
        let words = rows * cols * usize::from(bits) / 32;
        let groups = rows * cols / group;
        Self {
            weight: noise(words, 3 + seed)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
            scales: bytes(scale_type, &floats(groups, 5 + seed, 0.05)),
            biases: bytes(scale_type, &floats(groups, 7 + seed, 0.5)),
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

/// Compare products and embeddings with the CPU byte for byte.
///
/// # Panics
///
/// If the backend violates the contract or a fixture cannot run.
pub fn products_and_embeddings_equal_the_cpus_bytes(device: &impl Families, cpu: &impl Families) {
    for bits in [1, 2, 3, 4, 5, 6, 8] {
        for group in [32, 64, 128] {
            for scale_type in [DType::F32, DType::BF16, DType::F16] {
                let host = Host::new(4, 256, bits, group, scale_type);
                for dtype in [DType::F32, DType::BF16] {
                    let what =
                        format!("{bits} bits, groups of {group}, {scale_type:?} scales, {dtype:?}");
                    for kind in 0..3 {
                        assert_eq!(
                            product(device, &host, dtype, WeightArithmetic::Stored, kind),
                            product(cpu, &host, dtype, WeightArithmetic::Stored, kind),
                            "{what}, product {kind}"
                        );
                    }
                    if scale_type == DType::BF16 && dtype == DType::BF16 {
                        for kind in 0..3 {
                            assert_eq!(
                                product(device, &host, dtype, WeightArithmetic::Rounded, kind),
                                product(cpu, &host, dtype, WeightArithmetic::Rounded, kind),
                                "{what}, rounded product {kind}"
                            );
                        }
                    }
                    assert_eq!(
                        embed(device, &host, dtype),
                        embed(cpu, &host, dtype),
                        "{what}, embedding"
                    );
                }
            }
        }
    }
}

/// Rounded weights need bf16 scales and activations.
///
/// # Panics
///
/// If the backend violates the contract or a fixture cannot run.
pub fn rounded_weights_need_bf16_scales_and_activations(device: &impl Families) {
    let host = Host::new(4, 64, 4, 64, DType::F32);
    let matrix = Linear::<Affine>::matrix(device, &host.tensors()).unwrap();
    let x = upload(device, DType::BF16, &[0.5; 64]);
    let mut out = device.alloc(&TensorDesc::new(DType::BF16, [4])).unwrap();
    let queue = device.new_queue().unwrap();
    let mut batch = queue.batch();
    assert!(
        Linear::<Affine>::matmul(
            device,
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
///
/// # Panics
///
/// If the backend violates the contract or a fixture cannot run.
pub fn a_matrix_must_be_the_shape_it_says(device: &impl Families) {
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
    assert!(Linear::<Affine>::matrix(device, &wrong).is_err());
}

/// Each row of a product is the same alone as with others.
///
/// # Panics
///
/// If the backend violates the contract or a fixture cannot run.
pub fn a_row_is_the_same_alone_and_with_others(device: &impl Families) {
    let host = Host::new(8, 128, 4, 64, DType::BF16);
    let matrix = Linear::<Affine>::matrix(device, &host.tensors()).unwrap();
    let x = floats(3 * 128, 21, 2.0);
    let run = |rows: &[f32]| {
        let input = upload(device, DType::BF16, rows);
        let mut out = device
            .alloc(&TensorDesc::new(DType::BF16, [rows.len() / 128 * 8]))
            .unwrap();
        let queue = device.new_queue().unwrap();
        let mut batch = queue.batch();
        Linear::<Affine>::matmul(
            device,
            &mut batch,
            DType::BF16,
            WeightArithmetic::Stored,
            &matrix,
            &input,
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        device.read_back(&out).unwrap()
    };
    let all = run(&x);
    for (at, row) in x.chunks(128).enumerate() {
        assert_eq!(run(row), all[at * 16..(at + 1) * 16], "row {at}");
    }
}

/// The products of `x`'s groups, `[rows, groups, cols]`, with the matrices of `hosts`, one a group: `[rows, groups, outputs]`; or
/// if `transposed`, `[rows, groups, outputs]` into `[rows, groups, cols]`.
fn grouped<B: Families>(
    backend: &B,
    hosts: &[Host],
    dtype: DType,
    transposed: bool,
    x: &[f32],
) -> Vec<u8> {
    let matrices: Vec<_> = (hosts.iter())
        .map(|host| Linear::<Affine>::matrix(backend, &host.tensors()).unwrap())
        .collect();
    let [from, to] = ends(&hosts[0], transposed);
    let rows = x.len() / (hosts.len() * from);
    let input = upload(backend, dtype, x);
    let desc = TensorDesc::new(dtype, [rows, hosts.len() * to]);
    output(backend, &desc, |batch, out| {
        let grouped = if transposed {
            GroupedLinearTransposed::<Affine>::matmul_grouped_transposed
        } else {
            GroupedLinear::<Affine>::matmul_grouped
        };
        let stored = WeightArithmetic::Stored;
        grouped(backend, batch, dtype, stored, &matrices, &input, out)
    })
    .unwrap()
}

/// The widths of a product's rows with `host`'s matrix, `[inputs, outputs]`, or of a transposed one's.
const fn ends(host: &Host, transposed: bool) -> [usize; 2] {
    if transposed {
        [host.rows, host.cols]
    } else {
        [host.cols, host.rows]
    }
}

/// Groups of one row and of several, each of its own matrix, whose kernel takes rows one after another, forward and transposed: the
/// CPU's bytes, and each group's rows those of its own matrix's product.
///
/// # Panics
///
/// If the backend violates the contract or a fixture cannot run.
pub fn grouped_products_are_each_groups_own(device: &impl Families, cpu: &impl Families) {
    let (outputs, cols) = (8, 128);
    let hosts: Vec<Host> = (0..3)
        .map(|g| Host::seeded(outputs, cols, 4, 64, DType::BF16, 10 * g))
        .collect();
    assert_ne!(hosts[0].weight, hosts[1].weight);
    let groups = hosts.len();
    for (dtype, transposed) in [DType::F32, DType::BF16]
        .into_iter()
        .flat_map(|dtype| [(dtype, false), (dtype, true)])
    {
        let [from, to] = ends(&hosts[0], transposed);
        let width = to * dtype.size_bytes();
        for rows in [1, 2, 5] {
            let name = format!("{dtype:?}, {transposed}, {rows} rows");
            let x = floats(rows * groups * from, 17, 2.0);
            let want = grouped(cpu, &hosts, dtype, transposed, &x);
            assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
            let got = grouped(device, &hosts, dtype, transposed, &x);
            assert_eq!(got, want, "{name}");
            for (group, host) in hosts.iter().enumerate() {
                let matrix = Linear::<Affine>::matrix(device, &host.tensors()).unwrap();
                let own = upload(device, dtype, &group_of(&x, from, groups, group));
                let desc = TensorDesc::new(dtype, [rows, to]);
                let own = output(device, &desc, |batch, out| {
                    let alone = if transposed {
                        Linear::<Affine>::matmul_transposed
                    } else {
                        Linear::<Affine>::matmul
                    };
                    alone(
                        device,
                        batch,
                        dtype,
                        WeightArithmetic::Stored,
                        &matrix,
                        &own,
                        out,
                    )
                })
                .unwrap();
                assert_eq!(
                    group_of(&got, width, groups, group),
                    own,
                    "{name}, group {group}"
                );
            }
        }
    }
}
