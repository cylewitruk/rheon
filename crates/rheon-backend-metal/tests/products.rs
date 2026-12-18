//! Products with a bias, and a route's logits, against the CPU's.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, DenseMatrix, TensorDesc, TensorView, WeightArithmetic};
use rheon_layers::{
    base::{BiasedLinear, Linear},
    moe::RouteSteps,
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
use rheon_testing::{
    device::{output, shaped as upload},
    values::{around as values, bytes, floats, near_largest as near},
};

use both::{Read, metal};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// A matrix's tensors, quantized in groups of 32 if it has `bits`.
struct Tensors {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    shape: [usize; 2],
    dtype: DType,
    bits: Option<u8>,
}

impl Tensors {
    #[expect(clippy::cast_precision_loss, reason = "small sizes")]
    fn new(dtype: DType, [outputs, inputs]: [usize; 2], bits: Option<u8>) -> Self {
        let most = 2.0 / (inputs as f32).sqrt();
        let Some(width) = bits else {
            let weight = bytes(dtype, &values(outputs * inputs, 3, most));
            return Self {
                weight,
                scales: Vec::new(),
                biases: Vec::new(),
                shape: [outputs, inputs],
                dtype,
                bits,
            };
        };
        let words: Vec<u8> = (0..outputs * inputs * usize::from(width) / 32)
            .flat_map(|i| {
                u32::try_from((i * 2_654_435_761) % (1 << 32))
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        let groups = outputs * inputs / 32;
        Self {
            weight: words,
            scales: bytes(
                dtype,
                &values(groups, 5, most / 8.0)
                    .iter()
                    .map(|s| s.abs() + most / 64.0)
                    .collect::<Vec<_>>(),
            ),
            biases: bytes(dtype, &values(groups, 6, most)),
            shape: [outputs, inputs],
            dtype,
            bits,
        }
    }

    fn tensors(&self) -> AffineTensors<'_> {
        let [outputs, inputs] = self.shape;
        let view = |dtype, shape: &[usize], bytes| {
            TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
        };
        let Some(bits) = self.bits else {
            return AffineTensors::Dense(
                DenseMatrix::new(view(self.dtype, &[outputs, inputs], &self.weight))
                    .unwrap()
                    .into(),
            );
        };
        let words = inputs * usize::from(bits) / 32;
        AffineTensors::Quantized {
            shape: self.shape,
            weight: view(DType::U32, &[outputs, words], &self.weight),
            scales: view(self.dtype, &[outputs, inputs / 32], &self.scales),
            biases: view(self.dtype, &[outputs, inputs / 32], &self.biases),
            params: AffineParams::new(bits, 32).unwrap(),
        }
    }
}

fn biased<B: Read + BiasedLinear<Affine>>(
    backend: &B,
    tensors: &Tensors,
    arithmetic: WeightArithmetic,
    rows: usize,
) -> Vec<u8> {
    let [outputs, inputs] = tensors.shape;
    let dtype = tensors.dtype;
    let matrix = Linear::<Affine>::matrix(backend, &tensors.tensors()).unwrap();
    let bias = upload(backend, DType::F32, &[outputs], &values(outputs, 7, 0.5));
    let x = upload(
        backend,
        dtype,
        &[rows, inputs],
        &values(rows * inputs, rows, 1.0),
    );
    output(
        backend,
        &TensorDesc::new(dtype, [rows, outputs]),
        |batch, out| backend.matmul_biased(batch, dtype, arithmetic, &matrix, &bias, &x, out),
    )
    .unwrap()
}

#[test]
fn products_with_a_bias_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for bits in [None, Some(4), Some(3), Some(5), Some(6)] {
            // Widths of 8s, and one past a step of the products.
            for shape in [[5, 64], [33, 2112]] {
                let tensors = Tensors::new(dtype, shape, bits);
                let arithmetics = if bits.is_some() && dtype == DType::BF16 {
                    vec![WeightArithmetic::Stored, WeightArithmetic::Rounded]
                } else {
                    vec![WeightArithmetic::Stored]
                };
                for arithmetic in arithmetics {
                    for rows in [1, 3, 9] {
                        let name = format!(
                            "{dtype:?}, {shape:?}, bits {bits:?}, {arithmetic:?}, {rows} rows"
                        );
                        let [got, want] = [
                            biased(&metal, &tensors, arithmetic, rows),
                            biased(&cpu, &tensors, arithmetic, rows),
                        ]
                        .map(|b| floats(dtype, &b));
                        near(
                            &name,
                            &got,
                            &want,
                            if dtype == DType::F32 {
                                1e-5
                            } else {
                                1.0 / 128.0
                            },
                        );
                    }
                }
            }
        }
    }
}

fn logits<B: Read + RouteSteps>(
    backend: &B,
    [from, to]: [DType; 2],
    [experts, hidden]: [usize; 2],
    x: &[f32],
    biased: bool,
) -> Vec<u8> {
    let rows = x.len() / hidden;
    let matrix = upload(
        backend,
        DType::F32,
        &[experts, hidden],
        &values(experts * hidden, 1, 0.1),
    );
    let bias = biased.then(|| upload(backend, DType::F32, &[experts], &values(experts, 2, 0.2)));
    let x = upload(backend, from, &[rows, hidden], x);
    output(
        backend,
        &TensorDesc::new(to, [rows, experts]),
        |batch, out| backend.logits(batch, [from, to], hidden, &matrix, bias.as_ref(), &x, out),
    )
    .unwrap()
}

#[test]
fn route_logits_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for types in [
        [DType::BF16, DType::BF16],
        [DType::BF16, DType::F32],
        [DType::F32, DType::F32],
    ] {
        for [experts, hidden, rows] in [[8, 64, 1], [256, 2048, 1], [256, 2048, 5], [7, 37, 2]] {
            let x = values(rows * hidden, rows, 2.0);
            for biased in [false, true] {
                let name = format!(
                    "{types:?}, {experts} experts, {hidden} wide, {rows} rows, bias {biased}"
                );
                let sizes = [experts, hidden];
                let [got, want] = [
                    logits(&metal, types, sizes, &x, biased),
                    logits(&cpu, types, sizes, &x, biased),
                ]
                .map(|b| floats(types[1], &b));
                near(
                    &name,
                    &got,
                    &want,
                    if types[1] == DType::F32 {
                        1e-5
                    } else {
                        1.0 / 128.0
                    },
                );
            }
        }
    }
}

#[test]
fn a_rows_logits_do_not_depend_on_the_others() {
    let metal = metal();
    let (types, sizes) = ([DType::BF16, DType::BF16], [256, 2048]);
    let x = values(9 * 2048, 4, 2.0);
    let all = logits(&metal, types, sizes, &x, true);
    for rows in 1..9 {
        let some = logits(&metal, types, sizes, &x[..rows * 2048], true);
        assert_eq!(&all[..some.len()], some.as_slice(), "{rows} rows");
    }
}
