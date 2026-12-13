//! Rows rounded, or packed, in blocks of small floats, against the CPU backend's bytes.

use encodings::{BF16_MAX, model_encodings, other_encodings};
use rheon_core::{Backend, BlockEncoding, DType, ReadBack, TensorDesc};
use rheon_layers::base::RoundBlocks;
use rheon_testing::{
    device::{output, upload},
    values::{pattern, within_steps as same},
};

mod encodings;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// The backend checked against the CPU.
type Device = Cuda;

fn device() -> Device {
    Device::new().unwrap()
}

trait Families: Backend + ReadBack + RoundBlocks {}

impl<B> Families for B where B: Backend + ReadBack + RoundBlocks {}

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Values of every size, then blocks of 32 of the edges: NaN, infinities, both zeros, subnormals, the largest `bf16`, ties between
/// codes, values past what E4M3 scales hold, a block of zeros, and a block at the floor.
fn edges() -> Vec<f32> {
    let mut x: Vec<f32> = (0..32_i32)
        .flat_map(|block| {
            let scale = 2_f32.powi(block % 40 - 25);
            pattern(48, u32::try_from(block).unwrap())
                .into_iter()
                .map(move |v| v * scale)
        })
        .collect();
    let edges = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x0040_0000),
        BF16_MAX,
        -BF16_MAX,
        1.0,
        1.0625,
        1.1875,
        2.5,
        -3.5,
        5.0,
        448.0,
        464.0,
        3072.0,
        1e-30,
    ];
    for start in 0..4 {
        x.extend(
            (0..48)
                .map(|i| edges[(start * 7 + i) % edges.len()] * if i % 3 == 0 { 1.0 } else { 0.5 }),
        );
    }
    x.extend([0.0; 48]);
    x.extend([1e-4 * 0.5; 48]);
    x
}

fn rounded<B: Families>(backend: &B, dtype: DType, encoding: &BlockEncoding, x: &[f32]) -> Vec<u8> {
    let input = upload(backend, dtype, x);
    output(backend, &TensorDesc::new(dtype, [x.len()]), |batch, out| {
        backend.round_blocks(batch, dtype, encoding, &input, out)
    })
    .unwrap()
}

fn packed<B: Families>(
    backend: &B,
    dtype: DType,
    encoding: &BlockEncoding,
    x: &[f32],
) -> [Vec<u8>; 2] {
    let input = upload(backend, dtype, x);
    let (values, scales) = encoding.packed(x.len()).unwrap();
    let mut codes = backend
        .alloc(&TensorDesc::new(DType::U8, [values]))
        .unwrap();
    let scales = output(
        backend,
        &TensorDesc::new(DType::U8, [scales]),
        |batch, scales| backend.pack_blocks(batch, dtype, encoding, &input, &mut codes, scales),
    )
    .unwrap();
    [backend.read_back(&codes).unwrap(), scales]
}

#[test]
#[ignore = "needs a CUDA device"]
fn rounded_and_packed_rows_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let x = edges();
    for encoding in model_encodings().into_iter().chain(other_encodings()) {
        for dtype in TYPES {
            let name = format!("{encoding:?}, {dtype:?}");
            let x = &x[..x.len() - x.len() % encoding.block()];
            let want = rounded(&cpu, dtype, &encoding, x);
            assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
            same(
                dtype,
                &rounded(&device, dtype, &encoding, x),
                &want,
                0,
                &format!("{name}, rounded"),
            );
            let [values, scales] = packed(&device, dtype, &encoding, x);
            let [want_values, want_scales] = packed(&cpu, dtype, &encoding, x);
            assert_eq!(values, want_values, "{name}, codes");
            assert_eq!(scales, want_scales, "{name}, scales");
        }
    }
}
