//! Rows rounded and packed in blocks of small floats on Metal: the CPU's bytes.

#![cfg(target_os = "macos")]

use std::assert_matches;

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{BlockEncoding, DType, Error, Minifloat, ScaleRule, TensorDesc};
use rheon_layers::base::RoundBlocks;
use rheon_testing::{
    device::{output, shaped as upload},
    values::{around as values, same},
};

use both::{Read, metal};

mod both;

/// The model's encodings: products' inputs, index queries and keys, compressed entries.
fn encodings() -> [BlockEncoding; 3] {
    [
        BlockEncoding::new(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1e-4,
            ScaleRule::PowerUp,
        ),
        BlockEncoding::new(
            Minifloat::E2M1,
            32,
            Minifloat::E8M0,
            6.0 * 2.0_f32.powi(-126),
            ScaleRule::PowerUp,
        ),
        BlockEncoding::new(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            6.0 * 2.0_f32.powi(-9),
            ScaleRule::Nearest,
        ),
    ]
    .map(Result::unwrap)
}

/// Blocks of made-up values of every magnitude, then blocks of the edges: NaN, infinities, both zeros, subnormals, the largest
/// `bf16`, ties between codes, a block of zeros, and a block whose values are at the floor.
fn rows() -> Vec<f32> {
    let mut x: Vec<f32> = (0..64_usize)
        .flat_map(|block| {
            let scale = 2.0_f32.powi(i32::try_from(block % 40).unwrap() - 25);
            values(32, block, scale)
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
        3.389_531_4e38,
        -3.389_531_4e38,
        1.0,
        1.0625,
        1.1875,
        2.5,
        -3.5,
        5.0,
        448.0,
        464.0,
        1e-30,
    ];
    for start in 0..4 {
        x.extend(
            (0..32)
                .map(|i| edges[(start * 7 + i) % edges.len()] * if i % 3 == 0 { 1.0 } else { 0.5 }),
        );
    }
    x.extend([0.0; 32]);
    x.extend([1e-4 * 0.5; 32]);
    x
}

fn rounded<B: Read + RoundBlocks>(
    backend: &B,
    dtype: DType,
    encoding: &BlockEncoding,
    x: &[f32],
) -> Vec<u8> {
    let input = upload(backend, dtype, &[x.len()], x);
    output(backend, &TensorDesc::new(dtype, [x.len()]), |batch, out| {
        backend.round_blocks(batch, dtype, encoding, &input, out)
    })
    .unwrap()
}

fn packed<B: Read + RoundBlocks>(
    backend: &B,
    dtype: DType,
    encoding: &BlockEncoding,
    x: &[f32],
) -> [Vec<u8>; 2] {
    let input = upload(backend, dtype, &[x.len()], x);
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
    [B::read(&codes), scales]
}

#[test]
fn rounded_and_packed_rows_are_the_cpus() {
    let (metal, cpu) = (metal(), Cpu::new());
    let x = rows();
    for encoding in encodings() {
        for dtype in [DType::F32, DType::BF16] {
            let name = format!("{encoding:?}, {dtype:?}");
            let x = &x[..x.len() - x.len() % encoding.block()];
            same(
                &format!("{name}, rounded"),
                &rounded(&metal, dtype, &encoding, x),
                &rounded(&cpu, dtype, &encoding, x),
                dtype,
            );
            let [values, scales] = packed(&metal, dtype, &encoding, x);
            let [want_values, want_scales] = packed(&cpu, dtype, &encoding, x);
            same(&format!("{name}, codes"), &values, &want_values, DType::U8);
            same(&format!("{name}, scales"), &scales, &want_scales, DType::U8);
        }
    }
}

#[test]
fn blocks_metal_cant_reduce_are_refused() {
    let metal = metal();
    let encoding = BlockEncoding::new(
        Minifloat::E4M3,
        64,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    )
    .unwrap();
    let x = upload(&metal, DType::F32, &[64], &[1.0; 64]);
    let got = output(&metal, &TensorDesc::new(DType::F32, [64]), |batch, out| {
        metal.round_blocks(batch, DType::F32, &encoding, &x, out)
    });
    assert_matches!(got, Err(Error::Unsupported(_)));
}
