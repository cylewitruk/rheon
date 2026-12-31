//! Rows rounded, or packed, in blocks of small floats, against the CPU's bytes; and the encodings tests round with.

use rheon_core::{BlockEncoding, DType, Minifloat, ReadBack, ScaleRule, TensorDesc};
use rheon_layers::base::RoundBlocks;

use super::Pair;
use crate::{
    device::{output, read_bytes as read, shaped as upload},
    values::{TYPES, around, pattern, same},
};

/// Declares the tests of [`ops::blocks`]($crate::ops::blocks) on the [`Pair`]($crate::ops::Pair) an expression gives, each with the
/// attributes after it.
#[macro_export]
macro_rules! blocks_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::blocks]:
            rounded_and_packed_rows_are_the_cpus,
        }
    };
}

/// Declares the tests of [`ops::blocks`]($crate::ops::blocks) of encodings beside a model's, blocks of 8 and 48 among them, on the
/// [`Pair`]($crate::ops::Pair) an expression gives, each with the attributes after it.
#[macro_export]
macro_rules! other_blocks_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::blocks]:
            rows_of_other_encodings_are_the_cpus,
        }
    };
}

/// The largest `bf16`.
pub const BF16_MAX: f32 = 3.389_531_4e38;

fn encoding(
    element: Minifloat,
    block: usize,
    scale: Minifloat,
    floor: f32,
    rule: ScaleRule,
) -> BlockEncoding {
    BlockEncoding::new(element, block, scale, floor, rule).unwrap()
}

/// A model's encodings: products' inputs and window rows, index keys, compressed entries.
pub fn model_encodings() -> [BlockEncoding; 3] {
    [
        encoding(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1e-4,
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E2M1,
            32,
            Minifloat::E8M0,
            6.0 * 2_f32.powi(-126),
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            6.0 * 2_f32.powi(-9),
            ScaleRule::Nearest,
        ),
    ]
}

/// Others the constructor allows: E4M3 scales by either rule, so that a scale past 448 is clamped; blocks of 8 and of 48.
pub fn other_encodings() -> [BlockEncoding; 3] {
    [
        encoding(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            1e-4,
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E4M3,
            48,
            Minifloat::E4M3,
            1e-3,
            ScaleRule::Nearest,
        ),
        encoding(
            Minifloat::E2M1,
            8,
            Minifloat::E8M0,
            1e-6,
            ScaleRule::PowerUp,
        ),
    ]
}

/// Blocks of `width` made-up values of every magnitude, then blocks of the edges: NaN, infinities, both zeros, subnormals, the
/// largest `bf16`, ties between codes, a block of zeros, and a block at the floor; values past what E4M3 scales hold if `past`.
fn rows(
    width: usize,
    made: impl Fn(usize, usize, f32) -> Vec<f32>,
    blocks: usize,
    past: bool,
) -> Vec<f32> {
    let mut x: Vec<f32> = (0..blocks)
        .flat_map(|block| {
            let scale = 2_f32.powi(i32::try_from(block % 40).unwrap() - 25);
            made(width, block, scale)
        })
        .collect();
    let mut edges = vec![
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
        1e-30,
    ];
    if past {
        edges.insert(edges.len() - 1, 3072.0);
    }
    for start in 0..4 {
        x.extend(
            (0..width)
                .map(|i| edges[(start * 7 + i) % edges.len()] * if i % 3 == 0 { 1.0 } else { 0.5 }),
        );
    }
    x.extend(vec![0.0; width]);
    x.extend(vec![1e-4 * 0.5; width]);
    x
}

/// Values on a grid around zero, in blocks of 32.
fn around_rows() -> Vec<f32> {
    rows(32, around, 64, false)
}

/// Values of every sign and size, in blocks of 48.
fn patterned_rows() -> Vec<f32> {
    let made = |width, block, scale| {
        let values = pattern(width, u32::try_from(block).unwrap());
        values.into_iter().map(|v| v * scale).collect()
    };
    rows(48, made, 32, true)
}

fn rounded<B: ReadBack + RoundBlocks>(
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

fn packed<B: ReadBack + RoundBlocks>(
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
    [read(backend, &codes), scales]
}

/// Rows of `encodings`, of each of `rows`, rounded and packed: the CPU's bytes, and not all zero.
fn of_encodings<D, C>(pair: &Pair<D, C>, encodings: &[BlockEncoding], rows: &[Vec<f32>])
where
    D: ReadBack + RoundBlocks,
    C: ReadBack + RoundBlocks,
{
    for x in rows {
        for encoding in encodings {
            for dtype in TYPES {
                let name = format!("{encoding:?}, {dtype:?}, {} values", x.len());
                let x = &x[..x.len() - x.len() % encoding.block()];
                let want = rounded(&pair.cpu, dtype, encoding, x);
                assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
                let got = rounded(&pair.device, dtype, encoding, x);
                same(&format!("{name}, rounded"), &got, &want, dtype);

                let [values, scales] = packed(&pair.device, dtype, encoding, x);
                let [want_values, want_scales] = packed(&pair.cpu, dtype, encoding, x);
                same(&format!("{name}, codes"), &values, &want_values, DType::U8);
                same(&format!("{name}, scales"), &scales, &want_scales, DType::U8);
            }
        }
    }
}

/// A model's encodings, of rows of values of every size and of the edges.
pub fn rounded_and_packed_rows_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + RoundBlocks,
    C: ReadBack + RoundBlocks,
{
    let encodings = model_encodings();
    of_encodings(pair, &encodings, &[around_rows(), patterned_rows()]);

    // At scale 15/64 the exact quotients are halfway between E2M1 codes.
    // Multiplying by an approximate reciprocal can break ties in either direction.
    let ties = [6.0, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, 5.0];
    let row = ties
        .into_iter()
        .flat_map(|v| [v, -v])
        .map(|v| v * (15.0 / 64.0))
        .collect();
    let nearest = encodings
        .into_iter()
        .find(|encoding| {
            encoding.element() == Minifloat::E2M1
                && encoding.block() == ties.len() * 2
                && encoding.scale() == Minifloat::E4M3
                && encoding.rule() == ScaleRule::Nearest
        })
        .expect("the tie fixture requires 16 E2M1 values with a nearest E4M3 scale");
    of_encodings(pair, &[nearest], &[row]);
}

/// Encodings beside a model's, of rows of values of every size and of the edges.
pub fn rows_of_other_encodings_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + RoundBlocks,
    C: ReadBack + RoundBlocks,
{
    of_encodings(pair, &other_encodings(), &[patterned_rows()]);
}
