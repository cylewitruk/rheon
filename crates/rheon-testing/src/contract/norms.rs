//! Norms of rows, whose sums are in an order fixed by the width alone: a row's bytes are the same alone as among others, on values whose
//! sums round otherwise when added in another order.

use rheon_core::{DType, ReadBack, Result};
use rheon_layers::base::{LayerNorm, NormParams, RmsNorm, RmsNormOnce};

use crate::device::{noise, read_bytes, run, shaped, upload};

/// Rows of a call; widths in one pass, and past one, on the backends that tell them apart.
const ROWS: usize = 9;
const WIDTHS: [usize; 3] = [37, 576, 5000];

/// `rows` rows of `width` values about `offset`, of mixed signs, spread from 2⁻¹² to 2¹² past it: their squares and sums round
/// otherwise when added in another order.
fn sensitive(rows: usize, width: usize, offset: f32) -> Vec<f32> {
    (0..rows * width)
        .map(|i| {
            let (row, at) = (i / width, i % width);
            let sign = if (at * 5 + row) % 3 == 0 { -1.0 } else { 1.0 };
            let exponent = i32::try_from((at * 7 + row * 3) % 24).unwrap() - 12;
            let fraction = f32::from(u16::try_from((at * 37 + row * 11) % 97).unwrap()) / 97.0;
            offset + sign * (1.0 + fraction) * 2_f32.powi(exponent)
        })
        .collect()
}

/// A weight of `width` values near one.
fn weight(width: usize) -> Vec<f32> {
    (0..width)
        .map(|at| 0.75 + f32::from(u16::try_from(at % 13).unwrap()) / 26.0)
        .collect()
}

/// The bytes of `norm` over `x`, a call of each of `calls` rows in turn.
fn normed<B: ReadBack>(
    backend: &B,
    p: &NormParams,
    x: &[f32],
    calls: &[usize],
    norm: &impl Fn(&B, &mut B::Batch, &NormParams, &B::Buffer, &mut B::Buffer) -> Result<()>,
) -> Vec<u8> {
    let mut all = Vec::new();
    let mut at = 0;
    for &rows in calls {
        let input = shaped(
            backend,
            p.dtype,
            &[rows, p.width],
            &x[at * p.width..(at + rows) * p.width],
        );
        let mut out = noise(backend, p.rows(rows).byte_len());
        run(backend, |batch| norm(backend, batch, p, &input, &mut out)).unwrap();
        all.extend(read_bytes(backend, &out));
        at += rows;
    }
    all
}

/// Asserts that `norm` gives each row of values about `offset` the bytes it gives it among all rows of one call: alone, and in calls of
/// a few. Its weights, if it has them, are `groups` rows that the rows take in turn, so calls start at a multiple of them.
fn same_alone<B: ReadBack>(
    backend: &B,
    offset: f32,
    groups: usize,
    norm: impl Fn(&B, &mut B::Batch, &NormParams, &B::Buffer, &mut B::Buffer) -> Result<()>,
) {
    let calls: [&[usize]; 2] = if groups == 1 {
        [&[1; ROWS], &[2, 4, 3]]
    } else {
        [&[3; 3], &[6, 3]]
    };
    for dtype in [DType::F32, DType::BF16] {
        for width in WIDTHS {
            let p = NormParams {
                dtype,
                width,
                eps: 1e-6,
            };
            let x = sensitive(ROWS, width, offset);
            let whole = normed(backend, &p, &x, &[ROWS], &norm);
            for calls in calls {
                let apart = normed(backend, &p, &x, calls, &norm);
                assert_eq!(apart, whole, "{dtype:?}, {width} wide, calls of {calls:?}");
            }
        }
    }
}

/// A norm that rounds twice gives a row its bytes alone.
pub fn rms_norms_are_the_same_alone_and_among_others<B: RmsNorm + ReadBack>(backend: &B) {
    same_alone(backend, 0.0, 1, |b, batch, p, x, out| {
        let weight = upload(b, DType::F32, &weight(p.width));
        b.rms_norm(batch, p, &weight, x, out)
    });
}

/// A norm that rounds once gives a row its bytes alone: without a weight, and with one.
pub fn rms_norms_once_are_the_same_alone_and_among_others<B: RmsNormOnce + ReadBack>(backend: &B) {
    same_alone(backend, 0.0, 1, |b, batch, p, x, out| {
        b.rms_norm_once(batch, p, None, x, out)
    });
    same_alone(backend, 0.0, 1, |b, batch, p, x, out| {
        let weight = upload(b, DType::F32, &weight(p.width));
        b.rms_norm_once(batch, p, Some(&weight), x, out)
    });
}

/// A norm that rounds once gives a row its bytes alone with a row of weights for each of three groups, where the backend takes them.
pub fn grouped_rms_norms_once_are_the_same_alone_and_among_others<B: RmsNormOnce + ReadBack>(
    backend: &B,
) {
    same_alone(backend, 0.0, 3, |b, batch, p, x, out| {
        let weights = upload(b, DType::F32, &weight(3 * p.width));
        b.rms_norm_once(batch, p, Some(&weights), x, out)
    });
}

/// A layer norm gives a row its bytes alone, of values about a mean away from zero, with a bias and without.
pub fn layer_norms_are_the_same_alone_and_among_others<B: LayerNorm + ReadBack>(backend: &B) {
    for biased in [false, true] {
        same_alone(backend, 3.0, 1, |b, batch, p, x, out| {
            let weight = upload(b, DType::F32, &weight(p.width));
            let bias = biased.then(|| upload(b, DType::F32, &sensitive(1, p.width, 0.0)));
            b.layer_norm(batch, p, &weight, bias.as_ref(), x, out)
        });
    }
}
