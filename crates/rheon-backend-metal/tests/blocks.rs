//! Rows rounded and packed in blocks of small floats on Metal: the CPU's bytes; and blocks it can't reduce.

#![cfg(target_os = "macos")]

use std::assert_matches;

use both::{metal, pair};
use rheon_core::{BlockEncoding, DType, Error, Minifloat, ScaleRule, TensorDesc};
use rheon_layers::base::RoundBlocks as _;
use rheon_testing::{
    blocks_ops,
    device::{output, shaped as upload},
};

mod both;

blocks_ops!(pair());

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
