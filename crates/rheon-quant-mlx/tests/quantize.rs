//! The quantizer: what it writes reads back as the format says, each value within half a level of its own.

use half::bf16;
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_quant_mlx::{AffineParams, AffineWeight};

/// Made-up values of `n`, of every sign and size, and a group of one value repeated.
fn values(n: usize) -> Vec<f32> {
    let mut state = 0x2545_F491_u32;
    let mut values: Vec<f32> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            #[expect(clippy::cast_precision_loss, reason = "made-up values")]
            let unit = state as f32 / u32::MAX as f32;
            (unit - 0.5) * 0.25
        })
        .collect();
    values[..128].fill(0.0625);
    values
}

#[test]
fn quantized_values_read_back_within_half_a_level() {
    let (rows, cols) = (6, 256);
    let values = values(rows * cols);
    for (bits, group) in [(4, 64), (8, 32), (2, 128), (3, 64), (5, 32), (6, 128)] {
        let params = AffineParams::new(bits, group).unwrap();
        let q = params.quantize(&values, cols).unwrap();
        let words: Vec<u8> = q.weight.iter().flat_map(|w| w.to_le_bytes()).collect();
        let half = |v: &[bf16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let (scales, biases) = (half(&q.scales), half(&q.biases));
        let groups = [rows, cols / group];
        let weight = TensorView::new(
            TensorDesc::new(DType::U32, [rows, cols * usize::from(bits) / 32]),
            &words,
        )
        .unwrap();
        let scales_view = TensorView::new(TensorDesc::new(DType::BF16, groups), &scales).unwrap();
        let biases_view = TensorView::new(TensorDesc::new(DType::BF16, groups), &biases).unwrap();
        let read = AffineWeight::new(&weight, &scales_view, &biases_view, params)
            .unwrap()
            .dequantize();
        for (at, (got, want)) in read.iter().zip(&values).enumerate() {
            let scale = q.scales[at / group].to_f32();
            // Half a level, and the bias's rounding where the group is one value.
            let bias_error = (q.biases[at / group].to_f32() - want).abs();
            assert!(
                (got - want).abs() <= scale / 2.0 * 1.001 + bias_error.min(want.abs() / 128.0),
                "{bits} bits, element {at}: {got} for {want}"
            );
        }
        // A group of one value has no range.
        assert_eq!(q.scales[0], bf16::ZERO);
        assert_eq!(
            read[..group].iter().copied().fold(0.0_f32, f32::max),
            0.0625
        );
    }
    assert!(
        AffineParams::new(4, 64)
            .unwrap()
            .quantize(&values[..100], 100)
            .is_err()
    );
}
