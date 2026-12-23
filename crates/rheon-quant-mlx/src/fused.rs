//! Reference order for a four-bit affine product with fused scale and bias.
//! An output's inputs are dealt to 32 lanes. In a whole tile (inputs of 256s, outputs of 8s) a lane takes eight inputs at a
//! time, each divided by where its weight lies in its word, and fuses them with the word's values, its group's scale and bias;
//! elsewhere it takes every 32nd input, its weight's value made first. The lanes are then added neighbours first.

pub mod task;

/// Lanes of an output.
pub const LANES: usize = 32;
/// Inputs a lane takes at a time in a whole tile.
pub const VALUES: usize = 8;
/// Inputs the lanes take together in a whole tile.
pub const BLOCK: usize = VALUES * LANES;
/// Terms of a lane's eight inputs in a whole tile: each as it is used, then their sum.
pub const TERMS: usize = VALUES + 1;

/// Whether a 4-bit matrix of `rows` outputs and `cols` inputs is in whole tiles.
pub const fn tiled(rows: usize, cols: usize) -> bool {
    cols.is_multiple_of(BLOCK) && rows.is_multiple_of(8)
}

/// A lane's eight inputs as a tile uses them: `v0, v1/16, v2/256, v3/4096, v4, v5/16, v6/256, v7/4096`, then their sum.
///
/// # Panics
///
/// If `v` holds fewer than eight.
pub fn terms(v: &[f32]) -> [f32; TERMS] {
    let sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    [
        v[0],
        v[1] * (1.0 / 16.0),
        v[2] * (1.0 / 256.0),
        v[3] * (1.0 / 4096.0),
        v[4],
        v[5] * (1.0 / 16.0),
        v[6] * (1.0 / 256.0),
        v[7] * (1.0 / 4096.0),
        sum,
    ]
}

/// One lane's step of a tile: its eight weights in `word`, low half first, its `terms`, and its group's scale and bias, added to `r`.
pub fn lane_step(word: u32, terms: &[f32; TERMS], (scale, bias): (f32, f32), r: f32) -> f32 {
    let (p, q) = (word & 0xffff, word >> 16);
    #[expect(clippy::cast_precision_loss, reason = "16 bits at most")]
    let w = |bits: u32| bits as f32;
    let mut total = terms[0] * w(p & 0x000f);
    total = terms[1].mul_add(w(p & 0x00f0), total);
    total = terms[2].mul_add(w(p & 0x0f00), total);
    total = terms[3].mul_add(w(p & 0xf000), total);
    total = terms[4].mul_add(w(q & 0x000f), total);
    total = terms[5].mul_add(w(q & 0x00f0), total);
    total = terms[6].mul_add(w(q & 0x0f00), total);
    total = terms[7].mul_add(w(q & 0xf000), total);
    scale.mul_add(total, terms[8].mul_add(bias, r))
}

/// The lanes added neighbours first (`xor` 1, 2, 4, 8, then 16): lane 0's sum.
pub fn lanes_sum(lanes: [f32; LANES]) -> f32 {
    let mut lanes = lanes;
    for mask in [1, 2, 4, 8, 16] {
        let before = lanes;
        for (lane, v) in lanes.iter_mut().enumerate() {
            *v = before[lane] + before[lane ^ mask];
        }
    }
    lanes[0]
}

/// Output `output` of a 4-bit matrix of `cols` inputs in groups of `group`, not rounded: its packed values are `weight`, its groups'
/// scales and biases `pair` of each group, counting every group of the matrix in order, and its input `x`. `tiled` says whether the
/// matrix is in whole tiles ([`tiled`]).
///
/// # Panics
///
/// If `weight` or `x` is shorter than the matrix says.
pub fn output(
    weight: &[u8],
    (cols, group, tiled): (usize, usize, bool),
    pair: impl Fn(usize) -> (f32, f32),
    x: &[f32],
    output: usize,
) -> f32 {
    let (width, groups) = (cols / 2, cols / group);
    let row = &weight[output * width..][..width];
    let mut lanes = [0_f32; LANES];
    if tiled {
        let per = group / VALUES;
        for step in 0..cols / BLOCK {
            for (lane, r) in lanes.iter_mut().enumerate() {
                let at = step * BLOCK + lane * VALUES;
                let word =
                    u32::from_le_bytes(row[at / 2..at / 2 + 4].try_into().expect("four bytes"));
                let pair = pair(output * groups + step * (BLOCK / group) + lane / per);
                *r = lane_step(word, &terms(&x[at..at + VALUES]), pair, *r);
            }
        }
    } else {
        for (lane, r) in lanes.iter_mut().enumerate() {
            for at in (lane..cols).step_by(LANES) {
                let (scale, bias) = pair(output * groups + at / group);
                let byte = row[at / 2];
                let value = f32::from(if at.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    byte >> 4
                });
                *r = x[at].mul_add(scale.mul_add(value, bias), *r);
            }
        }
    }
    lanes_sum(lanes)
}

#[cfg(test)]
mod tests {
    use super::{lane_step, terms};

    /// The tiled order pairs inputs and adds the bias to the previous accumulator first.
    #[test]
    fn tiled_order() {
        // At this magnitude either sign loses the unit before the two pairs cancel.
        let large = 67_108_864.0;
        let paired = terms(&[large, 1.0, -large, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(paired[8].to_bits(), 0.0_f32.to_bits());

        let unit = terms(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let value = lane_step(1, &unit, (1.0, -large), large);
        assert_eq!(value.to_bits(), 1.0_f32.to_bits());

        // Distinct inputs bind each nibble to its position: 2 × (1² + … + 8²) − 36 + 3.
        let inputs = terms(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let value = lane_step(0x8765_4321, &inputs, (2.0, -1.0), 3.0);
        assert_eq!(value.to_bits(), 375.0_f32.to_bits());
    }
}
