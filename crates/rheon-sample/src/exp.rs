//! rheon's portable `exp` in `f32`: one implementation, used unchanged on every device, so that sampled picks don't depend on a
//! platform's math library. Cody and Waite's reduction by ln 2 in two parts, then a polynomial (Cephes' `expf`), then scaling by a
//! power of two in two steps so that subnormal results round once.

/// `e^x` in `f32`, within one ulp of the exact value.
#[expect(clippy::many_single_char_names, reason = "the reduction's usual names")]
pub fn exp(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    if x.is_nan() {
        return x;
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    let k = (x * LOG2E).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let r2 = r * r;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let y = p * r2 + r + 1.0;
    #[expect(clippy::cast_possible_truncation, reason = "k is in [-150, 128]")]
    let k = k as i32;
    // 2^k in two steps, each a normal power of two, so a subnormal result rounds only at the last.
    let half = k / 2;
    y * power_of_two(half) * power_of_two(k - half)
}

fn power_of_two(k: i32) -> f32 {
    #[expect(
        clippy::cast_sign_loss,
        reason = "a biased exponent of a normal number"
    )]
    f32::from_bits(((k + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance in ulps between `got` and the exact `want`, at `got`'s scale.
    fn ulps(got: f32, want: f64) -> f64 {
        let ulp = f64::from(f32::from_bits(got.to_bits() + 1)) - f64::from(got);
        ((f64::from(got) - want) / ulp.max(f64::from(f32::from_bits(1)))).abs()
    }

    #[test]
    fn it_is_within_one_ulp_over_the_range_a_softmax_uses() {
        let mut worst = 0.0_f64;
        let mut x = -103.9_f32;
        while x <= 0.0 {
            let got = exp(x);
            worst = worst.max(ulps(got, f64::from(x).exp()));
            x += 0.000_731;
        }
        assert!(worst <= 1.0, "worst {worst} ulps");
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-200.0), 0.0);
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
        assert!(exp(f32::NAN).is_nan());
    }
}
