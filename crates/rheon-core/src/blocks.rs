//! Rows of floats rounded, or stored, in blocks of small floats, each block with a scale of its own.

use crate::{Error, Result};

/// An invalid block encoding or a row that does not fit it.
#[derive(Debug, thiserror::Error)]
pub enum BlockError {
    /// Packed codes do not fill their storage.
    #[error("{count} codes of {bits} bits in {bytes} bytes")]
    Codes {
        /// Number of entries.
        count: usize,
        /// Bits per value.
        bits: usize,
        /// Byte count.
        bytes: usize,
    },
    /// E8M0 can only represent scales.
    #[error("a block encoding of E8M0 values")]
    Elements,
    /// E2M1 can only represent values.
    #[error("a block encoding with E2M1 scales")]
    Scales,
    /// Nearest rounding needs a mantissa.
    #[error("a block encoding with E8M0 scales rounded to the nearest")]
    Rounding,
    /// The block is empty or ends within a byte.
    #[error("a block encoding of blocks of {block} {element:?} values")]
    Width {
        /// Block size.
        block: usize,
        /// Packed element format.
        element: Minifloat,
    },
    /// The scale floor must be positive and finite.
    #[error("a block encoding with a floor of {floor}")]
    Floor {
        /// Supplied minimum scale.
        floor: f32,
    },
    /// Decoded elements or scales do not fit the row.
    #[error("{values} elements and {scales} scales of a row of {width}")]
    ElementsAndScales {
        /// Number of values.
        values: usize,
        /// Number of scales.
        scales: usize,
        /// Row width.
        width: usize,
    },
    /// The row is not a whole number of blocks.
    #[error("a row of {width} values in blocks of {block}")]
    Row {
        /// Row width.
        width: usize,
        /// Block size.
        block: usize,
    },
    /// The packed values or scales do not fit the row.
    #[error(
        "{values} bytes of values and {scales} of scales for a row of {width}, not {want_values} and {want_scales}"
    )]
    Packed {
        /// Supplied bytes of packed values.
        values: usize,
        /// Supplied bytes of scales.
        scales: usize,
        /// Row width.
        width: usize,
        /// Required bytes of packed values.
        want_values: usize,
        /// Required bytes of scales.
        want_scales: usize,
    },
}

/// A small float type that blocks hold their values or scales in, one code to a byte, in its low bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Minifloat {
    /// A sign, 4 bits of exponent (bias 7) and 3 of mantissa: largest ±448, no infinities; `0x7f` and `0xff` aren't numbers.
    E4M3,
    /// A sign, 2 bits of exponent (bias 1) and 1 of mantissa, in 4 bits: largest ±6, no infinities, nothing that isn't a number.
    E2M1,
    /// 8 bits of exponent alone, `2^(code - 127)`: powers of two from `2^-127` to `2^127`; `0xff` isn't a number.
    E8M0,
}

impl Minifloat {
    /// Bits of a code.
    pub const fn bits(self) -> usize {
        match self {
            Self::E4M3 | Self::E8M0 => 8,
            Self::E2M1 => 4,
        }
    }

    /// The largest finite value.
    pub fn max(self) -> f32 {
        match self {
            Self::E4M3 => 448.0,
            Self::E2M1 => 6.0,
            Self::E8M0 => pow2(127),
        }
    }

    /// The value of `code`, exactly. Bits above a code's are ignored.
    pub fn decode(self, code: u8) -> f32 {
        match self {
            Self::E8M0 => match code {
                0xff => f32::NAN,
                code => pow2(i32::from(code) - 127),
            },
            Self::E4M3 | Self::E2M1 => {
                let (sign, magnitude) = self.split(code);
                if self == Self::E4M3 && magnitude == 0x7f {
                    return f32::NAN;
                }
                let (mantissa_bits, bias) = self.layout();
                let (exponent, mantissa) = (
                    magnitude >> mantissa_bits,
                    magnitude & ((1 << mantissa_bits) - 1),
                );
                let value = if exponent == 0 {
                    f32::from(mantissa) * pow2(1 - bias - mantissa_bits)
                } else {
                    f32::from((1 << mantissa_bits) | mantissa)
                        * pow2(i32::from(exponent) - bias - mantissa_bits)
                };
                if sign { -value } else { value }
            }
        }
    }

    /// The code of `value` rounded to this type: to the nearest, ties to even, a value past the largest finite one saturating to it.
    /// Zero keeps its sign. `None` for a value it can't hold: NaN in [`E2M1`](Self::E2M1), and in [`E8M0`](Self::E8M0), which holds
    /// powers of two alone, anything else.
    pub fn encode(self, value: f32) -> Option<u8> {
        if self == Self::E8M0 {
            return match value {
                v if v.is_nan() => Some(0xff),
                v if v > 0.0 && v.is_finite() && v.to_bits().trailing_zeros() >= 23 => {
                    u8::try_from(exponent(v) + 127)
                        .ok()
                        .filter(|&code| code != 0xff)
                }
                // 2^-127 is the one subnormal f32 the type holds.
                v if v.to_bits() == pow2(-127).to_bits() => Some(0),
                _ => None,
            };
        }
        let sign = if value.is_sign_negative() {
            1 << (self.bits() - 1)
        } else {
            0
        };
        if value.is_nan() {
            return (self == Self::E4M3).then_some(0x7f | sign);
        }
        let (mantissa_bits, bias) = self.layout();
        let largest: u8 = if self == Self::E4M3 { 0x7e } else { 0x7 };
        let magnitude = value.abs();
        let least_normal = 1 - bias;
        let code = if magnitude.is_infinite() {
            i32::from(largest)
        } else if magnitude < pow2(least_normal) {
            // Multiples of the least subnormal; the multiple past the last is the least normal value's code.
            round_even(magnitude * pow2(bias - 1 + mantissa_bits))
        } else {
            let e = exponent(magnitude);
            let steps = round_even(magnitude * pow2(mantissa_bits - e));
            // `steps` is from 2^m to 2^(m + 1): the latter carries into the exponent.
            ((e + bias) << mantissa_bits) + steps - (1 << mantissa_bits)
        };
        let code = u8::try_from(code.min(i32::from(largest))).unwrap_or(largest);
        Some(code | sign)
    }

    /// The codes packed in `bytes`, in order: one to a byte, or two for a four-bit type, the first in the low bits.
    pub fn codes(self, bytes: &[u8]) -> impl Iterator<Item = u8> + '_ {
        let bits = self.bits();
        let mask = u8::try_from((1_u16 << bits) - 1).unwrap_or(u8::MAX);
        let per_byte = 8 / bits;
        bytes
            .iter()
            .flat_map(move |&byte| (0..per_byte).map(move |at| byte >> (at * bits) & mask))
    }

    /// Packs `codes` into `bytes` as [`codes`](Self::codes) reads them, each code's bits above the type's dropped. Fails unless they
    /// fill the bytes.
    fn pack_codes(self, codes: impl ExactSizeIterator<Item = u8>, bytes: &mut [u8]) -> Result<()> {
        let bits = self.bits();
        let per_byte = 8 / bits;
        if codes.len() != bytes.len() * per_byte {
            return Err(Error::mismatch(BlockError::Codes {
                count: codes.len(),
                bits,
                bytes: bytes.len(),
            }));
        }
        let mask = u8::try_from((1_u16 << bits) - 1).unwrap_or(u8::MAX);
        bytes.fill(0);
        for (at, code) in codes.enumerate() {
            bytes[at / per_byte] |= (code & mask) << (at % per_byte * bits);
        }
        Ok(())
    }

    /// Bits of mantissa, and the exponent's bias, of a type with a sign.
    const fn layout(self) -> (i32, i32) {
        match self {
            Self::E4M3 => (3, 7),
            Self::E2M1 => (1, 1),
            Self::E8M0 => (0, 127),
        }
    }

    /// The sign of `code`, and its other bits.
    const fn split(self, code: u8) -> (bool, u8) {
        let top = self.bits() - 1;
        (code >> top & 1 == 1, code & ((1 << top) - 1))
    }
}

/// How a block's scale follows from the largest magnitude of its values, `amax`, raised to the encoding's floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleRule {
    /// `2^ceil(log2(amax · r))`, `r` the reciprocal of the element type's largest value rounded to `f32`; the ceiling is the
    /// product's exponent, plus one unless its mantissa is zero.
    PowerUp,
    /// `amax` divided by the element type's largest value, rounded to the scale type.
    Nearest,
}

/// How a row is rounded or stored in blocks: each run of `block` values shares a scale; a value is divided by it, clamped to the
/// element type's largest, rounded to the element type, and multiplied back in `f32`. The clamp is a maximum with the least value
/// and then a minimum with the largest, each of which ignores NaN, as CUDA's do: a value that isn't a number becomes the least.
#[derive(Clone, Copy, Debug)]
pub struct BlockEncoding {
    element: Minifloat,
    block: usize,
    scale: Minifloat,
    floor: f32,
    rule: ScaleRule,
}

impl PartialEq for BlockEncoding {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for BlockEncoding {}

impl std::hash::Hash for BlockEncoding {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl BlockEncoding {
    /// Values of `element`, [`E4M3`](Minifloat::E4M3) or [`E2M1`](Minifloat::E2M1), in blocks of `block`, an even number for
    /// four-bit values; scales of `scale`, [`E8M0`](Minifloat::E8M0) or [`E4M3`](Minifloat::E4M3), by `rule` from each block's
    /// largest magnitude raised to `floor`, positive. [`ScaleRule::Nearest`] needs scales with a mantissa.
    pub fn new(
        element: Minifloat,
        block: usize,
        scale: Minifloat,
        floor: f32,
        rule: ScaleRule,
    ) -> Result<Self> {
        if element == Minifloat::E8M0 {
            return Err(Error::request(BlockError::Elements));
        }
        if scale == Minifloat::E2M1 {
            return Err(Error::request(BlockError::Scales));
        }
        if rule == ScaleRule::Nearest && scale == Minifloat::E8M0 {
            return Err(Error::request(BlockError::Rounding));
        }
        if block == 0 || !block.is_multiple_of(8 / element.bits()) {
            return Err(Error::request(BlockError::Width { block, element }));
        }
        if !(floor > 0.0 && floor.is_finite()) {
            return Err(Error::request(BlockError::Floor { floor }));
        }
        Ok(Self {
            element,
            block,
            scale,
            floor,
            rule,
        })
    }

    /// The type of values.
    pub const fn element(&self) -> Minifloat {
        self.element
    }

    /// Values that share a scale.
    pub const fn block(&self) -> usize {
        self.block
    }

    /// The type of scales.
    pub const fn scale(&self) -> Minifloat {
        self.scale
    }

    /// What a block's largest magnitude is raised to before its scale is made.
    pub const fn floor(&self) -> f32 {
        self.floor
    }

    /// How a block's scale is made.
    pub const fn rule(&self) -> ScaleRule {
        self.rule
    }

    /// Bytes of a row of `width` values packed, and of its scales. Fails unless `width` is whole blocks.
    pub fn packed(&self, width: usize) -> Result<(usize, usize)> {
        let blocks = self.blocks(width)?;
        Ok((width / (8 / self.element.bits()), blocks))
    }

    /// Rounds `row` in place: each value as packing and unpacking it gives it, but in a block with an infinity, whose scale is
    /// infinite under [`ScaleRule::PowerUp`] and stored as the scale type's largest. Zero times this scale gives
    /// the canonical quiet NaN. Fails unless the row is whole blocks.
    pub fn round(&self, row: &mut [f32]) -> Result<()> {
        self.blocks(row.len())?;
        for block in row.chunks_exact_mut(self.block) {
            let (_, scale) = self.scale_of(block);
            for value in block {
                let product = self.element.decode(self.code(*value, scale)) * scale;
                *value = if product.is_nan() {
                    f32::from_bits(0x7fc0_0000)
                } else {
                    product
                };
            }
        }
        Ok(())
    }

    /// Packs `row` into `values`, its codes, two to a byte, the first in the low four bits, for four-bit values, and `scales`, a code
    /// per block. Fails unless they are as long as [`packed`](Self::packed) says.
    pub fn pack(&self, row: &[f32], values: &mut [u8], scales: &mut [u8]) -> Result<()> {
        self.check_packed(row.len(), values, scales)?;
        let mut codes = Vec::with_capacity(row.len());
        for (block, code) in row.chunks_exact(self.block).zip(scales) {
            let (scale_code, scale) = self.scale_of(block);
            *code = scale_code;
            codes.extend(block.iter().map(|&value| self.code(value, scale)));
        }
        self.element.pack_codes(codes.into_iter(), values)
    }

    /// `row` as [`pack`](Self::pack) stores it, decoded: each value's element into `elements`, and each block's scale into `scales`,
    /// a value being its element times its block's scale. A product that rounds its input adds each block's products of elements
    /// times its scale, as the reference does, so that a block with a large or an infinite value is as stored. Fails unless the
    /// lengths fit each other.
    pub fn split(&self, row: &[f32], elements: &mut [f32], scales: &mut [f32]) -> Result<()> {
        let blocks = self.blocks(row.len())?;
        if (elements.len(), scales.len()) != (row.len(), blocks) {
            return Err(Error::mismatch(BlockError::ElementsAndScales {
                values: elements.len(),
                scales: scales.len(),
                width: row.len(),
            }));
        }
        let parts = row
            .chunks_exact(self.block)
            .zip(elements.chunks_exact_mut(self.block));
        for ((block, elements), stored) in parts.zip(scales) {
            let (code, scale) = self.scale_of(block);
            *stored = self.scale.decode(code);
            for (element, &value) in elements.iter_mut().zip(block) {
                *element = self.element.decode(self.code(value, scale));
            }
        }
        Ok(())
    }

    /// The values of a row packed as [`pack`](Self::pack) packs it, into `out`. Fails unless the lengths fit each other.
    pub fn unpack(&self, values: &[u8], scales: &[u8], out: &mut [f32]) -> Result<()> {
        self.check_packed(out.len(), values, scales)?;
        let mut codes = self.element.codes(values);
        for (block, &scale) in out.chunks_exact_mut(self.block).zip(scales) {
            let scale = self.scale.decode(scale);
            for (value, code) in block.iter_mut().zip(codes.by_ref()) {
                *value = self.element.decode(code) * scale;
            }
        }
        Ok(())
    }

    /// The code of `value` in a block of scale `scale`: divided by it, clamped and rounded.
    fn code(&self, value: f32, scale: f32) -> u8 {
        let max = self.element.max();
        // `max` and `min` ignore NaN, so the clamped value is a number.
        let clamped = (value / scale).max(-max).min(max);
        self.element.encode(clamped).unwrap_or(0)
    }

    /// The scale of `block`: its code, and the value its values are divided by and multiplied by, which is the code's but for a
    /// block with an infinity.
    fn scale_of(&self, block: &[f32]) -> (u8, f32) {
        // `max` ignores NaN.
        let amax = block
            .iter()
            .fold(0.0_f32, |amax, v| amax.max(v.abs()))
            .max(self.floor);
        // Stored as the scale type's largest past it, as CUDA's conversions saturate.
        let stored = |scale: f32| (self.scale.encode(scale.min(self.scale.max()))).unwrap_or(0);
        match self.rule {
            ScaleRule::PowerUp => {
                let scaled = amax * (1.0 / self.element.max());
                let mantissa = scaled.to_bits() & 0x007f_ffff;
                let scale = pow2(exponent_field(scaled) - 127 + i32::from(mantissa != 0));
                let code = stored(scale);
                let finite = scale.is_finite().then(|| self.scale.decode(code));
                (code, finite.unwrap_or(scale))
            }
            ScaleRule::Nearest => {
                let code = stored(amax / self.element.max());
                (code, self.scale.decode(code))
            }
        }
    }

    /// Blocks in a row of `width`. Fails unless it is whole blocks.
    fn blocks(&self, width: usize) -> Result<usize> {
        if width.is_multiple_of(self.block) {
            Ok(width / self.block)
        } else {
            Err(Error::mismatch(BlockError::Row {
                width,
                block: self.block,
            }))
        }
    }

    fn check_packed(&self, width: usize, values: &[u8], scales: &[u8]) -> Result<()> {
        let (want_values, want_scales) = self.packed(width)?;
        if (values.len(), scales.len()) == (want_values, want_scales) {
            Ok(())
        } else {
            Err(Error::mismatch(BlockError::Packed {
                values: values.len(),
                scales: scales.len(),
                width,
                want_values,
                want_scales,
            }))
        }
    }

    const fn key(&self) -> (Minifloat, usize, Minifloat, u32, ScaleRule) {
        (
            self.element,
            self.block,
            self.scale,
            self.floor.to_bits(),
            self.rule,
        )
    }
}

/// `2^e`, exactly where `f32` holds it: zero below its least subnormal, infinite past its largest.
fn pow2(e: i32) -> f32 {
    match e {
        128.. => f32::INFINITY,
        -126..=127 => f32::from_bits(u32::try_from(e + 127).unwrap_or(0) << 23),
        -149..=-127 => f32::from_bits(1 << (e + 149)),
        _ => 0.0,
    }
}

/// The biased exponent field of `v`.
fn exponent_field(v: f32) -> i32 {
    i32::try_from(v.to_bits() >> 23 & 0xff).unwrap_or(0)
}

/// `floor(log2(v))` of a positive, normal `v`.
fn exponent(v: f32) -> i32 {
    exponent_field(v) - 127
}

/// `v`, a whole number of a few bits once rounded, rounded to the nearest, ties to even.
fn round_even(v: f32) -> i32 {
    // Small enough to be exact.
    #[expect(clippy::cast_possible_truncation, reason = "a few bits")]
    let whole = v.round_ties_even() as i32;
    whole
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{BlockEncoding, Error, Minifloat, ScaleRule, pow2};

    #[test]
    fn every_code_decodes_and_encodes_back() {
        for (ty, codes) in [(Minifloat::E4M3, 0..=255_u8), (Minifloat::E2M1, 0..=15)] {
            for code in codes {
                let value = ty.decode(code);
                if value.is_nan() {
                    assert_eq!(
                        ty.encode(value).map(|c| c & 0x7f),
                        Some(0x7f),
                        "{ty:?} {code:#x}"
                    );
                } else {
                    assert_eq!(ty.encode(value), Some(code), "{ty:?} {code:#x} = {value}");
                }
            }
        }
        for code in 0..=254_u8 {
            assert_eq!(
                Minifloat::E8M0.encode(Minifloat::E8M0.decode(code)),
                Some(code)
            );
        }
    }

    #[test]
    fn values_are_as_the_types_define_them() {
        let e2m1: Vec<f32> = (0..16).map(|c| Minifloat::E2M1.decode(c)).collect();
        let table = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        assert_eq!(e2m1[..8], table);
        assert_eq!(e2m1[8..], table.map(|v: f32| -v));
        assert_eq!(Minifloat::E4M3.decode(0x7e), 448.0);
        assert_eq!(Minifloat::E4M3.decode(0x01), pow2(-9));
        assert_eq!(Minifloat::E4M3.decode(0x08), pow2(-6));
        assert_eq!(Minifloat::E4M3.decode(0x38), 1.0);
        assert!(Minifloat::E4M3.decode(0xff).is_nan());
        assert_eq!(Minifloat::E8M0.decode(127), 1.0);
        assert_eq!(Minifloat::E8M0.decode(0), pow2(-127));
        assert!(Minifloat::E8M0.decode(0xff).is_nan());
    }

    #[test]
    fn rounding_is_to_the_nearest_ties_to_even_and_saturates() {
        let e2m1 = |v| Minifloat::E2M1.decode(Minifloat::E2M1.encode(v).unwrap());
        for (v, want) in [
            (0.25, 0.0),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.01, 6.0),
        ] {
            assert_eq!(e2m1(v), want, "{v}");
            assert_eq!(e2m1(-v), -want, "-{v}");
        }
        assert_eq!(e2m1(1e9), 6.0);
        assert_eq!(e2m1(f32::NEG_INFINITY), -6.0);
        let e4m3 = |v| Minifloat::E4M3.decode(Minifloat::E4M3.encode(v).unwrap());
        assert_eq!(e4m3(464.0), 448.0);
        assert_eq!(e4m3(1e9), 448.0);
        // Halfway between 1 and the next value, 1.125, and between the least subnormal and zero.
        assert_eq!(e4m3(1.0625), 1.0);
        assert_eq!(e4m3(1.1875), 1.25);
        assert_eq!(e4m3(pow2(-10)), 0.0);
        assert_eq!(e4m3(pow2(-10) * 3.0), pow2(-8));
        for ty in [Minifloat::E4M3, Minifloat::E2M1] {
            assert!(ty.decode(ty.encode(-0.0).unwrap()).is_sign_negative());
            assert!(ty.decode(ty.encode(0.0).unwrap()).is_sign_positive());
        }
        assert_eq!(Minifloat::E2M1.encode(f32::NAN), None);
        assert_eq!(Minifloat::E8M0.encode(3.0), None);
    }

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
                6.0 * pow2(-126),
                ScaleRule::PowerUp,
            ),
            BlockEncoding::new(
                Minifloat::E2M1,
                16,
                Minifloat::E4M3,
                6.0 * pow2(-9),
                ScaleRule::Nearest,
            ),
        ]
        .map(Result::unwrap)
    }

    #[test]
    fn a_row_rounds_as_it_packs_and_unpacks() {
        let row: Vec<f32> = (0..64_u16)
            .map(|i| (f32::from(i) - 30.0).powi(3) / 97.0)
            .collect();
        for encoding in encodings() {
            let (values, scales) = encoding.packed(row.len()).unwrap();
            let (mut values, mut scales) = (vec![0; values], vec![0; scales]);
            encoding.pack(&row, &mut values, &mut scales).unwrap();
            let mut unpacked = vec![0.0; row.len()];
            encoding.unpack(&values, &scales, &mut unpacked).unwrap();
            let mut rounded = row.clone();
            encoding.round(&mut rounded).unwrap();
            assert_eq!(rounded, unpacked, "{encoding:?}");
            assert_ne!(rounded, row);
        }
    }

    #[test]
    fn scales_follow_their_rule() {
        let [fp8, fp4, kv] = encodings();
        let mut row = vec![0.0; 32];
        row[3] = 448.0 * 3.0;
        // 3 · 448 · fl(1/448) is past 2, so the scale is 4.
        let (code, scale) = fp8.scale_of(&row);
        assert_eq!((code, scale), (129, 4.0));
        // A block of zeros takes its floor's scale, and stays zero, signs and all.
        let mut zeros = vec![-0.0_f32; 32];
        fp4.round(&mut zeros).unwrap();
        assert!(zeros.iter().all(|v| *v == 0.0 && v.is_sign_negative()));
        assert_eq!(kv.scale_of(&[0.0; 16]).1, pow2(-9));
        // amax / 6 rounded to E4M3 may be below it: the largest value then clamps.
        let mut row = vec![0.0; 16];
        row[0] = 6.36;
        let (_, scale) = kv.scale_of(&row);
        assert_eq!(scale, 1.0);
        kv.round(&mut row).unwrap();
        assert_eq!(row[0], 6.0);
    }

    #[test]
    fn a_value_that_isnt_a_number_becomes_the_least_and_leaves_its_block_alone() {
        let [fp8, fp4, kv] = encodings();
        for encoding in [fp8, fp4, kv] {
            let mut row = vec![1.0_f32; 32];
            row[5] = f32::NAN;
            let (mut values, mut scales) = (vec![0; 32], vec![0; 2]);
            let (value_bytes, scale_bytes) = encoding.packed(32).unwrap();
            encoding
                .pack(&row, &mut values[..value_bytes], &mut scales[..scale_bytes])
                .unwrap();
            encoding.round(&mut row).unwrap();
            let (_, scale) = encoding.scale_of(&[1.0; 16]);
            assert_eq!(row[5], -encoding.element().max() * scale, "{encoding:?}");
            let mut plain = vec![1.0_f32; 32];
            encoding.round(&mut plain).unwrap();
            row.remove(5);
            plain.remove(5);
            assert_eq!(row, plain);
        }
    }

    #[test]
    fn an_infinity_makes_its_block_infinite_and_stores_the_largest_scale() {
        let [fp8, fp4, kv] = encodings();
        for encoding in [fp8, fp4] {
            let mut row = vec![1.0_f32; 32];
            row[0] = f32::INFINITY;
            assert_eq!(encoding.scale_of(&row), (0xfe, f32::INFINITY));
            encoding.round(&mut row).unwrap();
            // inf / inf isn't a number, so it clamps to the least; the rest are zeros times infinity.
            assert_eq!(row[0], f32::NEG_INFINITY);
            assert!(row[1..].iter().all(|v| v.to_bits() == 0x7fc0_0000));
        }
        let mut row = vec![1.0_f32; 16];
        row[0] = f32::INFINITY;
        assert_eq!(kv.scale_of(&row), (0x7e, 448.0));
        // As stored, the block is finite: the least element, zeros, and the largest scale.
        let mut row = vec![1.0_f32; 32];
        row[0] = f32::INFINITY;
        let (mut elements, mut scales) = (vec![0.0; 32], vec![0.0; 1]);
        fp8.split(&row, &mut elements, &mut scales).unwrap();
        assert_eq!(
            (elements[0], &elements[1..], scales[0]),
            (-448.0, &[0.0; 31][..], pow2(127))
        );
    }

    #[test]
    fn a_scale_past_its_type_is_its_largest_both_rounded_and_packed() {
        let encoding = BlockEncoding::new(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            1e-4,
            ScaleRule::PowerUp,
        )
        .unwrap();
        let mut row = vec![0.0_f32; 16];
        row[0] = 3072.0;
        let (mut values, mut scales) = (vec![0; 8], vec![0; 1]);
        encoding.pack(&row, &mut values, &mut scales).unwrap();
        let mut unpacked = vec![0.0; 16];
        encoding.unpack(&values, &scales, &mut unpacked).unwrap();
        encoding.round(&mut row).unwrap();
        assert_eq!((row[0], unpacked), (6.0 * 448.0, row));
    }

    #[test]
    fn encodings_that_cant_be_are_refused() {
        let refused = |element, block, scale, floor, rule| {
            assert_matches!(
                BlockEncoding::new(element, block, scale, floor, rule),
                Err(Error::Request(_))
            );
        };
        refused(
            Minifloat::E8M0,
            32,
            Minifloat::E8M0,
            1.0,
            ScaleRule::PowerUp,
        );
        refused(
            Minifloat::E4M3,
            32,
            Minifloat::E2M1,
            1.0,
            ScaleRule::PowerUp,
        );
        refused(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1.0,
            ScaleRule::Nearest,
        );
        refused(Minifloat::E2M1, 3, Minifloat::E8M0, 1.0, ScaleRule::PowerUp);
        refused(Minifloat::E4M3, 0, Minifloat::E8M0, 1.0, ScaleRule::PowerUp);
        refused(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            0.0,
            ScaleRule::PowerUp,
        );
        let [fp8, ..] = encodings();
        assert_matches!(fp8.round(&mut [0.0; 33]), Err(Error::Mismatch(_)));
    }
}
