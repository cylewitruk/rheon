//! Word layout for fused, indirect 4-bit matrix products on devices.

use rheon_core::{DType, Error, RecordMatrix, RecordPart, Result};

use crate::{AffineLayout, palette};

/// Six words per matrix, for three matrices.
const MATRICES: usize = 18;

/// A record address, three matrix descriptions, input row, weight and output position.
pub const WORDS: usize = 2 + MATRICES + 3;

/// Byte offsets and packing of the three matrices within a leased record.
pub struct Matrices([u32; MATRICES]);

/// The group size and optional palette width of a supported matrix.
///
/// # Errors
///
/// If its groups, precision or palette cannot be read.
pub fn packing(layout: &AffineLayout) -> Result<(usize, Option<u8>)> {
    let (params, width) = match layout {
        AffineLayout::Quantized {
            params,
            scales: DType::BF16,
        } => (params, None),
        AffineLayout::Paletted {
            params,
            scales: DType::BF16,
            width,
        } if *width <= palette::MAX_WIDTH => (params, Some(*width)),
        _ => {
            return Err(Error::Unsupported(
                "expected affine weights with BF16 pairs",
            ));
        }
    };
    if params.bits() != 4 || ![32, 64, 128].contains(&params.group_size()) {
        return Err(Error::Unsupported(
            "expected 4 bits in groups of 32, 64 or 128",
        ));
    }
    Ok((params.group_size(), width))
}

/// A kernel word, failing if the input is too large.
///
/// # Errors
///
/// If the value exceeds 32 bits.
pub fn word(value: usize) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::Shape(format!("{value} past what a kernel's words count")))
}

impl Matrices {
    /// Describe whole tiles addressed through a lease of `bytes` bytes.
    ///
    /// # Errors
    ///
    /// For an unsupported matrix, missing bytes, unaligned loads or index overflow.
    pub fn new(record: &[RecordMatrix<AffineLayout>; 3], bytes: usize) -> Result<Self> {
        let mut words = [0; MATRICES];
        for (matrix, to) in record.iter().zip(words.as_chunks_mut::<6>().0) {
            let (group, width) = packing(&matrix.layout)?;
            let [weight, first, second]: &[RecordPart; 3] = matrix
                .parts
                .as_slice()
                .try_into()
                .map_err(|_| Error::Shape("expected three affine parts".into()))?;
            if !super::tiled(matrix.rows, matrix.cols) || !weight.range.start.is_multiple_of(16) {
                return Err(Error::Shape(
                    "invalid tiled affine record or short lease".into(),
                ));
            }

            // One 16-byte load per 32 weights. Group and palette bit positions follow from that index.
            let quads = matrix
                .rows
                .checked_mul(matrix.cols / 32)
                .ok_or_else(|| Error::Shape("too many packed weights".into()))?;
            word(quads)?;
            // Each index is confined to its power-of-two palette, even for arbitrary record contents.
            let groups = quads / (group / 32);
            let (pairs, indices) = if let Some(bits) = width {
                (4usize << bits, palette::packed_len(groups, bits)?)
            } else {
                let bytes = groups
                    .checked_mul(2)
                    .ok_or_else(|| Error::Shape("too many pairs".into()))?;
                (bytes, bytes)
            };
            let weights = quads
                .checked_mul(16)
                .ok_or_else(|| Error::Shape("too many weights".into()))?;
            for (part, needed) in [(weight, weights), (first, pairs), (second, indices)] {
                check_part(part, needed, bytes)?;
            }
            to.copy_from_slice(&[
                word(weight.range.start)?,
                u32::from(width.is_some()),
                word(first.range.start)?,
                word(second.range.start)?,
                u32::from(width.unwrap_or(0)),
                word(group)?,
            ]);
        }
        Ok(Self(words))
    }

    /// The task for one pick. The address and offsets are in bytes.
    pub fn pick(&self, address: u64, row: u32, weight: f32, destination: u32) -> [u32; WORDS] {
        let mut words = [0; WORDS];
        #[expect(clippy::cast_possible_truncation, reason = "low and high halves")]
        words[..2].copy_from_slice(&[address as u32, (address >> 32) as u32]);
        words[2..2 + MATRICES].copy_from_slice(&self.0);
        words[2 + MATRICES..].copy_from_slice(&[row, weight.to_bits(), destination]);
        words
    }
}

/// Every load, including the last packed word, must be wholly within this part and its lease.
fn check_part(part: &RecordPart, needed: usize, bytes: usize) -> Result<()> {
    let range = &part.range;
    if !range.start.is_multiple_of(4)
        || range.end > bytes
        || range
            .end
            .checked_sub(range.start)
            .is_none_or(|len| len < needed)
    {
        return Err(Error::Shape(format!(
            "need {needed} bytes in {range:?} of {bytes}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Matrices;
    use crate::{AffineLayout, AffineParams};
    use rheon_core::{DType, RecordLayout};

    /// A valid lease cannot compensate for a truncated or reversed part inside it.
    #[test]
    fn checks_every_indirect_load() {
        let layout = AffineLayout::Paletted {
            params: AffineParams::new(4, 128).unwrap(),
            scales: DType::BF16,
            width: 17,
        };
        let record = RecordLayout::new([(8, 256, layout); 3]).unwrap();
        let matrices = record.matrices().try_into().unwrap();
        assert!(Matrices::new(matrices, record.size()).is_ok());
        assert!(Matrices::new(matrices, record.size() - 1).is_err());
        for at in 0..3 {
            let mut short = matrices.clone();
            let part = &mut short[1].parts[at];
            part.range.end = part.range.start + 1;
            assert!(Matrices::new(&short, record.size()).is_err());
            let mut reversed = matrices.clone();
            let part = &mut reversed[1].parts[at];
            part.range.end = part.range.start - 1;
            assert!(Matrices::new(&reversed, record.size()).is_err());
        }
    }
}
