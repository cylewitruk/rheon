//! Escaped `bf16` matrices: each weight's sign and fraction as a byte, its exponent as a 3-bit code for one of the matrix's seven most
//! frequent, or an escape whose exponent is stored apart. Six tensors, in this order:
//!
//! | Tensor | Type, shape | Holds |
//! | ---- | ---- | ---- |
//! | fractions | `U8 [rows, cols]` | Each weight's sign and 7 fraction bits |
//! | codes | `U8 [rows, cols × 3 / 8]` | Each weight's code, 3 bits, low bits first |
//! | blocks | `U32 [rows, cols / 128]` | Escapes in the row before each block of 128 weights |
//! | starts | `U32 [rows]` | Escapes before each row |
//! | escapes | `U8 [escapes]` | The escaped exponents in order |
//! | exponents | `U8 [8 + padding]` | The seven common exponents, then 0, then zeros |
//!
//! Common exponents go by frequency, ties to the lower exponent; integers are little-endian. The padding makes the matrix whole 16 KiB
//! blocks when its plain form is. A range of rows slices the first four and keeps the last two whole: `starts` holds absolute
//! positions.

use std::cmp::Reverse;

use crate::{
    DType, Error, Result, TensorDesc,
    records::{COPY_BLOCK, RECORD_ALIGN},
};

/// Malformed escaped matrix storage.
#[derive(Debug, thiserror::Error)]
pub enum EscapeError {
    /// The dimensions cannot be encoded.
    #[error("a {rows}×{cols} matrix with {escapes} escapes can't be escaped")]
    Dimensions {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Escapes.
        escapes: usize,
    },
    /// The input byte count is incompatible with the dimensions.
    #[error("{bytes} bytes for a {rows}×{cols} bf16 matrix")]
    Values {
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The component lengths are inconsistent.
    #[error(
        "parts of {lengths:?} and {bytes} bytes of exponents for a {rows}×{cols} escaped matrix"
    )]
    Parts {
        /// Lengths.
        lengths: [usize; 4],
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// A row starts outside its assigned escapes.
    #[error("an escaped matrix whose row {row} starts at escape {start}")]
    Start {
        /// Row index.
        row: usize,
        /// Starting offset.
        start: usize,
    },
    /// A block offset conflicts with the decoded codes.
    #[error("row {row}'s block {block} has {actual} escapes before it, expected {expected}")]
    Block {
        /// Row index.
        row: usize,
        /// Block index.
        block: usize,
        /// Required value.
        expected: usize,
        /// Observed value.
        actual: usize,
    },
    /// A code refers past the escape table.
    #[error("row {row} escapes past {index}")]
    PastEnd {
        /// Row index.
        row: usize,
        /// Requested index.
        index: usize,
    },
    /// Some escapes are unused.
    #[error("rows hold {actual} of {expected} escapes")]
    Count {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// The name copies give the encoding.
pub const ENCODING: &str = "escaped";
/// Weights whose escapes a count of `blocks` covers; a row is whole blocks.
pub const BLOCK: usize = 128;
/// Exponents a code names; the next code is an escape.
pub const COMMON: usize = 7;
/// The code of an escaped exponent.
pub const ESCAPE: u8 = 7;
/// An escaped matrix's parts' bytes, in order, and how many escapes it has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Escaped {
    /// Escaped exponents.
    pub escapes: usize,
    /// The six tensors' bytes.
    pub parts: [Vec<u8>; 6],
}

/// Whether a `bf16` matrix of `rows × cols` with `escapes` escapes can be escaped: whole blocks a row, at least one, and fewer than 2^32
/// values and escapes.
pub fn holds(rows: usize, cols: usize, escapes: usize) -> bool {
    lengths(rows, cols, escapes).is_some()
}

/// Bytes of the first five tensors of a matrix that [`holds`]; `None` for one it doesn't.
fn lengths(rows: usize, cols: usize, escapes: usize) -> Option<[usize; 5]> {
    let fits = |n: usize| u32::try_from(n).is_ok();
    let values = rows.checked_mul(cols)?;
    if cols == 0
        || !cols.is_multiple_of(BLOCK)
        || ![values, rows, cols, escapes].into_iter().all(fits)
    {
        return None;
    }
    // A matrix of fewer than 2^32 values: none of these overflow.
    Some([
        values,
        values / 8 * 3,
        values / BLOCK * 4,
        rows * 4,
        escapes,
    ])
}

/// Descriptors of the six tensors of a `bf16` matrix of `rows × cols` with `escapes` escapes. Fails if it can't be escaped. The
/// exponents are padded so that, where the plain matrix is whole [`COPY_BLOCK`]s, the escaped one ends on one too, its parts placed
/// as a record places them, each at a multiple of [`RECORD_ALIGN`].
pub fn parts(rows: usize, cols: usize, escapes: usize) -> Result<Vec<TensorDesc>> {
    let Some(lengths) = lengths(rows, cols, escapes) else {
        return Err(Error::mismatch(EscapeError::Dimensions {
            rows,
            cols,
            escapes,
        }));
    };
    let least = COMMON + 1;
    let exponents = if (lengths[0] * 2).is_multiple_of(COPY_BLOCK) {
        let start = lengths
            .iter()
            .fold(0_usize, |end, len| end.next_multiple_of(RECORD_ALIGN) + len)
            .next_multiple_of(RECORD_ALIGN);
        (start + least).next_multiple_of(COPY_BLOCK) - start
    } else {
        least
    };
    Ok(vec![
        TensorDesc::new(DType::U8, [rows, cols]),
        TensorDesc::new(DType::U8, [rows, cols / 8 * 3]),
        TensorDesc::new(DType::U32, [rows, cols / BLOCK]),
        TensorDesc::new(DType::U32, [rows]),
        TensorDesc::new(DType::U8, [escapes]),
        TensorDesc::new(DType::U8, [exponents]),
    ])
}

/// The exponent of a `bf16` value, and its sign and fraction as a byte.
const fn split(value: u16) -> (u8, u8) {
    let [low, high] = value.to_le_bytes();
    let exponent = ((value >> 7) & 0xff) as u8;
    (exponent, (high & 0x80) | (low & 0x7f))
}

/// The `bf16` value of `exponent` with the sign and fraction in `fraction`.
const fn join(exponent: u8, fraction: u8) -> u16 {
    (((fraction & 0x80) as u16) << 8) | ((exponent as u16) << 7) | (fraction & 0x7f) as u16
}

/// The code of weight `at` of a row's codes.
fn code(codes: &[u8], at: usize) -> u8 {
    let (byte, shift) = (at * 3 / 8, at * 3 % 8);
    let next = codes.get(byte + 1).copied().unwrap_or(0);
    let word = u16::from(codes[byte]) | (u16::from(next) << 8);
    ((word >> shift) & 7) as u8
}

/// The matrix of `rows × cols` `bf16` values in `values` (little-endian), escaped; `None` if it can't be.
pub fn encode(values: &[u8], [rows, cols]: [usize; 2]) -> Result<Option<Escaped>> {
    let count = rows
        .checked_mul(cols)
        .filter(|n| n.checked_mul(2) == Some(values.len()));
    let Some(count) = count else {
        return Err(Error::mismatch(EscapeError::Values {
            bytes: values.len(),
            rows,
            cols,
        }));
    };
    if !holds(rows, cols, 0) {
        return Ok(None);
    }
    let value = |at: usize| u16::from_le_bytes([values[2 * at], values[2 * at + 1]]);
    let mut seen = [0_usize; 256];
    for at in 0..count {
        seen[usize::from(split(value(at)).0)] += 1;
    }
    // By frequency, ties to the lower exponent.
    let mut order: Vec<u8> = (0..=u8::MAX)
        .filter(|&e| seen[usize::from(e)] > 0)
        .collect();
    order.sort_by_key(|&e| (Reverse(seen[usize::from(e)]), e));
    order.truncate(COMMON);
    let mut codes_of = [ESCAPE; 256];
    for (code, &exponent) in (0..).zip(&order) {
        codes_of[usize::from(exponent)] = code;
    }
    let escapes = count - order.iter().map(|&e| seen[usize::from(e)]).sum::<usize>();
    if !holds(rows, cols, escapes) {
        return Ok(None);
    }
    let row_codes = cols / 8 * 3;
    let mut fractions = Vec::with_capacity(count);
    let mut codes = vec![0_u8; rows * row_codes];
    let mut blocks = Vec::with_capacity(rows * (cols / BLOCK) * 4);
    let mut starts = Vec::with_capacity(rows * 4);
    let mut rare = Vec::with_capacity(escapes);
    for row in 0..rows {
        let words = u32::try_from(rare.len()).unwrap_or(u32::MAX);
        starts.extend(words.to_le_bytes());
        let mut in_row = 0_u32;
        let codes = &mut codes[row * row_codes..][..row_codes];
        for col in 0..cols {
            if col.is_multiple_of(BLOCK) {
                blocks.extend(in_row.to_le_bytes());
            }
            let (exponent, fraction) = split(value(row * cols + col));
            fractions.push(fraction);
            let code = codes_of[usize::from(exponent)];
            if code == ESCAPE {
                rare.push(exponent);
                in_row += 1;
            }
            let (byte, shift) = (col * 3 / 8, col * 3 % 8);
            codes[byte] |= code << shift;
            if shift > 5 {
                codes[byte + 1] |= code >> (8 - shift);
            }
        }
    }
    let mut exponents = order;
    exponents.resize(parts(rows, cols, escapes)?[5].byte_len(), 0);
    Ok(Some(Escaped {
        escapes,
        parts: [fractions, codes, blocks, starts, rare, exponents],
    }))
}

/// The `bf16` values (little-endian) of the escaped matrix of `rows × cols` in `parts`, which hold all its rows if `whole`, else some
/// of a larger one's, with its escapes and exponents. Fails unless every block's count, every row's start and, if `whole`, the total
/// agree with the codes.
pub fn decode(parts: [&[u8]; 6], [rows, cols]: [usize; 2], whole: bool) -> Result<Vec<u8>> {
    let [fractions, codes, blocks, starts, escapes, exponents] = parts;
    let wanted = self::parts(rows, cols, escapes.len())?;
    let lengths = [fractions, codes, blocks, starts].map(<[u8]>::len);
    let fits = lengths
        .iter()
        .zip(&wanted)
        .all(|(&len, desc)| len == desc.byte_len());
    // A slice's exponents are its backing's, padded for its rows.
    let exponents_fit = if whole {
        exponents.len() == wanted[5].byte_len()
    } else {
        exponents.len() > COMMON
    };
    if !fits || !exponents_fit {
        return Err(Error::mismatch(EscapeError::Parts {
            lengths,
            bytes: exponents.len(),
            rows,
            cols,
        }));
    }
    let word = |bytes: &[u8], at: usize| {
        let at = 4 * at;
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize
    };
    let (row_codes, per_row) = (cols / 8 * 3, cols / BLOCK);
    let mut out = Vec::with_capacity(rows * cols * 2);
    let mut next = None;
    for row in 0..rows {
        let start = word(starts, row);
        let misplaced = next.is_some_and(|next| next != start) || (whole && row == 0 && start != 0);
        if misplaced || start > escapes.len() {
            return Err(Error::mismatch(EscapeError::Start { row, start }));
        }
        let codes = &codes[row * row_codes..][..row_codes];
        let mut in_row = 0;
        for col in 0..cols {
            if col.is_multiple_of(BLOCK) {
                let block = col / BLOCK;
                let actual = word(blocks, row * per_row + block);
                if actual != in_row {
                    return Err(Error::mismatch(EscapeError::Block {
                        row,
                        block,
                        expected: in_row,
                        actual,
                    }));
                }
            }
            let code = code(codes, col);
            let exponent = if code == ESCAPE {
                let at = start + in_row;
                in_row += 1;
                *escapes
                    .get(at)
                    .ok_or_else(|| Error::mismatch(EscapeError::PastEnd { row, index: at }))?
            } else {
                exponents[usize::from(code)]
            };
            out.extend(join(exponent, fractions[row * cols + col]).to_le_bytes());
        }
        next = Some(start + in_row);
    }
    if whole && next.unwrap_or(0) != escapes.len() {
        return Err(Error::mismatch(EscapeError::Count {
            actual: next.unwrap_or(0),
            expected: escapes.len(),
        }));
    }
    Ok(out)
}

#[cfg(test)]
#[expect(clippy::cast_possible_truncation, reason = "made-up values, all small")]
mod tests {
    use super::{BLOCK, COMMON, ESCAPE, decode, encode, holds, parts};
    use crate::{DType, DenseLayout, RecordLayout, TensorDesc, records::COPY_BLOCK};

    fn bf16(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Values whose exponents are mostly a few, with `rare` other exponents a row.
    fn made(rows: usize, cols: usize, rare: usize) -> Vec<u16> {
        (0..rows * cols)
            .map(|at| {
                let (row, col) = (at / cols, at % cols);
                let exponent = if col % 31 == 3 && col / 31 < rare {
                    60 + row as u16 % 50
                } else {
                    120 + (at % 7) as u16
                };
                ((at as u16 % 2) << 15) | (exponent << 7) | (at as u16 % 128)
            })
            .collect()
    }

    fn round_trip(values: &[u16], shape: [usize; 2]) -> usize {
        let bytes = bf16(values);
        let escaped = encode(&bytes, shape).unwrap().unwrap();
        let lengths: Vec<_> = escaped.parts.iter().map(Vec::len).collect();
        let wanted: Vec<_> = parts(shape[0], shape[1], escaped.escapes)
            .unwrap()
            .iter()
            .map(TensorDesc::byte_len)
            .collect();
        assert_eq!(lengths, wanted);
        let views = escaped.parts.each_ref().map(Vec::as_slice);
        assert_eq!(decode(views, shape, true).unwrap(), bytes);
        escaped.escapes
    }

    #[test]
    fn matrices_round_trip() {
        // No escapes; escapes straddling lanes and blocks; zeros, subnormals, infinities and NaNs.
        assert_eq!(round_trip(&made(3, 256, 0), [3, 256]), 0);
        assert!(round_trip(&made(5, 384, 4), [5, 384]) > 0);
        let special = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80, 0x7fc1, 0xffff,
        ];
        let values: Vec<u16> = (0..2 * BLOCK)
            .map(|at| special[at % special.len()])
            .collect();
        round_trip(&values, [2, BLOCK]);
    }

    #[test]
    fn every_weight_escaped_decodes() {
        // More distinct exponents than codes, each as often: the lower seven are common, the rest escaped.
        let values: Vec<u16> = (0..4 * BLOCK)
            .map(|at| ((at % 16) as u16 + 100) << 7)
            .collect();
        let escaped = encode(&bf16(&values), [4, BLOCK]).unwrap().unwrap();
        assert_eq!(
            &escaped.parts[5][..=COMMON],
            &[100, 101, 102, 103, 104, 105, 106, 0]
        );
        assert_eq!(escaped.escapes, 4 * BLOCK * 9 / 16);
        // A matrix whose every code is an escape, which the encoder never makes, decodes.
        let mut all = escaped.clone();
        all.parts[1].fill(0xff);
        let per_row = BLOCK / BLOCK;
        all.parts[2] = vec![0; 4 * per_row * 4];
        all.parts[3] = (0..4_u32)
            .flat_map(|r| (r * BLOCK as u32).to_le_bytes())
            .collect();
        all.parts[4] = (0..4 * BLOCK).map(|at| ((at % 16) + 100) as u8).collect();
        let views = all.parts.each_ref().map(Vec::as_slice);
        assert_eq!(decode(views, [4, BLOCK], true).unwrap(), bf16(&values));
    }

    #[test]
    fn ties_go_to_the_lower_exponent() {
        let values: Vec<u16> = (0..BLOCK).map(|at| ((at % 8) as u16 + 10) << 7).collect();
        let escaped = encode(&bf16(&values), [1, BLOCK]).unwrap().unwrap();
        assert_eq!(&escaped.parts[5][..COMMON], &[10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(escaped.parts[4], vec![17; BLOCK / 8]);
    }

    #[test]
    fn a_matrix_whose_plain_form_is_whole_blocks_leaves_the_next_on_a_block() {
        for escapes in [0, 1, 15, 16, 17, 4000] {
            let record = RecordLayout::new([
                (64, 128, DenseLayout::Escaped { escapes }),
                (64, 128, DenseLayout::Plain(DType::BF16)),
            ])
            .unwrap();
            let next = record.matrices()[1].parts[0].range.start;
            assert_eq!(next % COPY_BLOCK, 0, "{escapes} escapes");
        }
        let escaped = encode(&bf16(&made(64, 128, 2)), [64, 128])
            .unwrap()
            .unwrap();
        assert!(escaped.parts[5][COMMON + 1..].iter().all(|&b| b == 0));
        // Not whole blocks: no padding.
        assert_eq!(parts(3, 128, 0).unwrap()[5].byte_len(), COMMON + 1);
    }

    #[test]
    fn a_slice_keeps_its_backings_escapes() {
        let (rows, cols) = (6, 256);
        let values = made(rows, cols, 3);
        let encoded = encode(&bf16(&values), [rows, cols]).unwrap().unwrap();
        let [fractions, codes, blocks, starts, escapes, exponents] = &encoded.parts;
        let range = 2..5;
        let slice = |bytes: &[u8], per: usize| bytes[range.start * per..range.end * per].to_vec();
        let parts = [
            slice(fractions, cols),
            slice(codes, cols * 3 / 8),
            slice(blocks, cols / BLOCK * 4),
            slice(starts, 4),
        ];
        let views = [
            &parts[0][..],
            &parts[1],
            &parts[2],
            &parts[3],
            escapes,
            exponents,
        ];
        let want = bf16(&values[range.start * cols..range.end * cols]);
        assert_eq!(decode(views, [3, cols], false).unwrap(), want);
        assert!(decode(views, [3, cols], true).is_err());
        // A row start past the backing's escapes is refused, though the row has none.
        let mut past = parts[3].clone();
        past[..4].copy_from_slice(&u32::try_from(escapes.len() + 1).unwrap().to_le_bytes());
        let views = [
            &parts[0][..],
            &parts[1],
            &parts[2],
            &past,
            escapes,
            exponents,
        ];
        assert!(decode(views, [3, cols], false).is_err());
    }

    #[test]
    fn disagreeing_counts_are_refused() {
        let shape = [3, 256];
        let escaped = encode(&bf16(&made(3, 256, 4)), shape).unwrap().unwrap();
        let broken = |part: usize, at: usize, byte: u8| {
            let mut parts = escaped.parts.clone();
            parts[part][at] = byte;
            let views = parts.each_ref().map(Vec::as_slice);
            decode(views, shape, true)
        };
        // A block's count, a row's start, a code turned into an escape, a truncated escape tensor.
        assert!(broken(2, 4, 9).is_err());
        assert!(broken(3, 4, 99).is_err());
        assert!(broken(1, 0, ESCAPE).is_err());
        let mut short = escaped.parts.clone();
        short[4].pop();
        assert!(decode(short.each_ref().map(Vec::as_slice), shape, true).is_err());
        // Exponents without their padding.
        let padded = encode(&bf16(&made(64, 128, 2)), [64, 128])
            .unwrap()
            .unwrap();
        let mut unpadded = padded.parts.clone();
        unpadded[5].truncate(COMMON + 1);
        assert!(decode(unpadded.each_ref().map(Vec::as_slice), [64, 128], true).is_err());
    }

    #[test]
    fn what_cant_be_escaped_stays_plain() {
        assert_eq!(encode(&bf16(&[0; 100]), [1, 100]).unwrap(), None);
        assert!(encode(&[0; 3], [1, 1]).is_err());
        // Offsets past 32 bits are computed, not allocated.
        assert!(!holds(1 << 17, 1 << 16, 0));
        assert!(!holds(1, BLOCK, 1 << 32));
        assert!(parts(1 << 17, 1 << 16, 0).is_err());
        // A column whose code starts past bit 2^32, and columns past 2^32 with no rows.
        let wide = parts(1, 1 << 31, 0).unwrap();
        assert_eq!(wide[1].byte_len(), 3 << 28);
        assert!(parts(0, BLOCK << 40, 0).is_err());
        assert!(parts(1 << 62, 0, 0).is_err());
    }
}
