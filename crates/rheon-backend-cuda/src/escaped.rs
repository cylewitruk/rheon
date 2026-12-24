//! Escaped `bf16` matrices ([`rheon_core::escaped`]): products decode them first, into `bf16` scratch.

use std::sync::Arc;

use rheon_core::{DType, Error, RecordPart, Result, TensorDesc, backend::Backend as _, escaped};

use crate::{
    Backend, Batch, Buffer,
    base::{kernel, record},
    kernels::{Arg, Launch},
    matrix::{Kind, Matrix, Place, Values},
    memory::Allocation,
    tables::table,
};

/// An escaped CUDA matrix cannot be decoded.
#[derive(Debug, thiserror::Error)]
pub enum EscapeError {
    /// The descriptors do not match the codec.
    #[error("{descs:?} for a [{rows}, {cols}] escaped matrix with {escapes} escapes")]
    Parts {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Number of exceptions.
        escapes: usize,
        /// Actual tensor descriptors.
        descs: Vec<TensorDesc>,
    },
    /// The record has the wrong number of parts.
    #[error("escaped matrix has {actual} tensors, expected six")]
    Count {
        /// Supplied value.
        actual: usize,
    },
    /// The decoded byte count exceeds the address space.
    #[error("escaped matrices decoded past 2^64 bytes")]
    Overflow,
    /// The input must be an escaped matrix.
    #[error("matrices decoded are escaped")]
    Encoded,
}

/// An escaped matrix in an expert's record: its six parts, and its escapes.
#[derive(Debug)]
pub struct Escaped {
    parts: [Place; 6],
    escapes: usize,
}

impl Escaped {
    /// The matrix `[rows, cols]` with `escapes` escapes whose parts are `parts` of `record`. Fails unless they are exactly the
    /// codec's.
    pub fn new(
        record: &Arc<Allocation>,
        [rows, cols]: [usize; 2],
        escapes: usize,
        parts: &[RecordPart],
    ) -> Result<Self> {
        let wanted = escaped::parts(rows, cols, escapes)?;
        let descs: Vec<&TensorDesc> = parts.iter().map(|part| &part.desc).collect();
        if descs.len() != wanted.len() || descs.iter().zip(&wanted).any(|(got, want)| *got != want)
        {
            return Err(Error::mismatch(EscapeError::Parts {
                rows,
                cols,
                escapes,
                descs: descs.into_iter().cloned().collect(),
            }));
        }
        let places: Vec<Place> = (parts.iter())
            .map(|part| Place::new(record, part))
            .collect::<Result<_>>()?;
        let parts = <[Place; 6]>::try_from(places).map_err(|_| {
            Error::mismatch(EscapeError::Count {
                actual: parts.len(),
            })
        })?;
        Ok(Self { parts, escapes })
    }

    /// Its escapes.
    pub const fn escapes(&self) -> usize {
        self.escapes
    }
}

/// `matrices`, escaped, decoded in one launch into `bf16` scratch that the batch holds until it has run, each at a multiple of 16
/// bytes.
pub fn decode(backend: &Backend, batch: &mut Batch, matrices: &[&Matrix]) -> Result<Vec<Matrix>> {
    if matrices.is_empty() {
        return Ok(Vec::new());
    }
    let (scratch, placed) = decoded(backend, batch, matrices)?;
    Ok((matrices.iter().zip(placed))
        .map(|(matrix, at)| {
            let values = Values::Dense {
                weight: Place::at(Arc::clone(&scratch.0), at),
                kind: Kind::Bf16,
            };
            Matrix::new(values, matrix.rows(), matrix.cols())
        })
        .collect())
}

/// The scratch [`decode`] decodes `matrices` into, and where each one's values start in it.
fn decoded(
    backend: &Backend,
    batch: &mut Batch,
    matrices: &[&Matrix],
) -> Result<(Buffer, Vec<usize>)> {
    let too_large = || Error::mismatch(EscapeError::Overflow);
    let (mut words, mut held, mut placed) = (Vec::new(), Vec::new(), Vec::new());
    let (mut len, mut most) = (0_usize, 1_usize);
    for matrix in matrices {
        let Values::Escaped(escaped) = matrix.values() else {
            return Err(Error::contract(EscapeError::Encoded));
        };
        let (rows, cols) = (matrix.rows(), matrix.cols());
        // The codec holds fewer than 2^32 values, rows, columns and escapes.
        let word = |value: usize| u64::try_from(value).map_err(|_| too_large());
        words.extend(escaped.parts.iter().map(Place::address));
        words.extend([
            word(rows)? | word(cols)? << 32,
            word(escaped.escapes)?,
            word(len)?,
        ]);
        held.extend(escaped.parts.iter().map(Place::held));
        placed.push(len);
        let bytes = rows * cols * DType::BF16.size_bytes();
        len = len
            .checked_add(bytes.next_multiple_of(16))
            .ok_or_else(too_large)?;
        most = most.max(rows * (cols / escaped::BLOCK));
    }
    let jobs = table(backend, &words)?;
    let scratch = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    let count = u64::try_from(matrices.len()).map_err(|_| too_large())?;
    let most = u64::try_from(most).map_err(|_| too_large())?;
    let mut args = vec![
        Arg::In(jobs.0),
        Arg::Out(Arc::clone(&scratch.0)),
        Arg::U64(count),
        Arg::U64(most),
    ];
    args.extend(held);
    let function = kernel(backend, "escaped_decode")?;
    record(
        batch,
        Launch::over(&backend.device, function, count * most, args)?,
    );
    Ok((scratch, placed))
}

#[cfg(test)]
mod tests {
    use rheon_core::{
        Completion as _, DenseLayout, Queue as _, ReadBack as _, TensorView, escape, escaped::BLOCK,
    };

    use super::*;

    /// An escaped `bf16` matrix of `shape`: its parts' bytes, and its escapes.
    fn escaped(values: &[u8], shape: [usize; 2]) -> (Vec<Vec<u8>>, usize) {
        let view = TensorView::new(TensorDesc::new(DType::BF16, shape), values).unwrap();
        let (layout, parts) = escape(&DenseLayout::Plain(DType::BF16), shape, &[view])
            .unwrap()
            .unwrap();
        let DenseLayout::Escaped { escapes } = layout else {
            unreachable!("escaped");
        };
        (parts, escapes)
    }

    /// Values of a few common exponents, some far smaller, so that some escape.
    fn escaping(count: usize, seed: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|at| {
                let exponent = if (at + seed) % 13 == 5 {
                    20 + at % 9
                } else {
                    120 + (at * 7 + seed) % 6
                };
                u16::try_from((exponent << 7) | ((at * 31 + seed) % 256))
                    .unwrap()
                    .to_le_bytes()
            })
            .collect()
    }

    /// The values of escaped matrix `parts` of `[rows, cols]` as the decoder reads them, its counts right or wrong: an escape past
    /// the matrix's last reads its last; a code that escapes in a matrix without escapes reads the zero after the common exponents.
    fn clamped(parts: &[Vec<u8>], [rows, cols]: [usize; 2]) -> Vec<u8> {
        let [fractions, codes, blocks, starts, escapes, exponents] = parts else {
            unreachable!("six parts");
        };
        let word = |bytes: &[u8], at: usize| {
            usize::try_from(u32::from_le_bytes(bytes[4 * at..][..4].try_into().unwrap())).unwrap()
        };
        let mut out = Vec::with_capacity(rows * cols * 2);
        for row in 0..rows {
            let row_codes = &codes[row * (cols / 8 * 3)..];
            let mut at = 0;
            for col in 0..cols {
                if col.is_multiple_of(BLOCK) {
                    at = word(starts, row) + word(blocks, row * (cols / BLOCK) + col / BLOCK);
                }
                let (byte, shift) = (col * 3 / 8, col * 3 % 8);
                let next = row_codes.get(byte + 1).copied().unwrap_or(0);
                let code = ((u16::from(row_codes[byte]) | (u16::from(next) << 8)) >> shift) & 7;
                let exponent = if code == 7 {
                    let last = escapes.len().checked_sub(1);
                    let e = last.map_or(exponents[7], |last| escapes[at.min(last)]);
                    at += 1;
                    e
                } else {
                    exponents[usize::from(code)]
                };
                let fraction = u16::from(fractions[row * cols + col]);
                let value = (fraction & 0x80) << 8 | u16::from(exponent) << 7 | (fraction & 0x7f);
                out.extend(value.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn the_tests_reading_is_the_codecs_where_counts_are_right() {
        let shape = [5, 384];
        let values = escaping(shape[0] * shape[1], 3);
        let (parts, escapes) = escaped(&values, shape);
        assert!(escapes > 0);
        assert_eq!(clamped(&parts, shape), values);
        // Row 2 starts past escapes of rows before it, as the device test's wrong block count needs.
        assert!(u32::from_le_bytes(parts[3][8..12].try_into().unwrap()) > 0);
    }

    /// Matrices of three sizes decoded in one launch, each read from its place in the scratch: with right counts, the codec's
    /// values; with wrong ones, the matrix's own bytes as [`clamped`] reads them.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn the_decoder_gives_the_codecs_values_and_stays_within_each_matrix() {
        let backend = Backend::new().unwrap();
        let none: Vec<u8> = (0..2 * 128_u16)
            .flat_map(|i| ((120 + i % 7) << 7 | (i % 128)).to_le_bytes())
            .collect();
        let mut cases = Vec::new();
        for (shape, seed) in [([5, 384], 3), ([3, 128], 8), ([2, 128], 0)] {
            let values = if seed == 0 {
                none.clone()
            } else {
                escaping(shape[0] * shape[1], seed)
            };
            let (parts, escapes) = escaped(&values, shape);
            cases.push((shape, values, parts, escapes));
        }
        assert!(cases[0].3 > 0 && cases[1].3 > 0 && cases[2].3 == 0);
        let mut wrong = cases.clone();
        // Every row's start past its escapes; a block's count past them; a code that escapes in a matrix without any.
        for row in 0..3 {
            wrong[1].2[3][row * 4..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        // Row 2's second block, after a row whose start isn't zero: the sum is past 32 bits.
        let start = u32::from_le_bytes(cases[0].2[3][8..12].try_into().unwrap());
        assert!(start > 0);
        wrong[0].2[2][28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        wrong[2].2[1][0] |= 7;
        for (cases, right) in [(&cases, true), (&wrong, false)] {
            let matrices: Vec<Matrix> = (cases.iter())
                .map(|(shape, _, parts, escapes)| {
                    let descs = escaped::parts(shape[0], shape[1], *escapes).unwrap();
                    let (mut bytes, mut record) = (Vec::new(), Vec::new());
                    for (desc, part) in descs.into_iter().zip(parts) {
                        let start = bytes.len().next_multiple_of(16);
                        bytes.resize(start, 0);
                        bytes.extend(part);
                        record.push(RecordPart {
                            desc,
                            range: start..bytes.len(),
                        });
                    }
                    let desc = TensorDesc::new(DType::U8, [bytes.len()]);
                    let held = backend
                        .upload(&TensorView::new(desc, &bytes).unwrap())
                        .unwrap();
                    let matrix = Escaped::new(&held.0, *shape, *escapes, &record).unwrap();
                    Matrix::new(Values::Escaped(matrix), shape[0], shape[1])
                })
                .collect();
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let refs: Vec<&Matrix> = matrices.iter().collect();
            let (scratch, placed) = decoded(&backend, &mut batch, &refs).unwrap();
            queue.commit(batch).wait_host().unwrap();
            let got = backend.read_back(&scratch).unwrap();
            for ((shape, values, parts, _), at) in cases.iter().zip(placed) {
                let want = if right {
                    values.clone()
                } else {
                    clamped(parts, *shape)
                };
                assert_eq!(got[at..][..want.len()], want, "{shape:?}, right {right}");
            }
        }
    }
}
