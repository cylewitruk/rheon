//! The copied request and reply of a frozen expert backward.

use std::{collections::BTreeMap, ops::Range};

use rheon_core::{Activations, DType, Error, Picks, RecordArithmetic, Result, TensorDesc};

use crate::request::pack_rows;
use crate::{Asked, ExchangeError, packed_len, unpack};

/// The transport tag for a frozen-backward frame. Forward expert tags are layer numbers.
pub const BACKWARD_TAG: u64 = 1 << u16::BITS;

/// Identity of a backward exchange, unique on its link across steps and retries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackwardId {
    /// The pass's chunk step.
    pub step: u64,
    /// The original forward block occurrence in that step.
    pub occurrence: u32,
    /// The experts' layer.
    pub layer: u16,
}

/// What an expert backward returns, one row and one scalar per pick, where requested.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickGradients<T> {
    /// Cotangents of the expert inputs.
    pub inputs: Option<T>,
    /// Cotangents of the pick weights.
    pub weights: Option<T>,
}

impl<T> PickGradients<T> {
    /// Applies the same conversion to both requested outputs.
    pub fn map<U>(self, mut convert: impl FnMut(T) -> U) -> PickGradients<U> {
        PickGradients {
            inputs: self.inputs.map(&mut convert),
            weights: self.weights.map(convert),
        }
    }

    /// The requested output lengths.
    pub fn lengths(&self, len: impl Fn(&T) -> usize) -> PickGradients<usize> {
        PickGradients {
            inputs: self.inputs.as_ref().map(&len),
            weights: self.weights.as_ref().map(len),
        }
    }
}

/// An owner's part of a frozen backward, with finished device or host operands.
pub struct BackwardShare<'a, T> {
    /// Which target in the provider receives the work.
    pub target: u16,
    /// Which rank in the placement owns the work, for reports and failures.
    pub placed: u16,
    /// Which step and block made the request.
    pub id: BackwardId,
    /// What the forward's projections used.
    pub arithmetic: &'a RecordArithmetic,
    /// What the actual forward selected, in expert order.
    pub picks: &'a Picks,
    /// A row of the forward inputs.
    pub activations: Activations,
    /// All the rows of this chunk, in the forward's type.
    pub x: T,
    /// Their unweighted output cotangents, in f32.
    pub dy: T,
}

impl<'a, T> BackwardShare<'a, T> {
    /// The same work with the rows in a different representation.
    pub fn with_rows<U>(&self, x: U, dy: U) -> BackwardShare<'a, U> {
        BackwardShare {
            target: self.target,
            placed: self.placed,
            id: self.id,
            arithmetic: self.arithmetic,
            picks: self.picks,
            activations: self.activations,
            x,
            dy,
        }
    }
}

/// Bytes in the frame identity, including its output flags and kind.
pub const REPLY_HEAD: usize = 16;

/// The request identity and the size of the forward-format body.
const REQUEST_HEAD: usize = REPLY_HEAD + 8;
const REQUEST: u8 = 1;
const REPLY: u8 = 2;

/// The output flags that accompany an exchange.
fn flags<T>(out: &PickGradients<T>) -> u8 {
    u8::from(out.inputs.is_some()) | (u8::from(out.weights.is_some()) << 1)
}

/// Writes the little-endian identity and the kind of frame.
fn head(out: &mut [u8], id: BackwardId, kind: u8, flags: u8) {
    out[..8].copy_from_slice(&id.step.to_le_bytes());
    out[8..12].copy_from_slice(&id.occurrence.to_le_bytes());
    out[12..14].copy_from_slice(&id.layer.to_le_bytes());
    out[14] = flags;
    out[15] = kind;
}

/// Reads a frame identity and output flags of the required kind.
fn identity(bytes: &[u8], kind: u8) -> Option<(BackwardId, u8)> {
    if bytes.get(15).copied()? != kind {
        return None;
    }
    let flags = *bytes.get(14)?;
    if flags > 3 {
        return None;
    }
    Some((
        BackwardId {
            step: u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?),
            occurrence: u32::from_le_bytes(bytes.get(8..12)?.try_into().ok()?),
            layer: u16::from_le_bytes(bytes.get(12..14)?.try_into().ok()?),
        },
        flags,
    ))
}

/// Packs rows once in their first pick's order and renumbers the sent picks to match them.
pub fn pack_backward<T>(
    share: &BackwardShare<'_, &[u8]>,
    out: &PickGradients<T>,
) -> Result<Vec<u8>> {
    let picks = share.picks;
    picks.check_weights()?;
    if picks.picks.is_empty()
        || share.activations.width == 0
        || !picks.picks.is_sorted_by_key(|(_, expert)| *expert)
    {
        return Err(Error::mismatch(ExchangeError::Packing));
    }
    let row = share.activations.rows(1).try_byte_len()?;
    let gradient = TensorDesc::new(DType::F32, [1, share.activations.width]).try_byte_len()?;
    share
        .activations
        .rows(picks.rows)
        .check_bytes(share.x.len())?;
    TensorDesc::new(DType::F32, [picks.rows, share.activations.width])
        .check_bytes(share.dy.len())?;

    let mut row_ids = BTreeMap::new();
    let mut rows = Vec::new();
    let mut chosen = picks.clone();
    for (pick, _) in &mut chosen.picks {
        let before = pick.row;
        if before >= picks.rows {
            return Err(Error::mismatch(ExchangeError::Packing));
        }
        pick.row = *row_ids.entry(before).or_insert_with(|| {
            let at = rows.len();
            rows.push(before);
            at
        });
    }
    chosen.rows = rows.len();

    let overflow = || Error::mismatch(ExchangeError::Length);
    let x_bytes = row.checked_mul(rows.len()).ok_or_else(overflow)?;
    let dy_bytes = gradient.checked_mul(rows.len()).ok_or_else(overflow)?;
    let len = packed_len(share.arithmetic, chosen.picks.len(), x_bytes).ok_or_else(overflow)?;
    let end = REQUEST_HEAD.checked_add(len).ok_or_else(overflow)?;
    let total = end.checked_add(dy_bytes).ok_or_else(overflow)?;
    let mut bytes = vec![0; total];
    head(&mut bytes, share.id, REQUEST, flags(out));
    bytes[REPLY_HEAD..REQUEST_HEAD].copy_from_slice(&(len as u64).to_le_bytes());
    pack_rows(
        &mut bytes[REQUEST_HEAD..end],
        share.id.layer,
        share.arithmetic,
        &chosen,
        x_bytes,
        |x| {
            for (to, &from) in x.chunks_exact_mut(row).zip(&rows) {
                to.copy_from_slice(&share.x[from * row..][..row]);
            }
        },
    )
    .ok_or_else(|| Error::contract(ExchangeError::Packing))?;
    for (to, &from) in bytes[end..].chunks_exact_mut(gradient).zip(&rows) {
        to.copy_from_slice(&share.dy[from * gradient..][..gradient]);
    }
    Ok(bytes)
}

/// Operands decoded from a frozen-backward request.
pub struct AskedBackward<'a> {
    /// Identity echoed in the reply.
    pub id: BackwardId,
    /// The request's forward-format operands, with compacted rows.
    pub asked: Asked<'a>,
    /// One unweighted f32 row per sent row.
    pub dy: &'a [u8],
    /// Which cotangents the reply returns.
    pub out: PickGradients<()>,
}

/// Reads a backward request with the same arithmetic and pick representation as a forward.
pub fn unpack_backward(bytes: &[u8]) -> Option<AskedBackward<'_>> {
    let (id, flags) = identity(bytes, REQUEST)?;
    let len = u64::from_le_bytes(bytes.get(REPLY_HEAD..REQUEST_HEAD)?.try_into().ok()?);
    let end = REQUEST_HEAD.checked_add(usize::try_from(len).ok()?)?;
    let asked = unpack(bytes.get(REQUEST_HEAD..end)?)?;
    if asked.layer != id.layer
        || asked.picks.rows == 0
        || asked.picks.picks.is_empty()
        || !asked.picks.picks.is_sorted_by_key(|(_, expert)| *expert)
        || asked
            .picks
            .picks
            .iter()
            .any(|(pick, _)| pick.row >= asked.picks.rows)
    {
        return None;
    }
    Some(AskedBackward {
        id,
        asked,
        dy: bytes.get(end..)?,
        out: PickGradients {
            inputs: (flags & 1 != 0).then_some(()),
            weights: (flags & 2 != 0).then_some(()),
        },
    })
}

/// The exact reply length, including its identity and kind.
pub fn reply_len(out: PickGradients<usize>) -> Result<usize> {
    REPLY_HEAD
        .checked_add(out.inputs.unwrap_or_default())
        .and_then(|len| len.checked_add(out.weights.unwrap_or_default()))
        .ok_or_else(|| Error::mismatch(ExchangeError::Length))
}

/// Where a checked reply's requested outputs lie.
pub fn reply_ranges(
    bytes: &[u8],
    id: BackwardId,
    out: PickGradients<usize>,
) -> Result<PickGradients<Range<usize>>> {
    let len = reply_len(out)?;
    if bytes.len() != len {
        return Err(Error::mismatch(ExchangeError::Reply {
            got: bytes.len(),
            len,
        }));
    }
    if identity(bytes, REPLY) != Some((id, flags(&out))) {
        return Err(Error::mismatch(ExchangeError::Identity));
    }
    let at = REPLY_HEAD + out.inputs.unwrap_or_default();
    Ok(PickGradients {
        inputs: out.inputs.map(|_| REPLY_HEAD..at),
        weights: out.weights.map(|_| at..len),
    })
}

/// The lengths of the requested cotangents for `picks` picks and one f32 row of `stride` bytes.
pub fn gradient_lengths<T>(
    out: &PickGradients<T>,
    picks: usize,
    stride: usize,
) -> Result<PickGradients<usize>> {
    let bytes = |requested, size: usize| -> Result<Option<usize>> {
        if requested {
            let len = picks
                .checked_mul(size)
                .ok_or_else(|| Error::mismatch(ExchangeError::Length))?;
            Ok(Some(len))
        } else {
            Ok(None)
        }
    };
    Ok(PickGradients {
        inputs: bytes(out.inputs.is_some(), stride)?,
        weights: bytes(out.weights.is_some(), size_of::<f32>())?,
    })
}

/// Writes the reply's identity with room for its requested outputs.
pub fn reply_frame(id: BackwardId, out: PickGradients<usize>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; reply_len(out)?];
    head(&mut bytes, id, REPLY, flags(&out));
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use rheon_core::{PickId, WeightArithmetic};

    use super::*;

    const ID: BackwardId = BackwardId {
        step: 45,
        occurrence: 6,
        layer: 2,
    };

    #[test]
    fn a_request_compacts_rows_and_keeps_repeated_and_unweighted_picks() {
        let picks = Picks {
            rows: 4,
            picks: vec![
                (
                    PickId {
                        row: 2,
                        position: 0,
                    },
                    0,
                ),
                (
                    PickId {
                        row: 2,
                        position: 1,
                    },
                    0,
                ),
                (
                    PickId {
                        row: 1,
                        position: 1,
                    },
                    1,
                ),
                (
                    PickId {
                        row: 2,
                        position: 2,
                    },
                    1,
                ),
            ],
            weights: vec![0.0, 0.8, 0.25, 0.4],
        };
        let activations = Activations {
            dtype: DType::BF16,
            width: 2,
        };
        let arithmetic = RecordArithmetic::from(vec![WeightArithmetic::Rounded]);
        let x = [0, 1, 2, 3].map(|value| [value; 4]).concat();
        let dy = [4, 5, 6, 7].map(|value| [value; 8]).concat();
        let share = BackwardShare {
            target: 1,
            placed: 1,
            id: ID,
            arithmetic: &arithmetic,
            picks: &picks,
            activations,
            x: x.as_slice(),
            dy: dy.as_slice(),
        };
        let out = PickGradients {
            inputs: None::<()>,
            weights: Some(()),
        };

        let mut bytes = pack_backward(&share, &out).unwrap();
        let decoded = unpack_backward(&bytes).unwrap();
        assert_eq!(decoded.id, ID);
        assert_eq!(decoded.out, out);
        assert_eq!(decoded.asked.arithmetic, arithmetic);
        assert_eq!(decoded.asked.picks.rows, 2);
        assert_eq!(decoded.asked.picks.weights, picks.weights);
        let compacted: Vec<_> = decoded
            .asked
            .picks
            .picks
            .iter()
            .map(|(pick, expert)| (pick.row, *expert))
            .collect();
        assert_eq!(compacted, [(0, 0), (0, 0), (1, 1), (0, 1)]);
        assert_eq!(decoded.asked.x, &[[2; 4], [1; 4]].concat());
        assert_eq!(decoded.dy, &[[6; 8], [5; 8]].concat());

        bytes[15] = REPLY;
        assert!(unpack_backward(&bytes).is_none());
    }

    #[test]
    fn a_reply_binds_identity_kind_and_lengths_before_writes() {
        let both = PickGradients {
            inputs: Some(32),
            weights: Some(8),
        };
        let bytes = reply_frame(ID, both).unwrap();
        let slices = reply_ranges(&bytes, ID, both).unwrap();
        assert_eq!(slices.inputs, Some(16..48));
        assert_eq!(slices.weights, Some(48..56));

        let swapped = PickGradients {
            inputs: None,
            weights: Some(40),
        };
        assert!(reply_ranges(&bytes, ID, swapped).is_err());
        assert!(reply_ranges(&bytes[..55], ID, both).is_err());
        for at in [0, 8, 12, 15] {
            let mut forged = bytes.clone();
            forged[at] ^= 1;
            assert!(reply_ranges(&forged, ID, both).is_err());
        }

        let receipt = PickGradients {
            inputs: None,
            weights: None,
        };
        let bytes = reply_frame(ID, receipt).unwrap();
        assert_eq!(bytes.len(), REPLY_HEAD);
        assert_eq!(
            reply_ranges(&bytes, ID, receipt).unwrap(),
            receipt.map(|_| 0..0)
        );
    }
}
