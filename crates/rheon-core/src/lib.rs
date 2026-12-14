//! Core types and traits for rheon.
//!
//! Dispatch is static throughout: backends, op families (in `rheon-layers`), architectures and
//! expert stores are generic parameters, never trait objects. [`EngineApi`] is the one object-safe trait, so a
//! `rheon-dyn` adapter can box any engine without changing this crate.

// Only to declare what lends memory to another device (`pins`); there is no `unsafe` block.
#![deny(unsafe_code)]

pub mod arch;
pub mod arithmetic;
pub mod backend;
pub mod blocks;
pub mod capability;
pub mod drive;
pub mod dtype;
pub mod engine;
pub mod error;
pub mod escaped;
pub mod experts;
pub mod host;
pub mod ir;
pub mod lower;
pub mod ops;
pub mod params;
pub mod pass;
#[allow(
    unsafe_code,
    reason = "declares an `unsafe` trait and an `unsafe` method; nothing here is `unsafe` code"
)]
pub mod pins;
pub mod quant;
pub mod records;
pub mod sequence;
pub mod table;
pub mod tensor;

pub use arch::{Architecture, Commit, SequenceState};
pub use arithmetic::{ExpertArithmetic, Profile, RecordArithmetic, WeightArithmetic};
pub use backend::{
    Backend, Batch, BatchId, Blocks, BufferId, BufferWriter, CacheRows, Completion, DeviceBuffer,
    Frozen, Queue, QueueId, ReadBack, Signal,
};
pub use blocks::{BlockEncoding, Minifloat, ScaleRule};
pub use drive::{Draft, Drive, Scoring};
pub use dtype::DType;
pub use engine::{EngineApi, TokenId, token_ids};
pub use error::{Error, Result};
pub use experts::{
    ExpertKey, ExpertStore, Fill, Guesses, Lease, LeaseTag, Priority, Released, RequestScope, Slot,
    SlotStatus,
};
pub use ops::{CombineOrder, PickId, Picks, RouteRow, Routing, check_weights};
pub use params::{ParamKey, ParamUse, ProductKey};
pub use pins::{Landed, Pins};
pub use quant::{
    Dense, DenseEncoding, DenseLayout, DenseMatrix, DenseTensors, Encoded, Encoding, EscapedMatrix,
    Files, FromFiles, HostMatrix, Layout, PLAIN, QuantFormat, Unchanged, escape, has_parts, named,
    part_of, unknown_encoding,
};
pub use records::{
    Activations, EncodedRecord, Expert, ExpertCatalog, ExpertLayout, ExpertParams, Experts,
    LayerExperts, LayerNames, NoExpert, RecordLayout, RecordMatrix, RecordPart, Records, Set,
    encode_record,
};
pub use sequence::{Boundary, Cut, Sequence, Staged, Step, StepSequence, StepSequences, Submitted};
pub use table::{GatherRows, TableRows};
pub use tensor::{
    Described, Layered, Listed, Numbers, TensorDesc, TensorFile, TensorSource, TensorView,
};

/// What [`best_token`] says of a row with a score that isn't a number.
pub const NOT_A_NUMBER: u32 = u32::MAX;

/// The best of a row's scores: the index of the highest, the lowest of a tie; [`NOT_A_NUMBER`] if one isn't a number, or there are
/// none.
pub fn best_token(scores: impl IntoIterator<Item = f32>) -> u32 {
    let mut best: Option<(f32, u32)> = None;
    for (score, id) in scores.into_iter().zip(0_u32..) {
        if score.is_nan() {
            return NOT_A_NUMBER;
        }
        if best.is_none_or(|(highest, _)| score > highest) {
            best = Some((score, id));
        }
    }
    best.map_or(NOT_A_NUMBER, |(_, id)| id)
}

/// How two scored things rank: the higher score first, NaN last, and of equal scores the lower id. One total order: keeping the best
/// `k` and sorting them is the same as sorting all and keeping the first `k`.
pub fn rank<I: Ord>(a: &(f32, I), b: &(f32, I)) -> std::cmp::Ordering {
    let scores = match (a.0.is_nan(), b.0.is_nan()) {
        (false, false) => b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal),
        (a, b) => a.cmp(&b),
    };
    scores.then_with(|| a.1.cmp(&b.1))
}

/// What a check keeps, as [`decide`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    /// Rows kept: the first, and each guess that the row before it picked.
    pub kept: usize,
    /// The token after the last kept row: its pick.
    pub next: u32,
    /// Whether a row that the decision read had a score that isn't a number. Nothing is kept then.
    pub failed: bool,
}

impl Decision {
    /// Words of its record on the device: rows kept, the next token, whether it failed, and the index of the guessing layer's pair
    /// that goes on.
    pub const WORDS: usize = 4;

    /// The record, for a step whose guessing layer has a pair for a row that waited, if `waited`.
    pub fn record(&self, waited: bool) -> [u32; Self::WORDS] {
        let pair = usize::from(waited) + self.kept - 1;
        [
            self.kept,
            self.next as usize,
            usize::from(self.failed),
            pair,
        ]
        .map(|word| u32::try_from(word).unwrap_or(u32::MAX))
    }

    /// Reads a record back, if it holds a decision for a check of `rows` rows, after a row that waited if `waited`: every word as
    /// [`record`](Self::record) writes it.
    pub fn read(record: &[u8], rows: usize, waited: bool) -> Option<Self> {
        let words: &[[u8; 4]; Self::WORDS] = record.as_chunks::<4>().0.as_array()?;
        if record.len() != Self::WORDS * 4 {
            return None;
        }
        let words = words.map(u32::from_le_bytes);
        let kept = usize::try_from(words[0])
            .ok()
            .filter(|kept| (1..=rows).contains(kept))?;
        let failed = match words[2] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let decision = Self {
            kept,
            next: words[1],
            failed,
        };
        // A decision that read only numbers has a next token.
        let whole = failed || decision.next != NOT_A_NUMBER;
        (whole && decision.record(waited) == words).then_some(decision)
    }
}

/// What a check of `tokens` keeps, from each row's best token `picks`: the first row, then each guess that the row before it
/// picked, up to the first that it didn't; the token after them is the last kept row's pick. A row that it reads whose pick is
/// [`NOT_A_NUMBER`] fails it.
pub fn decide(picks: &[u32], tokens: &[u32]) -> Decision {
    let mut kept = 1;
    while kept < tokens.len()
        && picks.get(kept - 1) == Some(&tokens[kept])
        && tokens[kept] != NOT_A_NUMBER
    {
        kept += 1;
    }
    let next = picks.get(kept - 1).copied().unwrap_or(NOT_A_NUMBER);
    let failed = picks
        .get(..kept)
        .is_none_or(|read| read.contains(&NOT_A_NUMBER));
    Decision { kept, next, failed }
}

/// The tokens after the guessing layer's pairs once a check of `tokens` has decided: those after the row that waited, if one did,
/// and after each kept row, the room full, padded with the next token. All zeros if the decision failed.
pub fn tokens_after(tokens: &[u32], decision: &Decision, waited: bool, room: usize) -> Vec<u32> {
    if decision.failed {
        return vec![0; room];
    }
    let mut after: Vec<u32> = tokens[usize::from(!waited)..decision.kept].to_vec();
    after.push(decision.next);
    after.resize(room, decision.next);
    after
}

#[cfg(test)]
mod tests {
    use super::{Decision, NOT_A_NUMBER, best_token, decide, tokens_after};

    /// The highest wins, the lowest index of a tie, also at minus infinity; a NaN anywhere, or nothing, says so.
    #[test]
    fn the_best_token_is_the_first_of_the_highest() {
        assert_eq!(best_token([1.0, 3.0, 2.0, 3.0]), 1);
        assert_eq!(best_token([f32::NEG_INFINITY; 3]), 0);
        assert_eq!(best_token([0.0, f32::INFINITY, f32::INFINITY]), 1);
        assert_eq!(best_token([5.0, f32::NAN, 1.0]), NOT_A_NUMBER);
        assert_eq!(best_token([]), NOT_A_NUMBER);
    }

    /// A right guess keeps both rows, a wrong one the first; a NaN read fails it, one after where it stops doesn't.
    #[test]
    fn a_check_keeps_the_guesses_that_were_picked() {
        let right = decide(&[7, 9], &[3, 7]);
        assert_eq!(
            right,
            Decision {
                kept: 2,
                next: 9,
                failed: false
            }
        );
        assert_eq!(tokens_after(&[3, 7], &right, true, 3), [3, 7, 9]);
        assert_eq!(tokens_after(&[3, 7], &right, false, 2), [7, 9]);
        let wrong = decide(&[8, 9], &[3, 7]);
        assert_eq!(
            wrong,
            Decision {
                kept: 1,
                next: 8,
                failed: false
            }
        );
        assert_eq!(tokens_after(&[3, 7], &wrong, false, 2), [8, 8]);
        assert!(decide(&[NOT_A_NUMBER, 9], &[3, 7]).failed);
        assert!(!decide(&[8, NOT_A_NUMBER], &[3, 7]).failed);
        assert!(decide(&[7, NOT_A_NUMBER], &[3, 7]).failed);
        let record = right.record(true);
        assert_eq!(record, [2, 9, 0, 2]);
        let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(Decision::read(&bytes, 2, true), Some(right));
        assert_eq!(Decision::read(&bytes, 1, true), None);
        // The pair's index has to agree too.
        assert_eq!(Decision::read(&bytes, 2, false), None);
        assert_eq!(Decision::read(&bytes[..12], 2, true), None);
        assert_eq!(
            Decision::read(&[bytes.clone(), vec![0; 4]].concat(), 2, true),
            None
        );
        let unread = Decision {
            kept: 1,
            next: NOT_A_NUMBER,
            failed: false,
        }
        .record(false);
        let unread: Vec<u8> = unread.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(Decision::read(&unread, 2, false), None);
    }
}
