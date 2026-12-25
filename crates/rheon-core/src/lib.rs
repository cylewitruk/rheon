//! Core types and traits for rheon.
//!
//! Dispatch is static throughout: backends, op families (in `rheon-layers`), architectures and
//! expert stores are generic parameters, never trait objects. [`EngineApi`] is object-safe, so a
//! `dyn` adapter could box any engine without changing this crate.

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
pub mod health;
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
pub mod prepare;
pub mod quant;
pub mod records;
pub mod sequence;
pub mod table;
pub mod tensor;
pub mod unwind;

pub use arch::{Architecture, Commit, FreezeStep, SequenceState};
pub use arithmetic::{ExpertArithmetic, Profile, RecordArithmetic, WeightArithmetic};
pub use backend::{
    Backend, Batch, BatchId, Blocks, BufferId, BufferWriter, CacheRows, Completion, DeviceBuffer,
    Frozen, Queue, QueueId, ReadBack, Signal,
};
pub use blocks::{BlockEncoding, Minifloat, ScaleRule};
pub use drive::{Draft, Drive, Scoring};
pub use dtype::DType;
pub use engine::{EngineApi, TokenId, token_ids};
pub use error::{Error, Resource, Result, TransportError};
pub use experts::{
    ExpertKey, ExpertStore, Fill, Guesses, Lease, LeaseTag, Need, Observing, Priority, Released,
    RequestScope, Slot, SlotStatus, observed_by,
};
pub use health::{Faults, Health};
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
pub use sequence::{
    Boundary, Cut, Forwarded, FrozenStep, RestoreError, Sequence, Staged, Step, StepSequence,
    StepSequences, Submitted,
};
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

#[cfg(test)]
mod tests {
    use super::{NOT_A_NUMBER, best_token};

    /// The highest wins, the lowest index of a tie, also at minus infinity; a NaN anywhere, or nothing, says so.
    #[test]
    fn the_best_token_is_the_first_of_the_highest() {
        assert_eq!(best_token([1.0, 3.0, 2.0, 3.0]), 1);
        assert_eq!(best_token([f32::NEG_INFINITY; 3]), 0);
        assert_eq!(best_token([0.0, f32::INFINITY, f32::INFINITY]), 1);
        assert_eq!(best_token([5.0, f32::NAN, 1.0]), NOT_A_NUMBER);
        assert_eq!(best_token([]), NOT_A_NUMBER);
    }
}
