//! Scheduler configuration, request and step failures.

use std::sync::Arc;

use rheon_core::{DType, Error};

use crate::Point;

/// A scheduler that cannot be constructed.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    /// A prompt chunk must advance the sequence.
    #[error("chunks of no tokens")]
    ZeroChunk,
}

/// A request that cannot run in the current conversation.
#[derive(Debug, thiserror::Error)]
pub enum RequestError {
    /// There is no prompt to continue.
    #[error("nothing to decode after: read first")]
    DecodeBeforeRead,
    /// There is no prompt against which to check the draft.
    #[error("nothing to check after: read first")]
    CheckBeforeRead,
    /// The held token has already ended this reply.
    #[error("the reply has ended")]
    ReplyEnded,
    /// The requested token is outside the vocabulary.
    #[error("a forced id {token} past the vocabulary of {width}")]
    ForcedToken {
        /// Requested token.
        token: u32,
        /// Number of tokens in the vocabulary.
        width: usize,
    },
}

/// An invalid step or a broken agreement with the model or backend.
#[derive(Debug, thiserror::Error)]
pub enum StepError {
    /// The model provided no input for the step.
    #[error("a plan without tokens")]
    MissingInput,
    /// The decision point has no picks to read.
    #[error("a decision without picks")]
    MissingHead,
    /// The model supplied a host cut without a corresponding landing.
    #[error("a cut at stage {stage} without its landing")]
    MissingLanding {
        /// The stage following the cut.
        stage: usize,
    },
    /// A boundary was visited without a matching cut.
    #[error("an unexpected host boundary")]
    UnexpectedBoundary,
    /// The last scored chunk has no choice.
    #[error("a prompt without a pick")]
    MissingPromptPick,
    /// Rechoosing a held token did not yield a token.
    #[error("a pick chosen again without a pick")]
    MissingHeldPick,
    /// The checked round had no token to return.
    #[error("a round without a pick")]
    MissingRoundPick,
    /// A choice requires a row of scores.
    #[error("a pick without its scores")]
    MissingScores,
    /// A scored step must produce a token.
    #[error("a step without a pick")]
    MissingPick,
    /// The choice buffer holds a different number of words than expected.
    #[error("a choice of {0} words, expected two")]
    ChoiceWords(usize),
    /// The device selected a token outside the vocabulary.
    #[error("a choice {token} past the vocabulary of {width}")]
    InvalidPick {
        /// The token returned.
        token: u32,
        /// Number of tokens in the vocabulary.
        width: usize,
    },
    /// No token met the limit.
    #[error("a pick with nothing left to choose")]
    NoChoice,
    /// The scores contained a NaN.
    #[error("a pick of scores that aren't numbers")]
    NotNumbers,
    /// No score reader supports this element type.
    #[error("unsupported score type {0:?}")]
    ScoreType(DType),
    /// The score buffer does not hold complete rows.
    #[error("{bytes} bytes of rows of {row}")]
    ScoreRows {
        /// Buffer length in bytes.
        bytes: usize,
        /// Row width in bytes.
        row: usize,
    },
    /// The engine saved a point that its sequence cannot restore.
    #[error("incompatible internal checkpoint")]
    IncompatibleCheckpoint,
    /// Publication did not report exactly one outcome.
    #[error("expected one commit, got {0}")]
    CommitCount(usize),
    /// A full step was published but unexpectedly needs replay.
    #[error("a fully accepted step requires replay")]
    UnexpectedReplay,
}

/// A refused explicit restore. Each case returns the intact point.
#[derive(Debug, thiserror::Error)]
pub enum PointError<C> {
    /// Work is still retiring.
    #[error("sequence is busy")]
    Busy(Box<Point<C>>),
    /// The point belongs to an incompatible sequence.
    #[error("a point of another model")]
    Incompatible(Box<Point<C>>),
    /// An earlier fault prevents restoration.
    #[error("engine faulted: {cause}")]
    Faulted {
        /// The first permanent fault.
        #[source]
        cause: Arc<Error>,
        /// The caller's unmodified point.
        point: Box<Point<C>>,
    },
}
