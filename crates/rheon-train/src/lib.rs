//! Training updates: what an update learns from ([`Objective`]), how it steps ([`Optimizer`]), and the [`Trainer`] that runs a
//! model's forwards and backwards for them.

#![forbid(unsafe_code)]

mod lend;
mod objective;
mod optim;
mod run;
mod sums;
mod trainer;

pub use lend::{Folds, LoanError};
pub use objective::{CrossEntropy, Example, Objective, ObjectiveError};
pub use optim::{Adam, AdamError, Optimizer, SavesState};
pub use run::{MANIFEST, Manifest, Owned, Owning, Receipt, Run, RunError};
pub use sums::{GradientError, Sums, add_partial};
pub use trainer::{
    CheckpointError, Gradients, OWNER, OwnerRestore, RestoresOwners, STATE, StateError, TERMS,
    Trainer, TrainerError,
};
