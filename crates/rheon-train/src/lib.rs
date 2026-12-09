//! Training updates: what an update learns from ([`Objective`]), how it steps ([`Optimizer`]), and the [`Trainer`] that runs a
//! model's forwards and backwards for them.

#![forbid(unsafe_code)]

mod lend;
mod objective;
mod optim;
mod run;
mod sums;
mod trainer;

pub use lend::Folds;
pub use objective::{CrossEntropy, Example, Objective};
pub use optim::{Adam, Optimizer, SavesState};
pub use run::{MANIFEST, Manifest, Owned, Owning, Receipt, Run};
pub use sums::{Sums, add_partial};
pub use trainer::{Gradients, OWNER, STATE, TERMS, Trainer};
