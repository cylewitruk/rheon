//! Training updates: what an update learns from ([`Objective`]), how it steps ([`Optimizer`]), and the [`Trainer`] that runs a
//! model's forwards and backwards for them.

#![forbid(unsafe_code)]

mod lend;
mod objective;
mod optim;
mod sums;
mod trainer;

pub use lend::Folds;
pub use objective::{CrossEntropy, Example, Objective};
pub use optim::{Adam, Optimizer};
pub use sums::{Sums, add_partial};
pub use trainer::{Gradients, Trainer};
