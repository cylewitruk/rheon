//! Parts of a model on another device of its host.
//!
//! [`Elsewhere`] is a mixer, a feed, a token part, ends, a half of them or a join that has another run on a device beside the model's, where its weights and its state
//! are: `attention.on(&cores)` describes one ([`OnDevice`]). A piece that sends something else is written over a [`Crossing`], which has
//! work done there and brings back what it made.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod crossing;
mod described;
mod piece;
mod state;

pub use crossing::{Carry, Crossing, CrossingError, Sent, There, ThroughHost};
pub use described::{Beside, OnDevice};
pub use piece::{Elsewhere, ElsewhereError, ElsewhereParams};
pub use state::{StateElsewhere, StateParams, StepElsewhere};
