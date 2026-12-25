//! Parts of a model on another device of its host.
//!
//! [`Elsewhere`] is a [`TokenMixer`](rheon_mixers::TokenMixer) that has another run on a device beside the model's, where its weights and
//! its state are: `attention.on(&cores)` describes one ([`OnDevice`]). A piece that sends something else than its rows is written over a
//! [`Crossing`], which has work done there and brings back what it made.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod crossing;
mod described;
mod mixer;
mod state;

pub use crossing::{Carry, Crossing, CrossingError, Sent, There, ThroughHost};
pub use described::{Beside, OnDevice};
pub use mixer::{Elsewhere, ElsewhereError, ElsewhereParams};
pub use state::{StateElsewhere, StateParams, StepElsewhere};
