//! A decoder that is made of choices.
//!
//! A [`Model`] lists them. [`Decoder`] runs any. Which layer has which kind, and which state, is data: a [`Layout`].

#![forbid(unsafe_code)]

mod decoder;
mod ends;
mod feed;

pub use decoder::{Decoder, Loaded, Part, StateOf, WorkOf};
pub use ends::{Ends, Table, TableParams, TableWeights};
pub use feed::{Feed, Gated, GatedWeights};

use rheon_core::{QuantFormat, Result, ir::StateUse};
use rheon_layers_residual::ResidualKind;
use serde::de::DeserializeOwned;

/// The choices of a model.
pub trait Model: Send + Sync + 'static {
    /// Settings, all of them.
    type Config: DeserializeOwned + Send + Sync;
    /// How weights are stored.
    type Quant: QuantFormat;
    /// What reads the past: a [`Mixer`](rheon_mixers::Mixer).
    type Mixer: 'static;
    /// What else a layer does: a [`Feed`].
    type Feed: 'static;
    /// How a part's output joins the stream.
    type Shortcut: ResidualKind;
    /// From tokens to the first stream, and from the last to scores: an [`Ends`].
    type Ends: 'static;

    /// What a model with these settings is made of, in order.
    fn layout(config: &Self::Config) -> Result<Layout>;
}

/// The parts of a model, in order.
pub type Layout = Vec<Work<StateUse, ()>>;

/// What a part does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work<M, F> {
    /// It reads the past.
    Mixer(M),
    /// It doesn't.
    Feed(F),
}
