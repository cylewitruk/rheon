//! A decoder that is made of choices.
//!
//! A [`Model`] lists them. [`Decoder`] runs any. Which layer has which kind, and which state, is data: a [`Layout`].

#![forbid(unsafe_code)]

mod decoder;
mod draft;
mod either;
mod ends;
mod exact;
mod experts;
mod feed;
mod stats;
mod tokens;

pub mod spec;

pub use decoder::{
    CompositionError, Decoder, DecoderTerms, DraftError, DraftShortcut, ExecutionError, KeptOf,
    Landing, Loaded, LoadedDraft, Overlaid, Overlay, Own, Part, PartTerms, PlanError, SharedError,
    Slot, StateOf, TermsOf, TrainingError, WorkOf, experts_arithmetic,
};
pub use draft::{
    ConcatJoin, ConcatJoinParams, ConcatJoinWeights, DraftJoin, DraftLayout, Fed, JoinError,
    JoinKind, JoinSlots, NoDraft, StreamJoin, StreamJoinParams, StreamJoinTerms, StreamJoinWeights,
};
pub use either::EitherError;
pub use ends::{
    Apart, Copied, Embeds, Ends, EndsSlots, Halves, HeadError, Picking, Scores, Table, TableParams,
    TableWeights, Whole,
};
pub use exact::{ExactModel, ExactPiece};
pub use experts::{ExpertError, ExpertPart, ExpertPartBack, NoExperts, Routed};
pub use feed::{
    Feed, FeedBack, FeedSlots, Gated, GatedWeights, NoFeed, Scaled, ScaledParams, ScaledWeights,
};
pub use stats::{Asked, AtOnce, Blocking, Blocks, EndsBack, EndsStats, Pass, StatsError, Trained};
pub use tokens::{
    NGrams, NGramsParams, NGramsTerms, NGramsWeights, NoTokens, StateBeside, Tables, TokenError,
    TokenPart, TokenSlots, finish_gather, hashed_ids, start_gather, table_rows,
};

use std::borrow::Cow;

use rheon_core::{
    Activations, Error, QuantFormat, RecordArithmetic, Result,
    ir::{Effect, Passing, StateUse, StepShape},
};
use rheon_layers::residual::{MixReads, ResidualKind};

/// Part indices and block implementations required by the decoder.
#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    /// The part index does not fit the plan.
    #[error("part {at} exceeds the part index space")]
    PartNumber {
        /// Requested index.
        at: usize,
    },
    /// The decoder cannot lower this block.
    #[error("no decoder implementation for {block}")]
    Block {
        /// Operation being lowered.
        block: &'static str,
    },
    /// The sequence belongs to another model.
    #[error("a sequence of another model")]
    Sequence,
}

/// The choices of a model.
pub trait Model: Send + Sync + 'static {
    /// Settings, all of them.
    type Config: Send + Sync;
    /// How weights are stored.
    type Quant: QuantFormat;
    /// What reads the past: a [`TokenMixer`](rheon_mixers::TokenMixer).
    type TokenMixer: 'static;
    /// What else a layer does: a [`Feed`].
    type Feed: 'static;
    /// What adds to the streams from the step's tokens: a [`TokenPart`], or [`NoTokens`].
    type Tokens: 'static;
    /// How a part's output joins the stream.
    type Shortcut: ResidualKind;
    /// From tokens to the first stream, and from the last to scores: an [`Ends`].
    type Ends: 'static;
    /// How the layer that guesses joins the trunk's rows and the tokens after them: a [`DraftJoin`], or [`NoDraft`].
    type Join: 'static;

    /// What a model with these settings is made of, in order.
    fn layout(config: &Self::Config) -> Result<Layout>;

    /// The same, borrowed where the settings hold it. By default, [`layout`](Self::layout)'s, owned.
    fn layout_ref(config: &Self::Config) -> Result<Cow<'_, Layout>> {
        Self::layout(config).map(Cow::Owned)
    }

    /// The layer that guesses, if these settings ask for one. By default, none.
    fn draft(config: &Self::Config) -> Result<Option<DraftLayout>> {
        let _ = config;
        Ok(None)
    }

    /// The same, borrowed where the settings hold it. By default, [`draft`](Self::draft)'s, owned.
    fn draft_ref(config: &Self::Config) -> Result<Option<Cow<'_, DraftLayout>>> {
        Self::draft(config).map(|draft| draft.map(Cow::Owned))
    }

    /// Tokens that end a reply. By default, none.
    fn ends(config: &Self::Config) -> &[u32] {
        let _ = config;
        &[]
    }

    /// Which of its parts' mixes its residual reads once they are written back, as its residual's settings for `config` say
    /// ([`Streams::mix_reads`](rheon_layers::residual::Streams::mix_reads)): a model is refused unless they agree. By default, none.
    fn mix_reads(config: &Self::Config) -> MixReads {
        let _ = config;
        MixReads::NONE
    }

    /// Whether layer `layer`'s shared expert, beside its routed experts, is a term of their sum before it rounds, rather than added
    /// after: as it must be where the experts weigh their own picks, and mustn't be where they don't. By default, never.
    fn shared_in_sum(config: &Self::Config, layer: u16) -> bool {
        let _ = (config, layer);
        false
    }

    /// The weights that the products of `of` use in a step of `shape`, a choice for each in its record's order: a reference may
    /// round weights by how many rows a step has. By default, as stored. A model that chooses others for its routed experts says
    /// every choice a step may make in its config's [`ExpertArithmetic`](rheon_core::ExpertArithmetic), which serving ranks check.
    /// A model composed in code chooses them in its pieces' descriptions ([`spec::Resolved::arithmetic`]).
    fn arithmetic(config: &Self::Config, shape: StepShape, of: ProductsOf) -> RecordArithmetic {
        let _ = (config, shape, of);
        RecordArithmetic::default()
    }

    /// The type of the rows its routers read, as its running `config` knows it: what a guesser of those rows is shown. By default
    /// unknown, and a guesser that must be shown them is refused.
    fn rows(config: &Self::Config) -> Option<Activations> {
        let _ = config;
        None
    }

    /// Whether the [`Tokens`](Work::Tokens) part `part` reads rows of its tables that the host gathers, as tables kept on disk are:
    /// then its ids are made in a stage of their own first, and the step is cut after it and before the part. By default, no part.
    fn rows_from_host(config: &Self::Config, part: u16) -> bool {
        let _ = (config, part);
        false
    }

    /// The declaration each part of its trunk runs, by number, as its layout numbers them: the parts of one declaration share its
    /// weights, and may share terms on them. By default empty: every part is its own.
    fn declared(config: &Self::Config) -> &[u32] {
        let _ = config;
        &[]
    }
}

/// What a slot that a model leaves empty has ([`NoFeed`], [`NoTokens`]), of which there is nothing: no part of it can be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Never {}

/// What a model chooses the weights of products for, by a step's shape ([`Model::arithmetic`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductsOf {
    /// The feed-forward of a part, by number: its own, or the shared expert beside its routed experts.
    Feed(u16),
    /// The routed experts of a layer, by number.
    Experts(u16),
    /// The join of the layer that guesses.
    Join,
}

/// The parts of a model, in order.
pub type Layout = Vec<Work<Uses, (), StateUse>>;

/// The number of the part at `at` in order, the trunk's first, then a layer's that guesses: fails past the last that a `u16` numbers.
pub fn part_number(at: usize) -> Result<u16> {
    u16::try_from(at).map_err(|_| Error::request(DecoderError::PartNumber { at }))
}

/// What a part that reads the past uses: states, and values of the step that parts pass on, numbered in the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Uses {
    /// The states it uses, each once. Its mixer is handed them in this order.
    pub states: Vec<StateUse>,
    /// The values it reads, each written by an earlier part.
    pub reads: Vec<u16>,
    /// The values it writes, each once in the model.
    pub writes: Vec<u16>,
}

impl Uses {
    /// What it does with each of its states, in order.
    pub fn effects(&self) -> Vec<Effect> {
        self.states.iter().map(|used| used.effect).collect()
    }

    /// How many values it reads and writes.
    pub const fn passing(&self) -> Passing {
        Passing {
            reads: self.reads.len(),
            writes: self.writes.len(),
        }
    }
}

/// One state, and no values.
impl From<StateUse> for Uses {
    fn from(used: StateUse) -> Self {
        Self {
            states: vec![used],
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }
}

/// What a part does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work<M, F, U = M> {
    /// It reads the past.
    TokenMixer(M),
    /// It doesn't.
    Feed(F),
    /// The routed experts of layer `0`, and a feed beside them on the same input, if it has one, whose output is added to theirs.
    Experts(u16, Option<F>),
    /// It adds to the streams what it makes of the step's tokens and a state, between the parts before and after it, without joining
    /// them itself.
    Tokens(U),
}
