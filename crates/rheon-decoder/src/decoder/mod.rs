use std::{
    borrow::Cow,
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    fmt,
    marker::PhantomData,
    mem, ptr,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_core::{
    Activations, Architecture, Backend, DType, DeviceBuffer as _, Draft, Drive, Error, Expert as _,
    ExpertCatalog, Experts, ParamKey, ParamUse, ProductKey, Queue, ReadBack, RecordArithmetic,
    Result, Scoring, SequenceState, TensorDesc,
    ir::{
        Bindings, Block, Bound, Effect, Grads, Lane, Mix, PlanCtx, Scored, Stage, StateUse,
        StepPlan, StepShape, Training, ValueId, ValueKind,
    },
    lower::LowerCx,
    sequence::{Boundary, Cut},
};
use rheon_layers::{
    base::{ExactTerm, Fill, Gather, Keep, NoTerm, SlotVisit, Term, TermRecords, within},
    moe::RouteBoundary,
    residual::{KindGrads, MixReads, Residual, ResidualKind, Streams},
};
use rheon_mixers::{Passed, TokenMixer, TokenMixerSlots};
use rheon_states::{Held, Or, Paired, Pairing, RowTensor, State, States, pair};

use crate::{
    Blocking, DecoderError, DraftJoin, DraftLayout, Ends, EndsSlots, ExpertPart, Fed, Feed,
    FeedSlots, JoinKind, JoinSlots, Layout, Model, NoExperts, Picking, ProductsOf,
    StateBeside as _, TokenPart, TokenSlots, Uses, Work, part_number,
};

mod draft;
mod shared;
mod train;

pub use draft::DraftError;
pub use shared::{Overlaid, Overlay, Own, SharedError, TermsOf};
use shared::{Runs, Shared};
pub use train::TrainingError;

/// Decoder parts, weights and state layout at construction.
#[derive(Debug, thiserror::Error)]
pub enum CompositionError {
    /// Term and part counts differ.
    #[error("terms of {actual} parts for a model of {expected}")]
    Terms {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The terms target another part kind.
    #[error("terms of another kind of part for part {at}")]
    TermKind {
        /// Part index.
        at: usize,
    },
    /// Join terms require a draft layer.
    #[error("terms of a join for a model without a layer that guesses")]
    Join,
    /// The terms target another declaration kind.
    #[error("terms of another kind of part for declaration {declaration}")]
    Declaration {
        /// Declaration index.
        declaration: u32,
    },
    /// The loaded draft parts differ from the settings.
    #[error("a layer that guesses whose parts aren't those of its settings")]
    DraftParts,
    /// The waiting state is out of order.
    #[error("the waiting row's state is {actual}, not the one after {expected} others")]
    Waiting {
        /// Observed value.
        actual: u16,
        /// Required value.
        expected: usize,
    },
    /// Draft and trunk streams have different types or widths.
    #[error("a layer that guesses of streams of {own:?} after a trunk of {trunk:?}")]
    Streams {
        /// Draft streams.
        own: TensorDesc,
        /// Trunk streams.
        trunk: TensorDesc,
    },
    /// Draft merging cannot read the last mix.
    #[error("a layer that guesses whose merge reads its last mix")]
    DraftMix,
    /// Only one of the settings and weights defines a draft.
    #[error(
        "a layer that guesses loaded for settings without one, or not loaded for settings with one"
    )]
    Draft,
    /// The loaded parts differ from the settings.
    #[error("a model's parts aren't those of its settings")]
    Parts,
    /// The residual and model disagree on mix reads.
    #[error(
        "a model whose settings read mixes as {reads:?} and whose residual reads them as {actual:?}"
    )]
    Reads {
        /// Mix reads declared by the model.
        reads: MixReads,
        /// Observed value.
        actual: MixReads,
    },
    /// A state has no writer.
    #[error("no part writes state {state}")]
    Writer {
        /// State identifier.
        state: usize,
    },
    /// A part refers to an unknown state.
    #[error("part {at} uses state {state}, which isn't of its layers")]
    State {
        /// Part index.
        at: usize,
        /// State identifier.
        state: u16,
    },
    /// A mixer uses a token part's state, or a token part a mixer's.
    #[error("part {at} uses state {state}, which is of another kind of part")]
    StateKind {
        /// Part index.
        at: usize,
        /// State identifier.
        state: u16,
    },
    /// Join weights disagree with the part.
    #[error(
        "part {at} with weights of joining the streams that it doesn't, or without those that it does"
    )]
    Shortcut {
        /// Part index.
        at: usize,
    },
    /// Draft routing cannot consume tokens.
    #[error("guessing with routes that read tokens")]
    Tokens,
    /// The shared expert and pick weighting disagree.
    #[error(
        "layer {layer} has incompatible settings (shared expert in sum: {in_sum}, weights own picks: {weighs})"
    )]
    Shared {
        /// Layer index.
        layer: u16,
        /// Whether the shared expert is included before rounding.
        in_sum: bool,
        /// Whether experts weight their picks.
        weighs: bool,
    },
}

/// Plan construction and agreement between stages, trained parts and their values.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// The trunk merge needs a mix unavailable when drafting.
    #[error("a layer that guesses beside a residual whose merge reads the last mix")]
    DraftBesideMerge,
    /// The stage trains a declaration its part does not run.
    #[error(
        "plan stage {at} ({block:?}) trains declaration {declaration}, which its part doesn't run"
    )]
    Declaration {
        /// Requested index.
        at: usize,
        /// Operation being lowered.
        block: Block,
        /// Declaration index.
        declaration: u32,
    },
    /// A trained declaration has an unmarked run.
    #[error(
        "part {part} runs declaration {declaration}, which trains, and no stage of it is marked so"
    )]
    MissingStage {
        /// Tensor part.
        part: u16,
        /// Declaration index.
        declaration: u32,
    },
    /// The stage does not belong to this model.
    #[error("plan stage {at} ({block:?}) isn't of this model's settings")]
    Stage {
        /// Requested index.
        at: usize,
        /// Operation being lowered.
        block: Block,
    },
    /// The stage chose different weights for the step.
    #[error(
        "plan stage {at} ({block:?}) uses weights other than those the model chooses for a step of {shape:?}"
    )]
    Weights {
        /// Requested index.
        at: usize,
        /// Operation being lowered.
        block: Block,
        /// Requested shape.
        shape: StepShape,
    },
    /// No stage runs the requested parameter.
    #[error("{unused:?}, which no stage of the plan runs")]
    Unused {
        /// Unused parameter.
        unused: ParamUse,
    },
    /// A value is read before it is written.
    #[error("part {part} reads value {value}, which no part before it writes")]
    Read {
        /// Tensor part.
        part: u16,
        /// Supplied value.
        value: u16,
    },
    /// A value is written twice.
    #[error("value {value} written twice, again by part {part}")]
    Written {
        /// Tensor part.
        part: u16,
        /// Supplied value.
        value: u16,
    },
}

/// Operands and outputs required while lowering the decoder.
#[derive(Debug, thiserror::Error)]
pub enum ExecutionError {
    /// The requested part does not exist.
    #[error("no part {at}")]
    Part {
        /// Part index.
        at: u16,
    },
    /// The trunk has no such part.
    #[error("no part {at} of the trunk")]
    Trunk {
        /// Part index.
        at: u16,
    },
    /// The draft has no such part.
    #[error("no part {at} that guesses")]
    Draft {
        /// Part index.
        at: u16,
    },
    /// There is no last row.
    #[error("no last row of no rows")]
    Empty,
    /// The part produced the wrong number of values.
    #[error("part {sublayer} wrote {actual} values of the step, not {expected}")]
    Outputs {
        /// Part index.
        sublayer: u16,
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The buffer does not split into complete rows.
    #[error("{bytes} bytes of {rows} rows")]
    Extent {
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The host rows were not gathered.
    #[error("no rows gathered for part {sublayer}")]
    Gather {
        /// Part index.
        sublayer: u16,
    },
    /// The state is of another kind of part.
    #[error("part {part} uses a state of another kind of part")]
    State {
        /// Part index.
        part: u16,
    },
    /// The stage refers to another part kind.
    #[error("part {part} is of another kind")]
    Kind {
        /// Tensor part.
        part: u16,
    },
    /// No trained key needs the captured product.
    #[error("a capture of {name} at part {part}, which no key wants")]
    Capture {
        /// Name in the input.
        name: String,
        /// Tensor part.
        part: u16,
    },
    /// The captured product belongs to another stage.
    #[error("a capture of {product} at part {part}'s stage")]
    Product {
        /// Product address.
        product: ProductKey,
        /// Tensor part.
        part: u16,
    },
}

/// What a model's mixers keep of a sequence.
type MixerState<M, B> = <<M as Model>::TokenMixer as TokenMixer<B, <M as Model>::Quant>>::State;

/// What a model's token parts keep of a sequence.
type TokenState<M, B> = <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::State;

/// What a model's layers keep of a sequence: its mixers' state, or either that or its token parts'.
pub type StateOf<M, B> =
    <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::Beside<MixerState<M, B>>;

/// What a model keeps of a sequence: its layers' states, and those of its layer that guesses, if it has one.
pub type KeptOf<M, B> = Paired<StateOf<M, B>>;

/// How a model's layer that guesses joins its streams.
pub type DraftShortcut<M> = <<M as Model>::Join as JoinKind>::Shortcut<<M as Model>::Shortcut>;

type StateParams<M, B> = <StateOf<M, B> as State<B>>::Params;
type JoinParams<M, B> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Params;
type JoinWeights<M, B> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Weights;

type TokenMixerParams<M, B> =
    <<M as Model>::TokenMixer as TokenMixer<B, <M as Model>::Quant>>::Params;
type TokenMixerWeights<M, B> =
    <<M as Model>::TokenMixer as TokenMixer<B, <M as Model>::Quant>>::Weights;
type FeedParams<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Params;
type FeedWeights<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Weights;
type TokenParams<M, B> = <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::Params;
type TokenPending<M, B> = <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::Pending;
type TokenWeights<M, B> = <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::Weights;
type EndParams<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Params;
type EndsPicking<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Picking;
type EndWeights<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Weights;

type TokenMixerTerms<M, B, R> =
    <<M as Model>::TokenMixer as TokenMixer<B, <M as Model>::Quant>>::Terms<R>;
type FeedTerms<M, B, R> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Terms<R>;
type TokenTerms<M, B, R> = <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant>>::Terms<R>;
type EndTerms<M, B, R> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Terms<R>;
type JoinTerms<M, B, R> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Terms<R>;

/// The terms of a part's products, of records `R`, as its kind takes them: of the feed beside routed experts, if any.
pub type PartTerms<M, B, R> =
    Work<TokenMixerTerms<M, B, R>, FeedTerms<M, B, R>, TokenTerms<M, B, R>>;

/// The terms of a model's products, of term `T`.
pub struct DecoderTerms<M: Model, B: Backend, T: Term<B>>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// Each part's, as the model's parts are numbered: the layer that guesses' after the layers'.
    pub parts: Vec<PartTerms<M, B, T::Record>>,
    /// The head's.
    pub ends: EndTerms<M, B, T::Record>,
    /// The layer that guesses' join's, if it has one and they have any.
    pub join: Option<JoinTerms<M, B, T::Record>>,
}

impl<M: Model, B: Backend, T: Term<B>> DecoderTerms<M, B, T>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// None, for the parts of `loaded`.
    pub fn empty(loaded: &Loaded<M, B>) -> Self {
        let parts = (loaded.works())
            .map(|work| match work {
                Work::TokenMixer(_) => Work::TokenMixer(Default::default()),
                Work::Feed(_) => Work::Feed(Default::default()),
                Work::Experts(layer, _) => Work::Experts(*layer, None),
                Work::Tokens(_) => Work::Tokens(Default::default()),
            })
            .collect();
        Self {
            parts,
            ends: Default::default(),
            join: None,
        }
    }

    /// Fails unless they are one for each part of `loaded`, of its kind, and each fits its product.
    fn check(&self, backend: &B, loaded: &Loaded<M, B>) -> Result<()> {
        let parts: Vec<_> = loaded.works().collect();
        if parts.len() != self.parts.len() {
            return Err(Error::request(CompositionError::Terms {
                actual: self.parts.len(),
                expected: parts.len(),
            }));
        }
        for (at, (work, terms)) in parts.into_iter().zip(&self.parts).enumerate() {
            match (work, terms) {
                (Work::TokenMixer((uses, params, weights)), Work::TokenMixer(terms)) => {
                    let layer = (params, &**weights);
                    M::TokenMixer::check_terms::<T>(backend, layer, terms, &uses.effects())?;
                }
                (Work::Feed((params, weights)), Work::Feed(terms)) => {
                    M::Feed::check_terms::<T>(backend, params, weights, terms)?;
                }
                (
                    Work::Experts(layer, Some((params, weights))),
                    Work::Experts(own, Some(terms)),
                ) if layer == own => {
                    M::Feed::check_terms::<T>(backend, params, weights, terms)?;
                }
                (Work::Experts(layer, _), Work::Experts(own, None)) if layer == own => {}
                (Work::Tokens((_, params, weights)), Work::Tokens(terms)) => {
                    M::Tokens::check_terms::<T>(backend, params, weights, terms)?;
                }
                _ => {
                    return Err(Error::request(CompositionError::TermKind { at }));
                }
            }
        }
        let (params, weights) = &loaded.ends;
        M::Ends::check_terms::<T>(backend, params, weights, &self.ends)?;
        match (&self.join, &loaded.draft) {
            (None, _) => Ok(()),
            (Some(terms), Some(draft)) => {
                M::Join::check_terms::<T>(backend, &draft.join.0, &draft.join.1, terms)
            }
            (Some(_), None) => Err(Error::request(CompositionError::Join)),
        }
    }
}

impl<M: Model, B: Backend, T: Term<B>> DecoderTerms<M, B, T>
where
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    /// The terms of `records` for the parts of `loaded`, each in the slot at its address: `parts.4.keys.queries`, `ends.head`,
    /// `join.embed`. Fails on a record that no slot of theirs takes.
    pub fn from_records(loaded: &Loaded<M, B>, records: TermRecords<T::Record>) -> Result<Self> {
        let mut terms = Self::empty(loaded);
        let mut fill = Fill::new(records);
        let (parts, ends, join) = (&mut terms.parts, &mut terms.ends, &mut terms.join);
        visit_slots::<M, B, T::Record>(loaded, parts, None, ends, join, &mut fill)?;
        fill.finish()?;
        Ok(terms)
    }
}

/// The terms of each declaration run more than once, of records `R`, and which parts run it.
type DeclaredOf<'a, M, B, R> = Option<(&'a Runs, &'a mut BTreeMap<u32, PartTerms<M, B, R>>)>;

/// Visits the slots of the products of `loaded`'s parts, those of the declarations that its parts run more than once if they are
/// given, as their first part walks them, its head and its join, by address, in `terms`.
fn visit_slots<M: Model, B: Backend, R: Send + Sync>(
    loaded: &Loaded<M, B>,
    parts: &mut [PartTerms<M, B, R>],
    declared: DeclaredOf<'_, M, B, R>,
    ends: &mut EndTerms<M, B, R>,
    join: &mut Option<JoinTerms<M, B, R>>,
    visit: &mut impl SlotVisit<R>,
) -> Result<()>
where
    M::TokenMixer: TokenMixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    {
        let mut all = within("parts", visit);
        for (at, (work, terms)) in loaded.works().zip(parts).enumerate() {
            let name = at.to_string();
            let mut visit = within(&name, &mut all);
            match (work, terms) {
                (Work::TokenMixer((uses, params, weights)), Work::TokenMixer(terms)) => {
                    M::TokenMixer::slots((params, weights), terms, &uses.effects(), &mut visit)?;
                }
                (Work::Feed((params, weights)), Work::Feed(terms))
                | (Work::Experts(_, Some((params, weights))), Work::Experts(_, Some(terms))) => {
                    M::Feed::slots((params, weights), terms, &mut visit)?;
                }
                (Work::Experts(_, Some((params, weights))), Work::Experts(_, none)) => {
                    let terms = none.get_or_insert_with(Default::default);
                    M::Feed::slots((params, weights), terms, &mut visit)?;
                }
                (Work::Experts(_, None), Work::Experts(..)) => {}
                (Work::Tokens((_, params, weights)), Work::Tokens(terms)) => {
                    M::Tokens::slots((params, weights), terms, &mut visit)?;
                }
                _ => {
                    return Err(Error::request(CompositionError::TermKind { at }));
                }
            }
        }
    }
    if let Some((runs, declared)) = declared {
        let mut all = within("declared", visit);
        for (declaration, at) in runs.declarations() {
            let Some(terms) = declared.get_mut(&declaration) else {
                continue;
            };
            let name = declaration.to_string();
            let mut visit = within(&name, &mut all);
            match (&loaded.parts[usize::from(at[0])].work, terms) {
                (Work::TokenMixer((_, params, weights)), Work::TokenMixer(terms)) => {
                    let effects = runs.effects(at[0]);
                    M::TokenMixer::slots((params, weights), terms, effects, &mut visit)?;
                }
                (Work::Feed((params, weights)), Work::Feed(terms)) => {
                    M::Feed::slots((params, weights), terms, &mut visit)?;
                }
                _ => {
                    return Err(Error::request(CompositionError::Declaration {
                        declaration,
                    }));
                }
            }
        }
    }
    M::Ends::slots(&loaded.ends.1, ends, &mut within("ends", visit))?;
    if let Some(draft) = &loaded.draft {
        let join = join.get_or_insert_with(Default::default);
        M::Join::slots(&draft.join.1, join, &mut within("join", visit))?;
    }
    Ok(())
}

/// `terms`, their records borrowed.
fn borrow_part<M: Model, B: Backend, R: Send + Sync>(
    terms: &PartTerms<M, B, R>,
) -> PartTerms<M, B, &R>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    match terms {
        Work::TokenMixer(terms) => Work::TokenMixer(M::TokenMixer::borrow(terms)),
        Work::Feed(terms) => Work::Feed(M::Feed::borrow(terms)),
        Work::Experts(layer, terms) => Work::Experts(*layer, terms.as_ref().map(M::Feed::borrow)),
        Work::Tokens(terms) => Work::Tokens(M::Tokens::borrow(terms)),
    }
}

/// Settings and weights of what a part does: its weights shared with the other parts that run them.
pub type WorkOf<M, B> = Work<
    (Uses, TokenMixerParams<M, B>, Arc<TokenMixerWeights<M, B>>),
    (FeedParams<M, B>, Arc<FeedWeights<M, B>>),
    (StateUse, TokenParams<M, B>, Arc<TokenWeights<M, B>>),
>;

/// A part of a model, which joins the streams as `R` does: the trunk's, by default.
pub struct Part<M: Model, B: Backend, R: ResidualKind = <M as Model>::Shortcut>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    /// What it does.
    pub work: WorkOf<M, B>,
    /// Weights of how it joins the stream, shared as its work's are: none for a [`Tokens`](Work::Tokens) part, which doesn't.
    pub shortcut: Option<Arc<R::Weights<B>>>,
}

impl<M: Model, B: Backend, R: ResidualKind> Part<M, B, R>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    /// A mixer of its own weights, which uses states as `uses` says, joining the streams by `shortcut`.
    pub fn token_mixer(
        uses: Uses,
        params: TokenMixerParams<M, B>,
        weights: TokenMixerWeights<M, B>,
        shortcut: R::Weights<B>,
    ) -> Self {
        Self {
            work: Work::TokenMixer((uses, params, Arc::new(weights))),
            shortcut: Some(Arc::new(shortcut)),
        }
    }

    /// A feed of its own weights, joining the streams by `shortcut`.
    pub fn feed(
        params: FeedParams<M, B>,
        weights: FeedWeights<M, B>,
        shortcut: R::Weights<B>,
    ) -> Self {
        Self {
            work: Work::Feed((params, Arc::new(weights))),
            shortcut: Some(Arc::new(shortcut)),
        }
    }

    /// Layer `at`'s routed experts, and a feed of its own weights beside them if `feed` is one, joining the streams by `shortcut`.
    pub fn experts(
        at: u16,
        feed: Option<(FeedParams<M, B>, FeedWeights<M, B>)>,
        shortcut: R::Weights<B>,
    ) -> Self {
        let feed = feed.map(|(params, weights)| (params, Arc::new(weights)));
        Self {
            work: Work::Experts(at, feed),
            shortcut: Some(Arc::new(shortcut)),
        }
    }

    /// A part that adds what it makes of the step's tokens and the state `used`.
    pub fn tokens(used: StateUse, params: TokenParams<M, B>, weights: TokenWeights<M, B>) -> Self {
        Self {
            work: Work::Tokens((used, params, Arc::new(weights))),
            shortcut: None,
        }
    }
}

/// A model's settings and weights, loaded.
pub struct Loaded<M: Model, B: Backend>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// The states that its layers keep of a sequence.
    pub states: Vec<StateParams<M, B>>,
    /// Its parts, as its layout has them.
    pub parts: Vec<Part<M, B>>,
    /// Settings of how parts join the stream.
    pub shortcut: <M::Shortcut as ResidualKind>::Params,
    /// Weights of what joins the streams into the rows that the head reads.
    pub last: <M::Shortcut as ResidualKind>::Last<B>,
    /// The ends.
    pub ends: (EndParams<M, B>, EndWeights<M, B>),
    /// The layer that guesses, if its settings ask for one.
    pub draft: Option<LoadedDraft<M, B>>,
}

impl<M: Model, B: Backend> Loaded<M, B>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// What each part does, as the model's parts are numbered: the layer that guesses' after the trunk's.
    fn works(&self) -> impl Iterator<Item = &WorkOf<M, B>> {
        let draft = self.draft.iter().flat_map(|draft| &draft.parts);
        let draft = draft.map(|part| &part.work);
        self.parts.iter().map(|part| &part.work).chain(draft)
    }
}

/// A layer that guesses, loaded: as [`Model::draft`] lays it out.
pub struct LoadedDraft<M: Model, B: Backend>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// The states that it keeps of a sequence over pairs, numbered after the layers'.
    pub states: Vec<StateParams<M, B>>,
    /// Its parts, numbered after the layers'.
    pub parts: Vec<Part<M, B, DraftShortcut<M>>>,
    /// Settings of how its parts join its streams, whose rows are the trunk's.
    pub shortcut: <DraftShortcut<M> as ResidualKind>::Params,
    /// How it joins what it's fed of the trunk's rows and the tokens after them.
    pub join: (JoinParams<M, B>, JoinWeights<M, B>),
    /// Weights of what joins its streams into the rows that the head reads.
    pub last: <DraftShortcut<M> as ResidualKind>::Last<B>,
}

/// A decoder with the choices of `M`, routed experts `E` if it has any, and terms `T` on its products, which give each row alone,
/// each part reading its terms as `S` does: its own, or, installed by address, its own over its declaration's.
pub struct Decoder<M: Model, B: Backend, E = NoExperts, T: Term<B> = NoTerm, S = Own>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    backend: Arc<B>,
    config: M::Config,
    /// Its place in memory identifies the model.
    states: Arc<[Pairing<StateParams<M, B>>]>,
    loaded: Loaded<M, B>,
    experts: E,
    /// The layer that guesses, if it has one: the number of its first part, and its layout.
    guessing: Option<(u16, DraftLayout)>,
    terms: DecoderTerms<M, B, T>,
    /// Terms on the declarations that its parts run more than once.
    shared: Shared<PartTerms<M, B, T::Record>>,
    /// How its head's statistics take a chunk's rows where they can: a wanted blocking, and a budget of bytes for them.
    head: (Blocking, usize),
    /// How each part reads its terms.
    strategy: PhantomData<fn() -> S>,
}

impl<M: Model, B: Backend> Decoder<M, B>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// A model with settings `config`, whose layout the parts of `loaded` must be, without experts.
    pub fn new(backend: Arc<B>, config: M::Config, loaded: Loaded<M, B>) -> Result<Self> {
        Self::with_experts(backend, config, loaded, NoExperts)
    }
}

impl<M: Model, B: Backend, E: ExpertPart<B, M::Quant>> Decoder<M, B, E>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// A model with settings `config`, whose layout the parts of `loaded` must be, and routed experts `experts`, which must have those
    /// of each layer whose parts have experts. Its layer that guesses, if its settings ask for one, must be loaded too.
    pub fn with_experts(
        backend: Arc<B>,
        config: M::Config,
        mut loaded: Loaded<M, B>,
        experts: E,
    ) -> Result<Self> {
        let layout = M::layout_ref(&config)?;
        let guessing = M::draft_ref(&config)?.map(Cow::into_owned);
        let mut states: Vec<_> = mem::take(&mut loaded.states)
            .into_iter()
            .map(Pairing::Plain)
            .collect();
        // The number of the layer that guesses' first part, which only a model that guesses needs.
        let mut first = None;
        match (&guessing, &mut loaded.draft) {
            (None, None) => {}
            (Some(guessing), Some(draft)) => {
                let after = first_draft_part(&layout)?;
                first = Some(after);
                if !same_parts(&draft.parts, &guessing.parts) {
                    return Err(Error::request(CompositionError::DraftParts));
                }
                let own = mem::take(&mut draft.states);
                states.extend(own.into_iter().map(Pairing::Pairs));
                if usize::from(guessing.waiting) != states.len() {
                    return Err(Error::request(CompositionError::Waiting {
                        actual: guessing.waiting,
                        expected: states.len(),
                    }));
                }
                let fed = fed_rows(M::Join::FED, &loaded.shortcut, 1);
                states.push(Pairing::Waiting(RowTensor {
                    dtype: fed.dtype,
                    width: fed.shape.iter().product(),
                }));
                let (trunk, own) = (&loaded.shortcut, &draft.shortcut);
                M::Join::check(&backend, &draft.join.0, &draft.join.1, trunk, own)?;
                // The head and the embedding of the tokens after are the trunk's.
                if (own.dtype(), own.hidden()) != (trunk.dtype(), trunk.hidden()) {
                    return Err(Error::mismatch(CompositionError::Streams {
                        own: own.streams(1),
                        trunk: trunk.streams(1),
                    }));
                }
                if own.mix_reads().merge {
                    return Err(Error::capability(CompositionError::DraftMix));
                }
                check_draft(after, guessing, &states)?;
            }
            _ => {
                return Err(Error::request(CompositionError::Draft));
            }
        }
        if !same_parts(&loaded.parts, &layout) {
            return Err(Error::request(CompositionError::Parts));
        }
        let reads = M::mix_reads(&config);
        if reads != loaded.shortcut.mix_reads() {
            return Err(Error::request(CompositionError::Reads {
                reads,
                actual: loaded.shortcut.mix_reads(),
            }));
        }
        // Any shape has the same states.
        let shape = StepShape::Decode { sequences: 1 };
        let settings = Settings {
            tokens: E::TOKENS,
            rows: M::rows(&config),
            hosted: |part| M::rows_from_host(&config, part),
            reads,
            in_sum: |layer| M::shared_in_sum(&config, layer),
            arithmetic: |of| M::arithmetic(&config, shape, of),
            picks: false,
            fed: M::Join::FED,
            declared: M::declared(&config),
            residual: M::Shortcut::GRADS,
        };
        let scoring = (Scored::Every, None);
        let plan = plan::<B>(&layout, guessing.as_ref(), shape, &settings, scoring)?;
        plan.validate()?;
        let written = |state| u16::try_from(state).is_ok_and(|s| plan.writer(s).is_some());
        if let Some(state) = (0..states.len()).find(|&state| !written(state)) {
            return Err(Error::request(CompositionError::Writer { state }));
        }
        check_parts(&loaded, &states, &experts, |layer| {
            M::shared_in_sum(&config, layer)
        })?;
        let runs = Runs::new(M::declared(&config), &loaded.parts)?;
        Ok(Self {
            backend,
            config,
            states: states.into(),
            terms: DecoderTerms::empty(&loaded),
            shared: Shared::new(runs),
            loaded,
            experts,
            guessing: first.zip(guessing),
            head: (Blocking::Whole, usize::MAX),
            strategy: PhantomData,
        })
    }

    /// The model with `terms` on its products: a model of its own, so that a sequence of this one is refused by it. Fails unless
    /// they are one for each part, of its kind, and each fits its product.
    pub fn with_terms<T: ExactTerm<B>>(
        self,
        terms: DecoderTerms<M, B, T>,
    ) -> Result<Decoder<M, B, E, T>> {
        terms.check(&self.backend, &self.loaded)?;
        Ok(Decoder {
            states: self.states.to_vec().into(),
            backend: self.backend,
            config: self.config,
            loaded: self.loaded,
            experts: self.experts,
            guessing: self.guessing,
            terms,
            shared: self.shared.rebind(),
            head: self.head,
            strategy: PhantomData,
        })
    }

    /// The model with `records` on its products, each at its address: `parts.4.keys.queries` on part 4's alone,
    /// `declared.2.keys.queries` on every part that runs declaration 2, which its model runs more than once ([`Model::declared`]).
    /// A model of its own, so that a sequence of this one is refused by it. Fails on a record that no slot takes, or that doesn't
    /// fit its product in every part that runs it, and on a product with a term of its own part's and one of its declaration's.
    pub fn with_term_records<T: ExactTerm<B>>(
        self,
        records: TermRecords<T::Record>,
    ) -> Result<Decoder<M, B, E, T, Overlaid>>
    where
        M::TokenMixer: TokenMixerSlots<B, M::Quant>,
        M::Feed: FeedSlots<B, M::Quant>,
        M::Tokens: TokenSlots<B, M::Quant>,
        M::Ends: EndsSlots<B, M::Quant>,
        M::Join: JoinSlots<B, M::Quant>,
    {
        let mut terms = DecoderTerms::<M, B, T>::empty(&self.loaded);
        let mut shared = self.shared.rebind::<PartTerms<M, B, T::Record>>();
        let mut declared = empty_declared(&self.loaded, shared.runs());
        let mut fill = Fill::new(records);
        let (parts, ends, join) = (&mut terms.parts, &mut terms.ends, &mut terms.join);
        let declarations = Some((shared.runs(), &mut declared));
        visit_slots::<M, B, T::Record>(&self.loaded, parts, declarations, ends, join, &mut fill)?;
        fill.finish()?;
        terms.check(&self.backend, &self.loaded)?;
        let (parts, runs) = (&self.loaded.parts, shared.runs());
        let taken =
            shared::resolve::<M, B, T>(&self.backend, parts, &terms.parts, runs, &declared)?;
        shared.install(declared, taken);
        Ok(Decoder {
            states: self.states.to_vec().into(),
            backend: self.backend,
            config: self.config,
            loaded: self.loaded,
            experts: self.experts,
            guessing: self.guessing,
            terms,
            shared,
            head: self.head,
            strategy: PhantomData,
        })
    }
}

/// Each declaration of `runs`' terms, none yet, of its parts' kind.
fn empty_declared<M: Model, B: Backend, R: Send + Sync>(
    loaded: &Loaded<M, B>,
    runs: &Runs,
) -> BTreeMap<u32, PartTerms<M, B, R>>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let kind = |at: &[u16]| match &loaded.parts[usize::from(at[0])].work {
        Work::TokenMixer(_) => Work::TokenMixer(Default::default()),
        _ => Work::Feed(Default::default()),
    };
    runs.declarations().map(|(d, at)| (d, kind(at))).collect()
}

impl<M: Model, B: Backend, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>, S: TermsOf<M, B>>
    Decoder<M, B, E, T, S>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// The terms on its products, each part's own: those on its declarations are among [`term_records`](Self::term_records).
    pub const fn terms(&self) -> &DecoderTerms<M, B, T> {
        &self.terms
    }

    /// The same, its head's statistics taking a chunk's rows in `wanted` blocks where they can, their room within `budget` bytes;
    /// by default the chunk at once, unbounded.
    #[must_use]
    pub const fn with_head(mut self, wanted: Blocking, budget: usize) -> Self {
        self.head = (wanted, budget);
        self
    }

    /// The terms of the layer that guesses' join, borrowed: none if it has none.
    fn join_terms(&self) -> JoinTerms<M, B, &T::Record> {
        (self.terms.join.as_ref()).map_or_else(Default::default, M::Join::borrow)
    }

    /// Each of its terms' records with where it is added, by its product's address, those on its declarations among them, as
    /// [`with_term_records`](Decoder::with_term_records) takes them.
    pub fn term_records(&self) -> Result<TermRecords<&T::Record>>
    where
        M::TokenMixer: TokenMixerSlots<B, M::Quant>,
        M::Feed: FeedSlots<B, M::Quant>,
        M::Tokens: TokenSlots<B, M::Quant>,
        M::Ends: EndsSlots<B, M::Quant>,
        M::Join: JoinSlots<B, M::Quant>,
    {
        let terms = &self.terms;
        let mut parts: Vec<PartTerms<M, B, &T::Record>> = (terms.parts.iter())
            .map(borrow_part::<M, B, T::Record>)
            .collect();
        let mut ends = M::Ends::borrow(&terms.ends);
        let mut join = terms.join.as_ref().map(M::Join::borrow);
        let mut declared: BTreeMap<u32, PartTerms<M, B, &T::Record>> = (self.shared.declared())
            .iter()
            .map(|(&d, terms)| (d, borrow_part::<M, B, T::Record>(terms)))
            .collect();
        let declared = Some((self.shared.runs(), &mut declared));
        let mut gather = Gather::new();
        visit_slots::<M, B, &T::Record>(
            &self.loaded,
            &mut parts,
            declared,
            &mut ends,
            &mut join,
            &mut gather,
        )?;
        Ok(gather.records())
    }

    /// The terms of part `at`'s products.
    fn part_terms(&self, at: u16) -> Result<&PartTerms<M, B, T::Record>> {
        (self.terms.parts.get(usize::from(at)))
            .ok_or_else(|| Error::contract(ExecutionError::Part { at }))
    }

    /// Notes in `marked` the part of `stage`, at `at`, under each declaration whose terms it is marked as training. Fails unless the
    /// part runs that declaration, as this model runs them.
    fn mark_declarations(
        &self,
        (at, stage): (usize, &Stage),
        marked: &mut BTreeMap<u32, Vec<u16>>,
    ) -> Result<()> {
        for &used in &stage.params {
            let ParamUse::Declared(declaration) = used else {
                continue;
            };
            let part = match stage.block {
                Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } => {
                    Some(sublayer)
                }
                _ => None,
            };
            let runs = |part: u16| self.shared.runs().declaration(part) == Some(declaration);
            let Some(part) = part.filter(|&part| runs(part)) else {
                return Err(Error::contract(PlanError::Declaration {
                    at,
                    block: stage.block.clone(),
                    declaration,
                }));
            };
            marked.entry(declaration).or_default().push(part);
        }
        Ok(())
    }

    /// Fails unless every part that runs a declaration in `marked`, as this model runs them, is marked so: whatever settings planned
    /// it, none of a declaration's gradient is lost.
    fn every_run_marked(&self, marked: &BTreeMap<u32, Vec<u16>>) -> Result<()> {
        for (&declaration, parts) in marked {
            let all = self.shared.runs().runs_of(declaration).unwrap_or_default();
            if let Some(part) = all.iter().find(|part| !parts.contains(part)) {
                return Err(Error::contract(PlanError::MissingStage {
                    part: *part,
                    declaration,
                }));
            }
        }
        Ok(())
    }

    /// Whose terms part `at` reads.
    fn owner(&self, at: u16) -> Owner {
        Owner {
            part: at,
            declaration: self.shared.runs().declaration(at),
        }
    }

    /// The terms of declaration `declaration`, if it is run more than once.
    fn declared_terms(&self, declaration: u32) -> Option<&PartTerms<M, B, T::Record>> {
        self.shared.declared().get(&declaration)
    }

    /// The terms that mixer part `at`, of `layer`, runs with: its own, and its declaration's where it reads them.
    fn token_mixer_terms(
        &self,
        at: u16,
        layer: (&TokenMixerParams<M, B>, &TokenMixerWeights<M, B>),
    ) -> Result<TokenMixerTerms<M, B, &T::Record>> {
        let Work::TokenMixer(own) = self.part_terms(at)? else {
            return Err(other_kind(at));
        };
        let overlay = match self.shared.overlay(at) {
            None => None,
            Some((Work::TokenMixer(terms), taken, effects)) => {
                Some(Overlay::new(terms, taken, effects))
            }
            Some(_) => return Err(other_kind(at)),
        };
        S::token_mixer(layer, own, overlay)
    }

    /// The terms that feed part `at`, of `layer`, runs with, the feed beside routed experts among them: its own, and its
    /// declaration's where it reads them.
    fn feed_terms(
        &self,
        at: u16,
        layer: (&FeedParams<M, B>, &FeedWeights<M, B>),
    ) -> Result<FeedTerms<M, B, &T::Record>> {
        let own = match self.part_terms(at)? {
            Work::Feed(terms) | Work::Experts(_, Some(terms)) => terms,
            Work::Experts(_, None) => return Ok(Default::default()),
            _ => return Err(other_kind(at)),
        };
        let overlay = match self.shared.overlay(at) {
            None => None,
            Some((Work::Feed(terms), taken, effects)) => Some(Overlay::new(terms, taken, effects)),
            Some(_) => return Err(other_kind(at)),
        };
        S::feed(layer, own, overlay)
    }

    /// The model's routed experts.
    pub const fn experts(&self) -> &E {
        &self.experts
    }

    /// The model's settings.
    pub const fn config(&self) -> &M::Config {
        &self.config
    }

    /// The model's parts and ends.
    pub const fn loaded(&self) -> &Loaded<M, B> {
        &self.loaded
    }

    /// The states of an empty sequence.
    pub fn state(&self) -> Result<States<B, KeptOf<M, B>>> {
        States::new(Arc::clone(&self.backend), Arc::clone(&self.states))
    }

    /// What part `at` does, of the trunk or the layer that guesses.
    fn work(&self, at: u16) -> Result<&WorkOf<M, B>> {
        let (parts, index) = (&self.loaded.parts, usize::from(at));
        let draft = (index.checked_sub(parts.len()))
            .and_then(|own| self.loaded.draft.as_ref()?.parts.get(own))
            .map(|part| &part.work);
        (parts.get(index).map(|part| &part.work))
            .or(draft)
            .ok_or_else(|| Error::contract(ExecutionError::Part { at }))
    }

    /// Whether `stage`'s products use the weights that the model chooses for a step of `shape`, as planned and as expert parallelism's
    /// rewrites keep them; a stage that has none does. The model is asked only of a part that has a feed, or a layer of experts
    /// that the part whose rows the stage reads uses.
    fn weighs_as_chosen(&self, stage: &Stage, shape: StepShape, made: &Made<'_>) -> bool {
        let chosen = |of| M::arithmetic(&self.config, shape, of);
        let work = |part| self.work(part).ok();
        let feed = |part| {
            let has = matches!(work(part), Some(Work::Feed(_) | Work::Experts(_, Some(_))));
            has.then(|| chosen(ProductsOf::Feed(part)))
        };
        // The part whose rows the stage reads, as the streams entered it, if it uses layer `layer`'s experts.
        let owner = |layer| {
            let part = stage.inputs.first().and_then(|&rows| made.entered(rows));
            part.filter(|&at| matches!(work(at), Some(Work::Experts(own, _)) if *own == layer))
        };
        let experts = |layer| owner(layer).map(|_| chosen(ProductsOf::Experts(layer)));
        match stage.block {
            Block::FeedForward {
                sublayer,
                ref arithmetic,
            } => feed(sublayer).as_ref() == Some(arithmetic),
            Block::Moe {
                layer,
                ref arithmetic,
                ..
            }
            | Block::MoeLocal {
                layer,
                ref arithmetic,
                ..
            }
            | Block::Exchange {
                layer,
                ref arithmetic,
                ..
            } => experts(layer).as_ref() == Some(arithmetic),
            Block::MoeShared {
                layer,
                ref routed,
                ref shared,
            } => {
                // The part whose experts and shared expert it fuses, whose rows and route its routed experts read; its shared expert
                // is added after their sum, as the block adds it.
                let routes = made.read_by_experts(stage, layer).is_some();
                let beside =
                    owner(layer).filter(|&at| matches!(work(at), Some(Work::Experts(_, Some(_)))));
                routes
                    && experts(layer).as_ref() == Some(routed)
                    && beside.and_then(feed).as_ref() == Some(shared)
                    && !M::shared_in_sum(&self.config, layer)
            }
            _ => true,
        }
    }

    /// Whether `stage`, layer `layer`'s experts' sum or its combine, takes a shared expert's outputs as a term (`shared`) exactly where
    /// this model's settings say, for the use of the layer whose rows its experts read: without one, if that use has no shared expert
    /// or one added after; with one, as the feed of that same use, made of those rows.
    fn shared_term(&self, stage: &Stage, layer: u16, shared: bool, made: &Made<'_>) -> bool {
        let read = made.read_by_experts(stage, layer);
        let owner = read.and_then(|rows| made.entered(rows));
        let beside = match owner.map(|owner| self.work(owner)) {
            Some(Ok(Work::Experts(own, feed))) if *own == layer => feed.is_some(),
            _ => return false,
        };
        // Asked only of a layer this model's part uses.
        let in_sum = M::shared_in_sum(&self.config, layer);
        if !shared {
            return !(in_sum && beside);
        }
        let Some((feed, 0)) = stage
            .inputs
            .last()
            .and_then(|term| made.0.get(term).copied())
        else {
            return false;
        };
        let of_owner =
            matches!(feed.block, Block::FeedForward { sublayer, .. } if Some(sublayer) == owner);
        in_sum && beside && of_owner && feed.inputs.first().copied() == read
    }

    /// Whether the layer that guesses' input, stage `at` of `plan`, is fed what its join says of every row of the trunk: the streams
    /// that the trunk's last part leaves (its embedding's, if it has none), or those merged, all of them.
    fn fed_whole(&self, plan: &StepPlan<B>, at: usize, made: &Made<'_>) -> bool {
        let last = self.loaded.parts.len().checked_sub(1);
        let left = plan.stages().iter().find_map(|stage| {
            let ends = match (&stage.block, last) {
                (Block::Embed, None) => true,
                (
                    Block::ResidualExit { sublayer }
                    | Block::TokenStreams { sublayer }
                    | Block::TokenRows { sublayer },
                    Some(last),
                ) => usize::from(*sublayer) == last,
                _ => false,
            };
            ends.then(|| stage.outputs.first().copied()).flatten()
        });
        let Some(fed) = plan.stages()[at].inputs.first() else {
            return false;
        };
        match M::Join::FED {
            Fed::Streams => Some(*fed) == left,
            Fed::Merged => made.0.get(fed).is_some_and(|&(merge, out)| {
                let whole = merge.inputs.first().copied() == left;
                out == 0 && matches!(merge.block, Block::ResidualMerge { norm: 0, .. }) && whole
            }),
        }
    }

    /// The weights of how part `at` of the trunk joins the streams.
    fn joins(&self, at: u16) -> Result<&<M::Shortcut as ResidualKind>::Weights<B>> {
        let part = self.loaded.parts.get(usize::from(at));
        let part = part.ok_or_else(|| Error::contract(ExecutionError::Trunk { at }))?;
        part.shortcut.as_deref().ok_or_else(|| other_kind(at))
    }

    /// The weights of how part `at` of the layer that guesses joins its streams.
    fn draft_joins(&self, at: u16) -> Result<&<DraftShortcut<M> as ResidualKind>::Weights<B>> {
        let own = usize::from(at).checked_sub(self.loaded.parts.len());
        let part = own.and_then(|own| self.loaded.draft.as_ref()?.parts.get(own));
        let part = part.ok_or_else(|| Error::contract(ExecutionError::Draft { at }))?;
        part.shortcut.as_deref().ok_or_else(|| other_kind(at))
    }

    /// What the layer that guesses is fed of `rows` of the trunk's rows.
    fn fed(&self, rows: usize) -> TensorDesc {
        fed_rows(M::Join::FED, &self.loaded.shortcut, rows)
    }
}

impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>, S: TermsOf<M, B>> Architecture<B>
    for Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut> + Residual<DraftShortcut<M>>,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant, Picking: Picking<B>>,
    M::Join: DraftJoin<B, M::Quant>,
{
    type Config = M::Config;
    type State = States<B, KeptOf<M, B>>;
    type Experts = E::Set;

    fn experts(&self) -> Option<&ExpertCatalog<E::Set>> {
        self.experts.catalog()
    }

    fn plan(config: &M::Config, shape: StepShape, cx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        let guessing = M::draft_ref(config)?;
        let settings = Settings {
            tokens: E::TOKENS,
            rows: M::rows(config),
            hosted: |part| M::rows_from_host(config, part),
            reads: M::mix_reads(config),
            in_sum: |layer| M::shared_in_sum(config, layer),
            arithmetic: |of| M::arithmetic(config, shape, of),
            picks: cx.picked(),
            fed: M::Join::FED,
            declared: M::declared(config),
            residual: M::Shortcut::GRADS,
        };
        let layout = M::layout_ref(config)?;
        plan(
            &layout,
            guessing.as_deref(),
            shape,
            &settings,
            (cx.scored(), cx.trained()),
        )
    }

    /// Fails unless each of `plan`'s mixer stages reads the values its part does, as the parts that write them made them, and writes
    /// those its part does; each of its entries, `LastRows` and merges reads the mix that this model's residual reads, of the part
    /// it reads, a merge's streams and mix picked alike; and its feed-forward and routed experts' products, after expert
    /// parallelism's rewrites too, use the weights that the model chooses for the step's shape.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let reads = self.loaded.shortcut.mix_reads();
        let trunk = &self.loaded.parts;
        // The last part of the trunk before `part` that joins the streams.
        let before = |part: usize| {
            (0..part.min(trunk.len()))
                .rev()
                .find(|&at| trunk[at].shortcut.is_some())
        };
        let last = before(trunk.len()).and_then(|at| u16::try_from(at).ok());
        let made = Made::of(plan);
        // Whether `stage` reads, as its second input, the mix of `part` if it is given and `previous` says so, and none if neither.
        let mix = |stage: &Stage, previous: bool, part: Option<u16>| match (previous, part) {
            (false, None) => true,
            (true, Some(part)) => stage
                .inputs
                .get(1)
                .is_some_and(|&mix| made.mix(mix) == Some(part)),
            _ => false,
        };
        let ours = |stage: &Stage| match stage.block {
            Block::Attention { sublayer, passing } => {
                let Ok(Work::TokenMixer((uses, ..))) = self.work(sublayer) else {
                    return false;
                };
                // The number of each value it reads, as the part that wrote it numbers it.
                let number = |value| {
                    let (part, at) = made.written(value)?;
                    let Ok(Work::TokenMixer((uses, ..))) = self.work(part) else {
                        return None;
                    };
                    uses.writes.get(at).copied()
                };
                let values = stage.inputs.iter().skip(1).map(|&value| number(value));
                uses.passing() == passing && values.eq(uses.reads.iter().map(|&value| Some(value)))
            }
            Block::ResidualEnter { sublayer, previous } => {
                let part = before(usize::from(sublayer)).filter(|_| reads.entries);
                let part = part.filter(|_| usize::from(sublayer) < trunk.len());
                mix(stage, previous, part.and_then(|at| u16::try_from(at).ok()))
            }
            Block::ResidualMerge { norm: 0, previous } => {
                mix(stage, previous, last.filter(|_| reads.merge)) && made.picked_alike(stage)
            }
            Block::LastRows { mix: previous } => mix(stage, previous, last.filter(|_| reads.merge)),
            // It leaves the part whose mix it reads.
            Block::ResidualExit { sublayer } => {
                stage.inputs.get(2).and_then(|&mix| made.mix(mix)) == Some(sublayer)
            }
            Block::ResidualMerge { previous, .. } => !previous,
            Block::Moe { layer, shared, .. } | Block::Combine { layer, shared, .. } => {
                self.shared_term(stage, layer, shared, &made)
            }
            _ => true,
        };
        // The parts marked as training each declaration's terms: none in a plan that doesn't train one.
        let mut marked = BTreeMap::new();
        for (at, stage) in plan.stages().iter().enumerate() {
            self.mark_declarations((at, stage), &mut marked)?;
            let fed = stage.block != Block::DraftInput || self.fed_whole(plan, at, &made);
            if !(ours(stage) && fed) {
                return Err(Error::contract(PlanError::Stage {
                    at,
                    block: stage.block.clone(),
                }));
            }
            if !self.weighs_as_chosen(stage, plan.shape(), &made) {
                return Err(Error::contract(PlanError::Weights {
                    at,
                    block: stage.block.clone(),
                    shape: plan.shape(),
                }));
            }
        }
        self.every_run_marked(&marked)
    }

    fn owns(&self, block: &Block) -> bool {
        let own = matches!(
            block,
            Block::Embed
                | Block::ResidualEnter { .. }
                | Block::ResidualStep { .. }
                | Block::ResidualExit { .. }
                | Block::ResidualMerge { norm: 0, .. }
                | Block::Attention { .. }
                | Block::TokenStreams { .. }
                | Block::TokenIds { .. }
                | Block::TokenRows { .. }
                | Block::FeedForward { .. }
                | Block::LastRows { .. }
                | Block::Head
        );
        let guesses = self.guessing.is_some()
            && matches!(
                block,
                Block::DraftInput | Block::ResidualMerge { norm: 1, .. }
            );
        own || guesses || self.experts.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        let Some((first, guessing)) = &self.guessing else {
            return self.layer_states(block);
        };
        match block {
            Block::DraftInput => vec![StateUse {
                state: guessing.waiting,
                effect: Effect::Writes,
            }],
            Block::Attention { sublayer, .. } if sublayer == first => {
                let mut used = self.layer_states(block);
                used.push(StateUse {
                    state: guessing.waiting,
                    effect: Effect::ReadsStep,
                });
                used
            }
            Block::ResidualStep { next } if first.checked_add(1) == Some(*next) => picks(guessing),
            Block::ResidualMerge { norm: 1, .. } if guessing.parts.len() == 1 => picks(guessing),
            _ => self.layer_states(block),
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()> {
        if !cx
            .sequences
            .iter()
            .all(|s| Arc::ptr_eq(s.model(), &self.states))
        {
            return Err(Error::contract(DecoderError::Sequence));
        }
        let (b, rows) = (&*self.backend, cx.sequences.tokens());
        let (ends, shortcut) = (&self.loaded.ends, &self.loaded.shortcut);
        let row = shortcut.rows(rows);
        match &stage.block {
            Block::Embed => {
                let mut embedded = b.alloc(&row)?;
                let tokens = cx.values.buffer(stage.inputs[0])?;
                M::Ends::embed(b, cx.batch, &ends.0, &ends.1, tokens, &mut embedded)?;
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                Residual::<M::Shortcut>::start(b, cx.batch, shortcut, &embedded, &mut streams)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(streams))
            }
            Block::Attention { sublayer, .. } => self.attention(*sublayer, stage, cx),
            Block::TokenStreams { sublayer } | Block::TokenRows { sublayer } => {
                self.tokens(*sublayer, stage, cx)
            }
            Block::TokenIds { sublayer } => self.token_ids(*sublayer, stage, cx),
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => {
                let (Work::Feed((params, weights)) | Work::Experts(_, Some((params, weights)))) =
                    self.work(*sublayer)?
                else {
                    return Err(other_kind(*sublayer));
                };
                let terms = self.feed_terms(*sublayer, (params, weights))?;
                let mut out = b.alloc(&self.input_rows(stage, cx)?)?;
                let owner = self.owner(*sublayer);
                let mut keep = keep_of(cx, owner);
                let x = cx.values.buffer(stage.inputs[0])?;
                let feed = (params, weights, &terms);
                let into = (&mut out, keep.as_mut().map(|(keep, _)| keep));
                M::Feed::encode::<T>(b, cx.batch, feed.0, feed.1, feed.2, arithmetic, x, into)?;
                capture(cx, owner, keep)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            block if self.experts.owns(block) => {
                let row = self.input_rows(stage, cx)?;
                self.experts.lower(b, &row, stage, cx)
            }
            Block::DraftInput => draft::input(self, stage, cx),
            Block::LastRows { mix } => {
                let x = cx.values.buffer(stage.inputs[0])?;
                let mut sequences = cx.sequences.iter();
                let last = |at: usize| {
                    let last = at.checked_sub(1);
                    last.ok_or_else(|| Error::mismatch(ExecutionError::Empty))
                };
                let ends = if sequences.len() == 1 {
                    vec![last(rows)?]
                } else {
                    let mut at = 0_usize;
                    let ends = sequences.by_ref().map(|sequence| {
                        at += sequence.tokens();
                        last(at)
                    });
                    ends.collect::<Result<Vec<_>>>()?
                };
                let mut pick = |x: &B::Buffer| self.pick_rows(cx.batch, x, rows, &ends);
                let out = pick(x)?;
                let picked = if *mix {
                    Some(map_mix(cx.values.mix(stage.inputs[1])?, &mut pick)?)
                } else {
                    None
                };
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))?;
                match picked {
                    Some(mix) => cx.values.bind(stage.outputs[1], Bound::Mix(mix)),
                    None => Ok(()),
                }
            }
            Block::Head => {
                let x = cx.values.buffer(stage.inputs[0])?;
                let read =
                    TensorDesc::count_rows(shortcut.dtype(), shortcut.hidden(), x.byte_len())?;
                let mut scores = b.alloc(&M::Ends::scores(&ends.0, read))?;
                let head = M::Ends::borrow(&self.terms.ends);
                M::Ends::score::<T>(b, cx.batch, &ends.0, (&ends.1, &head), x, &mut scores)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(scores))
            }
            _ => self.residual(stage, cx),
        }
    }
}

impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>, S: TermsOf<M, B>>
    Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut> + Residual<DraftShortcut<M>>,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant, Picking: Picking<B>>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// Rows like those of `stage`'s first input: the step's, or, in the layer that guesses, its pairs' or one a sequence.
    fn input_rows(
        &self,
        stage: &Stage,
        cx: &LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<TensorDesc> {
        let shortcut = &self.loaded.shortcut;
        let x = cx.values.buffer(stage.inputs[0])?;
        let rows = TensorDesc::count_rows(shortcut.dtype(), shortcut.hidden(), x.byte_len())?;
        Ok(shortcut.rows(rows))
    }

    /// Encodes the mixer of part `sublayer`; in the layer that guesses' first, of its pairs.
    fn attention(
        &self,
        sublayer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let b = &*self.backend;
        let Work::TokenMixer((uses, params, weights)) = self.work(sublayer)? else {
            return Err(other_kind(sublayer));
        };
        let terms = self.token_mixer_terms(sublayer, (params, weights))?;
        if let Some((first, guessing)) = &self.guessing
            && sublayer == *first
            && let Some(used) = uses.states.first()
        {
            pair(cx, guessing.waiting, used.state)?;
        }
        let mut out = b.alloc(&self.input_rows(stage, cx)?)?;
        let (shape, v) = (cx.shape(), &*cx.values);
        let x = v.buffer(stage.inputs[0])?;
        let reads = (stage.inputs[1..].iter()).map(|&value| v.buffer(value));
        let mut passed = Passed {
            reads: reads.collect::<Result<_>>()?,
            writes: Vec::new(),
        };
        let owner = self.owner(sublayer);
        let keep = keep_of(cx, owner).map(|(keep, keys)| (RefCell::new(keep), keys));
        let ids: Vec<_> = uses.states.iter().map(|used| used.state).collect();
        let held = cx.sequences.held_each(&ids)?.into_iter();
        let mut states = held
            .map(|held| mixer_states::<M, B>(sublayer, held))
            .collect::<Result<Vec<_>>>()?;
        M::TokenMixer::encode::<T>(
            b,
            cx.batch,
            params,
            (weights, &terms, keep.as_ref().map(|(keep, _)| keep)),
            shape,
            x,
            &mut states,
            &mut passed,
            &mut out,
        )?;
        drop(states);
        let written = passed.writes;
        if written.len() != stage.outputs.len() - 1 {
            return Err(Error::contract(ExecutionError::Outputs {
                sublayer,
                actual: written.len(),
                expected: stage.outputs.len() - 1,
            }));
        }
        capture(
            cx,
            owner,
            keep.map(|(keep, keys)| (keep.into_inner(), keys)),
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))?;
        for (&value, buffer) in stage.outputs[1..].iter().zip(written) {
            cx.values.bind(value, Bound::Buffer(buffer))?;
        }
        Ok(())
    }

    /// Rows `ends` of `x`, which holds `rows` rows, as the ends pick them.
    fn pick_rows(
        &self,
        batch: &mut B::Batch,
        x: &B::Buffer,
        rows: usize,
        ends: &[usize],
    ) -> Result<B::Buffer> {
        let bytes = x.byte_len();
        let width = (bytes.checked_div(rows))
            .filter(|&w| w > 0 && w * rows == bytes)
            .ok_or_else(|| Error::mismatch(ExecutionError::Extent { bytes, rows }))?;
        let desc = TensorDesc::new(DType::U8, [ends.len(), width]);
        let mut out = self.backend.alloc_unset(&desc)?;
        EndsPicking::<M, B>::pick(&self.backend, batch, x, (width, ends), &mut out)?;
        Ok(out)
    }

    /// Encodes token part `sublayer`.
    fn tokens(
        &self,
        sublayer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let Work::Tokens((used, params, weights)) = self.work(sublayer)? else {
            return Err(other_kind(sublayer));
        };
        let Work::Tokens(terms) = self.part_terms(sublayer)? else {
            return Err(other_kind(sublayer));
        };
        let terms = M::Tokens::borrow(terms);
        let (b, shortcut) = (&*self.backend, &self.loaded.shortcut);
        let mut out = b.alloc_unset(&shortcut.streams(cx.sequences.tokens()))?;
        let v = &*cx.values;
        let (streams, tokens) = (v.buffer(stage.inputs[0])?, v.buffer(stage.inputs[1])?);
        let rows = stage
            .inputs
            .get(2)
            .map(|&rows| v.buffer(rows))
            .transpose()?;
        let mut states = token_states::<M, B>(sublayer, cx.sequences.held(used.state)?)?;
        M::Tokens::encode::<T>(
            b,
            cx.batch,
            params,
            (weights, &terms),
            (tokens, rows),
            streams,
            &mut states,
            &mut out,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }

    /// The ids by which part `sublayer` reads rows of its tables, of the step's tokens and its kept state.
    fn token_ids(
        &self,
        sublayer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let Work::Tokens((used, params, weights)) = self.work(sublayer)? else {
            return Err(other_kind(sublayer));
        };
        let tokens = cx.values.buffer(stage.inputs[0])?;
        let mut states = token_states::<M, B>(sublayer, cx.sequences.held(used.state)?)?;
        let ids = M::Tokens::ids(
            &*self.backend,
            cx.batch,
            params,
            weights,
            tokens,
            &mut states,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(ids))
    }

    /// Encodes a stage of a residual: of the trunk's kind, or of the layer that guesses' own for its parts and its merge.
    fn residual(
        &self,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let draft = match stage.block {
            Block::ResidualMerge { norm: 0, .. } => false,
            Block::ResidualMerge { norm: 1, .. } => true,
            Block::ResidualEnter { sublayer, .. }
            | Block::ResidualExit { sublayer }
            | Block::ResidualStep { next: sublayer } => {
                (self.guessing.as_ref()).is_some_and(|(first, _)| sublayer >= *first)
            }
            _ => {
                return Err(Error::capability(DecoderError::Block {
                    block: stage.block.name(),
                }));
            }
        };
        let loaded = &self.loaded;
        match (draft, &loaded.draft) {
            (false, _) => {
                let joins = |at| self.joins(at);
                let kind = (&loaded.shortcut, &loaded.last, joins);
                self.residual_of::<M::Shortcut>(kind, stage, cx)
            }
            (true, Some(draft)) => {
                let joins = |at| self.draft_joins(at);
                let kind = (&draft.shortcut, &draft.last, joins);
                self.residual_of::<DraftShortcut<M>>(kind, stage, cx)
            }
            (true, None) => Err(Error::capability(DecoderError::Block {
                block: stage.block.name(),
            })),
        }
    }

    /// Encodes a stage of a residual of kind `K`, of settings `shortcut`, whose merge joins by `last`, and whose parts join by
    /// `joins`.
    fn residual_of<'a, K: ResidualKind>(
        &'a self,
        (shortcut, last, joins): (
            &K::Params,
            &K::Last<B>,
            impl Fn(u16) -> Result<&'a K::Weights<B>>,
        ),
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()>
    where
        B: Residual<K>,
    {
        let b = &*self.backend;
        let (input, output) = (&stage.inputs, &stage.outputs);
        let rows = shortcut.stream_rows(cx.values.buffer(input[0])?)?;
        let row = shortcut.rows(rows);
        match stage.block {
            Block::ResidualEnter { sublayer, previous } => {
                let weights = joins(sublayer)?;
                let mut entered = b.alloc(&row)?;
                let streams = cx.values.buffer(input[0])?;
                let previous = previous.then(|| cx.values.mix(input[1])).transpose()?;
                let mix = Residual::<K>::enter(
                    b,
                    cx.batch,
                    shortcut,
                    weights,
                    streams,
                    previous,
                    &mut entered,
                )?;
                cx.values.bind(output[0], Bound::Buffer(entered))?;
                cx.values.bind(output[1], Bound::Mix(mix))
            }
            // The step out of the layer that guesses' first part: each sequence's last kept pair goes on.
            Block::ResidualStep { next } if !stage.states.is_empty() => {
                let weights = joins(next)?;
                let picked = draft::picked(self, stage, cx)?;
                let v = &*cx.values;
                let (streams, out, mix) = match &picked {
                    Some((streams, out, mix)) => (streams, out, mix),
                    None => (v.buffer(input[0])?, v.buffer(input[1])?, v.mix(input[2])?),
                };
                let rows = shortcut.stream_rows(streams)?;
                let mut next = b.alloc(&shortcut.streams(rows))?;
                let mut entered = b.alloc(&shortcut.rows(rows))?;
                let mix = Residual::<K>::step(
                    b,
                    cx.batch,
                    shortcut,
                    weights,
                    streams,
                    out,
                    mix,
                    &mut next,
                    &mut entered,
                )?;
                cx.values.bind(output[0], Bound::Buffer(next))?;
                cx.values.bind(output[1], Bound::Buffer(entered))?;
                cx.values.bind(output[2], Bound::Mix(mix))
            }
            Block::ResidualStep { next } => {
                let weights = joins(next)?;
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let mut entered = b.alloc(&row)?;
                let v = &*cx.values;
                let mix = Residual::<K>::step(
                    b,
                    cx.batch,
                    shortcut,
                    weights,
                    v.buffer(input[0])?,
                    v.buffer(input[1])?,
                    v.mix(input[2])?,
                    &mut streams,
                    &mut entered,
                )?;
                cx.values.bind(output[0], Bound::Buffer(streams))?;
                cx.values.bind(output[1], Bound::Buffer(entered))?;
                cx.values.bind(output[2], Bound::Mix(mix))
            }
            Block::ResidualExit { .. } => {
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let v = &*cx.values;
                let (old, out, mix) = (v.buffer(input[0])?, v.buffer(input[1])?, v.mix(input[2])?);
                Residual::<K>::exit(b, cx.batch, shortcut, old, out, mix, &mut streams)?;
                cx.values.bind(output[0], Bound::Buffer(streams))
            }
            Block::ResidualMerge { previous, .. } => {
                // Of the layer that guesses, when its first part is its only one: its last kept pairs alone.
                let picked = if stage.states.is_empty() {
                    None
                } else {
                    draft::picked_streams(self, stage, cx)?
                };
                let v = &*cx.values;
                let streams = match &picked {
                    Some(streams) => streams,
                    None => v.buffer(input[0])?,
                };
                let mix = previous.then(|| v.mix(input[1])).transpose()?;
                let row = shortcut.rows(shortcut.stream_rows(streams)?);
                // Every row's, or the last rows' that a prompt chunk scores.
                let mut merged = b.alloc(&row)?;
                Residual::<K>::merge(b, cx.batch, shortcut, last, streams, mix, &mut merged)?;
                cx.values.bind(output[0], Bound::Buffer(merged))
            }
            _ => Err(Error::capability(DecoderError::Block {
                block: stage.block.name(),
            })),
        }
    }

    /// The states that a layer's `block` uses.
    fn layer_states(&self, block: &Block) -> Vec<StateUse> {
        let (Block::Attention { sublayer, .. }
        | Block::TokenStreams { sublayer }
        | Block::TokenRows { sublayer }
        | Block::TokenIds { sublayer }) = block
        else {
            return Vec::new();
        };
        let reads = matches!(block, Block::TokenIds { .. });
        match self.work(*sublayer) {
            Ok(Work::Tokens((used, ..))) if reads => vec![StateUse {
                effect: Effect::ReadsKept,
                ..*used
            }],
            Ok(Work::TokenMixer((uses, ..))) => uses.states.clone(),
            Ok(Work::Tokens((used, ..))) => vec![*used],
            _ => Vec::new(),
        }
    }
}

/// Checks each part of `loaded`, and of its layer that guesses: that it joins the streams unless it is of tokens, that `experts` have
/// its experts and its shared expert is in their sum where `in_sum` says, and that its mixer or token part fits the states it uses,
/// of `states`.
fn check_parts<M: Model, B: Backend, E: ExpertPart<B, M::Quant>>(
    loaded: &Loaded<M, B>,
    states: &[Pairing<StateParams<M, B>>],
    experts: &E,
    in_sum: impl Fn(u16) -> bool,
) -> Result<()>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let rows = Activations {
        dtype: loaded.shortcut.dtype(),
        width: loaded.shortcut.hidden(),
    };
    // The trunk's parts use its states, and the layer that guesses' its pairs'.
    let trunk = loaded.parts.len();
    let joins = (loaded.parts.iter().map(|part| part.shortcut.is_some())).chain(
        loaded
            .draft
            .iter()
            .flat_map(|draft| &draft.parts)
            .map(|part| part.shortcut.is_some()),
    );
    for (at, (work, joins)) in loaded.works().zip(joins).enumerate() {
        let state = |used: &StateUse| match (states.get(usize::from(used.state)), at < trunk) {
            (Some(Pairing::Plain(p)), true) | (Some(Pairing::Pairs(p)), false) => Ok(p),
            _ => Err(Error::request(CompositionError::State {
                at,
                state: used.state,
            })),
        };
        let other = |used: &StateUse| {
            Error::request(CompositionError::StateKind {
                at,
                state: used.state,
            })
        };
        let tokens = matches!(work, Work::Tokens(_));
        if tokens == joins {
            return Err(Error::request(CompositionError::Shortcut { at }));
        }
        match work {
            Work::Experts(layer, shared) => {
                experts.check(*layer, rows)?;
                let in_sum = in_sum(*layer);
                check_shared(experts.catalog(), *layer, (shared.is_some(), in_sum))?;
            }
            Work::TokenMixer((uses, params, weights)) => {
                let states = (uses.states.iter())
                    .map(|used| match StateOf::<M, B>::whose(state(used)?) {
                        Or::First(own) => Ok((own, used.effect)),
                        Or::Second(_) => Err(other(used)),
                    })
                    .collect::<Result<Vec<_>>>()?;
                M::TokenMixer::check(params, weights, &states, uses.passing())?;
            }
            Work::Tokens((used, params, weights)) => {
                let streams = &loaded.shortcut;
                let Or::Second(own) = StateOf::<M, B>::whose(state(used)?) else {
                    return Err(other(used));
                };
                M::Tokens::check(params, weights, streams, own, used.effect)?;
            }
            Work::Feed(_) => {}
        }
    }
    Ok(())
}

/// The state that the stage that picks each sequence's last kept pair of `guessing` reads: its first part's.
fn picks(guessing: &DraftLayout) -> Vec<StateUse> {
    match guessing.parts.first() {
        Some(Work::TokenMixer(uses)) => (uses.states.first())
            .map(|used| StateUse {
                state: used.state,
                effect: Effect::ReadsStep,
            })
            .into_iter()
            .collect(),
        _ => Vec::new(),
    }
}

/// `mix`, each of its buffers made into another by `f`.
fn map_mix<B: Backend>(
    mix: &Mix<B>,
    f: impl FnMut(&B::Buffer) -> Result<B::Buffer>,
) -> Result<Mix<B>> {
    Ok(match mix {
        Mix::Unit => Mix::Unit,
        Mix::Buffers(buffers) => Mix::Buffers(buffers.iter().map(f).collect::<Result<_>>()?),
    })
}

/// The states of a mixer, part `part`, each at its rows.
fn mixer_states<M: Model, B: Backend>(
    part: u16,
    held: Vec<Held<'_, B, KeptOf<M, B>>>,
) -> Result<Vec<Held<'_, B, MixerState<M, B>>>>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    held.into_iter()
        .map(|held| match StateOf::<M, B>::held(held.inner()?) {
            Or::First(held) => Ok(held),
            Or::Second(_) => Err(Error::contract(ExecutionError::State { part })),
        })
        .collect()
}

/// Those of a token part, part `part`.
fn token_states<M: Model, B: Backend>(
    part: u16,
    held: Vec<Held<'_, B, KeptOf<M, B>>>,
) -> Result<Vec<Held<'_, B, TokenState<M, B>>>>
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    held.into_iter()
        .map(|held| match StateOf::<M, B>::held(held.inner()?) {
            Or::Second(held) => Ok(held),
            Or::First(_) => Err(Error::contract(ExecutionError::State { part })),
        })
        .collect()
}

/// Its steps are cut after each router whose route lands on the host.
impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>, S: TermsOf<M, B>> Drive<B>
    for Decoder<M, B, E, T, S>
where
    B: Residual<M::Shortcut> + Residual<DraftShortcut<M>> + ReadBack,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant, Picking: Picking<B>>,
    M::Join: DraftJoin<B, M::Quant>,
{
    type Landing = Landing<TokenPending<M, B>>;

    fn ends(&self) -> &[u32] {
        M::ends(&self.config)
    }

    /// Rows are picked alone where the ends pick rows as wide as the streams', and as each buffer of a mix that the merge reads; or,
    /// where the layer that guesses is fed the trunk's rows merged, as wide as those. Each head's best tokens may be picked on the
    /// device, by a [`Picker`](rheon_layers::base::Picker) beside the model.
    fn scoring(&self) -> Scoring {
        let (b, shortcut) = (&*self.backend, &self.loaded.shortcut);
        let last_only = if self.guessing.is_some() && M::Join::FED == Fed::Merged {
            EndsPicking::<M, B>::picks(b, shortcut.rows(1).byte_len())
        } else {
            let mut widths = [shortcut.streams(1).byte_len()]
                .into_iter()
                .chain(shortcut.mix_widths());
            widths.all(|width| EndsPicking::<M, B>::picks(b, width))
        };
        Scoring {
            last_only,
            picks: true,
        }
    }

    fn scores(&self) -> (DType, usize) {
        let scores = M::Ends::scores(&self.loaded.ends.0, 1);
        (scores.dtype, scores.shape.last().copied().unwrap_or(0))
    }

    fn draft(&self, plan: &StepPlan<B>, picked: bool) -> Option<Draft> {
        let block = Block::DraftInput;
        let stage = plan
            .stages()
            .iter()
            .position(|stage| stage.block == block)?;
        let after = *plan.stages()[stage].inputs.get(1)?;
        if matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Some(Draft::Known { after });
        }
        // The trunk's head, then the layer that guesses': the second is the guess, its scores or its best token if `picked`.
        let head = if picked { Block::Best } else { Block::Head };
        let heads = plan.stages().iter().filter(|stage| stage.block == head);
        let guess = heads
            .filter_map(|stage| stage.outputs.first().copied())
            .nth(1)?;
        Some(Draft::Decided {
            stage,
            after,
            guess,
        })
    }

    fn known_after(&self, state: &Self::State, tokens: &[u32]) -> Result<Vec<u32>> {
        draft::successors(self, state, tokens, tokens.len(), None)
    }

    fn decided_after(
        &self,
        state: &Self::State,
        tokens: &[u32],
        kept: usize,
        next: u32,
    ) -> Result<Vec<u32>> {
        draft::successors(self, state, tokens, kept, Some(next))
    }

    fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<Self::Landing>) {
        let (cuts, routes) = self.experts.cuts(&self.backend, plan);
        let mut routes = routes.into_iter();
        let mut all: Vec<(Cut, Option<Self::Landing>)> = cuts
            .into_iter()
            .map(|cut| match cut {
                Cut::Land(_) => (cut, routes.next().map(Landing::Route)),
                Cut::Submit(_) => (cut, None),
            })
            .collect();
        // A part's ids and rows share the gather between them, which this step owns: it's dropped with the step's landings.
        let mut slots: Vec<(u16, Slot<_>)> = Vec::new();
        let mut slot = |sublayer: u16| {
            let found = slots.iter().find(|(of, _)| *of == sublayer);
            let slot = found.map_or_else(Slot::default, |(_, slot)| slot.clone());
            if found.is_none() {
                slots.push((sublayer, slot.clone()));
            }
            slot
        };
        for (at, stage) in plan.stages().iter().enumerate() {
            match stage.block {
                // The host reads the ids once they're made, and starts the gather.
                Block::TokenIds { sublayer } => all.push((
                    Cut::Land(at + 1),
                    Some(Landing::Ids {
                        sublayer,
                        ids: stage.outputs[0],
                        gather: slot(sublayer),
                    }),
                )),
                // It waits for the rows before the part reads them.
                Block::TokenRows { sublayer } => all.push((
                    Cut::Land(at),
                    Some(Landing::Rows {
                        sublayer,
                        rows: stage.inputs[2],
                        gather: slot(sublayer),
                    }),
                )),
                _ => {}
            }
        }
        all.sort_by_key(|(cut, _)| cut.stage());
        all.into_iter().unzip_landings()
    }

    fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        landing: &Self::Landing,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        match landing {
            Landing::Route(route) => self.experts.land(&self.backend, at, route, values),
            Landing::Ids {
                sublayer,
                ids,
                gather,
            } => {
                at.wait()?;
                let Work::Tokens((_, params, weights)) = self.work(*sublayer)? else {
                    return Err(other_kind(*sublayer));
                };
                let ids = self.backend.read_back(values.buffer(*ids)?)?;
                gather.put(M::Tokens::start(params, weights, &ids)?);
                Ok(())
            }
            Landing::Rows {
                sublayer,
                rows,
                gather,
            } => {
                let gather = gather.take().ok_or_else(|| {
                    Error::contract(ExecutionError::Gather {
                        sublayer: *sublayer,
                    })
                })?;
                let Work::Tokens((_, params, _)) = self.work(*sublayer)? else {
                    return Err(other_kind(*sublayer));
                };
                let gathered = M::Tokens::finish(&*self.backend, params, gather)?;
                values.bind(*rows, Bound::Buffer(gathered))
            }
        }
    }
}

/// What the host does at a cut of a decoder's step, whose rows of tokens are gathered as `P`.
#[derive(Debug)]
pub enum Landing<P> {
    /// It takes a route, as the experts' part says.
    Route(RouteBoundary),
    /// It reads part `sublayer`'s ids, made in `ids`, and starts gathering their rows into `gather`.
    Ids {
        /// The token part.
        sublayer: u16,
        /// Its ids.
        ids: ValueId,
        /// The gather.
        gather: Slot<P>,
    },
    /// It waits for the rows in `gather`, and binds them to `rows`.
    Rows {
        /// The token part.
        sublayer: u16,
        /// Where the rows go.
        rows: ValueId,
        /// The gather.
        gather: Slot<P>,
    },
}

/// A gather under way between the landings of one step, which own it.
pub struct Slot<P>(Arc<Mutex<Option<P>>>);

impl<P> Slot<P> {
    fn put(&self, gather: P) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(gather);
    }

    fn take(&self) -> Option<P> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

impl<P> Default for Slot<P> {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }
}

impl<P> Clone for Slot<P> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<P> fmt::Debug for Slot<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let started = self.0.lock().is_ok_and(|gather| gather.is_some());
        f.debug_struct("Slot").field("started", &started).finish()
    }
}

/// Cuts, and the landings of those that land, in order.
trait UnzipLandings<L> {
    fn unzip_landings(self) -> (Vec<Cut>, Vec<L>);
}

impl<L, I: Iterator<Item = (Cut, Option<L>)>> UnzipLandings<L> for I {
    fn unzip_landings(self) -> (Vec<Cut>, Vec<L>) {
        let (mut cuts, mut landings) = (Vec::new(), Vec::new());
        for (cut, landing) in self {
            cuts.push(cut);
            landings.extend(landing);
        }
        (cuts, landings)
    }
}

/// Whether `parts` are those that `layout` lays out.
fn same_parts<M: Model, B: Backend, R: ResidualKind>(
    parts: &[Part<M, B, R>],
    layout: &Layout,
) -> bool
where
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
{
    let parts = parts.iter().map(|part| match &part.work {
        Work::TokenMixer((uses, ..)) => Work::TokenMixer(uses.clone()),
        Work::Feed(_) => Work::Feed(()),
        Work::Experts(layer, feed) => Work::Experts(*layer, feed.as_ref().map(|_| ())),
        Work::Tokens((used, ..)) => Work::Tokens(*used),
    });
    parts.eq(layout.iter().cloned())
}

/// Checks that a layer that guesses, whose first part is `first`, reads the past only in its first part, over pairs of `states`.
fn check_draft<P>(first: u16, guessing: &DraftLayout, states: &[Pairing<P>]) -> Result<()> {
    let pairs = |state: u16| matches!(states.get(usize::from(state)), Some(Pairing::Pairs(_)));
    guessing.check(first, pairs)
}

fn other_kind(part: u16) -> Error {
    Error::contract(ExecutionError::Kind { part })
}

/// What a model's settings, and the step planned, say of its plans beyond its layout.
struct Settings<'d, H, S, A> {
    /// Whether its routers read the rows' tokens.
    tokens: bool,
    /// The type of the rows its routers read, where the model says ([`Model::rows`]).
    rows: Option<Activations>,
    /// Whether the host gathers the rows of a token part's tables, by part.
    hosted: H,
    /// Which mixes its residual reads once they are written back.
    reads: MixReads,
    /// Whether a layer's shared expert is a term of its experts' sum, by layer ([`Model::shared_in_sum`]).
    in_sum: S,
    /// The weights products use in the step planned ([`Model::arithmetic`]).
    arithmetic: A,
    /// Whether each head's scores are followed by each row's best token, picked on the device ([`Block::Best`]).
    picks: bool,
    /// What its layer that guesses, if it has one, is fed of the trunk's rows ([`JoinKind::FED`]).
    fed: Fed,
    /// The declaration each part of its trunk runs ([`Model::declared`]).
    declared: &'d [u32],
    /// What a backward does with its residual's forwards.
    residual: KindGrads,
}

/// The plan of a model that is made of `layout`, and of `guessing` after it if it guesses, as `settings` say. A prompt chunk scores
/// the rows that `scored` says; other steps score every row.
fn plan<B: Backend>(
    layout: &Layout,
    guessing: Option<&DraftLayout>,
    shape: StepShape,
    settings: &Settings<
        '_,
        impl Fn(u16) -> bool,
        impl Fn(u16) -> bool,
        impl Fn(ProductsOf) -> RecordArithmetic,
    >,
    (scored, training): (Scored, Option<&Training>),
) -> Result<StepPlan<B>> {
    let (tokens, hosted, reads) = (settings.tokens, &settings.hosted, settings.reads);
    if guessing.is_some() && reads.merge {
        return Err(Error::capability(PlanError::DraftBesideMerge));
    }
    let mut plan = StepPlan::new(shape);
    let input = plan.input(ValueKind::Tokens);
    let gathered = gathered(&mut plan, layout, input, hosted)?;
    let [mut streams] = push(&mut plan, Block::Embed, &[input], &[]);
    let mut parts = Parts {
        pending: None,
        last: None,
        passed: HashMap::new(),
    };
    for (at, work) in layout.iter().enumerate() {
        let part = part_number(at)?;
        if let Work::Tokens(used) = work {
            // The part before leaves the streams first; the next enters them after.
            if let Some((left, output, mix)) = parts.pending.take() {
                let exit = Block::ResidualExit { sublayer: left };
                [streams] = push(&mut plan, exit, &[streams, output, mix], &[]);
            }
            [streams] = match gathered.get(&part) {
                Some(&rows) => {
                    let block = Block::TokenRows { sublayer: part };
                    push(&mut plan, block, &[streams, input, rows], &[*used])
                }
                None => push(
                    &mut plan,
                    Block::TokenStreams { sublayer: part },
                    &[streams, input],
                    &[*used],
                ),
            };
            continue;
        }
        let previous = parts.last.filter(|_| reads.entries);
        let entering = (streams, parts.pending, previous);
        let (entered, mix);
        [streams, entered, mix] = enter(&mut plan, part, entering, training.is_some());
        let tokens = tokens.then_some(input);
        let output = part_stages(
            &mut plan,
            (part, work, entered),
            (
                tokens,
                settings.rows,
                &settings.in_sum,
                &settings.arithmetic,
            ),
            &[],
            &mut parts.passed,
        )?;
        parts.pending = Some((part, output, mix));
        parts.last = Some(mix);
    }
    if let Some((left, output, mix)) = parts.pending {
        let exit = Block::ResidualExit { sublayer: left };
        [streams] = push(&mut plan, exit, &[streams, output, mix], &[]);
    }
    // The mix that the merge reads, if it reads one.
    let last = parts.last.filter(|_| reads.merge);
    if let Some(training) = training {
        let kept = (settings.declared, settings.residual);
        return statistics(plan, (streams, last), training, kept);
    }
    let draft = match guessing {
        Some(guessing) => Some((first_draft_part(layout)?, guessing)),
        None => None,
    };
    // Where the layer that guesses is fed the trunk's rows merged, every row is merged once, and the head reads its rows of those.
    let every = draft.is_some() && settings.fed == Fed::Merged;
    let every = every.then(|| merge::<B>(&mut plan, 0, (streams, last), &[])[0]);
    let scored = match (shape, scored) {
        (StepShape::Prefill { .. }, Scored::Nothing) => None,
        // A chunk of one row is its last.
        (StepShape::Prefill { tokens }, Scored::Last) if tokens > 1 => {
            Some(last_rows(&mut plan, every, (streams, last)))
        }
        _ => Some(every.unwrap_or_else(|| merge::<B>(&mut plan, 0, (streams, last), &[])[0])),
    };
    if let Some(row) = scored {
        let [logits] = push(&mut plan, Block::Head, &[row], &[]);
        if settings.picks {
            push::<B, 1>(&mut plan, Block::Best, &[logits], &[]);
        }
    }
    if let Some((first, guessing)) = draft {
        draft_stages(
            &mut plan,
            first,
            guessing,
            every.unwrap_or(streams),
            settings,
        )?;
    }
    if scored.is_none() {
        // Nothing after each state's last writer is read.
        plan.drop_unread();
    }
    Ok(plan)
}

/// Each sequence's last row, merged: of `merged`, every row merged already, or else of the streams, and of the mix that the merge
/// reads, merged after they are picked, so that the merge runs on those alone.
fn last_rows<B: Backend>(
    plan: &mut StepPlan<B>,
    merged: Option<ValueId>,
    (streams, mix): (ValueId, Option<ValueId>),
) -> ValueId {
    if let Some(rows) = merged {
        return push::<B, 1>(plan, Block::LastRows { mix: false }, &[rows], &[])[0];
    }
    let block = Block::LastRows { mix: mix.is_some() };
    let inputs: Vec<_> = [streams].into_iter().chain(mix).collect();
    let picked = push_all(plan, block, &inputs, &[]);
    merge::<B>(plan, 0, (picked[0], picked.get(1).copied()), &[])[0]
}

/// The number of the first part of a layer that guesses after the trunk's parts, `layout`.
fn first_draft_part(layout: &Layout) -> Result<u16> {
    part_number(layout.len())
}

/// What a layer that guesses is fed, as `fed` says, of `rows` rows of a trunk whose streams are `trunk`.
fn fed_rows(fed: Fed, trunk: &impl Streams, rows: usize) -> TensorDesc {
    match fed {
        Fed::Streams => trunk.streams(rows),
        Fed::Merged => trunk.rows(rows),
    }
}

/// The rows that the host gathers for the token parts of `layout` that `hosted` says, by part, read by ids of the step's `tokens`. The
/// ids come first, so that the host reads while the layers before run; the rows are bound at a cut.
fn gathered<B: Backend>(
    plan: &mut StepPlan<B>,
    layout: &Layout,
    tokens: ValueId,
    hosted: impl Fn(u16) -> bool,
) -> Result<HashMap<u16, ValueId>> {
    let mut gathered = HashMap::new();
    for (at, work) in layout.iter().enumerate() {
        let part = part_number(at)?;
        if let Work::Tokens(used) = work
            && hosted(part)
        {
            let reads = StateUse {
                effect: Effect::ReadsKept,
                ..*used
            };
            let [_ids] = push(
                plan,
                Block::TokenIds { sublayer: part },
                &[tokens],
                &[reads],
            );
            gathered.insert(part, plan.input(ValueKind::Activation));
        }
    }
    Ok(gathered)
}

/// Where each value of a plan is made: the stage, and its place among the stage's outputs.
struct Made<'p>(HashMap<ValueId, (&'p Stage, usize)>);

impl<'p> Made<'p> {
    fn of<B: Backend>(plan: &'p StepPlan<B>) -> Self {
        let outputs = (plan.stages().iter()).flat_map(|stage| {
            stage
                .outputs
                .iter()
                .enumerate()
                .map(move |(at, &value)| (value, (stage, at)))
        });
        Self(outputs.collect())
    }

    /// The part whose mix `value` is: as its entry or the step into it made it, or rows of it picked.
    fn mix(&self, value: ValueId) -> Option<u16> {
        match self.0.get(&value)? {
            (stage, 1) => match stage.block {
                Block::ResidualEnter { sublayer, .. } => Some(sublayer),
                Block::LastRows { mix: true } => self.mix(*stage.inputs.get(1)?),
                _ => None,
            },
            (stage, 2) => match stage.block {
                Block::ResidualStep { next } => Some(next),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `stage`'s streams and mix, its first two inputs, are both rows that one stage picked, or neither is.
    fn picked_alike(&self, stage: &Stage) -> bool {
        let picker = |value: Option<&ValueId>| {
            let &(stage, _) = self.0.get(value?)?;
            matches!(stage.block, Block::LastRows { mix: true }).then_some(stage)
        };
        match (picker(stage.inputs.first()), picker(stage.inputs.get(1))) {
            (None, None) => true,
            (Some(streams), Some(mix)) => ptr::eq(streams, mix),
            _ => false,
        }
    }

    /// The rows that the experts of `stage`, layer `layer`'s sum (with its shared expert or not) or a split block's combine, read, if they and the route are of one
    /// router of that layer: the sum's rows and route are those the router read and made; a combine's route is, and its parts are
    /// that layer's experts on each of the picks the route was dispatched into, once, all of the same rows.
    fn read_by_experts(&self, stage: &Stage, layer: u16) -> Option<ValueId> {
        let of_layer = |block: &Block| match *block {
            Block::Router { layer: own, .. }
            | Block::Dispatch { layer: own, .. }
            | Block::MoeLocal { layer: own, .. }
            | Block::Exchange { layer: own, .. } => own == layer,
            _ => false,
        };
        let (route, rows) = match stage.block {
            Block::Moe { .. } | Block::MoeShared { .. } => {
                (*stage.inputs.get(1)?, *stage.inputs.first()?)
            }
            Block::Combine { parts, .. } => {
                let route = *stage.inputs.first()?;
                let pairs = stage.inputs.get(1..1 + 2 * usize::from(parts))?;
                let mut read = None;
                for &[picks, partial] in pairs.as_chunks::<2>().0 {
                    let (dispatch, _) = self.0.get(&picks)?;
                    let (part, 0) = *self.0.get(&partial)? else {
                        return None;
                    };
                    let dispatched = matches!(dispatch.block, Block::Dispatch { .. })
                        && dispatch.inputs.first() == Some(&route);
                    let local =
                        matches!(part.block, Block::MoeLocal { .. } | Block::Exchange { .. })
                            && part.inputs.get(1) == Some(&picks);
                    let rows = *part.inputs.first()?;
                    let alike = read.replace(rows).is_none_or(|before| before == rows);
                    if !(dispatched
                        && local
                        && of_layer(&dispatch.block)
                        && of_layer(&part.block)
                        && alike)
                    {
                        return None;
                    }
                }
                // The parts are those of one dispatch, each once.
                let mut picks: Vec<_> = (pairs.as_chunks::<2>().0.iter())
                    .map(|&[picks, _]| picks)
                    .collect();
                let (dispatch, _) = self.0.get(picks.first()?)?;
                let mut outputs = dispatch.outputs.clone();
                picks.sort_unstable();
                outputs.sort_unstable();
                if picks != outputs {
                    return None;
                }
                (route, read?)
            }
            _ => return None,
        };
        let (router, 0) = *self.0.get(&route)? else {
            return None;
        };
        let of_router = matches!(router.block, Block::Router { .. }) && of_layer(&router.block);
        (of_router && router.inputs.first() == Some(&rows)).then_some(rows)
    }

    /// The part whose rows `value` is, as the streams entered it.
    fn entered(&self, value: ValueId) -> Option<u16> {
        match *self.0.get(&value)? {
            (
                &Stage {
                    block: Block::ResidualEnter { sublayer, .. },
                    ..
                },
                0,
            )
            | (
                &Stage {
                    block: Block::ResidualStep { next: sublayer },
                    ..
                },
                1,
            ) => Some(sublayer),
            _ => None,
        }
    }

    /// The part whose mixer wrote `value`, a value of the step, and its place among the values that part writes.
    fn written(&self, value: ValueId) -> Option<(u16, usize)> {
        let &(stage, at) = self.0.get(&value)?;
        match stage.block {
            Block::Attention { sublayer, .. } => Some((sublayer, at.checked_sub(1)?)),
            _ => None,
        }
    }
}

/// What a plan carries from its parts to those after them.
struct Parts {
    /// The part before, its output and its mix, not written back yet.
    pending: Option<(u16, ValueId, ValueId)>,
    /// The mix of the last part that joined the streams.
    last: Option<ValueId>,
    /// The values of the step that parts wrote, by number.
    passed: HashMap<u16, ValueId>,
}

/// Merges `streams` into the rows that head `norm` reads, by `mix` if the residual reads one.
fn merge<B: Backend>(
    plan: &mut StepPlan<B>,
    norm: u16,
    (streams, mix): (ValueId, Option<ValueId>),
    states: &[StateUse],
) -> [ValueId; 1] {
    let block = Block::ResidualMerge {
        norm,
        previous: mix.is_some(),
    };
    let inputs: Vec<_> = [streams].into_iter().chain(mix).collect();
    push(plan, block, &inputs, states)
}

/// Enters part `part` from `streams` and, if there is one, the part before's output and mix: in one stage, or, for a training plan,
/// in two, so that a layer begins and ends with streams. An entry of its own reads `previous`, the mix of the last part that joined the
/// streams, if it is given. Gives the streams, the part's input and its mix.
fn enter<B: Backend>(
    plan: &mut StepPlan<B>,
    part: u16,
    (mut streams, before, previous): (ValueId, Option<(u16, ValueId, ValueId)>, Option<ValueId>),
    training: bool,
) -> [ValueId; 3] {
    let enter = |plan: &mut StepPlan<B>, streams: ValueId| {
        let block = Block::ResidualEnter {
            sublayer: part,
            previous: previous.is_some(),
        };
        let inputs: Vec<_> = [streams].into_iter().chain(previous).collect();
        push::<B, 2>(plan, block, &inputs, &[])
    };
    match before {
        None => {
            let [entered, mix] = enter(plan, streams);
            [streams, entered, mix]
        }
        Some((left, output, mix)) if training => {
            let exit = Block::ResidualExit { sublayer: left };
            [streams] = push(plan, exit, &[streams, output, mix], &[]);
            let [entered, mix] = enter(plan, streams);
            [streams, entered, mix]
        }
        Some((_, output, mix)) => {
            let step = Block::ResidualStep { next: part };
            push(plan, step, &[streams, output, mix], &[])
        }
    }
}

/// Ends a training plan on its `streams`, merged by `mix` if the residual reads one: every row's statistics against targets, as
/// `training` asks, its stages that train marked by the parts' declarations, and its residual's stages as `residual` says. The layer
/// that guesses trains with its own step.
fn statistics<B: Backend>(
    mut plan: StepPlan<B>,
    streams: (ValueId, Option<ValueId>),
    training: &Training,
    (declared, residual): (&[u32], KindGrads),
) -> Result<StepPlan<B>> {
    let [row] = merge(&mut plan, 0, streams, &[]);
    let targets = plan.input(ValueKind::Tokens);
    let head = Block::HeadStats {
        targets: ValueKind::Tokens,
        block: training.head,
    };
    push::<B, 1>(&mut plan, head, &[row, targets], &[]);
    train(&mut plan, &training.uses, declared)?;
    declare_residual(&mut plan, residual)?;
    plan.for_training();
    Ok(plan)
}

/// Declares what the backwards of `plan`'s residual stages do with their forwards, as `residual` says.
fn declare_residual<B: Backend>(plan: &mut StepPlan<B>, residual: KindGrads) -> Result<()> {
    for at in 0..plan.stages().len() {
        let stage = &plan.stages()[at];
        let own = || stage.grads.clone();
        let grads = match stage.block {
            Block::ResidualExit { .. } => {
                let mut grads = own();
                grads.reads_inputs[..2].copy_from_slice(&residual.exit_reads);
                grads
            }
            Block::ResidualEnter {
                previous: false, ..
            } => Grads {
                again: residual.entry_again,
                ..own()
            },
            _ => continue,
        };
        plan.declare(at, grads)?;
    }
    Ok(())
}

/// Marks the stages of `plan` that run the products `uses` names as using them: a part's mixer or feed, its own terms' and those
/// of the declaration it runs (`declared`, by part), and the head's statistics.
fn train<B: Backend>(plan: &mut StepPlan<B>, uses: &[ParamUse], declared: &[u32]) -> Result<()> {
    let marked: Vec<(usize, Vec<ParamUse>)> = (plan.stages().iter().enumerate())
        .filter_map(|(at, stage)| {
            let params = match stage.block {
                Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } => {
                    let declaration = declared.get(usize::from(sublayer));
                    let declaration = declaration.map(|&d| ParamUse::Declared(d));
                    [Some(ParamUse::Part(sublayer)), declaration]
                }
                Block::HeadStats { .. } => [Some(ParamUse::Ends), None],
                _ => return None,
            };
            let params: Vec<ParamUse> = (params.into_iter().flatten())
                .filter(|param| uses.contains(param))
                .collect();
            (!params.is_empty()).then_some((at, params))
        })
        .collect();
    let marks = |used: &ParamUse| marked.iter().any(|(_, params)| params.contains(used));
    if let Some(unused) = uses.iter().find(|used| !marks(used)) {
        return Err(Error::request(PlanError::Unused { unused: *unused }));
    }
    // A stage's uses are set at once: setting them replaces those before.
    for (at, params) in marked {
        plan.train(at, params)?;
    }
    Ok(())
}

/// Appends the stages of part `part`, which does `work` on `entered`, its routers reading `tokens` if they do and rows of type `rows`
/// where the model says, its shared expert a term of its experts' sum where `in_sum` says, its products' weights as `arithmetic` chooses them, and returns its output. A part that reads the past also uses the `reading` states,
/// and reads and writes values of the step in `passed`, by number.
fn part_stages<B: Backend>(
    plan: &mut StepPlan<B>,
    (part, work, entered): (u16, &Work<Uses, (), StateUse>, ValueId),
    (tokens, rows, in_sum, arithmetic): (
        Option<ValueId>,
        Option<Activations>,
        &impl Fn(u16) -> bool,
        &impl Fn(ProductsOf) -> RecordArithmetic,
    ),
    reading: &[StateUse],
    passed: &mut HashMap<u16, ValueId>,
) -> Result<ValueId> {
    let feed = |plan: &mut StepPlan<B>| {
        let block = Block::FeedForward {
            sublayer: part,
            arithmetic: arithmetic(ProductsOf::Feed(part)),
        };
        push::<B, 1>(plan, block, &[entered], &[])[0]
    };
    match work {
        Work::TokenMixer(uses) => {
            let read = |value: &u16| {
                passed.get(value).copied().ok_or_else(|| {
                    Error::contract(PlanError::Read {
                        part,
                        value: *value,
                    })
                })
            };
            let reads = uses.reads.iter().map(read);
            let inputs = [Ok(entered)].into_iter().chain(reads);
            let inputs = inputs.collect::<Result<Vec<_>>>()?;
            let states: Vec<_> = uses.states.iter().chain(reading).copied().collect();
            let block = Block::Attention {
                sublayer: part,
                passing: uses.passing(),
            };
            let outputs = push_all(plan, block, &inputs, &states);
            for (&value, &id) in uses.writes.iter().zip(&outputs[1..]) {
                if passed.insert(value, id).is_some() {
                    return Err(Error::contract(PlanError::Written { part, value }));
                }
            }
            Ok(outputs[0])
        }
        Work::Feed(()) => Ok(feed(plan)),
        Work::Experts(layer, shared) => {
            let reads: Vec<_> = [entered].into_iter().chain(tokens).collect();
            let picks = Block::Router {
                layer: *layer,
                tokens: tokens.is_some(),
                rows,
            };
            let [route] = push(plan, picks, &reads, &[]);
            let term = shared.is_some() && in_sum(*layer);
            // A shared expert in the sum runs first, its outputs the block's last input; else it is added after.
            let term = term.then(|| feed(plan));
            let moe = Block::Moe {
                layer: *layer,
                arithmetic: arithmetic(ProductsOf::Experts(*layer)),
                shared: term.is_some(),
            };
            let inputs: Vec<_> = [entered, route].into_iter().chain(term).collect();
            let [experts] = push(plan, moe, &inputs, &[]);
            if shared.is_some() && term.is_none() {
                let beside = feed(plan);
                Ok(push::<B, 1>(plan, Block::Add, &[experts, beside], &[])[0])
            } else {
                Ok(experts)
            }
        }
        Work::Tokens(_) => unreachable!("planned apart"),
    }
}

/// Appends the layer that guesses, `guessing`, whose first part is `first`, on `fed`, what it's fed of every row of the trunk. Every pair
/// goes through its first part; in a check or a decode, each sequence's last kept pair goes on to the head. Its routers read the rows'
/// tokens if `tokens`.
fn draft_stages<B: Backend>(
    plan: &mut StepPlan<B>,
    first: u16,
    guessing: &DraftLayout,
    fed: ValueId,
    settings: &Settings<
        '_,
        impl Fn(u16) -> bool,
        impl Fn(u16) -> bool,
        impl Fn(ProductsOf) -> RecordArithmetic,
    >,
) -> Result<()> {
    if settings.tokens {
        return Err(Error::capability(CompositionError::Tokens));
    }
    let waiting = |effect| StateUse {
        state: guessing.waiting,
        effect,
    };
    let after = plan.input(ValueKind::Tokens);
    let block = Block::DraftInput;
    let [mut streams] = push(plan, block, &[fed, after], &[waiting(Effect::Writes)]);
    let mut pending: Option<(u16, ValueId, ValueId)> = None;
    let mut passed = HashMap::new();
    for (at, work) in guessing.parts.iter().enumerate() {
        let part = part_number(usize::from(first) + at)?;
        let (entered, mix);
        match pending {
            None => {
                let enter = Block::ResidualEnter {
                    sublayer: part,
                    previous: false,
                };
                [entered, mix] = push(plan, enter, &[streams], &[]);
            }
            Some((_, output, before)) => {
                // Out of the first part, which reads its own state's step to pick the pairs that go on.
                let picks = if at == 1 { picks(guessing) } else { Vec::new() };
                let step = Block::ResidualStep { next: part };
                [streams, entered, mix] = push(plan, step, &[streams, output, before], &picks);
            }
        }
        let more = [waiting(Effect::ReadsStep)];
        let output = part_stages(
            plan,
            (part, work, entered),
            (None, settings.rows, &settings.in_sum, &settings.arithmetic),
            &more,
            &mut passed,
        )?;
        if at == 0 && matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Ok(());
        }
        pending = Some((part, output, mix));
    }
    if let Some((left, output, mix)) = pending {
        let exit = Block::ResidualExit { sublayer: left };
        [streams] = push(plan, exit, &[streams, output, mix], &[]);
    }
    // With no part after the first, its last mix picks the pairs that go on.
    let picking = if guessing.parts.len() == 1 {
        picks(guessing)
    } else {
        Vec::new()
    };
    let [row] = merge(plan, 1, (streams, None), &picking);
    let [guess] = push(plan, Block::Head, &[row], &[]);
    if settings.picks {
        push::<B, 1>(plan, Block::Best, &[guess], &[]);
    }
    Ok(())
}

/// Appends `block` with fresh outputs.
fn push<B: Backend, const N: usize>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
    states: &[StateUse],
) -> [ValueId; N] {
    push_all(plan, block, inputs, states)
        .try_into()
        .expect("the block's outputs")
}

/// Appends `block` with fresh outputs, as many as it has.
fn push_all<B: Backend>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
    states: &[StateUse],
) -> Vec<ValueId> {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    plan.push_stateful(block, Lane::Gpu, inputs, outputs.as_slice(), states);
    outputs
}

/// Fails unless a shared expert beside layer `layer`'s experts in `catalog`, if `shared`, is a term of their sum (`in_sum`) exactly
/// where they weigh their own picks: their sum takes it before it rounds, and a sum of outputs weighted by the combine adds it after.
fn check_shared<X: Experts>(
    catalog: Option<&ExpertCatalog<X>>,
    layer: u16,
    (shared, in_sum): (bool, bool),
) -> Result<()> {
    let Some(catalog) = catalog.filter(|_| shared) else {
        return Ok(());
    };
    let weighs = X::Kind::weighs(catalog.layer(layer)?.params());
    if weighs != in_sum {
        return Err(Error::request(CompositionError::Shared {
            layer,
            in_sum,
            weighs,
        }));
    }
    Ok(())
}

/// The weights a decoder's routed experts run with unless the model chooses others ([`Model::arithmetic`]): as stored.
pub fn experts_arithmetic() -> RecordArithmetic {
    RecordArithmetic::default()
}

/// The segments before a part's slots' names in its products' addresses.
fn part_of(part: u16) -> [String; 2] {
    ["parts".into(), part.to_string()]
}

/// Whose terms part `part` reads: its own, and those of the declaration it runs more than once, if it does.
#[derive(Clone, Copy, Debug)]
struct Owner {
    part: u16,
    declaration: Option<u32>,
}

impl Owner {
    /// The segments before the names of the part's slots in the addresses of its own terms and of its declaration's.
    fn prefixes(self) -> Prefixes {
        let declared = (self.declaration).map(|d| ["declared".to_owned(), d.to_string()]);
        Prefixes(part_of(self.part), declared)
    }
}

/// The segments before the names of a part's slots in the addresses of its own terms, and of its declaration's if it has one.
struct Prefixes([String; 2], Option<[String; 2]>);

impl Prefixes {
    /// The name in the part of the slot of `product`, if it is the part's or its declaration's.
    fn name(&self, product: &ProductKey) -> Option<String> {
        let segments = product.segments();
        let rest = (segments.strip_prefix(&self.0[..]))
            .or_else(|| segments.strip_prefix(&self.1.as_ref()?[..]))?;
        Some(rest.join("."))
    }
}

/// What a part's terms keep in a stage, and, for a part that runs a declaration more than once, the trained key that each name it
/// keeps goes under.
type Kept<K> = (K, Option<Vec<ParamKey>>);

/// What a part's terms keep in the stage `cx` lowers: the names in the part of the trained keys its captures want there, its own
/// or its declaration's, and for a part that runs a declaration, those keys; none if they want nothing.
fn keep_of<B: Backend, S: SequenceState>(
    cx: &LowerCx<'_, B, S>,
    owner: Owner,
) -> Option<Kept<Keep<B>>> {
    let captures = cx.captures.as_deref()?;
    let prefixes = owner.prefixes();
    let name_of = |ParamKey::Term(product): &ParamKey| prefixes.name(product);
    let wanted = captures.wanted(cx.at);
    // A part's own alone: a kept name's key is the part's, made when it is captured.
    let (names, keys): (Vec<String>, _) = if owner.declaration.is_none() {
        (wanted.filter_map(name_of).collect(), None)
    } else {
        let (names, keys) = (wanted.filter_map(|key| Some((name_of(key)?, key.clone())))).unzip();
        (names, Some(keys))
    };
    (!names.is_empty()).then(|| (Keep::wanting(names), keys))
}

/// Gives what a part's terms kept in `keep` to the captures of the stage `cx` lowers, each under the key it was wanted for.
fn capture<B: Backend, S: SequenceState>(
    cx: &mut LowerCx<'_, B, S>,
    owner: Owner,
    keep: Option<Kept<Keep<B>>>,
) -> Result<()> {
    let (Some((keep, mut keys)), Some(captures)) = (keep, cx.captures.as_deref_mut()) else {
        return Ok(());
    };
    for (name, buffer) in keep.into_kept() {
        let key = match keys.as_mut() {
            None => {
                let path = part_of(owner.part)
                    .into_iter()
                    .chain(name.split('.').map(str::to_owned));
                ParamKey::Term(ProductKey::new(path)?)
            }
            // The key whose segments after its owner's are the name's, moved out.
            Some(keys) => {
                let named = |ParamKey::Term(product): &ParamKey| {
                    let rest = product.segments().get(2..).unwrap_or_default();
                    rest.iter().map(String::as_str).eq(name.split('.'))
                };
                let at = keys.iter().position(named).ok_or_else(|| {
                    Error::contract(ExecutionError::Capture {
                        name: name.clone(),
                        part: owner.part,
                    })
                })?;
                keys.swap_remove(at)
            }
        };
        captures.put(cx.at, key, buffer)?;
    }
    Ok(())
}

/// What a part's forward stage, at `forward`, kept for its backward, taken from the captures of the step `cx` lowers.
fn kept_of<B: Backend, S: SequenceState>(
    cx: &mut LowerCx<'_, B, S>,
    forward: Option<usize>,
    owner: Owner,
) -> Result<Option<Keep<B>>> {
    let (Some(at), Some(captures)) = (forward, cx.captures.as_deref_mut()) else {
        return Ok(None);
    };
    let prefixes = owner.prefixes();
    let mut kept = BTreeMap::new();
    for (ParamKey::Term(product), buffer) in captures.take(at) {
        let name = prefixes.name(&product).ok_or_else(|| {
            Error::contract(ExecutionError::Product {
                product: product.clone(),
                part: owner.part,
            })
        })?;
        kept.insert(name, buffer);
    }
    Ok((!kept.is_empty()).then(|| Keep::kept(kept)))
}
