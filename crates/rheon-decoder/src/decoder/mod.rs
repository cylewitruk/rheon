use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    fmt, mem,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_core::{
    Activations, Architecture, Backend, DType, DeviceBuffer as _, Draft, Drive, Error, Expert as _,
    ExpertCatalog, Experts, ParamKey, ParamUse, ProductKey, Queue, ReadBack, RecordArithmetic,
    Result, Scoring, SequenceState, TensorDesc,
    ir::{
        Bindings, Block, Bound, Effect, Lane, PlanCtx, Scored, Stage, StateUse, StepPlan,
        StepShape, Training, ValueId, ValueKind,
    },
    lower::LowerCx,
    sequence::{Boundary, Cut},
};
use rheon_layers_base::{
    ExactTerm, Fill, Gather, Keep, NoTerm, SlotVisit, Term, TermRecords, within,
};
use rheon_layers_moe::RouteBoundary;
use rheon_layers_residual::{Residual, ResidualKind, Streams as _};
use rheon_mixers::{Mixer, MixerSlots};
use rheon_states::{Held, Paired, Pairing, RowTensor, State, States};

use crate::{
    Blocking, DraftJoin, DraftLayout, Ends, EndsSlots, ExpertPart, Feed, FeedSlots, JoinSlots,
    Layout, Model, NoExperts, TokenPart, TokenSlots, Work,
};

mod draft;
mod train;

/// What a model's layers keep of a sequence.
pub type StateOf<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::State;

/// What a model keeps of a sequence: its layers' states, and those of its layer that guesses, if it has one.
pub type KeptOf<M, B> = Paired<StateOf<M, B>>;

type StateParams<M, B> = <StateOf<M, B> as State<B>>::Params;
type JoinParams<M, B> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Params;
type JoinWeights<M, B> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Weights;

type MixerParams<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::Params;
type MixerWeights<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::Weights;
type FeedParams<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Params;
type FeedWeights<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Weights;
type TokenParams<M, B> =
    <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant, StateOf<M, B>>>::Params;
type TokenPending<M, B> =
    <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant, StateOf<M, B>>>::Pending;
type TokenWeights<M, B> =
    <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant, StateOf<M, B>>>::Weights;
type EndParams<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Params;
type EndWeights<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Weights;

type MixerTerms<M, B, R> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::Terms<R>;
type FeedTerms<M, B, R> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Terms<R>;
type TokenTerms<M, B, R> =
    <<M as Model>::Tokens as TokenPart<B, <M as Model>::Quant, StateOf<M, B>>>::Terms<R>;
type EndTerms<M, B, R> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Terms<R>;
type JoinTerms<M, B, R> = <<M as Model>::Join as DraftJoin<B, <M as Model>::Quant>>::Terms<R>;

/// The terms of a part's products, of records `R`, as its kind takes them: of the feed beside routed experts, if any.
pub type PartTerms<M, B, R> = Work<MixerTerms<M, B, R>, FeedTerms<M, B, R>, TokenTerms<M, B, R>>;

/// The terms of a model's products, of term `T`.
pub struct DecoderTerms<M: Model, B: Backend, T: Term<B>>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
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
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// None, for the parts of `loaded`.
    pub fn empty(loaded: &Loaded<M, B>) -> Self {
        let draft = loaded.draft.iter().flat_map(|draft| &draft.parts);
        let parts = (loaded.parts.iter().chain(draft))
            .map(|part| match &part.work {
                Work::Mixer(_) => Work::Mixer(Default::default()),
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
        let draft = loaded.draft.iter().flat_map(|draft| &draft.parts);
        let parts: Vec<_> = loaded.parts.iter().chain(draft).collect();
        if parts.len() != self.parts.len() {
            return Err(Error::InvalidConfig(format!(
                "terms of {} parts for a model of {}",
                self.parts.len(),
                parts.len()
            )));
        }
        for (at, (part, terms)) in parts.into_iter().zip(&self.parts).enumerate() {
            match (&part.work, terms) {
                (Work::Mixer((used, params, weights)), Work::Mixer(terms)) => {
                    let layer = (params, weights);
                    M::Mixer::check_terms::<T>(backend, layer, terms, used.effect)?;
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
                    return Err(Error::InvalidConfig(format!(
                        "terms of another kind of part for part {at}"
                    )));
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
            (Some(_), None) => Err(Error::InvalidConfig(
                "terms of a join for a model without a layer that guesses".into(),
            )),
        }
    }
}

impl<M: Model, B: Backend, T: Term<B>> DecoderTerms<M, B, T>
where
    M::Mixer: MixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant, StateOf<M, B>>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    /// The terms of `records` for the parts of `loaded`, each in the slot at its address: `parts.4.keys.queries`, `ends.head`,
    /// `join.embed`. Fails on a record that no slot of theirs takes.
    pub fn from_records(loaded: &Loaded<M, B>, records: TermRecords<T::Record>) -> Result<Self> {
        let mut terms = Self::empty(loaded);
        let mut fill = Fill::new(records);
        let (parts, ends, join) = (&mut terms.parts, &mut terms.ends, &mut terms.join);
        visit_slots::<M, B, T::Record>(loaded, parts, ends, join, &mut fill)?;
        fill.finish()?;
        Ok(terms)
    }
}

/// Visits the slots of the products of `loaded`'s parts, its head and its join, by address, in `terms`.
fn visit_slots<M: Model, B: Backend, R: Send + Sync>(
    loaded: &Loaded<M, B>,
    parts: &mut [PartTerms<M, B, R>],
    ends: &mut EndTerms<M, B, R>,
    join: &mut Option<JoinTerms<M, B, R>>,
    visit: &mut impl SlotVisit<R>,
) -> Result<()>
where
    M::Mixer: MixerSlots<B, M::Quant>,
    M::Feed: FeedSlots<B, M::Quant>,
    M::Tokens: TokenSlots<B, M::Quant, StateOf<M, B>>,
    M::Ends: EndsSlots<B, M::Quant>,
    M::Join: JoinSlots<B, M::Quant>,
{
    let draft = loaded.draft.iter().flat_map(|draft| &draft.parts);
    {
        let mut all = within("parts", visit);
        for (at, (part, terms)) in loaded.parts.iter().chain(draft).zip(parts).enumerate() {
            let at = at.to_string();
            let mut visit = within(&at, &mut all);
            match (&part.work, terms) {
                (Work::Mixer((used, params, weights)), Work::Mixer(terms)) => {
                    M::Mixer::slots((params, weights), terms, used.effect, &mut visit)?;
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
                    return Err(Error::InvalidConfig(format!(
                        "terms of another kind of part for part {at}"
                    )));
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

/// Settings and weights of what a part does.
pub type WorkOf<M, B> = Work<
    (StateUse, MixerParams<M, B>, MixerWeights<M, B>),
    (FeedParams<M, B>, FeedWeights<M, B>),
    (StateUse, TokenParams<M, B>, TokenWeights<M, B>),
>;

/// A part of a model.
pub struct Part<M: Model, B: Backend>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
{
    /// What it does.
    pub work: WorkOf<M, B>,
    /// Weights of how it joins the stream: none for a [`Tokens`](Work::Tokens) part, which doesn't.
    pub shortcut: Option<<M::Shortcut as ResidualKind>::Weights<B>>,
}

/// A model's settings and weights, loaded.
pub struct Loaded<M: Model, B: Backend>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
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

/// A layer that guesses, loaded: as [`Model::draft`] lays it out.
pub struct LoadedDraft<M: Model, B: Backend>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// The states that it keeps of a sequence over pairs, numbered after the layers'.
    pub states: Vec<StateParams<M, B>>,
    /// Its parts, numbered after the layers'.
    pub parts: Vec<Part<M, B>>,
    /// How it joins the trunk's rows and the tokens after them.
    pub join: (JoinParams<M, B>, JoinWeights<M, B>),
    /// Weights of what joins its streams into the rows that the head reads.
    pub last: <M::Shortcut as ResidualKind>::Last<B>,
}

/// A decoder with the choices of `M`, routed experts `E` if it has any, and terms `T` on its products, which give each row alone.
pub struct Decoder<M: Model, B: Backend, E = NoExperts, T: Term<B> = NoTerm>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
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
    /// How its head's statistics take a chunk's rows where they can: a wanted blocking, and a budget of bytes for them.
    head: (Blocking, usize),
}

impl<M: Model, B: Backend> Decoder<M, B>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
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
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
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
        let layout = M::layout(&config)?;
        let guessing = M::draft(&config)?;
        let first = u16::try_from(layout.len())
            .map_err(|_| Error::InvalidConfig("too many parts".into()))?;
        let mut states: Vec<_> = mem::take(&mut loaded.states)
            .into_iter()
            .map(Pairing::Plain)
            .collect();
        match (&guessing, &mut loaded.draft) {
            (None, None) => {}
            (Some(guessing), Some(draft)) => {
                if !same_parts(&draft.parts, &guessing.parts) {
                    return Err(Error::InvalidConfig(
                        "a layer that guesses whose parts aren't those of its settings".into(),
                    ));
                }
                let own = mem::take(&mut draft.states);
                states.extend(own.into_iter().map(Pairing::Pairs));
                if usize::from(guessing.waiting) != states.len() {
                    return Err(Error::InvalidConfig(format!(
                        "the waiting row's state is {}, not the one after {} others",
                        guessing.waiting,
                        states.len()
                    )));
                }
                let streams = loaded.shortcut.streams(1);
                states.push(Pairing::Waiting(RowTensor {
                    dtype: streams.dtype,
                    width: streams.shape.iter().product(),
                }));
                M::Join::check(&draft.join.0, &draft.join.1, &loaded.shortcut)?;
                check_draft(first, guessing, &states)?;
            }
            _ => {
                return Err(Error::InvalidConfig(
                    "a layer that guesses loaded for settings without one, or not loaded for settings with one".into(),
                ));
            }
        }
        if !same_parts(&loaded.parts, &layout) {
            return Err(Error::InvalidConfig(
                "a model's parts aren't those of its settings".into(),
            ));
        }
        // Any shape has the same states.
        let shape = StepShape::Decode { sequences: 1 };
        let tokens = (E::TOKENS, |part| M::rows_from_host(&config, part));
        let scoring = (Scored::Every, None);
        let plan = plan::<B>(&layout, guessing.as_ref(), shape, tokens, scoring)?;
        plan.validate()?;
        let written = |state| u16::try_from(state).is_ok_and(|s| plan.writer(s).is_some());
        if let Some(state) = (0..states.len()).find(|&state| !written(state)) {
            return Err(Error::InvalidConfig(format!(
                "no part writes state {state}"
            )));
        }
        let rows = Activations {
            dtype: loaded.shortcut.dtype(),
            width: loaded.shortcut.hidden(),
        };
        let state = |used: &StateUse| match states.get(usize::from(used.state)) {
            Some(Pairing::Plain(p) | Pairing::Pairs(p)) => Ok(p),
            _ => Err(Error::InvalidConfig(format!(
                "state {} of {}",
                used.state,
                states.len()
            ))),
        };
        let draft_parts = loaded.draft.iter().flat_map(|draft| &draft.parts);
        for (at, part) in loaded.parts.iter().chain(draft_parts).enumerate() {
            let tokens = matches!(part.work, Work::Tokens(_));
            if tokens == part.shortcut.is_some() {
                return Err(Error::InvalidConfig(format!(
                    "part {at} with weights of joining the streams that it doesn't, or without those that it does"
                )));
            }
            match &part.work {
                Work::Experts(layer, shared) => {
                    experts.check(*layer, rows)?;
                    check_shared(experts.catalog(), *layer, shared.is_some())?;
                }
                Work::Mixer((used, params, weights)) => {
                    M::Mixer::check(params, weights, state(used)?, used.effect)?;
                }
                Work::Tokens((used, params, weights)) => {
                    let streams = &loaded.shortcut;
                    M::Tokens::check(params, weights, streams, state(used)?, used.effect)?;
                }
                Work::Feed(_) => {}
            }
        }
        Ok(Self {
            backend,
            config,
            states: states.into(),
            terms: DecoderTerms::empty(&loaded),
            loaded,
            experts,
            guessing: guessing.map(|layout| (first, layout)),
            head: (Blocking::Whole, usize::MAX),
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
            head: self.head,
        })
    }
}

impl<M: Model, B: Backend, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>> Decoder<M, B, E, T>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// The terms on its products.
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

    /// Each of its terms' records with where it is added, by its product's address, as [`DecoderTerms::from_records`] takes them.
    pub fn term_records(&self) -> Result<TermRecords<&T::Record>>
    where
        M::Mixer: MixerSlots<B, M::Quant>,
        M::Feed: FeedSlots<B, M::Quant>,
        M::Tokens: TokenSlots<B, M::Quant, StateOf<M, B>>,
        M::Ends: EndsSlots<B, M::Quant>,
        M::Join: JoinSlots<B, M::Quant>,
    {
        let terms = &self.terms;
        let mut parts: Vec<PartTerms<M, B, &T::Record>> = (terms.parts.iter())
            .map(|part| match part {
                Work::Mixer(terms) => Work::Mixer(M::Mixer::borrow(terms)),
                Work::Feed(terms) => Work::Feed(M::Feed::borrow(terms)),
                Work::Experts(layer, terms) => {
                    Work::Experts(*layer, terms.as_ref().map(M::Feed::borrow))
                }
                Work::Tokens(terms) => Work::Tokens(M::Tokens::borrow(terms)),
            })
            .collect();
        let mut ends = M::Ends::borrow(&terms.ends);
        let mut join = terms.join.as_ref().map(M::Join::borrow);
        let mut gather = Gather::new();
        visit_slots::<M, B, &T::Record>(
            &self.loaded,
            &mut parts,
            &mut ends,
            &mut join,
            &mut gather,
        )?;
        Ok(gather.records())
    }

    /// The terms of part `at`'s products.
    fn part_terms(&self, at: u16) -> Result<&PartTerms<M, B, T::Record>> {
        (self.terms.parts.get(usize::from(at)))
            .ok_or_else(|| Error::InvalidConfig(format!("no part {at}")))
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

    fn part(&self, at: u16) -> Result<&Part<M, B>> {
        let (parts, at) = (&self.loaded.parts, usize::from(at));
        let draft = at
            .checked_sub(parts.len())
            .and_then(|own| self.loaded.draft.as_ref()?.parts.get(own));
        parts
            .get(at)
            .or(draft)
            .ok_or_else(|| Error::InvalidConfig(format!("no part {at}")))
    }

    /// The weights of how part `at` joins the streams.
    fn joins(&self, at: u16) -> Result<&<M::Shortcut as ResidualKind>::Weights<B>> {
        self.part(at)?
            .shortcut
            .as_ref()
            .ok_or_else(|| other_kind(at))
    }
}

impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>> Architecture<B>
    for Decoder<M, B, E, T>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    type Config = M::Config;
    type State = States<B, KeptOf<M, B>>;
    type Experts = E::Set;

    fn experts(&self) -> Option<&ExpertCatalog<E::Set>> {
        self.experts.catalog()
    }

    fn plan(config: &M::Config, shape: StepShape, cx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        if cx.picked() {
            return Err(Error::Unsupported("plans that pick the best tokens"));
        }
        let guessing = M::draft(config)?;
        let hosted = |part| M::rows_from_host(config, part);
        plan(
            &M::layout(config)?,
            guessing.as_ref(),
            shape,
            (E::TOKENS, hosted),
            (cx.scored(), cx.trained()),
        )
    }

    fn owns(&self, block: &Block) -> bool {
        let own = matches!(
            block,
            Block::Embed
                | Block::ResidualEnter { .. }
                | Block::ResidualStep { .. }
                | Block::ResidualExit
                | Block::ResidualMerge { norm: 0 }
                | Block::Attention { .. }
                | Block::TokenStreams { .. }
                | Block::TokenIds { .. }
                | Block::TokenRows { .. }
                | Block::FeedForward { .. }
                | Block::LastRows
                | Block::Head
        );
        let guesses = self.guessing.is_some()
            && matches!(
                block,
                Block::DraftInput { decided: false } | Block::ResidualMerge { norm: 1 }
            );
        own || guesses || self.experts.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        let Some((first, guessing)) = &self.guessing else {
            return self.layer_states(block);
        };
        match block {
            Block::DraftInput { decided: false } => vec![StateUse {
                state: guessing.waiting,
                effect: Effect::Writes,
            }],
            Block::Attention { sublayer } if sublayer == first => {
                let mut used = self.layer_states(block);
                used.push(StateUse {
                    state: guessing.waiting,
                    effect: Effect::ReadsStep,
                });
                used
            }
            Block::ResidualStep { next } if *next == first + 1 => picks(guessing),
            Block::ResidualMerge { norm: 1 } if guessing.parts.len() == 1 => picks(guessing),
            _ => self.layer_states(block),
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()> {
        if !cx
            .sequences
            .iter()
            .all(|s| Arc::ptr_eq(s.model(), &self.states))
        {
            return Err(Error::InvalidConfig("a sequence of another model".into()));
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
                b.start(cx.batch, shortcut, &embedded, &mut streams)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(streams))
            }
            Block::Attention { sublayer } => self.attention(*sublayer, stage, cx),
            Block::TokenStreams { sublayer } | Block::TokenRows { sublayer } => {
                self.tokens(*sublayer, stage, cx)
            }
            Block::TokenIds { sublayer } => self.token_ids(*sublayer, stage, cx),
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => {
                let (Work::Feed((params, weights)) | Work::Experts(_, Some((params, weights)))) =
                    &self.part(*sublayer)?.work
                else {
                    return Err(other_kind(*sublayer));
                };
                let none = Default::default();
                let terms = match self.part_terms(*sublayer)? {
                    Work::Feed(terms) | Work::Experts(_, Some(terms)) => terms,
                    Work::Experts(_, None) => &none,
                    _ => return Err(other_kind(*sublayer)),
                };
                let terms = M::Feed::borrow(terms);
                let mut out = b.alloc(&self.input_rows(stage, cx)?)?;
                let mut keep = keep_of(cx, *sublayer);
                let x = cx.values.buffer(stage.inputs[0])?;
                let feed = (params, weights, &terms);
                let into = (&mut out, keep.as_mut());
                M::Feed::encode::<T>(b, cx.batch, feed.0, feed.1, feed.2, arithmetic, x, into)?;
                capture(cx, *sublayer, keep)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            block if self.experts.owns(block) => {
                let row = self.input_rows(stage, cx)?;
                self.experts.lower(b, &row, stage, cx)
            }
            Block::DraftInput { decided: false } => draft::input(self, stage, cx),
            Block::LastRows => {
                let x = cx.values.buffer(stage.inputs[0])?;
                // A row of what it picks from: the streams, or rows already merged.
                let width = (x.byte_len().checked_div(rows))
                    .filter(|&w| w > 0 && w * rows == x.byte_len())
                    .ok_or_else(|| {
                        Error::Shape(format!("{} bytes of {rows} rows", x.byte_len()))
                    })?;
                let last = |at: usize| {
                    let last = at.checked_sub(1);
                    last.ok_or_else(|| Error::Shape("no last row of no rows".into()))
                };
                let mut sequences = cx.sequences.iter();
                let t = shortcut.dtype();
                let out = TensorDesc::new(t, [sequences.len(), width / t.size_bytes()]);
                let mut out = b.alloc_unset(&out)?;
                if sequences.len() == 1 {
                    M::Ends::pick(b, cx.batch, x, (width, &[last(rows)?]), &mut out)?;
                } else {
                    let mut at = 0_usize;
                    let ends = sequences.by_ref().map(|sequence| {
                        at += sequence.tokens();
                        last(at)
                    });
                    let ends = ends.collect::<Result<Vec<_>>>()?;
                    M::Ends::pick(b, cx.batch, x, (width, &ends), &mut out)?;
                }
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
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

impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>> Decoder<M, B, E, T>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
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
        let Work::Mixer((used, params, weights)) = &self.part(sublayer)?.work else {
            return Err(other_kind(sublayer));
        };
        let Work::Mixer(terms) = self.part_terms(sublayer)? else {
            return Err(other_kind(sublayer));
        };
        let terms = M::Mixer::borrow(terms);
        if let Some((first, guessing)) = &self.guessing
            && sublayer == *first
        {
            draft::pair(cx, guessing.waiting, used.state)?;
        }
        let mut out = b.alloc(&self.input_rows(stage, cx)?)?;
        let (shape, x) = (cx.shape(), cx.values.buffer(stage.inputs[0])?);
        let keep = keep_of(cx, sublayer).map(RefCell::new);
        let mut states = layers(cx.sequences.held(used.state)?)?;
        M::Mixer::encode::<T>(
            b,
            cx.batch,
            params,
            (weights, &terms, keep.as_ref()),
            shape,
            x,
            &mut states,
            &mut out,
        )?;
        drop(states);
        capture(cx, sublayer, keep.map(RefCell::into_inner))?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }

    /// Encodes token part `sublayer`.
    fn tokens(
        &self,
        sublayer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let Work::Tokens((used, params, weights)) = &self.part(sublayer)?.work else {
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
        let mut states = layers(cx.sequences.held(used.state)?)?;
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
        let Work::Tokens((used, params, weights)) = &self.part(sublayer)?.work else {
            return Err(other_kind(sublayer));
        };
        let tokens = cx.values.buffer(stage.inputs[0])?;
        let mut states = layers(cx.sequences.held(used.state)?)?;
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

    fn residual(
        &self,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, KeptOf<M, B>>>,
    ) -> Result<()> {
        let (b, shortcut) = (&*self.backend, &self.loaded.shortcut);
        let (input, output) = (&stage.inputs, &stage.outputs);
        let rows = shortcut.stream_rows(cx.values.buffer(input[0])?)?;
        let row = shortcut.rows(rows);
        match stage.block {
            Block::ResidualEnter { sublayer } => {
                let weights = self.joins(sublayer)?;
                let mut entered = b.alloc(&row)?;
                let streams = cx.values.buffer(input[0])?;
                let mix = b.enter(cx.batch, shortcut, weights, streams, None, &mut entered)?;
                cx.values.bind(output[0], Bound::Buffer(entered))?;
                cx.values.bind(output[1], Bound::Mix(mix))
            }
            // The step out of the layer that guesses' first part: each sequence's last kept pair goes on.
            Block::ResidualStep { next } if !stage.states.is_empty() => {
                let weights = self.joins(next)?;
                let picked = draft::picked(self, stage, cx)?;
                let v = &*cx.values;
                let (streams, out, mix) = match &picked {
                    Some((streams, out, mix)) => (streams, out, mix),
                    None => (v.buffer(input[0])?, v.buffer(input[1])?, v.mix(input[2])?),
                };
                let rows = shortcut.stream_rows(streams)?;
                let mut next = b.alloc(&shortcut.streams(rows))?;
                let mut entered = b.alloc(&shortcut.rows(rows))?;
                let mix = b.step(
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
                let weights = self.joins(next)?;
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let mut entered = b.alloc(&row)?;
                let v = &*cx.values;
                let mix = b.step(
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
            Block::ResidualExit => {
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let v = &*cx.values;
                let (old, out) = (v.buffer(input[0])?, v.buffer(input[1])?);
                b.exit(cx.batch, shortcut, old, out, v.mix(input[2])?, &mut streams)?;
                cx.values.bind(output[0], Bound::Buffer(streams))
            }
            Block::ResidualMerge { norm } => {
                // Of the layer that guesses, when its first part is its only one: its last kept pairs alone.
                let picked = if stage.states.is_empty() {
                    None
                } else {
                    draft::picked_streams(self, stage, cx)?
                };
                let streams = match &picked {
                    Some(streams) => streams,
                    None => cx.values.buffer(input[0])?,
                };
                let row = shortcut.rows(shortcut.stream_rows(streams)?);
                // Every row's, or the last rows' that a prompt chunk scores; the layer that guesses has its own.
                let mut merged = b.alloc(&row)?;
                let last = match (norm, &self.loaded.draft) {
                    (0, _) => &self.loaded.last,
                    (1, Some(draft)) => &draft.last,
                    _ => return Err(Error::Unsupported(stage.block.name())),
                };
                b.merge(cx.batch, shortcut, last, streams, None, &mut merged)?;
                cx.values.bind(output[0], Bound::Buffer(merged))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }

    /// The states that a layer's `block` uses.
    fn layer_states(&self, block: &Block) -> Vec<StateUse> {
        let (Block::Attention { sublayer }
        | Block::TokenStreams { sublayer }
        | Block::TokenRows { sublayer }
        | Block::TokenIds { sublayer }) = block
        else {
            return Vec::new();
        };
        let reads = matches!(block, Block::TokenIds { .. });
        match self.part(*sublayer).map(|part| &part.work) {
            Ok(Work::Tokens((used, ..))) if reads => vec![StateUse {
                effect: Effect::ReadsKept,
                ..*used
            }],
            Ok(Work::Mixer((used, ..)) | Work::Tokens((used, ..))) => vec![*used],
            _ => Vec::new(),
        }
    }
}

/// The state that the stage that picks each sequence's last kept pair of `guessing` reads: its first part's.
fn picks(guessing: &DraftLayout) -> Vec<StateUse> {
    match guessing.parts.first() {
        Some(Work::Mixer(used)) => vec![StateUse {
            state: used.state,
            effect: Effect::ReadsStep,
        }],
        _ => Vec::new(),
    }
}

/// Layers' states, each at its rows.
fn layers<B: Backend, S: State<B>>(
    held: Vec<Held<'_, B, Paired<S>>>,
) -> Result<Vec<Held<'_, B, S>>> {
    held.into_iter().map(Held::inner).collect()
}

/// Its steps are cut after each router whose route lands on the host.
impl<M: Model, B, E: ExpertPart<B, M::Quant>, T: ExactTerm<B>> Drive<B> for Decoder<M, B, E, T>
where
    B: Residual<M::Shortcut> + ReadBack,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    type Landing = Landing<TokenPending<M, B>>;

    fn ends(&self) -> &[u32] {
        M::ends(&self.config)
    }

    fn scoring(&self) -> Scoring {
        let width = self.loaded.shortcut.streams(1).byte_len();
        Scoring {
            last_only: M::Ends::picks(&self.backend, width),
            picks: false,
        }
    }

    fn scores(&self) -> (DType, usize) {
        let scores = M::Ends::scores(&self.loaded.ends.0, 1);
        (scores.dtype, scores.shape.last().copied().unwrap_or(0))
    }

    fn draft(&self, plan: &StepPlan<B>, picked: bool) -> Option<Draft> {
        if picked {
            return None;
        }
        let block = Block::DraftInput { decided: false };
        let stage = plan
            .stages()
            .iter()
            .position(|stage| stage.block == block)?;
        let after = *plan.stages()[stage].inputs.get(1)?;
        if matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Some(Draft::Known { after });
        }
        // The trunk's head, then the layer that guesses': the second is the guess.
        let heads = plan
            .stages()
            .iter()
            .filter(|stage| stage.block == Block::Head);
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
                let Work::Tokens((_, params, weights)) = &self.part(*sublayer)?.work else {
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
                    Error::InvalidConfig(format!("no rows gathered for part {sublayer}"))
                })?;
                let Work::Tokens((_, params, _)) = &self.part(*sublayer)?.work else {
                    return Err(other_kind(*sublayer));
                };
                let gathered = M::Tokens::finish(&self.backend, params, gather)?;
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
        sublayer: u16,
        ids: ValueId,
        gather: Slot<P>,
    },
    /// It waits for the rows in `gather`, and binds them to `rows`.
    Rows {
        sublayer: u16,
        rows: ValueId,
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
fn same_parts<M: Model, B: Backend>(parts: &[Part<M, B>], layout: &Layout) -> bool
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
{
    let parts = parts.iter().map(|part| match &part.work {
        Work::Mixer((used, ..)) => Work::Mixer(*used),
        Work::Feed(_) => Work::Feed(()),
        Work::Experts(layer, feed) => Work::Experts(*layer, feed.as_ref().map(|_| ())),
        Work::Tokens((used, ..)) => Work::Tokens(*used),
    });
    parts.eq(layout.iter().copied())
}

/// Checks that a layer that guesses, whose first part is `first`, reads the past only in its first part, over pairs, and that the
/// trunk's parts use none of its states.
fn check_draft<P>(first: u16, guessing: &DraftLayout, states: &[Pairing<P>]) -> Result<()> {
    let pairs =
        |used: &StateUse| matches!(states.get(usize::from(used.state)), Some(Pairing::Pairs(_)));
    match &guessing.parts[..] {
        [Work::Mixer(used), rest @ ..]
            if pairs(used)
                && used.effect == Effect::Writes
                && rest
                    .iter()
                    .all(|work| matches!(work, Work::Feed(()) | Work::Experts(..))) =>
        {
            Ok(())
        }
        _ => Err(Error::InvalidConfig(format!(
            "a layer that guesses, from part {first}, that reads the past other than in its first part over pairs"
        ))),
    }
}

fn other_kind(part: u16) -> Error {
    Error::InvalidConfig(format!("part {part} is of another kind"))
}

/// The plan of a model that is made of `layout`, and of `guessing` after it if it guesses, whose routers read the rows' tokens if
/// `tokens`. A prompt chunk scores the rows that `scored` says; other steps score every row.
fn plan<B: Backend>(
    layout: &Layout,
    guessing: Option<&DraftLayout>,
    shape: StepShape,
    (tokens, hosted): (bool, impl Fn(u16) -> bool),
    (scored, training): (Scored, Option<&Training>),
) -> Result<StepPlan<B>> {
    let mut plan = StepPlan::new(shape);
    let input = plan.input(ValueKind::Tokens);
    // Ids of rows that the host gathers come first, so that it reads while the layers before run; the rows are bound at a cut.
    let mut gathered = HashMap::new();
    for (at, work) in layout.iter().enumerate() {
        let part = u16::try_from(at).map_err(|_| Error::InvalidConfig("too many parts".into()))?;
        if let Work::Tokens(used) = work
            && hosted(part)
        {
            let reads = StateUse {
                effect: Effect::ReadsKept,
                ..*used
            };
            let [_ids] = push(
                &mut plan,
                Block::TokenIds { sublayer: part },
                &[input],
                &[reads],
            );
            gathered.insert(part, plan.input(ValueKind::Activation));
        }
    }
    let [mut streams] = push(&mut plan, Block::Embed, &[input], &[]);
    // The part before: its output and mix.
    let mut pending: Option<(ValueId, ValueId)> = None;
    for (at, work) in layout.iter().enumerate() {
        let part = u16::try_from(at).map_err(|_| Error::InvalidConfig("too many parts".into()))?;
        if let Work::Tokens(used) = work {
            // The part before leaves the streams first; the next enters them after.
            if let Some((output, mix)) = pending.take() {
                [streams] = push(&mut plan, Block::ResidualExit, &[streams, output, mix], &[]);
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
        let (entered, mix);
        [streams, entered, mix] = enter(&mut plan, part, (streams, pending), training.is_some());
        let output = part_stages(
            &mut plan,
            part,
            *work,
            entered,
            tokens.then_some(input),
            &[],
        );
        pending = Some((output, mix));
    }
    if let Some((output, mix)) = pending {
        [streams] = push(&mut plan, Block::ResidualExit, &[streams, output, mix], &[]);
    }
    if let Some(training) = training {
        return statistics(plan, streams, training);
    }
    let first =
        u16::try_from(layout.len()).map_err(|_| Error::InvalidConfig("too many parts".into()))?;
    let merged = match (shape, scored) {
        (StepShape::Prefill { .. }, Scored::Nothing) => {
            push::<B, 1>(&mut plan, Block::ResidualMerge { norm: 0 }, &[streams], &[]);
            if let Some(guessing) = guessing {
                draft_stages(&mut plan, first, guessing, streams, tokens)?;
            }
            // Nothing after each state's last writer is read.
            plan.drop_unread();
            return Ok(plan);
        }
        // Each sequence's last row of the streams, so the last mix runs on those alone. A chunk of one row is its last.
        (StepShape::Prefill { tokens }, Scored::Last) if tokens > 1 => {
            push::<B, 1>(&mut plan, Block::LastRows, &[streams], &[])[0]
        }
        _ => streams,
    };
    let [row] = push(&mut plan, Block::ResidualMerge { norm: 0 }, &[merged], &[]);
    let [_scores] = push(&mut plan, Block::Head, &[row], &[]);
    if let Some(guessing) = guessing {
        draft_stages(&mut plan, first, guessing, streams, tokens)?;
    }
    Ok(plan)
}

/// Enters part `part` from `streams` and, if there is one, the part before's output and mix: in one stage, or, for a training plan,
/// in two, so that a layer begins and ends with streams. Gives the streams, the part's input and its mix.
fn enter<B: Backend>(
    plan: &mut StepPlan<B>,
    part: u16,
    (mut streams, before): (ValueId, Option<(ValueId, ValueId)>),
    training: bool,
) -> [ValueId; 3] {
    let enter = Block::ResidualEnter { sublayer: part };
    match before {
        None => {
            let [entered, mix] = push(plan, enter, &[streams], &[]);
            [streams, entered, mix]
        }
        Some((output, mix)) if training => {
            [streams] = push(plan, Block::ResidualExit, &[streams, output, mix], &[]);
            let [entered, mix] = push(plan, enter, &[streams], &[]);
            [streams, entered, mix]
        }
        Some((output, mix)) => {
            let step = Block::ResidualStep { next: part };
            push(plan, step, &[streams, output, mix], &[])
        }
    }
}

/// Ends a training plan on its `streams`: every row's statistics against targets, as `training` asks, and its stages that train
/// marked. The layer that guesses trains with its own step.
fn statistics<B: Backend>(
    mut plan: StepPlan<B>,
    streams: ValueId,
    training: &Training,
) -> Result<StepPlan<B>> {
    let [row] = push(&mut plan, Block::ResidualMerge { norm: 0 }, &[streams], &[]);
    let targets = plan.input(ValueKind::Tokens);
    let head = Block::HeadStats {
        targets: ValueKind::Tokens,
        block: training.head,
    };
    push::<B, 1>(&mut plan, head, &[row, targets], &[]);
    train(&mut plan, &training.uses)?;
    plan.for_training();
    Ok(plan)
}

/// Marks the stages of `plan` that run the products `uses` names as using them: a part's mixer or feed, and the head's statistics.
fn train<B: Backend>(plan: &mut StepPlan<B>, uses: &[ParamUse]) -> Result<()> {
    let marked: Vec<(usize, ParamUse)> = (plan.stages().iter().enumerate())
        .filter_map(|(at, stage)| {
            let param = match stage.block {
                Block::Attention { sublayer } | Block::FeedForward { sublayer, .. } => {
                    ParamUse::Part(sublayer)
                }
                Block::HeadStats { .. } => ParamUse::Ends,
                _ => return None,
            };
            uses.contains(&param).then_some((at, param))
        })
        .collect();
    if let Some(unused) = (uses.iter()).find(|&used| !marked.iter().any(|(_, param)| param == used))
    {
        return Err(Error::InvalidConfig(format!(
            "{unused:?}, which no stage of the plan runs"
        )));
    }
    for (at, used) in marked {
        plan.train(at, [used])?;
    }
    Ok(())
}

/// Appends the stages of part `part`, which does `work` on `entered`, its routers reading `tokens` if they do, and returns its
/// output. A part that reads the past also uses `more` states.
fn part_stages<B: Backend>(
    plan: &mut StepPlan<B>,
    part: u16,
    work: Work<StateUse, ()>,
    entered: ValueId,
    tokens: Option<ValueId>,
    reading: &[StateUse],
) -> ValueId {
    let feed = |plan: &mut StepPlan<B>| {
        let block = Block::FeedForward {
            sublayer: part,
            arithmetic: RecordArithmetic::default(),
        };
        push::<B, 1>(plan, block, &[entered], &[])[0]
    };
    match work {
        Work::Mixer(used) => {
            let block = Block::Attention { sublayer: part };
            if reading.is_empty() {
                return push::<B, 1>(plan, block, &[entered], &[used])[0];
            }
            let used: Vec<_> = [used].into_iter().chain(reading.iter().copied()).collect();
            push::<B, 1>(plan, block, &[entered], &used)[0]
        }
        Work::Feed(()) => feed(plan),
        Work::Experts(layer, shared) => {
            let reads: Vec<_> = [entered].into_iter().chain(tokens).collect();
            let picks = Block::Router {
                layer,
                tokens: tokens.is_some(),
            };
            let [route] = push(plan, picks, &reads, &[]);
            let moe = Block::Moe {
                layer,
                arithmetic: experts_arithmetic(),
            };
            let [experts] = push(plan, moe, &[entered, route], &[]);
            if shared.is_some() {
                let beside = feed(plan);
                push::<B, 1>(plan, Block::Add, &[experts, beside], &[])[0]
            } else {
                experts
            }
        }
        Work::Tokens(_) => unreachable!("planned apart"),
    }
}

/// Appends the layer that guesses, `guessing`, whose first part is `first`, on the trunk's `streams` of every row, before the last
/// mix. Every pair goes through its first part; in a check or a decode, each sequence's last kept pair goes on to the head.
fn draft_stages<B: Backend>(
    plan: &mut StepPlan<B>,
    first: u16,
    guessing: &DraftLayout,
    streams: ValueId,
    tokens: bool,
) -> Result<()> {
    if tokens {
        return Err(Error::Unsupported("guessing with routes that read tokens"));
    }
    let waiting = |effect| StateUse {
        state: guessing.waiting,
        effect,
    };
    let after = plan.input(ValueKind::Tokens);
    let block = Block::DraftInput { decided: false };
    let [mut streams] = push(plan, block, &[streams, after], &[waiting(Effect::Writes)]);
    let mut pending: Option<(ValueId, ValueId)> = None;
    for (at, work) in guessing.parts.iter().enumerate() {
        let part = u16::try_from(at)
            .ok()
            .and_then(|at| first.checked_add(at))
            .ok_or_else(|| Error::InvalidConfig("too many parts".into()))?;
        let (entered, mix);
        match pending {
            None => {
                let enter = Block::ResidualEnter { sublayer: part };
                [entered, mix] = push(plan, enter, &[streams], &[]);
            }
            Some((output, before)) => {
                // Out of the first part, which reads its own state's step to pick the pairs that go on.
                let picks = if at == 1 { picks(guessing) } else { Vec::new() };
                let step = Block::ResidualStep { next: part };
                [streams, entered, mix] = push(plan, step, &[streams, output, before], &picks);
            }
        }
        let output = part_stages(
            plan,
            part,
            *work,
            entered,
            None,
            &[waiting(Effect::ReadsStep)],
        );
        if at == 0 && matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Ok(());
        }
        pending = Some((output, mix));
    }
    if let Some((output, mix)) = pending {
        [streams] = push(plan, Block::ResidualExit, &[streams, output, mix], &[]);
    }
    // With no part after the first, its last mix picks the pairs that go on.
    let last = if guessing.parts.len() == 1 {
        picks(guessing)
    } else {
        Vec::new()
    };
    let [row] = push(plan, Block::ResidualMerge { norm: 1 }, &[streams], &last);
    let [_guess] = push(plan, Block::Head, &[row], &[]);
    Ok(())
}

/// Appends `block` with fresh outputs.
fn push<B: Backend, const N: usize>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
    states: &[StateUse],
) -> [ValueId; N] {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    plan.push_stateful(block, Lane::Gpu, inputs, outputs.as_slice(), states);
    outputs.try_into().expect("the block's outputs")
}

/// Fails if layer `layer`'s experts in `catalog` weigh their own picks and `shared` beside them: their sum takes the shared output
/// before it rounds, which a step doesn't plan.
fn check_shared<X: Experts>(
    catalog: Option<&ExpertCatalog<X>>,
    layer: u16,
    shared: bool,
) -> Result<()> {
    let Some(catalog) = catalog.filter(|_| shared) else {
        return Ok(());
    };
    if X::Kind::weighs(catalog.layer(layer)?.params()) {
        return Err(Error::Unsupported(
            "a shared expert beside experts that weigh their own picks",
        ));
    }
    Ok(())
}

/// The weights a decoder's routed experts run with, at every step: as stored.
pub fn experts_arithmetic() -> RecordArithmetic {
    RecordArithmetic::default()
}

/// The segments before a part's slots' names in its products' addresses.
fn part_of(part: u16) -> [String; 2] {
    ["parts".into(), part.to_string()]
}

/// What part `part`'s terms keep in the stage `cx` lowers: the names in the part of the trained keys its captures want there;
/// none if they want nothing.
fn keep_of<B: Backend, S: SequenceState>(cx: &LowerCx<'_, B, S>, part: u16) -> Option<Keep<B>> {
    let captures = cx.captures.as_deref()?;
    let prefix = part_of(part);
    let wanted: Vec<String> = (captures.wanted(cx.at))
        .filter_map(|ParamKey::Term(product)| {
            let rest = product.segments().strip_prefix(&prefix[..])?;
            Some(rest.join("."))
        })
        .collect();
    (!wanted.is_empty()).then(|| Keep::wanting(wanted))
}

/// Gives what part `part`'s terms kept in `keep` to the captures of the stage `cx` lowers.
fn capture<B: Backend, S: SequenceState>(
    cx: &mut LowerCx<'_, B, S>,
    part: u16,
    keep: Option<Keep<B>>,
) -> Result<()> {
    let (Some(keep), Some(captures)) = (keep, cx.captures.as_deref_mut()) else {
        return Ok(());
    };
    for (name, buffer) in keep.into_kept() {
        let path = part_of(part)
            .into_iter()
            .chain(name.split('.').map(str::to_owned));
        let key = ParamKey::Term(ProductKey::new(path)?);
        captures.put(cx.at, key, buffer)?;
    }
    Ok(())
}

/// What part `part`'s forward stage, at `forward`, kept for its backward, taken from the captures of the step `cx` lowers.
fn kept_of<B: Backend, S: SequenceState>(
    cx: &mut LowerCx<'_, B, S>,
    forward: Option<usize>,
    part: u16,
) -> Result<Option<Keep<B>>> {
    let (Some(at), Some(captures)) = (forward, cx.captures.as_deref_mut()) else {
        return Ok(None);
    };
    let prefix = part_of(part);
    let mut kept = BTreeMap::new();
    for (ParamKey::Term(product), buffer) in captures.take(at) {
        let rest = product
            .segments()
            .strip_prefix(&prefix[..])
            .ok_or_else(|| {
                Error::InvalidConfig(format!("a capture of {product} at part {part}'s stage"))
            })?;
        kept.insert(rest.join("."), buffer);
    }
    Ok((!kept.is_empty()).then(|| Keep::kept(kept)))
}
