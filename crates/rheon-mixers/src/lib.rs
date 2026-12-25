//! What reads the past.
//!
//! A typical layer of a model does two things: it moves information between tokens, and it transforms each token by itself. A [`TokenMixer`]
//! does the first: attention, which looks back at earlier tokens, or a recurrent layer, which keeps a memory of them. (The second is a
//! feed-forward block, or routed experts.) Here a mixer is always one of tokens; what mixes the streams of a residual is another thing.
//!
//! It says what a layer calculates of its rows and of a [`State`]. [`Attention`] is the ready-made one, which is made of
//! choices. Two kinds in one model are [`Either`], or [`Same`] if they share a state.

#![forbid(unsafe_code)]

mod attention;
mod back;
mod delta;
mod indexed;
mod keys;
mod picks;
mod reading;

pub use attention::{
    Attention, AttentionError, AttentionParams, AttentionTerms, AttentionWeights, HeadNorms,
    NoNorms, NoRotation, PartialRotary, RmsHeads, RmsHeadsWeights, Rotary, Rotation, Which,
};
pub use back::{
    AttentionBackError, HeadNormsBack, KeysBack, KeysLayer, LayerBack, MadeGrads, NormAgain,
    NormBack, Remade, RotationBack, StatesBack, TokenMixerBack, Turn, WrittenGrads,
};
pub use delta::{DeltaLayerError, GatedDelta, GatedDeltaLayer, delta_state};
pub use indexed::{Indexed, IndexedError, IndexedParams, IndexedTerms, IndexedWeights};
pub use keys::{
    GatedGrouped, GatedGroupedTerms, GatedGroupedWeights, Grouped, GroupedTerms, GroupedWeights,
    Keys, KeysCx, KeysError, KeysSlots,
};
pub use picks::{
    Best, BlockScorer, BlockSelector, IndexedRows, PickError, Rectified, Weighted, best_blocks,
    pick_places,
};
pub use reading::{Reading, ReadingSlots};
pub use rheon_states::{Either, Or};

use std::{cell::RefCell, fmt, marker::PhantomData};

use rheon_core::{
    Backend, Error, QuantFormat, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::base::{Keep, SlotVisit, Term};
use rheon_states::{Held, State};

/// Layer state, values passed between layers and mixer kind.
#[derive(Debug, thiserror::Error)]
pub enum TokenMixerError {
    /// The layer requires exactly one state.
    #[error("a layer of one state, given {count}")]
    States {
        /// Number of entries.
        count: usize,
    },
    /// The layer cannot pass step values.
    #[error("a layer that passes no values of the step, given {passing:?}")]
    Passing {
        /// Step values read and written.
        passing: Passing,
    },
    /// The settings, weights and state disagree on the mixer kind.
    #[error("a layer's settings, weights and state are of two kinds")]
    Kind,
}

/// A layer as [`TokenMixer::encode`] takes it: its weights, its terms, and where its terms keep what their backward reads, if anywhere.
pub type TokenMixerLayer<'a, 'r, 'k, B, Q, M, T> = (
    &'a <M as TokenMixer<B, Q>>::Weights,
    &'a <M as TokenMixer<B, Q>>::Terms<&'r <T as Term<B>>::Record>,
    Option<&'k RefCell<Keep<B>>>,
);

/// The states a layer uses, in its part's order: one list a state, of one held state a sequence of the step.
pub type UsedStates<'s, 'h, B, S> = &'s mut [Vec<Held<'h, B, S>>];

/// The values of the step that a layer reads and writes beside its rows, in its part's order.
pub struct Passed<'a, B: Backend> {
    /// Those it reads, as earlier parts wrote them.
    pub reads: Vec<&'a B::Buffer>,
    /// Those it writes, each pushed in order by the layer, which makes it.
    pub writes: Vec<B::Buffer>,
}

impl<B: Backend> Passed<'_, B> {
    /// None either way.
    pub const fn none() -> Self {
        Self {
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }
}

/// The one use of a layer that uses one state. Fails otherwise.
pub fn one_use<T>(uses: &[T]) -> Result<&T> {
    match uses {
        [one] => Ok(one),
        _ => Err(several(uses.len())),
    }
}

/// [`one_use`], to write.
pub fn one_use_mut<T>(uses: &mut [T]) -> Result<&mut T> {
    let count = uses.len();
    match uses {
        [one] => Ok(one),
        _ => Err(several(count)),
    }
}

fn several(count: usize) -> Error {
    Error::request(TokenMixerError::States { count })
}

/// Fails unless `passing` is none, for a layer that passes no values of the step.
pub fn passes_nothing(passing: Passing) -> Result<()> {
    if passing == Passing::NONE {
        Ok(())
    } else {
        Err(Error::request(TokenMixerError::Passing { passing }))
    }
}

/// What reads the past, attention or a recurrent layer, with weights in format `Q`: the part of a layer that moves information between
/// tokens.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `TokenMixer<{B}, {Q}>`"
)]
pub trait TokenMixer<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What it keeps of a sequence.
    type State: State<B>;
    /// What a layer keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits a product that a layer of `params` and `weights` runs, using its states as `effects` say.
    fn check_terms<T: Term<B>>(
        backend: &B,
        layer: (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effects: &[Effect],
    ) -> Result<()>;

    /// Whether a layer fits `states`, each the settings of a state that it uses and how, in its part's order, and reads and writes
    /// values of the step as `passing` says. Asked when a model is made.
    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        states: &[(&<Self::State as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()>;

    /// Encodes a layer of weights and terms `layer`, for all sequences of a step: rows of the first one come first in `x` and `out`,
    /// which it fills, and in the values of `passed`. What its terms keep for their backward goes into `layer`'s keep, where it wants it.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        layer: TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

impl<B, Q, A, C> TokenMixer<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixer<B, Q>,
    C: TokenMixer<B, Q>,
{
    type Params = Or<A::Params, C::Params>;
    type State = Either<A::State, C::State>;
    type Weights = Or<A::Weights, C::Weights>;
    type Terms<R: Send + Sync> = Option<ArmTerms<B, Q, A, C, R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        borrow_either::<B, Q, A, C, R>(terms.as_ref())
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        layer: (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effects: &[Effect],
    ) -> Result<()> {
        check_either::<B, Q, A, C, T>(backend, layer.0, layer.1, terms.as_ref(), effects)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        states: &[(&<Self::State as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for &(state, effect) in states {
            match state {
                Or::First(state) => first.push((state, effect)),
                Or::Second(state) => second.push((state, effect)),
            }
        }
        match (params, weights) {
            (Or::First(p), Or::First(w)) if second.is_empty() => A::check(p, w, &first, passing),
            (Or::Second(p), Or::Second(w)) if first.is_empty() => C::check(p, w, &second, passing),
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for state in states {
            let (mut firsts, mut seconds) = (Vec::new(), Vec::new());
            for held in state {
                match held.reborrow().split() {
                    Or::First(own) => firsts.push(own),
                    Or::Second(own) => seconds.push(own),
                }
            }
            first.push(firsts);
            second.push(seconds);
        }
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights, arms(terms.as_ref(), (&empty.0, &empty.1))) {
            (Or::First(p), Or::First(w), (Some(t), _)) if second.iter().all(Vec::is_empty) => {
                let layer = (w, t, keep);
                A::encode::<T>(backend, batch, p, layer, shape, x, &mut first, passed, out)
            }
            (Or::Second(p), Or::Second(w), (_, Some(t))) if first.iter().all(Vec::is_empty) => {
                let layer = (w, t, keep);
                C::encode::<T>(backend, batch, p, layer, shape, x, &mut second, passed, out)
            }
            _ => Err(mixed()),
        }
    }
}

/// Two kinds of mixers that keep the same, so that one may read what the other wrote.
pub struct Same<A, C>(PhantomData<(A, C)>);

impl<B, Q, A, C> TokenMixer<B, Q> for Same<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixer<B, Q>,
    C: TokenMixer<B, Q, State = A::State>,
{
    type Params = Or<A::Params, C::Params>;
    type State = A::State;
    type Weights = Or<A::Weights, C::Weights>;
    type Terms<R: Send + Sync> = Option<ArmTerms<B, Q, A, C, R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        borrow_either::<B, Q, A, C, R>(terms.as_ref())
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        layer: (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effects: &[Effect],
    ) -> Result<()> {
        check_either::<B, Q, A, C, T>(backend, layer.0, layer.1, terms.as_ref(), effects)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        states: &[(&<Self::State as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        match (params, weights) {
            (Or::First(p), Or::First(w)) => A::check(p, w, states, passing),
            (Or::Second(p), Or::Second(w)) => C::check(p, w, states, passing),
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights, arms(terms.as_ref(), (&empty.0, &empty.1))) {
            (Or::First(p), Or::First(w), (Some(t), _)) => {
                let layer = (w, t, keep);
                A::encode::<T>(backend, batch, p, layer, shape, x, states, passed, out)
            }
            (Or::Second(p), Or::Second(w), (_, Some(t))) => {
                let layer = (w, t, keep);
                C::encode::<T>(backend, batch, p, layer, shape, x, states, passed, out)
            }
            _ => Err(mixed()),
        }
    }
}

/// The terms of a layer of one of two kinds, `A` or `C`.
type ArmTerms<B, Q, A, C, R> =
    Or<<A as TokenMixer<B, Q>>::Terms<R>, <C as TokenMixer<B, Q>>::Terms<R>>;

/// A [`TokenMixer`] that names its terms' slots, for term files, in one order for a layer and its effects ([`SlotVisit`]).
pub trait TokenMixerSlots<B: Backend, Q: QuantFormat>: TokenMixer<B, Q> {
    /// Visits each of `terms`' slots that a layer of `params` and `weights`, using its states as `effects` say, runs a product for, by
    /// name.
    fn slots<R: Send + Sync>(
        layer: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effects: &[Effect],
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B, Q, A, C> TokenMixerSlots<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixerSlots<B, Q>,
    C: TokenMixerSlots<B, Q>,
{
    /// The loaded arm's, without a segment of their own.
    fn slots<R: Send + Sync>(
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effects: &[Effect],
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        either_slots::<B, Q, A, C, R>(params, weights, terms, effects, visit)
    }
}

impl<B, Q, A, C> TokenMixerSlots<B, Q> for Same<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixerSlots<B, Q>,
    C: TokenMixerSlots<B, Q, State = A::State>,
{
    /// The loaded arm's, without a segment of their own.
    fn slots<R: Send + Sync>(
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effects: &[Effect],
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        either_slots::<B, Q, A, C, R>(params, weights, terms, effects, visit)
    }
}

/// The slots of the arm that `params` and `weights` are of: those of `terms`, made that arm's if they are of none.
fn either_slots<B, Q, A, C, R>(
    params: &Or<A::Params, C::Params>,
    weights: &Or<A::Weights, C::Weights>,
    terms: &mut Option<ArmTerms<B, Q, A, C, R>>,
    effects: &[Effect],
    visit: &mut impl SlotVisit<R>,
) -> Result<()>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixerSlots<B, Q>,
    C: TokenMixerSlots<B, Q>,
    R: Send + Sync,
{
    let terms = terms.get_or_insert_with(|| match weights {
        Or::First(_) => Or::First(A::Terms::default()),
        Or::Second(_) => Or::Second(C::Terms::default()),
    });
    match (params, weights, terms) {
        (Or::First(p), Or::First(w), Or::First(t)) => A::slots((p, w), t, effects, visit),
        (Or::Second(p), Or::Second(w), Or::Second(t)) => C::slots((p, w), t, effects, visit),
        _ => Err(mixed()),
    }
}

/// Terms of two kinds of layers, borrowed.
fn borrow_either<B, Q, A, C, R>(
    terms: Option<&ArmTerms<B, Q, A, C, R>>,
) -> Option<ArmTerms<B, Q, A, C, &R>>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixer<B, Q>,
    C: TokenMixer<B, Q>,
    R: Send + Sync,
{
    terms.map(|terms| match terms {
        Or::First(terms) => Or::First(A::borrow(terms)),
        Or::Second(terms) => Or::Second(C::borrow(terms)),
    })
}

/// Fails unless `terms`, if any, are of the kind of layer that `params` and `weights` are, and fit it.
fn check_either<B, Q, A, C, T>(
    backend: &B,
    params: &Or<A::Params, C::Params>,
    weights: &Or<A::Weights, C::Weights>,
    terms: Option<&ArmTerms<B, Q, A, C, T::Record>>,
    effects: &[Effect],
) -> Result<()>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenMixer<B, Q>,
    C: TokenMixer<B, Q>,
    T: Term<B>,
{
    match (params, weights, terms) {
        (_, _, None) => Ok(()),
        (Or::First(p), Or::First(w), Some(Or::First(t))) => {
            A::check_terms::<T>(backend, (p, w), t, effects)
        }
        (Or::Second(p), Or::Second(w), Some(Or::Second(t))) => {
            C::check_terms::<T>(backend, (p, w), t, effects)
        }
        _ => Err(mixed()),
    }
}

/// Each arm's terms: those given, the other arm's none; or, if none are given, `empty`.
const fn arms<'t, F, S>(
    terms: Option<&'t Or<F, S>>,
    empty: (&'t F, &'t S),
) -> (Option<&'t F>, Option<&'t S>) {
    match terms {
        None => (Some(empty.0), Some(empty.1)),
        Some(Or::First(terms)) => (Some(terms), None),
        Some(Or::Second(terms)) => (None, Some(terms)),
    }
}

fn mixed() -> Error {
    Error::request(TokenMixerError::Kind)
}
