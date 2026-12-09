//! What reads the past.
//!
//! A [`Mixer`] says what a layer calculates of its rows and of a [`State`]. [`Attention`] is the ready-made one, which is made of
//! choices. Two kinds in one model are [`Either`], or [`Same`] if they share a state.

#![forbid(unsafe_code)]

mod attention;
mod back;
mod delta;
mod indexed;
mod keys;
mod reading;

pub use attention::{
    Attention, AttentionParams, AttentionTerms, AttentionWeights, HeadNorms, NoNorms, NoRotation,
    PartialRotary, RmsHeads, RmsHeadsWeights, Rotary, Rotation, Which,
};
pub use back::{
    HeadNormsBack, KeysBack, KeysLayer, LayerBack, MadeGrads, MixerBack, NormAgain, NormBack,
    Remade, RotationBack, StatesBack, Turn, WrittenGrads,
};
pub use delta::{GatedDelta, GatedDeltaLayer};
pub use indexed::{Indexed, IndexedParams, IndexedTerms, IndexedWeights};
pub use keys::{
    GatedGrouped, GatedGroupedTerms, GatedGroupedWeights, Grouped, GroupedTerms, GroupedWeights,
    Keys, KeysCx, KeysSlots,
};
pub use reading::{Reading, ReadingSlots};
pub use rheon_states::{Either, Or};

use std::{cell::RefCell, fmt, marker::PhantomData};

use rheon_core::{
    Backend, Error, QuantFormat, Result,
    ir::{Effect, StepShape},
};
use rheon_layers_base::{Keep, SlotVisit, Term};
use rheon_states::{Held, State};

/// A layer as [`Mixer::encode`] takes it: its weights, its terms, and where its terms keep what their backward reads, if anywhere.
pub type MixerLayer<'a, 'r, 'k, B, Q, M, T> = (
    &'a <M as Mixer<B, Q>>::Weights,
    &'a <M as Mixer<B, Q>>::Terms<&'r <T as Term<B>>::Record>,
    Option<&'k RefCell<Keep<B>>>,
);

/// What reads the past, with weights in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Mixer<{B}, {Q}>`"
)]
pub trait Mixer<B: Backend, Q: QuantFormat>: 'static {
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

    /// Fails unless each of `terms` fits a product that a layer of `params` and `weights` runs, using its state as `effect` says.
    fn check_terms<T: Term<B>>(
        backend: &B,
        layer: (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effect: Effect,
    ) -> Result<()>;

    /// Whether a layer fits a state with settings `state`, which it uses as `effect` says. Asked when a model is made.
    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()>;

    /// Encodes a layer of weights and terms `layer`, for all sequences of a step: rows of the first one come first in `x` and `out`.
    /// What its terms keep for their backward goes into `layer`'s keep, where it wants it.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        layer: MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()>;
}

impl<B, Q, A, C> Mixer<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: Mixer<B, Q>,
    C: Mixer<B, Q>,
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
        effect: Effect,
    ) -> Result<()> {
        check_either::<B, Q, A, C, T>(backend, layer.0, layer.1, terms.as_ref(), effect)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()> {
        match (params, weights, state) {
            (Or::First(p), Or::First(w), Or::First(s)) => A::check(p, w, s, effect),
            (Or::Second(p), Or::Second(w), Or::Second(s)) => C::check(p, w, s, effect),
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for held in states {
            match held.reborrow().split() {
                Or::First(own) => first.push(own),
                Or::Second(own) => second.push(own),
            }
        }
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights, arms(terms.as_ref(), (&empty.0, &empty.1))) {
            (Or::First(p), Or::First(w), (Some(t), _)) if second.is_empty() => {
                A::encode::<T>(backend, batch, p, (w, t, keep), shape, x, &mut first, out)
            }
            (Or::Second(p), Or::Second(w), (_, Some(t))) if first.is_empty() => {
                C::encode::<T>(backend, batch, p, (w, t, keep), shape, x, &mut second, out)
            }
            _ => Err(mixed()),
        }
    }
}

/// Two kinds of mixers that keep the same, so that one may read what the other wrote.
pub struct Same<A, C>(PhantomData<(A, C)>);

impl<B, Q, A, C> Mixer<B, Q> for Same<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: Mixer<B, Q>,
    C: Mixer<B, Q, State = A::State>,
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
        effect: Effect,
    ) -> Result<()> {
        check_either::<B, Q, A, C, T>(backend, layer.0, layer.1, terms.as_ref(), effect)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()> {
        match (params, weights) {
            (Or::First(p), Or::First(w)) => A::check(p, w, state, effect),
            (Or::Second(p), Or::Second(w)) => C::check(p, w, state, effect),
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights, arms(terms.as_ref(), (&empty.0, &empty.1))) {
            (Or::First(p), Or::First(w), (Some(t), _)) => {
                A::encode::<T>(backend, batch, p, (w, t, keep), shape, x, states, out)
            }
            (Or::Second(p), Or::Second(w), (_, Some(t))) => {
                C::encode::<T>(backend, batch, p, (w, t, keep), shape, x, states, out)
            }
            _ => Err(mixed()),
        }
    }
}

/// The terms of a layer of one of two kinds, `A` or `C`.
type ArmTerms<B, Q, A, C, R> = Or<<A as Mixer<B, Q>>::Terms<R>, <C as Mixer<B, Q>>::Terms<R>>;

/// A [`Mixer`] that names its terms' slots, for term files.
pub trait MixerSlots<B: Backend, Q: QuantFormat>: Mixer<B, Q> {
    /// Visits each of `terms`' slots that a layer of `params` and `weights`, using its state as `effect` says, runs a product for, by
    /// name.
    fn slots<R: Send + Sync>(
        layer: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B, Q, A, C> MixerSlots<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: MixerSlots<B, Q>,
    C: MixerSlots<B, Q>,
{
    /// The loaded arm's, without a segment of their own.
    fn slots<R: Send + Sync>(
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        either_slots::<B, Q, A, C, R>(params, weights, terms, effect, visit)
    }
}

impl<B, Q, A, C> MixerSlots<B, Q> for Same<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: MixerSlots<B, Q>,
    C: MixerSlots<B, Q, State = A::State>,
{
    /// The loaded arm's, without a segment of their own.
    fn slots<R: Send + Sync>(
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        either_slots::<B, Q, A, C, R>(params, weights, terms, effect, visit)
    }
}

/// The slots of the arm that `params` and `weights` are of: those of `terms`, made that arm's if they are of none.
fn either_slots<B, Q, A, C, R>(
    params: &Or<A::Params, C::Params>,
    weights: &Or<A::Weights, C::Weights>,
    terms: &mut Option<ArmTerms<B, Q, A, C, R>>,
    effect: Effect,
    visit: &mut impl SlotVisit<R>,
) -> Result<()>
where
    B: Backend,
    Q: QuantFormat,
    A: MixerSlots<B, Q>,
    C: MixerSlots<B, Q>,
    R: Send + Sync,
{
    let terms = terms.get_or_insert_with(|| match weights {
        Or::First(_) => Or::First(A::Terms::default()),
        Or::Second(_) => Or::Second(C::Terms::default()),
    });
    match (params, weights, terms) {
        (Or::First(p), Or::First(w), Or::First(t)) => A::slots((p, w), t, effect, visit),
        (Or::Second(p), Or::Second(w), Or::Second(t)) => C::slots((p, w), t, effect, visit),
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
    A: Mixer<B, Q>,
    C: Mixer<B, Q>,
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
    effect: Effect,
) -> Result<()>
where
    B: Backend,
    Q: QuantFormat,
    A: Mixer<B, Q>,
    C: Mixer<B, Q>,
    T: Term<B>,
{
    match (params, weights, terms) {
        (_, _, None) => Ok(()),
        (Or::First(p), Or::First(w), Some(Or::First(t))) => {
            A::check_terms::<T>(backend, (p, w), t, effect)
        }
        (Or::Second(p), Or::Second(w), Some(Or::Second(t))) => {
            C::check_terms::<T>(backend, (p, w), t, effect)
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
    Error::InvalidConfig("a layer's settings, weights and state are of two kinds".into())
}
