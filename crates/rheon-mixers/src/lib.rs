//! What reads the past.
//!
//! A [`Mixer`] says what a layer calculates of its rows and of a [`State`]. [`Attention`] is the ready-made one, which is made of
//! choices. Two kinds in one model are [`Either`], or [`Same`] if they share a state.

#![forbid(unsafe_code)]

mod attention;
mod delta;
mod indexed;
mod keys;
mod reading;

pub use attention::{
    Attention, AttentionParams, AttentionWeights, HeadNorms, NoNorms, NoRotation, PartialRotary,
    RmsHeads, RmsHeadsWeights, Rotary, Rotation, Which,
};
pub use delta::{GatedDelta, GatedDeltaLayer};
pub use indexed::{Indexed, IndexedParams, IndexedWeights};
pub use keys::{GatedGrouped, GatedGroupedWeights, Grouped, GroupedWeights, Keys, KeysCx};
pub use reading::Reading;
pub use rheon_states::{Either, Or};

use std::{fmt, marker::PhantomData};

use rheon_core::{
    Backend, Error, QuantFormat, Result,
    ir::{Effect, StepShape},
};
use rheon_states::{Held, State};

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

    /// Whether a layer fits a state with settings `state`, which it uses as `effect` says. Asked when a model is made.
    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()>;

    /// Encodes a layer, for all sequences of a step: rows of the first one come first in `x` and `out`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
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

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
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
        match (params, weights) {
            (Or::First(p), Or::First(w)) if second.is_empty() => {
                A::encode(backend, batch, p, w, shape, x, &mut first, out)
            }
            (Or::Second(p), Or::Second(w)) if first.is_empty() => {
                C::encode(backend, batch, p, w, shape, x, &mut second, out)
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

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        shape: StepShape,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        match (params, weights) {
            (Or::First(p), Or::First(w)) => A::encode(backend, batch, p, w, shape, x, states, out),
            (Or::Second(p), Or::Second(w)) => {
                C::encode(backend, batch, p, w, shape, x, states, out)
            }
            _ => Err(mixed()),
        }
    }
}

fn mixed() -> Error {
    Error::InvalidConfig("a layer's settings, weights and state are of two kinds".into())
}
