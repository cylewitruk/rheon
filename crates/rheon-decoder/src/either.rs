//! Feeds and token parts of two kinds in one model: which one a part is, is data.

use rheon_core::{Backend, Error, QuantFormat, RecordArithmetic, Result, ir::Effect};
use rheon_layers::{
    base::{Contribution, Keep, LinearGrad, SlotVisit, Term, TermBack},
    residual::Streams,
};
use rheon_states::{Either, Held, Or, State};

use crate::{Feed, FeedBack, FeedSlots, TokenPart, TokenSlots, feed::FeedTerms};

/// A part that isn't of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EitherError {
    /// The settings, weights, terms and state disagree on the kind.
    #[error("a part's settings, weights, terms and state are of two kinds")]
    Kind,
}

fn mixed() -> Error {
    Error::request(EitherError::Kind)
}

/// The kind that a part is, whose terms are none's where none are given.
impl<B, Q, A, C> Feed<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: Feed<B, Q>,
    C: Feed<B, Q>,
{
    type Params = Or<A::Params, C::Params>;
    type Weights = Or<A::Weights, C::Weights>;
    type Terms<R: Send + Sync> = Option<Or<A::Terms<R>, C::Terms<R>>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        terms.as_ref().map(|terms| match terms {
            Or::First(terms) => Or::First(A::borrow(terms)),
            Or::Second(terms) => Or::Second(C::borrow(terms)),
        })
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        match (params, weights, terms) {
            (Or::First(_), Or::First(_), None) | (Or::Second(_), Or::Second(_), None) => Ok(()),
            (Or::First(p), Or::First(w), Some(Or::First(t))) => {
                A::check_terms::<T>(backend, p, w, t)
            }
            (Or::Second(p), Or::Second(w), Some(Or::Second(t))) => {
                C::check_terms::<T>(backend, p, w, t)
            }
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        let terms = terms.as_ref().map(Or::as_ref);
        match (params, weights) {
            (Or::First(p), Or::First(w)) => {
                let empty = A::Terms::default();
                let t = own(terms, Or::first, &empty)?;
                A::encode::<T>(backend, batch, p, w, t, arithmetic, x, out)
            }
            (Or::Second(p), Or::Second(w)) => {
                let empty = C::Terms::default();
                let t = own(terms, Or::second, &empty)?;
                C::encode::<T>(backend, batch, p, w, t, arithmetic, x, out)
            }
            _ => Err(mixed()),
        }
    }
}

/// What `given` holds of the kind that `kind` takes, or `none` where nothing is given. Fails if it holds the other kind's.
fn own<F, S, T>(given: Option<Or<F, S>>, kind: fn(Or<F, S>) -> Option<T>, none: T) -> Result<T> {
    given.map_or(Some(none), kind).ok_or_else(mixed)
}

/// Its kind's.
impl<B, Q, A, C> FeedBack<B, Q> for Either<A, C>
where
    B: LinearGrad,
    Q: QuantFormat,
    A: FeedBack<B, Q>,
    C: FeedBack<B, Q>,
{
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        (terms, grads, kept): FeedTerms<'_, '_, '_, B, Q, Self, T>,
        arithmetic: &RecordArithmetic,
        operands: [&B::Buffer; 2],
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let (terms, grads) = (
            terms.as_ref().map(Or::as_ref),
            grads.as_mut().map(Or::as_mut),
        );
        match (params, weights) {
            (Or::First(p), Or::First(w)) => {
                let (empty, mut none) = Default::default();
                let t = own(terms, Or::first, &empty)?;
                let g = own(grads, Or::first, &mut none)?;
                A::encode_back::<T>(backend, batch, p, w, (t, g, kept), arithmetic, operands, dx)
            }
            (Or::Second(p), Or::Second(w)) => {
                let (empty, mut none) = Default::default();
                let t = own(terms, Or::second, &empty)?;
                let g = own(grads, Or::second, &mut none)?;
                C::encode_back::<T>(backend, batch, p, w, (t, g, kept), arithmetic, operands, dx)
            }
            _ => Err(mixed()),
        }
    }
}

impl<B, Q, A, C> FeedSlots<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: FeedSlots<B, Q>,
    C: FeedSlots<B, Q>,
{
    /// The kind's that is loaded, without a segment of their own.
    fn slots<R: Send + Sync>(
        layer: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let terms = terms.get_or_insert_with(|| none_of(layer.1));
        match (layer, terms) {
            ((Or::First(p), Or::First(w)), Or::First(t)) => A::slots((p, w), t, visit),
            ((Or::Second(p), Or::Second(w)), Or::Second(t)) => C::slots((p, w), t, visit),
            _ => Err(mixed()),
        }
    }
}

/// No terms, of the kind that `weights` are.
fn none_of<A, C, S: Default, U: Default>(weights: &Or<A, C>) -> Or<S, U> {
    match weights {
        Or::First(_) => Or::First(S::default()),
        Or::Second(_) => Or::Second(U::default()),
    }
}

/// The kind that a part is, whose state is of that kind, beside the mixers'.
impl<B, Q, A, C> TokenPart<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenPart<B, Q>,
    C: TokenPart<B, Q>,
{
    type Params = Or<A::Params, C::Params>;
    type State = Either<A::State, C::State>;
    type Beside<S: State<B>> = Either<S, Self::State>;
    type Weights = Or<A::Weights, C::Weights>;
    type Terms<R: Send + Sync> = Option<Or<A::Terms<R>, C::Terms<R>>>;
    type Pending = Or<A::Pending, C::Pending>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        terms.as_ref().map(|terms| match terms {
            Or::First(terms) => Or::First(A::borrow(terms)),
            Or::Second(terms) => Or::Second(C::borrow(terms)),
        })
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        match (params, weights, terms) {
            (Or::First(_), Or::First(_), None) | (Or::Second(_), Or::Second(_), None) => Ok(()),
            (Or::First(p), Or::First(w), Some(Or::First(t))) => {
                A::check_terms::<T>(backend, p, w, t)
            }
            (Or::Second(p), Or::Second(w), Some(Or::Second(t))) => {
                C::check_terms::<T>(backend, p, w, t)
            }
            _ => Err(mixed()),
        }
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        streams: &impl Streams,
        state: &<Self::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()> {
        match (params, weights, state) {
            (Or::First(p), Or::First(w), Or::First(s)) => A::check(p, w, streams, s, effect),
            (Or::Second(p), Or::Second(w), Or::Second(s)) => C::check(p, w, streams, s, effect),
            _ => Err(mixed()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        tokens: (&B::Buffer, Option<&B::Buffer>),
        streams: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let terms = terms.as_ref().map(Or::as_ref);
        match (params, weights) {
            (Or::First(p), Or::First(w)) => {
                let empty = A::Terms::default();
                let part = (w, own(terms, Or::first, &empty)?);
                let mut states = all(states, Or::first)?;
                A::encode::<T>(backend, batch, p, part, tokens, streams, &mut states, out)
            }
            (Or::Second(p), Or::Second(w)) => {
                let empty = C::Terms::default();
                let part = (w, own(terms, Or::second, &empty)?);
                let mut states = all(states, Or::second)?;
                C::encode::<T>(backend, batch, p, part, tokens, streams, &mut states, out)
            }
            _ => Err(mixed()),
        }
    }

    fn ids(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
    ) -> Result<B::Buffer> {
        match (params, weights) {
            (Or::First(p), Or::First(w)) => {
                A::ids(backend, batch, p, w, tokens, &mut all(states, Or::first)?)
            }
            (Or::Second(p), Or::Second(w)) => {
                C::ids(backend, batch, p, w, tokens, &mut all(states, Or::second)?)
            }
            _ => Err(mixed()),
        }
    }

    fn start(params: &Self::Params, weights: &Self::Weights, ids: &[u8]) -> Result<Self::Pending> {
        match (params, weights) {
            (Or::First(p), Or::First(w)) => A::start(p, w, ids).map(Or::First),
            (Or::Second(p), Or::Second(w)) => C::start(p, w, ids).map(Or::Second),
            _ => Err(mixed()),
        }
    }

    fn finish<U: Backend>(
        backend: &U,
        params: &Self::Params,
        pending: Self::Pending,
    ) -> Result<U::Buffer> {
        match (params, pending) {
            (Or::First(p), Or::First(pending)) => A::finish(backend, p, pending),
            (Or::Second(p), Or::Second(pending)) => C::finish(backend, p, pending),
            _ => Err(mixed()),
        }
    }
}

/// A state of a sequence, as either kind.
type HeldAs<'h, B, A, C> = Or<Held<'h, B, A>, Held<'h, B, C>>;

/// Each sequence's state, all of the kind that `kind` takes. Fails if one isn't.
fn all<'s, B: Backend, A: State<B>, C: State<B>, S>(
    states: &'s mut [Held<'_, B, Either<A, C>>],
    kind: fn(HeldAs<'s, B, A, C>) -> Option<S>,
) -> Result<Vec<S>> {
    let split = states.iter_mut().map(|held| kind(held.reborrow().split()));
    split.collect::<Option<_>>().ok_or_else(mixed)
}

impl<B, Q, A, C> TokenSlots<B, Q> for Either<A, C>
where
    B: Backend,
    Q: QuantFormat,
    A: TokenSlots<B, Q>,
    C: TokenSlots<B, Q>,
{
    /// The kind's that is loaded, without a segment of their own.
    fn slots<R: Send + Sync>(
        part: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let terms = terms.get_or_insert_with(|| none_of(part.1));
        match (part, terms) {
            ((Or::First(p), Or::First(w)), Or::First(t)) => A::slots((p, w), t, visit),
            ((Or::Second(p), Or::Second(w)), Or::Second(t)) => C::slots((p, w), t, visit),
            _ => Err(mixed()),
        }
    }
}
