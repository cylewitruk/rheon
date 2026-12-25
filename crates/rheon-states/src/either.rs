use std::marker::PhantomData;

use rheon_core::{Backend, Result};

use crate::{Access, Held, Place, State, StateBack, StepBuffer};

/// One of two kinds. Which one a state is, is data.
pub struct Either<A, C>(PhantomData<(A, C)>);

/// What is of one kind or the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Or<A, C> {
    /// Of the first kind.
    First(A),
    /// Of the second.
    Second(C),
}

impl<A, C> Or<A, C> {
    /// It, borrowed.
    pub const fn as_ref(&self) -> Or<&A, &C> {
        match self {
            Self::First(own) => Or::First(own),
            Self::Second(own) => Or::Second(own),
        }
    }

    /// It, borrowed to change.
    pub const fn as_mut(&mut self) -> Or<&mut A, &mut C> {
        match self {
            Self::First(own) => Or::First(own),
            Self::Second(own) => Or::Second(own),
        }
    }

    /// What it is, if of the first kind.
    pub fn first(self) -> Option<A> {
        match self {
            Self::First(own) => Some(own),
            Self::Second(_) => None,
        }
    }

    /// What it is, if of the second kind.
    pub fn second(self) -> Option<C> {
        match self {
            Self::First(_) => None,
            Self::Second(own) => Some(own),
        }
    }
}

/// A state's params, what is kept and its step are always of the same kind, as [`State::empty`] and [`State::stage`] make them so.
const MIXED: &str = "a state is of one kind";

/// Its kind's.
impl<B: Backend, A: StateBack<B>, C: StateBack<B>> StateBack<B> for Either<A, C> {
    type Written = Or<A::Written, C::Written>;
}

impl<B: Backend, A: State<B>, C: State<B>> State<B> for Either<A, C> {
    type Params = Or<A::Params, C::Params>;
    type Kept = Or<A::Kept, C::Kept>;
    type Step = Or<A::Step, C::Step>;

    fn empty(backend: &B, params: &Self::Params) -> Result<Self::Kept> {
        match params {
            Or::First(p) => A::empty(backend, p).map(Or::First),
            Or::Second(p) => C::empty(backend, p).map(Or::Second),
        }
    }

    fn stage(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        match (params, kept) {
            (Or::First(p), Or::First(kept)) => A::stage(backend, p, kept, at).map(Or::First),
            (Or::Second(p), Or::Second(kept)) => C::stage(backend, p, kept, at).map(Or::Second),
            _ => unreachable!("{MIXED}"),
        }
    }

    fn stage_checked(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        match (params, kept) {
            (Or::First(p), Or::First(kept)) => {
                A::stage_checked(backend, p, kept, at).map(Or::First)
            }
            (Or::Second(p), Or::Second(kept)) => {
                C::stage_checked(backend, p, kept, at).map(Or::Second)
            }
            _ => unreachable!("{MIXED}"),
        }
    }

    fn buffers(step: &Self::Step) -> Vec<StepBuffer> {
        match step {
            Or::First(step) => A::buffers(step),
            Or::Second(step) => C::buffers(step),
        }
    }

    fn accepts(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Or::First(p), Or::First(step)) => A::accepts(p, step, at, accepted),
            (Or::Second(p), Or::Second(step)) => C::accepts(p, step, at, accepted),
            _ => unreachable!("{MIXED}"),
        }
    }

    fn recorded(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Or::First(p), Or::First(step)) => A::recorded(p, step, at, accepted),
            (Or::Second(p), Or::Second(step)) => C::recorded(p, step, at, accepted),
            _ => unreachable!("{MIXED}"),
        }
    }

    fn can_keep(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Or::First(p), Or::First(step)) => A::can_keep(p, step, at, accepted),
            (Or::Second(p), Or::Second(step)) => C::can_keep(p, step, at, accepted),
            _ => unreachable!("{MIXED}"),
        }
    }

    fn kept(
        backend: &B,
        params: &Self::Params,
        kept: Self::Kept,
        step: Self::Step,
        at: Place,
        accepted: usize,
    ) -> Self::Kept {
        match (params, kept, step) {
            (Or::First(p), Or::First(kept), Or::First(step)) => {
                Or::First(A::kept(backend, p, kept, step, at, accepted))
            }
            (Or::Second(p), Or::Second(kept), Or::Second(step)) => {
                Or::Second(C::kept(backend, p, kept, step, at, accepted))
            }
            _ => unreachable!("{MIXED}"),
        }
    }
}

impl<'a, B: Backend, A: State<B>, C: State<B>> Held<'a, B, Either<A, C>> {
    /// The state as the kind that it is.
    pub fn split(self) -> Or<Held<'a, B, A>, Held<'a, B, C>> {
        let at = self.at;
        match (self.params, self.kept) {
            (Or::First(params), Or::First(kept)) => Or::First(Held {
                params,
                kept,
                step: match self.step {
                    Access::None => Access::None,
                    Access::Read(Or::First(step)) => Access::Read(step),
                    Access::Write(Or::First(step)) => Access::Write(step),
                    _ => unreachable!("{MIXED}"),
                },
                at,
            }),
            (Or::Second(params), Or::Second(kept)) => Or::Second(Held {
                params,
                kept,
                step: match self.step {
                    Access::None => Access::None,
                    Access::Read(Or::Second(step)) => Access::Read(step),
                    Access::Write(Or::Second(step)) => Access::Write(step),
                    _ => unreachable!("{MIXED}"),
                },
                at,
            }),
            _ => unreachable!("{MIXED}"),
        }
    }
}
