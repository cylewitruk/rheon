use std::marker::PhantomData;

use rheon_core::{Backend, Result};

use crate::{Access, Held, Place, State, StepBuffer};

/// Two states of one sequence, kept together.
pub struct Both<A, C>(PhantomData<(A, C)>);

impl<B: Backend, A: State<B>, C: State<B>> State<B> for Both<A, C> {
    type Params = (A::Params, C::Params);
    type Kept = (A::Kept, C::Kept);
    type Step = (A::Step, C::Step);

    fn empty(backend: &B, (a, c): &Self::Params) -> Result<Self::Kept> {
        Ok((A::empty(backend, a)?, C::empty(backend, c)?))
    }

    fn stage(
        backend: &B,
        (a, c): &Self::Params,
        (kept_a, kept_c): &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        Ok((
            A::stage(backend, a, kept_a, at)?,
            C::stage(backend, c, kept_c, at)?,
        ))
    }

    fn stage_checked(
        backend: &B,
        (a, c): &Self::Params,
        (kept_a, kept_c): &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        Ok((
            A::stage_checked(backend, a, kept_a, at)?,
            C::stage_checked(backend, c, kept_c, at)?,
        ))
    }

    fn buffers((a, c): &Self::Step) -> Vec<StepBuffer> {
        let mut all = A::buffers(a);
        all.extend(C::buffers(c));
        all
    }

    fn accepts((a, c): &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        A::accepts(a, &step.0, at, accepted) && C::accepts(c, &step.1, at, accepted)
    }

    fn recorded((a, c): &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        A::recorded(a, &step.0, at, accepted) && C::recorded(c, &step.1, at, accepted)
    }

    fn can_keep((a, c): &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        A::can_keep(a, &step.0, at, accepted) && C::can_keep(c, &step.1, at, accepted)
    }

    fn kept(
        backend: &B,
        (a, c): &Self::Params,
        (kept_a, kept_c): Self::Kept,
        (step_a, step_c): Self::Step,
        at: Place,
        accepted: usize,
    ) -> Self::Kept {
        (
            A::kept(backend, a, kept_a, step_a, at, accepted),
            C::kept(backend, c, kept_c, step_c, at, accepted),
        )
    }
}

impl<'a, B: Backend, A: State<B>, C: State<B>> Held<'a, B, Both<A, C>> {
    /// The two states, each as a stage has it.
    pub fn split(self) -> (Held<'a, B, A>, Held<'a, B, C>) {
        let (params, kept, at) = (self.params, self.kept, self.at);
        let (a, c) = match self.step {
            Access::None => (Access::None, Access::None),
            Access::Read((a, c)) => (Access::Read(a), Access::Read(c)),
            Access::Write((a, c)) => (Access::Write(a), Access::Write(c)),
        };
        (
            Held {
                params: &params.0,
                kept: &kept.0,
                step: a,
                at,
            },
            Held {
                params: &params.1,
                kept: &kept.1,
                step: c,
                at,
            },
        )
    }
}
