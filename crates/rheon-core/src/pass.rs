//! Plan passes over the step IR in [`crate::ir`].
//!
//! Parallelism and offloading are passes: they rewrite a plan, so model crates know nothing about them.
//! Passes compose statically as tuples; `(A, B)` runs `A` then `B`, and `()` is the identity. Each pass
//! names the lowerer for the blocks it inserts, so composing passes composes their lowerers too.

#![forbid(unsafe_code)]

use crate::{
    Architecture, Backend, Cut, ExpertCatalog, Experts, ParamUse, Result, ir::StepPlan,
    lower::Lower,
};

/// A rewrite of a step plan.
pub trait Pass<B: Backend> {
    /// Lowers the blocks this pass inserts (a [`Lower`](crate::lower::Lower) for the engine's
    /// sequence state), for experts `X`; `()` for a pass that inserts none it must lower itself.
    type Lower<'a, X: Experts>
    where
        Self: 'a;

    /// Rewrites `plan` in place.
    fn run(&self, plan: &mut StepPlan<B>) -> Result<()>;

    /// The lowerer for the blocks this pass inserts. Engines call [`lowerer`], which takes the experts from
    /// the architecture.
    fn lowerer<'a, X: Experts>(
        &'a self,
        experts: Option<&'a ExpertCatalog<X>>,
    ) -> Self::Lower<'a, X>;
}

/// A pass's lowerer that takes experts `X`. One that takes any implements it for every `X`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't lower experts `{X}`",
    label = "this doesn't implement `Takes<{X}>`"
)]
pub trait Takes<X: Experts> {}

impl<X: Experts> Takes<X> for () {}

impl<X: Experts, L: Takes<X> + ?Sized> Takes<X> for &L {}

/// Registers `passes` with architecture `A`: the lowerer for the blocks they insert, for `A`'s sequence state and
/// experts, so a pass can't lower a model's blocks with another kind of expert, or another format. A pass whose lowerer doesn't
/// fit fails to compile here.
///
/// Here the pass always lowers one kind of expert, but the architecture's are another:
///
/// ```compile_fail,E0277
/// use rheon_core::{Activations, Architecture, Backend, DType, Dense, Expert, ExpertCatalog, Experts, Result, SequenceState, Set};
/// use rheon_core::{ir::*, lower::{Lower, LowerCx}};
/// use rheon_core::pass::{self, Pass, Takes};
/// use std::marker::PhantomData;
///
/// struct Mine;
/// struct Lowerer<X>(PhantomData<X>);
/// impl Expert for Mine {
///     type Params = usize;
///     fn shapes(n: &usize) -> Vec<[usize; 2]> { vec![[*n, *n]] }
///     fn activations(n: &usize) -> Activations { Activations { dtype: DType::F32, width: *n } }
/// }
/// impl<X: Experts> Takes<X> for Lowerer<X> {}
/// impl<B: Backend, S: SequenceState, X: Experts> Lower<B, S> for Lowerer<X> {
///     fn owns(&self, _: &Block) -> bool { false }
///     fn lower(&self, _: &Stage, _: &mut LowerCx<'_, B, S>) -> Result<()> { Ok(()) }
/// }
/// struct OnlyMine;
/// type MyExperts = Set<Mine, Dense, ()>;
/// impl<B: Backend> Pass<B> for OnlyMine {
///     type Lower<'a, X: Experts> = Lowerer<MyExperts>;
///     fn run(&self, _: &mut StepPlan<B>) -> Result<()> { Ok(()) }
///     fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> Lowerer<MyExperts> { Lowerer(PhantomData) }
/// }
/// struct Other;
/// impl Expert for Other {
///     type Params = usize;
///     fn shapes(n: &usize) -> Vec<[usize; 2]> { vec![[*n, *n]] }
///     fn activations(n: &usize) -> Activations { Activations { dtype: DType::F32, width: *n } }
/// }
/// fn register<B: Backend, A: Architecture<B, Experts = Set<Other, Dense, ()>>>(model: &A) {
///     pass::lowerer::<B, A, _>(&OnlyMine, model);
/// }
/// ```
///
/// The same pass registers with an architecture that has the kind:
///
/// ```
/// # use rheon_core::{Activations, Architecture, Backend, DType, Dense, Expert, ExpertCatalog, Experts, Result, SequenceState, Set};
/// # use rheon_core::{ir::*, lower::{Lower, LowerCx}};
/// # use rheon_core::pass::{self, Pass, Takes};
/// # use std::marker::PhantomData;
///
/// # struct Mine;
/// # struct Lowerer<X>(PhantomData<X>);
/// # impl Expert for Mine {
/// #     type Params = usize;
/// #     fn shapes(n: &usize) -> Vec<[usize; 2]> { vec![[*n, *n]] }
/// #     fn activations(n: &usize) -> Activations { Activations { dtype: DType::F32, width: *n } }
/// # }
/// # impl<X: Experts> Takes<X> for Lowerer<X> {}
/// # impl<B: Backend, S: SequenceState, X: Experts> Lower<B, S> for Lowerer<X> {
/// #     fn owns(&self, _: &Block) -> bool { false }
/// #     fn lower(&self, _: &Stage, _: &mut LowerCx<'_, B, S>) -> Result<()> { Ok(()) }
/// # }
/// # struct OnlyMine;
/// # type MyExperts = Set<Mine, Dense, ()>;
/// # impl<B: Backend> Pass<B> for OnlyMine {
/// #     type Lower<'a, X: Experts> = Lowerer<MyExperts>;
/// #     fn run(&self, _: &mut StepPlan<B>) -> Result<()> { Ok(()) }
/// #     fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> Lowerer<MyExperts> { Lowerer(PhantomData) }
/// # }
/// fn register<B: Backend, A: Architecture<B, Experts = MyExperts>>(model: &A) {
///     pass::lowerer::<B, A, _>(&OnlyMine, model);
/// }
/// ```
pub fn lowerer<'a, B: Backend, A: Architecture<B>, P: Pass<B>>(
    passes: &'a P,
    model: &'a A,
) -> P::Lower<'a, A::Experts>
where
    P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    passes.lowerer::<A::Experts>(model.experts())
}

/// One try at the training update after `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainAttempt {
    /// Identity of this try within the coordinator's run.
    pub id: u64,
    /// Number of updates already published by the trainer.
    pub base: u32,
}

/// A pass's parameter owner in a checkpoint operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterOwner {
    /// The owner's manifest key.
    pub name: String,
    /// The live endpoint's identity.
    pub instance: u64,
    /// The published version of its parameters.
    pub version: u64,
}

/// A pass whose inserted blocks have backwards: it lowers the [`Block::Back`](crate::ir::Block::Back) stages of the fragments it
/// declares. An update that runs backward needs it of every pass; inference needs only [`Pass`].
///
/// ```compile_fail
/// use rheon_core::{Backend, pass::{Pass, TrainsPass}};
///
/// fn backward<B: Backend, P: TrainsPass<B>>() {}
/// fn any_pass<B: Backend, P: Pass<B>>() {
///     backward::<B, P>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "pass `{Self}` has no backward on backend `{B}`",
    label = "an update that runs backward needs `TrainsPass` for this pass"
)]
pub trait TrainsPass<B: Backend>: Pass<B> {
    /// Lowers the backwards of the blocks this pass inserts, for experts `X`; `()` for a pass that inserts none.
    type LowerBack<'a, X: Experts>
    where
        Self: 'a;

    /// Declares parameters owned by this pass before the model plans its head backward.
    fn training_uses(&self, _: &mut Vec<ParamUse>) {}

    /// Lists checkpoint owners of parameters held by this pass, with their published versions.
    fn parameter_owners(&self, _: &mut Vec<ParameterOwner>) {}

    /// Selects owner versions after their staged checkpoint state has been installed.
    fn resume_owners(&self, _: &[(String, u64)], _: u32) {}

    /// Begins isolated work for this try.
    fn begin_attempt(&self, _: TrainAttempt) -> Result<()> {
        Ok(())
    }

    /// Prepares replacements, with the current version still selected.
    fn prepare_attempt(&self, _: TrainAttempt) -> Result<()> {
        Ok(())
    }

    /// Selects the prepared version after the routing rank has published.
    fn publish_attempt(&self, _: TrainAttempt) {}

    /// Clears the try's work, if it started. The selected version is unchanged.
    fn discard_attempt(&self, _: TrainAttempt) {}

    /// Adds cuts at which the host needs already-completed operands of this pass's backward.
    fn backward_cuts(&self, _: &StepPlan<B>, _: &mut Vec<Cut>) {}

    /// The lowerer of those backwards. Engines call [`back_lowerer`], which takes the experts from the architecture.
    fn back_lowerer<'a, X: Experts>(
        &'a self,
        experts: Option<&'a ExpertCatalog<X>>,
    ) -> Self::LowerBack<'a, X>;
}

/// Registers the backwards of `passes` with architecture `A`, as [`lowerer`] registers their forwards.
pub fn back_lowerer<'a, B: Backend, A: Architecture<B>, P: TrainsPass<B>>(
    passes: &'a P,
    model: &'a A,
) -> P::LowerBack<'a, A::Experts>
where
    P::LowerBack<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    passes.back_lowerer::<A::Experts>(model.experts())
}

impl<B: Backend> TrainsPass<B> for () {
    type LowerBack<'a, X: Experts> = ();

    fn back_lowerer<'a, X: Experts>(
        &'a self,
        _: Option<&'a ExpertCatalog<X>>,
    ) -> Self::LowerBack<'a, X> {
    }
}

impl<B: Backend> Pass<B> for () {
    type Lower<'a, X: Experts> = ();

    fn run(&self, _plan: &mut StepPlan<B>) -> Result<()> {
        Ok(())
    }

    fn lowerer<'a, X: Experts>(&'a self, _: Option<&'a ExpertCatalog<X>>) -> Self::Lower<'a, X> {}
}

macro_rules! impl_pass_tuple {
    ($($p:ident),+) => {
        impl<X: Experts, $($p: Takes<X>),+> Takes<X> for ($($p,)+) {}

        impl<B: Backend, $($p: Pass<B>),+> Pass<B> for ($($p,)+) {
            type Lower<'a, X: Experts> = ($($p::Lower<'a, X>,)+) where Self: 'a;

            #[allow(non_snake_case)]
            fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
                let ($($p,)+) = self;
                $($p.run(plan)?;)+
                Ok(())
            }

            #[allow(non_snake_case)]
            fn lowerer<'a, X: Experts>(
                &'a self,
                experts: Option<&'a ExpertCatalog<X>>,
            ) -> Self::Lower<'a, X> {
                let ($($p,)+) = self;
                ($($p.lowerer::<X>(experts),)+)
            }
        }
    };
}

macro_rules! impl_trains_pass_tuple {
    ($($p:ident),+) => {
        impl<B: Backend, $($p: TrainsPass<B>),+> TrainsPass<B> for ($($p,)+) {
            type LowerBack<'a, X: Experts> = ($($p::LowerBack<'a, X>,)+) where Self: 'a;

            #[allow(non_snake_case)]
            fn training_uses(&self, uses: &mut Vec<ParamUse>) {
                let ($($p,)+) = self;
                $($p.training_uses(uses);)+
            }

            #[allow(non_snake_case)]
            fn parameter_owners(&self, names: &mut Vec<ParameterOwner>) {
                let ($($p,)+) = self;
                $($p.parameter_owners(names);)+
            }

            #[allow(non_snake_case)]
            fn resume_owners(&self, versions: &[(String, u64)], count: u32) {
                let ($($p,)+) = self;
                $($p.resume_owners(versions, count);)+
            }

            #[allow(non_snake_case)]
            fn begin_attempt(&self, attempt: TrainAttempt) -> Result<()> {
                let ($($p,)+) = self;
                $($p.begin_attempt(attempt)?;)+
                Ok(())
            }

            #[allow(non_snake_case)]
            fn prepare_attempt(&self, attempt: TrainAttempt) -> Result<()> {
                let ($($p,)+) = self;
                $($p.prepare_attempt(attempt)?;)+
                Ok(())
            }

            #[allow(non_snake_case)]
            fn publish_attempt(&self, attempt: TrainAttempt) {
                let ($($p,)+) = self;
                $($p.publish_attempt(attempt);)+
            }

            #[allow(non_snake_case)]
            fn discard_attempt(&self, attempt: TrainAttempt) {
                let ($($p,)+) = self;
                $($p.discard_attempt(attempt);)+
            }

            #[allow(non_snake_case)]
            fn backward_cuts(&self, plan: &StepPlan<B>, cuts: &mut Vec<Cut>) {
                let ($($p,)+) = self;
                $($p.backward_cuts(plan, cuts);)+
            }

            #[allow(non_snake_case)]
            fn back_lowerer<'a, X: Experts>(
                &'a self,
                experts: Option<&'a ExpertCatalog<X>>,
            ) -> Self::LowerBack<'a, X> {
                let ($($p,)+) = self;
                ($($p.back_lowerer::<X>(experts),)+)
            }
        }
    };
}

impl_trains_pass_tuple!(P1);
impl_trains_pass_tuple!(P1, P2);
impl_trains_pass_tuple!(P1, P2, P3);
impl_trains_pass_tuple!(P1, P2, P3, P4);
impl_trains_pass_tuple!(P1, P2, P3, P4, P5);
impl_trains_pass_tuple!(P1, P2, P3, P4, P5, P6);
impl_trains_pass_tuple!(P1, P2, P3, P4, P5, P6, P7);
impl_trains_pass_tuple!(P1, P2, P3, P4, P5, P6, P7, P8);

impl_pass_tuple!(P1);
impl_pass_tuple!(P1, P2);
impl_pass_tuple!(P1, P2, P3);
impl_pass_tuple!(P1, P2, P3, P4);
impl_pass_tuple!(P1, P2, P3, P4, P5);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6, P7);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6, P7, P8);
