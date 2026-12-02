//! Plan passes over the step IR in [`rheon_core::ir`].
//!
//! Parallelism and offloading are passes: they rewrite a plan, so model crates know nothing about them.
//! Passes compose statically as tuples; `(A, B)` runs `A` then `B`, and `()` is the identity. Each pass
//! names the lowerer for the blocks it inserts, so composing passes composes their lowerers too.

#![forbid(unsafe_code)]

pub use rheon_core::ir;

use rheon_core::{
    Architecture, Backend, ExpertCatalog, QuantFormat, Result, ir::StepPlan, lower::Lower,
};

/// A rewrite of a step plan.
pub trait Pass<B: Backend> {
    /// Lowers the blocks this pass inserts (a [`Lower`](rheon_core::lower::Lower) for the engine's
    /// sequence state), with weights in format `Q`; `()` for a pass that inserts none it must lower itself.
    type Lower<'a, Q: QuantFormat>
    where
        Self: 'a;

    /// Rewrites `plan` in place.
    fn run(&self, plan: &mut StepPlan<B>) -> Result<()>;

    /// The lowerer for the blocks this pass inserts. Engines call [`lowerer`], which takes the format from
    /// the architecture.
    fn lowerer<'a, Q: QuantFormat>(
        &'a self,
        experts: Option<&'a ExpertCatalog<Q>>,
    ) -> Self::Lower<'a, Q>;
}

/// A pass's lowerer that takes weights in format `Q`. One that takes any format implements it for every `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't lower weights in format `{Q}`",
    label = "this doesn't implement `Takes<{Q}>`"
)]
pub trait Takes<Q: QuantFormat> {}

impl<Q: QuantFormat> Takes<Q> for () {}

impl<Q: QuantFormat, L: Takes<Q> + ?Sized> Takes<Q> for &L {}

/// Registers `passes` with architecture `A`: the lowerer for the blocks they insert, for `A`'s sequence state and
/// weight format, so a pass can't lower a model's blocks in another format. A pass whose lowerer doesn't fit
/// fails to compile here.
///
/// Here the pass always lowers dense weights, but the architecture's are in another format:
///
/// ```compile_fail
/// use rheon_core::{Architecture, Backend, Dense, DenseLayout, DenseMatrix, ExpertCatalog, QuantFormat, Result, SequenceState, TensorSource};
/// use rheon_core::{ir::*, lower::{Lower, LowerCx}};
/// use rheon_plan::{Pass, Takes};
/// use std::marker::PhantomData;
///
/// struct DenseOnly;
/// struct Lowerer<Q>(PhantomData<Q>);
/// impl<Q: QuantFormat> Takes<Q> for Lowerer<Q> {}
/// impl<B: Backend, S: SequenceState, Q: QuantFormat> Lower<B, S> for Lowerer<Q> {
///     fn owns(&self, _: &Block) -> bool { false }
///     fn lower(&self, _: &Stage, _: &mut LowerCx<'_, B, S>) -> Result<()> { Ok(()) }
/// }
/// impl<B: Backend> Pass<B> for DenseOnly {
///     type Lower<'a, Q: QuantFormat> = Lowerer<Dense>;
///     fn run(&self, _: &mut StepPlan<B>) -> Result<()> { Ok(()) }
///     fn lowerer<'a, Q: QuantFormat>(&'a self, _: Option<&'a ExpertCatalog<Q>>) -> Lowerer<Dense> { Lowerer(PhantomData) }
/// }
/// struct Other;
/// impl QuantFormat for Other {
///     const NAME: &'static str = "other";
///     type Layout = DenseLayout;
///     type Tensors<'a> = DenseMatrix<'a>;
///     fn part_names(layout: &DenseLayout, name: &str) -> Vec<String> { Dense::part_names(layout, name) }
///     fn unquantized(matrix: DenseMatrix<'_>) -> DenseMatrix<'_> { matrix }
///     fn matrix<'a>(&self, source: &'a impl TensorSource, name: &str) -> Result<DenseMatrix<'a>> {
///         Dense.matrix(source, name)
///     }
/// }
///
/// fn register<B: Backend, A: Architecture<B, Quant = Other>>(model: &A) {
///     rheon_plan::lowerer::<B, A, _>(&DenseOnly, model);
/// }
/// ```
///
/// The same pass registers with an architecture whose weights are dense:
///
/// ```
/// # use rheon_core::{Architecture, Backend, Dense, ExpertCatalog, QuantFormat, Result, SequenceState};
/// # use rheon_core::{ir::*, lower::{Lower, LowerCx}};
/// # use rheon_plan::{Pass, Takes};
/// # use std::marker::PhantomData;
/// # struct DenseOnly;
/// # struct Lowerer<Q>(PhantomData<Q>);
/// # impl<Q: QuantFormat> Takes<Q> for Lowerer<Q> {}
/// # impl<B: Backend, S: SequenceState, Q: QuantFormat> Lower<B, S> for Lowerer<Q> {
/// #     fn owns(&self, _: &Block) -> bool { false }
/// #     fn lower(&self, _: &Stage, _: &mut LowerCx<'_, B, S>) -> Result<()> { Ok(()) }
/// # }
/// # impl<B: Backend> Pass<B> for DenseOnly {
/// #     type Lower<'a, Q: QuantFormat> = Lowerer<Dense>;
/// #     fn run(&self, _: &mut StepPlan<B>) -> Result<()> { Ok(()) }
/// #     fn lowerer<'a, Q: QuantFormat>(&'a self, _: Option<&'a ExpertCatalog<Q>>) -> Lowerer<Dense> { Lowerer(PhantomData) }
/// # }
/// fn register<B: Backend, A: Architecture<B, Quant = Dense>>(model: &A) {
///     rheon_plan::lowerer::<B, A, _>(&DenseOnly, model);
/// }
/// ```
pub fn lowerer<'a, B: Backend, A: Architecture<B>, P: Pass<B>>(
    passes: &'a P,
    model: &'a A,
) -> P::Lower<'a, A::Quant>
where
    P::Lower<'a, A::Quant>: Lower<B, A::State> + Takes<A::Quant>,
{
    passes.lowerer::<A::Quant>(model.experts())
}

impl<B: Backend> Pass<B> for () {
    type Lower<'a, Q: QuantFormat> = ();

    fn run(&self, _plan: &mut StepPlan<B>) -> Result<()> {
        Ok(())
    }

    fn lowerer<'a, Q: QuantFormat>(
        &'a self,
        _: Option<&'a ExpertCatalog<Q>>,
    ) -> Self::Lower<'a, Q> {
    }
}

macro_rules! impl_pass_tuple {
    ($($p:ident),+) => {
        impl<Q: QuantFormat, $($p: Takes<Q>),+> Takes<Q> for ($($p,)+) {}

        impl<B: Backend, $($p: Pass<B>),+> Pass<B> for ($($p,)+) {
            type Lower<'a, Q: QuantFormat> = ($($p::Lower<'a, Q>,)+) where Self: 'a;

            #[allow(non_snake_case)]
            fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
                let ($($p,)+) = self;
                $($p.run(plan)?;)+
                Ok(())
            }

            #[allow(non_snake_case)]
            fn lowerer<'a, Q: QuantFormat>(
                &'a self,
                experts: Option<&'a ExpertCatalog<Q>>,
            ) -> Self::Lower<'a, Q> {
                let ($($p,)+) = self;
                ($($p.lowerer::<Q>(experts),)+)
            }
        }
    };
}

impl_pass_tuple!(P1);
impl_pass_tuple!(P1, P2);
impl_pass_tuple!(P1, P2, P3);
impl_pass_tuple!(P1, P2, P3, P4);
impl_pass_tuple!(P1, P2, P3, P4, P5);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6, P7);
impl_pass_tuple!(P1, P2, P3, P4, P5, P6, P7, P8);
