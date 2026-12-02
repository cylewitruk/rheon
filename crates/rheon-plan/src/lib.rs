//! Plan passes over the step IR in [`rheon_core::ir`].
//!
//! Parallelism and offloading are passes: they rewrite a plan, so model crates know nothing about them.
//! Passes compose statically as tuples; `(A, B)` runs `A` then `B`, and `()` is the identity. Each pass
//! names the lowerer for the blocks it inserts, so composing passes composes their lowerers too.

#![forbid(unsafe_code)]

pub use rheon_core::ir;

use rheon_core::{Backend, Result, SequenceState, ir::StepPlan, lower::Lower};

/// A rewrite of a step plan.
pub trait Pass<B: Backend> {
    /// Lowers the blocks this pass inserts (a [`Lower`](rheon_core::lower::Lower) for the engine's
    /// sequence state); `()` for a pass that inserts none it must lower itself.
    type Lower<'a>
    where
        Self: 'a;

    /// Rewrites `plan` in place.
    fn run(&self, plan: &mut StepPlan<B>) -> Result<()>;

    /// The lowerer for the blocks this pass inserts.
    fn lowerer(&self) -> Self::Lower<'_>;
}

/// The lowerer for the blocks `passes` insert, checked to lower for sequence state `S`. This is where a pass
/// is registered with an engine, so a pass whose lowerer doesn't fit fails to compile here.
///
/// ```compile_fail
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Result, ir::StepPlan};
/// use rheon_plan::Pass;
///
/// struct NoLowerer;
/// impl Pass<Backend> for NoLowerer {
///     type Lower<'a> = usize;
///     fn run(&self, _plan: &mut StepPlan<Backend>) -> Result<()> {
///         Ok(())
///     }
///     fn lowerer(&self) -> usize {
///         0
///     }
/// }
/// let _ = rheon_plan::lowerer::<Backend, (), _>(&NoLowerer);
/// ```
pub fn lowerer<'a, B: Backend, S: SequenceState, P: Pass<B>>(passes: &'a P) -> P::Lower<'a>
where
    P::Lower<'a>: Lower<B, S>,
{
    passes.lowerer()
}

impl<B: Backend> Pass<B> for () {
    type Lower<'a> = ();

    fn run(&self, _plan: &mut StepPlan<B>) -> Result<()> {
        Ok(())
    }

    fn lowerer(&self) -> Self::Lower<'_> {}
}

macro_rules! impl_pass_tuple {
    ($($p:ident),+) => {
        impl<B: Backend, $($p: Pass<B>),+> Pass<B> for ($($p,)+) {
            type Lower<'a> = ($($p::Lower<'a>,)+) where Self: 'a;

            #[allow(non_snake_case)]
            fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
                let ($($p,)+) = self;
                $($p.run(plan)?;)+
                Ok(())
            }

            #[allow(non_snake_case)]
            fn lowerer(&self) -> Self::Lower<'_> {
                let ($($p,)+) = self;
                ($($p.lowerer(),)+)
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
