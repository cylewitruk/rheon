//! Plan passes over the step IR in [`rheon_core::ir`].
//!
//! Parallelism and offloading are passes: they rewrite a plan, so model crates know nothing about them.
//! Passes compose statically as tuples; `(A, B)` runs `A` then `B`, and `()` is the identity.

#![forbid(unsafe_code)]

pub use rheon_core::ir;

use rheon_core::{Backend, Result, ir::StepPlan};

/// A rewrite of a step plan.
pub trait Pass<B: Backend> {
    /// Rewrites `plan` in place.
    fn run(&self, plan: &mut StepPlan<B>) -> Result<()>;
}

impl<B: Backend> Pass<B> for () {
    fn run(&self, _plan: &mut StepPlan<B>) -> Result<()> {
        Ok(())
    }
}

macro_rules! impl_pass_tuple {
    ($($p:ident),+) => {
        impl<B: Backend, $($p: Pass<B>),+> Pass<B> for ($($p,)+) {
            #[allow(non_snake_case)]
            fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
                let ($($p,)+) = self;
                $($p.run(plan)?;)+
                Ok(())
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
