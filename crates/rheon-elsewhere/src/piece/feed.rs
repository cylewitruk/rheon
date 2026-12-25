//! A feed that runs on another device.

use rheon_core::{Backend, QuantFormat, ReadBack, RecordArithmetic, Result};
use rheon_decoder::Feed;
use rheon_devices::Opens;
use rheon_layers::base::{CopyRows, Keep, NoTerm, Term};

use crate::{Carry, Elsewhere, ElsewhereParams};

impl<B, Q, D, F, H> Feed<B, Q> for Elsewhere<D, F, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    F: Feed<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, F::Params>;
    type Weights = F::Weights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &Self::Params, _: &F::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    fn encode<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &F::Weights,
        (): &(),
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        (out, _): (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        params.run(batch, [x], out, |backend, batch, [x], out| {
            let terms = Default::default();
            F::encode::<NoTerm>(
                backend,
                batch,
                &params.inner,
                weights,
                &terms,
                arithmetic,
                x,
                (out, None),
            )
        })
    }
}
