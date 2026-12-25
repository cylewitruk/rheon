//! A feed that runs on another device.

use rheon_core::{Backend, QuantFormat, ReadBack, RecordArithmetic, Result};
use rheon_decoder::Feed;
use rheon_devices::Opens;
use rheon_layers::base::{CopyRows, Keep, NoTerm, Term};

use crate::{Carry, Elsewhere, ElsewhereParams, Sent, There};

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
        let record = |there: There<'_, D::Backend>| {
            let ([x], [out]) = (there.sent, there.out) else {
                unreachable!("its rows were sent, and come back");
            };
            F::encode::<NoTerm>(
                there.backend,
                there.batch,
                &params.inner,
                weights,
                &Default::default(),
                arithmetic,
                x,
                (out, None),
            )?;
            Ok(Vec::new())
        };
        let sends = [Sent::whole(x)];
        params
            .crossing
            .cross(batch, &sends, &mut [out], record, |_| Ok(()))?;
        Ok(())
    }
}
