//! A join of a layer that guesses that runs on another device.

use rheon_core::{Backend, CacheRows, QuantFormat, ReadBack, RecordArithmetic, Result};
use rheon_decoder::{DraftJoin, Fed, JoinKind};
use rheon_devices::Opens;
use rheon_layers::{
    base::{CopyRows, NoTerm, Term},
    residual::{ResidualKind, Streams},
};

use crate::{Carry, Elsewhere, ElsewhereParams};

/// Its join's: the layer that guesses' parts join their streams on the model's device.
impl<D: 'static, J: JoinKind, H: 'static> JoinKind for Elsewhere<D, J, H> {
    type Shortcut<Trunk: ResidualKind> = J::Shortcut<Trunk>;
    const FED: Fed = J::FED;
}

impl<B, Q, D, J, H> DraftJoin<B, Q> for Elsewhere<D, J, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    J: DraftJoin<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, J::Params>;
    type Weights = J::Weights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &Self::Params, _: &J::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    /// Its matrices as its own device holds them.
    fn check(
        _: &B,
        params: &Self::Params,
        weights: &J::Weights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()> {
        let there = params.crossing.there();
        J::check(there, &params.inner, weights, trunk, own)
    }

    /// On the model's device, where the rows are.
    fn copy_rows(
        backend: &B,
        batch: &mut B::Batch,
        width: usize,
        from: &[CacheRows<'_, B>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.copy_rows(batch, width, from, out)
    }

    fn encode<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, ()): (&J::Weights, &()),
        arithmetic: &RecordArithmetic,
        rows: &B::Buffer,
        embedded: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let sends = [rows, embedded];
        params.run(
            batch,
            sends,
            out,
            |backend, batch, [rows, embedded], out| {
                let join = (weights, &Default::default());
                J::encode::<NoTerm>(
                    backend,
                    batch,
                    &params.inner,
                    join,
                    arithmetic,
                    rows,
                    embedded,
                    out,
                )
            },
        )
    }
}
