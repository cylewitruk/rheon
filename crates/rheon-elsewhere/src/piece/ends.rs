//! An embedding and a head that run on another device, together or either alone.

use rheon_core::{Backend, QuantFormat, ReadBack, Result, TensorDesc};
use rheon_decoder::{Embeds, Ends, Scores};
use rheon_devices::Opens;
use rheon_layers::base::{CopyRows, NoTerm, Term};

use crate::{Carry, Elsewhere, ElsewhereParams};

impl<B, Q, D, E, H> Embeds<B, Q> for Elsewhere<D, E, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    E: Embeds<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, E::Params>;
    type Weights = E::Weights;

    fn embed(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &E::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        params.run(batch, [tokens], out, |backend, batch, [tokens], out| {
            E::embed(backend, batch, &params.inner, weights, tokens, out)
        })
    }
}

/// The rows to score are picked on the model's device, before they cross.
impl<B, Q, D, S, H> Scores<B, Q> for Elsewhere<D, S, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    S: Scores<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, S::Params>;
    type Weights = S::Weights;
    type Terms<R: Send + Sync> = ();
    type Picking = S::Picking;

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &Self::Params, _: &S::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    fn scores(params: &Self::Params, rows: usize) -> TensorDesc {
        S::scores(&params.inner, rows)
    }

    fn check_statistics(params: &Self::Params) -> Result<()> {
        S::check_statistics(&params.inner)
    }

    fn scratch<T: Term<B>>(_: &Self::Params, (): &(), _: [usize; 2]) -> Result<usize> {
        Ok(0)
    }

    fn score<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, ()): (&S::Weights, &()),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        params.run(batch, [x], out, |backend, batch, [x], out| {
            let head = (weights, &Default::default());
            S::score::<NoTerm>(backend, batch, &params.inner, head, x, out)
        })
    }
}

/// Both there, of one matrix where they are tied.
impl<B, Q, D, E, H> Ends<B, Q> for Elsewhere<D, E, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    E: Ends<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, E::Params>;
    type Weights = E::Weights;
    type Terms<R: Send + Sync> = ();
    type Picking = E::Picking;

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &Self::Params, _: &E::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    fn embed(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &E::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        params.run(batch, [tokens], out, |backend, batch, [tokens], out| {
            E::embed(backend, batch, &params.inner, weights, tokens, out)
        })
    }

    fn scores(params: &Self::Params, rows: usize) -> TensorDesc {
        E::scores(&params.inner, rows)
    }

    fn check_statistics(params: &Self::Params) -> Result<()> {
        E::check_statistics(&params.inner)
    }

    fn scratch<T: Term<B>>(_: &Self::Params, (): &(), _: [usize; 2]) -> Result<usize> {
        Ok(0)
    }

    fn score<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, ()): (&E::Weights, &()),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        params.run(batch, [x], out, |backend, batch, [x], out| {
            let ends = (weights, &Default::default());
            E::score::<NoTerm>(backend, batch, &params.inner, ends, x, out)
        })
    }
}
