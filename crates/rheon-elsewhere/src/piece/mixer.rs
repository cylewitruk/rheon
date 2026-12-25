//! A mixer that runs on another device.

use rheon_core::{
    Backend, QuantFormat, ReadBack, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_devices::Opens;
use rheon_layers::base::{CopyRows, NoTerm, Term};
use rheon_mixers::{Passed, TokenMixer, TokenMixerLayer, UsedStates};
use rheon_states::State;

use crate::{Carry, Elsewhere, ElsewhereParams, Sent, StateElsewhere, StateParams, There};

impl<B, Q, D, M, H> TokenMixer<B, Q> for Elsewhere<D, M, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    M: TokenMixer<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, M::Params>;
    type State = StateElsewhere<D::Backend, M::State>;
    type Weights = M::Weights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&Self::Params, &M::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    /// As the mixer does, of states that its own device keeps.
    fn check(
        params: &Self::Params,
        weights: &M::Weights,
        states: &[(&StateParams<D::Backend, StateParamsOf<M, D, Q>>, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let states = (states.iter()).map(|&(state, effect)| Ok((params.state(state)?, effect)));
        let states = states.collect::<Result<Vec<_>>>()?;
        M::check(&params.inner, weights, &states, passing)
    }

    fn encode<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let read = passed.reads.iter().copied();
        let sends: Vec<_> = [x].into_iter().chain(read).map(Sent::whole).collect();

        let record = |there: There<'_, D::Backend>| {
            let [x, reads @ ..] = there.sent else {
                unreachable!("its rows were sent");
            };
            let [out] = there.out else {
                unreachable!("its rows come back");
            };
            let mut states: Vec<Vec<_>> = (states.iter_mut())
                .map(|held| held.iter_mut().map(StateElsewhere::there).collect())
                .collect();
            let mut passed = Passed {
                reads: reads.iter().collect(),
                writes: Vec::new(),
            };
            let terms = Default::default();
            M::encode::<NoTerm>(
                there.backend,
                there.batch,
                &params.inner,
                (weights, &terms, None),
                shape,
                x,
                &mut states,
                &mut passed,
                out,
            )?;
            Ok(passed.writes)
        };
        let ((), written) = params
            .crossing
            .cross(batch, &sends, &mut [out], record, |_| Ok(()))?;
        passed.writes.extend(written);
        Ok(())
    }
}

/// The settings of what mixer `M` keeps on the device that `D` drives.
type StateParamsOf<M, D, Q> =
    <<M as TokenMixer<<D as Opens>::Backend, Q>>::State as State<<D as Opens>::Backend>>::Params;
