//! A token part that runs on another device.

use rheon_core::{Backend, QuantFormat, ReadBack, Result, ir::Effect};
use rheon_decoder::TokenPart;
use rheon_devices::Opens;
use rheon_layers::{
    base::{CopyRows, NoTerm, Term},
    residual::Streams,
};
use rheon_states::{Either, Held, State};

use crate::{Carry, Elsewhere, ElsewhereParams, Sent, StateElsewhere, StateParams, There};

/// Its ids are made there too, and come back for the host to read. The rows that the host gathers go to the model's device, and on from
/// there with the streams.
impl<B, Q, D, P, H> TokenPart<B, Q> for Elsewhere<D, P, H>
where
    B: Backend + ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    P: TokenPart<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
{
    type Params = ElsewhereParams<B, D::Backend, H, P::Params>;
    type State = StateElsewhere<D::Backend, P::State>;
    type Beside<S: State<B>> = Either<S, Self::State>;
    type Weights = P::Weights;
    type Terms<R: Send + Sync> = ();
    type Pending = P::Pending;

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, _: &Self::Params, _: &P::Weights, (): &()) -> Result<()> {
        Ok(())
    }

    /// As the part does, of a state that its own device keeps.
    fn check(
        params: &Self::Params,
        weights: &P::Weights,
        streams: &impl Streams,
        state: &StateParams<D::Backend, StateParamsOf<P, D, Q>>,
        effect: Effect,
    ) -> Result<()> {
        let state = params.state(state)?;
        P::check(&params.inner, weights, streams, state, effect)
    }

    fn encode<T: Term<B>>(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, ()): (&P::Weights, &()),
        (tokens, gathered): (&B::Buffer, Option<&B::Buffer>),
        streams: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let sends = [streams, tokens].into_iter().chain(gathered);
        let sends: Vec<_> = sends.map(Sent::whole).collect();

        let record = |there: There<'_, D::Backend>| {
            let ([streams, tokens, gathered @ ..], [out]) = (there.sent, there.out) else {
                unreachable!("its streams and tokens were sent, and its streams come back");
            };
            let mut states: Vec<_> = states.iter_mut().map(StateElsewhere::there).collect();
            P::encode::<NoTerm>(
                there.backend,
                there.batch,
                &params.inner,
                (weights, &Default::default()),
                (tokens, gathered.first()),
                streams,
                &mut states,
                out,
            )?;
            Ok(Vec::new())
        };
        params
            .crossing
            .cross(batch, &sends, &mut [out], record, |_| Ok(()))?;
        Ok(())
    }

    fn ids(
        _: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &P::Weights,
        tokens: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
    ) -> Result<B::Buffer> {
        let record = |there: There<'_, D::Backend>| {
            let [tokens] = there.sent else {
                unreachable!("its tokens were sent");
            };
            let mut states: Vec<_> = states.iter_mut().map(StateElsewhere::there).collect();
            let (backend, batch) = (there.backend, there.batch);
            let ids = P::ids(backend, batch, &params.inner, weights, tokens, &mut states)?;
            Ok(vec![ids])
        };
        let sends = [Sent::whole(tokens)];
        let ((), made) = params
            .crossing
            .cross(batch, &sends, &mut [], record, |_| Ok(()))?;
        let Ok([ids]) = <[_; 1]>::try_from(made) else {
            unreachable!("its ids come back");
        };
        Ok(ids)
    }

    fn start(params: &Self::Params, weights: &P::Weights, ids: &[u8]) -> Result<P::Pending> {
        P::start(&params.inner, weights, ids)
    }

    fn finish<U: Backend>(
        backend: &U,
        params: &Self::Params,
        pending: P::Pending,
    ) -> Result<U::Buffer> {
        P::finish(backend, &params.inner, pending)
    }
}

/// The settings of what token part `P` keeps on the device that `D` drives.
type StateParamsOf<P, D, Q> =
    <<P as TokenPart<<D as Opens>::Backend, Q>>::State as State<<D as Opens>::Backend>>::Params;
