//! A mixer that runs on another device.

use std::{fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, Error, QuantFormat, ReadBack, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_decoder::ExactPiece;
use rheon_devices::Opens;
use rheon_layers::base::{CopyRows, NoTerm, Term};
use rheon_mixers::{Passed, TokenMixer, TokenMixerLayer, UsedStates};
use rheon_states::State;
use rheon_topology::{DeviceId, DeviceRef};

use crate::{Carry, Crossing, Sent, StateElsewhere, StateParams, There, ThroughHost};

/// A layer that can't run where it is said to.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ElsewhereError {
    /// It uses a state that another device keeps.
    #[error("a layer on device {here} uses a state that device {there} keeps")]
    State {
        /// Where the layer runs.
        here: String,
        /// Where the state is.
        there: String,
    },
    /// Its device has been ended.
    #[error("device {0} has ended, and what it keeps can't be gone on from")]
    Ended(String),
}

/// Mixer `M` on the device that `D` drives, beside the one that the model runs on: its weights and its states are there. The rows of the
/// part and the values that it reads cross to it, and what it makes of them crosses back, as `H` carries them, while the model's batch
/// waits. It runs with no terms, and has no backward.
///
/// Two layers that share a state are on one device. In some layers only, it is an arm of [`Either`](rheon_mixers::Either).
///
/// A model of it doesn't train:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
/// use rheon_mixers::{Attention, TokenMixerBack};
///
/// fn trains<M: TokenMixerBack<Backend, Dense>>() {}
///
/// fn attention<D: Opens<Backend = Backend>>() {
///     trains::<Attention>();
///     trains::<Elsewhere<D, Attention>>();
/// }
/// ```
///
/// Nor does a device run a mixer whose ops its backend lacks:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ReadBack};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
/// use rheon_mixers::{Attention, TokenMixer};
///
/// fn runs<M: TokenMixer<Backend, Dense>>() {}
///
/// fn unable<D: Opens<Backend: ReadBack>>() {
///     runs::<Elsewhere<D, Attention>>();
/// }
/// ```
pub struct Elsewhere<D, M, H = ThroughHost>(PhantomData<Kinds<D, M, H>>);

/// [`Elsewhere`]'s, as a type.
type Kinds<D, M, H> = fn() -> (D, M, H);

/// Settings of [`Elsewhere`]: those of its mixer, `P`, the device, and the way there. Two are alike if they say the same of one device.
pub struct ElsewhereParams<B: Backend, C: Backend, H, P> {
    device: DeviceId,
    crossing: Arc<Crossing<B, C, H>>,
    /// The mixer's.
    pub inner: P,
}

impl<B: Backend, C: Backend, H, P> ElsewhereParams<B, C, H, P> {
    /// Of a mixer with settings `inner` on `device`, to which `crossing` leads.
    pub fn new<D: Opens<Backend = C>>(
        device: &DeviceRef<D>,
        crossing: Arc<Crossing<B, C, H>>,
        inner: P,
    ) -> Self {
        Self {
            device: device.id().clone(),
            crossing,
            inner,
        }
    }
}

impl<B: Backend, C: Backend, H, P: Clone> Clone for ElsewhereParams<B, C, H, P> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            crossing: Arc::clone(&self.crossing),
            inner: self.inner.clone(),
        }
    }
}

impl<B: Backend, C: Backend, H, P: PartialEq> PartialEq for ElsewhereParams<B, C, H, P> {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device && self.inner == other.inner
    }
}

impl<B: Backend, C: Backend, H, P: fmt::Debug> fmt::Debug for ElsewhereParams<B, C, H, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElsewhereParams")
            .field("device", &self.device)
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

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
        let states = states.iter().map(|&(state, effect)| {
            if *state.device() == params.device {
                return Ok((&state.inner, effect));
            }
            Err(Error::request(ElsewhereError::State {
                here: params.device.name(),
                there: state.device().name(),
            }))
        });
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
        let ((), written) =
            (params.crossing).cross(batch, &sends, &mut [out], record, |_| Ok(()))?;
        passed.writes.extend(written);
        Ok(())
    }
}

/// The settings of what mixer `M` keeps on the device that `D` drives.
type StateParamsOf<M, D, Q> =
    <<M as TokenMixer<<D as Opens>::Backend, Q>>::State as State<<D as Opens>::Backend>>::Params;

/// Its mixer's, on its device.
impl<B, Q, D, M, H> ExactPiece<B, Q> for Elsewhere<D, M, H>
where
    B: Backend,
    Q: QuantFormat,
    D: Opens,
    M: ExactPiece<D::Backend, Q>,
    H: 'static,
{
}
