use rheon_core::{
    Backend, Error, QuantFormat, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    base::{SlotVisit, Term},
    ssm::{self as ssm, DeltaState, GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights},
};
use rheon_states::{Access, Held, Recurrent, RecurrentParams};

use crate::{
    Passed, TokenMixer, TokenMixerLayer, TokenMixerSlots, UsedStates, one_use, one_use_mut,
    passes_nothing,
};

/// Gated delta configuration and state access.
#[derive(Debug, thiserror::Error)]
pub enum DeltaLayerError {
    /// The layer must write its own state.
    #[error("gated delta attention that doesn't write its own state")]
    Effect,
    /// The state layout differs from the layer settings.
    #[error("gated delta attention of {params:?} with a state of {state:?}")]
    Mismatch {
        /// Supplied settings.
        params: GatedDeltaParams,
        /// Supplied state settings.
        state: RecurrentParams,
    },
    /// The step has no writable state.
    #[error("delta attention without its state to write")]
    MissingState,
    /// The step uses a different state kind.
    #[error("a step of another state")]
    StateKind,
}

/// Gated delta attention, over a [`Recurrent`] state of its window and its state, in that order.
#[derive(Clone, Copy, Debug)]
pub struct GatedDelta;

/// Settings of a [`GatedDelta`] layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaLayer {
    /// Sizes.
    pub params: GatedDeltaParams,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: GatedDeltaArithmetic,
}

impl GatedDeltaLayer {
    /// The state that it keeps. Fails if its sizes do.
    pub fn state(&self) -> Result<RecurrentParams> {
        let (window, state) = self.params.checked()?;
        Ok(RecurrentParams {
            tensors: vec![window, state],
        })
    }
}

impl<B, Q> TokenMixer<B, Q> for GatedDelta
where
    B: ssm::GatedDelta<Q>,
    Q: QuantFormat,
{
    type Params = GatedDeltaLayer;
    type State = Recurrent;
    type Weights = GatedDeltaWeights<B::Matrix, B>;
    /// None: one kernel, which takes no terms yet.
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&GatedDeltaLayer, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        params: &GatedDeltaLayer,
        _: &Self::Weights,
        states: &[(&RecurrentParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let &(state, effect) = one_use(states)?;
        passes_nothing(passing)?;
        if effect != Effect::Writes {
            return Err(Error::request(DeltaLayerError::Effect));
        }
        if *state != params.state()? {
            return Err(Error::request(DeltaLayerError::Mismatch {
                params: params.params,
                state: state.clone(),
            }));
        }
        Ok(())
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &GatedDeltaLayer,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Recurrent>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let mut sequences = one_use_mut(states)?
            .iter_mut()
            .map(|held| delta_state(held.reborrow()))
            .collect::<Result<Vec<_>>>()?;
        backend.gated_delta(
            batch,
            &params.params,
            weights,
            &params.arithmetic,
            x,
            &mut sequences,
            out,
        )
    }
}

/// None.
impl<B, Q> TokenMixerSlots<B, Q> for GatedDelta
where
    B: ssm::GatedDelta<Q>,
    Q: QuantFormat,
{
    fn slots<R: Send + Sync>(
        _: (&GatedDeltaLayer, &Self::Weights),
        (): &mut (),
        _: &[Effect],
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        Ok(())
    }
}

/// A sequence's state of delta attention, as the stage that writes it holds it: the window and recurrence kept, and the step's.
pub fn delta_state<B: Backend>(held: Held<'_, B, Recurrent>) -> Result<DeltaState<'_, B>> {
    let (Access::Write(step), [window, state]) = (held.step, &held.kept.tensors[..]) else {
        return Err(Error::contract(DeltaLayerError::MissingState));
    };
    let every_row = step.every_row;
    let [next_window, next_state] = &mut step.tensors[..] else {
        return Err(Error::contract(DeltaLayerError::StateKind));
    };
    Ok(DeltaState {
        rows: held.at.rows,
        window,
        state,
        slot: held.kept.slot,
        next_window,
        next_state,
        every_row,
    })
}
