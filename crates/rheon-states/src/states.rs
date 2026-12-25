use std::{fmt, mem, sync::Arc};

use rheon_core::{
    Backend, BufferId, Commit, Error, FreezeStep, Result, SequenceState,
    ir::{Effect, StateUse},
};

use crate::{Access, Freeze, Held, Place, State, StepBuffer};

/// State addressing and staging failures.
#[derive(Debug, thiserror::Error)]
pub enum StateError {
    /// The step would overflow the sequence position.
    #[error("a step of {tokens} rows at {start}")]
    Position {
        /// Tokens in the step.
        tokens: usize,
        /// Starting offset.
        start: usize,
    },
    /// No such state is present.
    #[error("no state {state}")]
    Missing {
        /// State identifier.
        state: u16,
    },
    /// The stage borrowed a state twice.
    #[error("state {state} used twice")]
    Duplicate {
        /// State identifier.
        state: u16,
    },
    /// The step was staged from another model's states.
    #[error("a step of another model's states")]
    Model,
}

/// All states of one sequence.
pub struct States<B: Backend, S: State<B>> {
    backend: Arc<B>,
    /// Its place in memory identifies the model.
    params: Arc<[S::Params]>,
    position: usize,
    kept: Vec<S::Kept>,
}

/// A snapshot of [`States`], which shares what they keep. Only states of the same model accept it.
pub struct StatesCheckpoint<B: Backend, S: State<B>> {
    params: Arc<[S::Params]>,
    position: usize,
    kept: Vec<S::Kept>,
}

/// A step's uncommitted work.
pub struct Pending<B: Backend, S: State<B>> {
    at: Place,
    params: Arc<[S::Params]>,
    steps: Vec<S::Step>,
}

impl<B: Backend, S: State<B>> Pending<B, S> {
    fn buffers(&self) -> impl Iterator<Item = StepBuffer> {
        self.steps.iter().flat_map(S::buffers)
    }
}

impl<B: Backend, S: State<B>> States<B, S> {
    /// An empty sequence of the model that `params`, its own list of states, belongs to.
    pub fn new(backend: Arc<B>, params: Arc<[S::Params]>) -> Result<Self> {
        let kept = params
            .iter()
            .map(|p| S::empty(&backend, p))
            .collect::<Result<_>>()?;
        Ok(Self {
            backend,
            params,
            position: 0,
            kept,
        })
    }

    /// Whether these are states of the model that `params`, its own list of states, belongs to.
    pub fn belong_to(&self, params: &Arc<[S::Params]>) -> bool {
        Arc::ptr_eq(&self.params, params)
    }

    /// Room for a step of `tokens` rows, each state's made by `stage`.
    fn staged(
        &self,
        tokens: usize,
        stage: impl Fn(&B, &S::Params, &S::Kept, Place) -> Result<S::Step>,
    ) -> Result<Pending<B, S>> {
        let at = Place {
            start: self.position,
            rows: tokens,
        };
        if at.start.checked_add(at.rows).is_none() {
            return Err(Error::mismatch(StateError::Position {
                tokens,
                start: at.start,
            }));
        }
        let states = self.params.iter().zip(&self.kept);
        let steps = states.map(|(p, kept)| stage(&self.backend, p, kept, at));
        Ok(Pending {
            at,
            params: Arc::clone(&self.params),
            steps: steps.collect::<Result<_>>()?,
        })
    }

    /// What is kept in state `state`.
    pub fn kept(&self, state: usize) -> Option<&S::Kept> {
        self.kept.get(state)
    }

    /// Each state's settings, by number.
    pub fn params(&self) -> &[S::Params] {
        &self.params
    }
}

impl<B: Backend, S: State<B>> States<B, S> {
    /// State `used`, of which `own` is the step's part, at `at`.
    fn held_in<'a>(
        &'a self,
        own: Option<&'a mut S::Step>,
        at: Place,
        used: StateUse,
    ) -> Result<Held<'a, B, S>> {
        let state = usize::from(used.state);
        let state = self.params.get(state).zip(self.kept.get(state)).zip(own);
        let ((params, kept), own) = state.ok_or_else(|| no_state(used.state))?;
        Ok(Held {
            params,
            kept,
            step: match used.effect {
                Effect::Writes => Access::Write(own),
                Effect::ReadsStep => Access::Read(own),
                Effect::ReadsKept => Access::None,
            },
            at,
        })
    }
}

fn no_state(state: u16) -> Error {
    Error::contract(StateError::Missing { state })
}

impl<B: Backend, S: State<B>> Clone for StatesCheckpoint<B, S> {
    fn clone(&self) -> Self {
        Self {
            params: Arc::clone(&self.params),
            position: self.position,
            kept: self.kept.clone(),
        }
    }
}

impl<B: Backend, S: State<B>> fmt::Debug for States<B, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("States")
            .field("params", &self.params)
            .field("position", &self.position)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, S: State<B>> fmt::Debug for StatesCheckpoint<B, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatesCheckpoint")
            .field("position", &self.position)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, S: State<B>> SequenceState for States<B, S> {
    type Checkpoint = StatesCheckpoint<B, S>;
    type Pending = Pending<B, S>;
    type Model = Arc<[S::Params]>;
    type Held<'a> = Held<'a, B, S>;

    fn position(&self) -> usize {
        self.position
    }

    fn model(&self) -> &Arc<[S::Params]> {
        &self.params
    }

    fn states(&self) -> usize {
        self.kept.len()
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        StatesCheckpoint {
            params: Arc::clone(&self.params),
            position: self.position,
            kept: self.kept.clone(),
        }
    }

    fn restore(&mut self, checkpoint: Self::Checkpoint) -> Result<(), Self::Checkpoint> {
        if !self.belong_to(&checkpoint.params) {
            return Err(checkpoint);
        }
        self.position = checkpoint.position;
        self.kept = checkpoint.kept;
        Ok(())
    }

    fn stage(&mut self, tokens: usize) -> Result<Self::Pending> {
        self.staged(tokens, S::stage)
    }

    fn stage_checked(&mut self, tokens: usize) -> Result<Self::Pending> {
        self.staged(tokens, S::stage_checked)
    }

    fn held<'a>(&'a self, step: &'a mut Self::Pending, used: StateUse) -> Result<Self::Held<'a>> {
        let own = step.steps.get_mut(usize::from(used.state));
        self.held_in(own, step.at, used)
    }

    fn held_each<'a>(
        &'a self,
        step: &'a mut Self::Pending,
        used: &[StateUse],
    ) -> Result<Vec<Self::Held<'a>>> {
        if let [one] = used {
            return Ok(vec![self.held(step, *one)?]);
        }
        // Each state's step, split off in the order of their numbers, then put in `used`'s.
        let mut order: Vec<usize> = (0..used.len()).collect();
        order.sort_by_key(|&at| used[at].state);
        let mut steps: Vec<Option<&mut S::Step>> = used.iter().map(|_| None).collect();
        let (mut rest, mut first) = (&mut step.steps[..], 0);
        for at in order {
            let state = usize::from(used[at].state);
            let skip = state.checked_sub(first).ok_or_else(|| {
                Error::contract(StateError::Duplicate {
                    state: used[at].state,
                })
            })?;
            let tail = mem::take(&mut rest).get_mut(skip..).unwrap_or_default();
            let (own, tail) = tail
                .split_first_mut()
                .ok_or_else(|| no_state(used[at].state))?;
            steps[at] = Some(own);
            (rest, first) = (tail, state + 1);
        }
        let at = step.at;
        (used.iter().zip(steps))
            .map(|(&used, own)| self.held_in(own, at, used))
            .collect()
    }

    fn accepts(step: &Self::Pending, accepted: usize) -> bool {
        let mut all = step.params.iter().zip(&step.steps);
        all.all(|(p, own)| S::accepts(p, own, step.at, accepted))
    }

    fn settled(step: &Self::Pending, accepted: usize) -> bool {
        // Nothing is published of a step that keeps no rows, whatever it decided.
        let mut all = step.params.iter().zip(&step.steps);
        let recorded = accepted == 0 || all.all(|(p, own)| S::recorded(p, own, step.at, accepted));
        recorded && !step.buffers().any(|buffer| buffer.in_use)
    }

    fn buffers(step: &Self::Pending) -> Vec<BufferId> {
        step.buffers().map(|buffer| buffer.id).collect()
    }

    fn publish(&mut self, step: Self::Pending, accepted: usize) -> Commit {
        let Pending { at, steps, .. } = step;
        if accepted == 0 {
            return Commit::Truncated;
        }
        // All are asked before any is replaced.
        let mut all = self.params.iter().zip(&steps);
        if !all.all(|(p, step)| S::can_keep(p, step, at, accepted)) {
            return Commit::Replay;
        }
        let kept = mem::take(&mut self.kept);
        let all = self.params.iter().zip(kept).zip(steps);
        self.kept = all
            .map(|((p, kept), step)| S::kept(&self.backend, p, kept, step, at, accepted))
            .collect();
        self.position += accepted;
        Commit::Truncated
    }
}

/// Each state's step frozen, as its stages' readers see it.
impl<B: Backend, S: Freeze<B>> FreezeStep<B> for States<B, S> {
    fn freeze(&self, step: &Pending<B, S>, batch: &mut B::Batch) -> Result<Pending<B, S>> {
        if !Arc::ptr_eq(&self.params, &step.params) {
            return Err(Error::contract(StateError::Model));
        }
        let all = self.params.iter().zip(&self.kept).zip(&step.steps);
        let steps = all.map(|((p, kept), own)| S::freeze(&self.backend, batch, p, kept, own));
        Ok(Pending {
            at: step.at,
            params: Arc::clone(&step.params),
            steps: steps.collect::<Result<_>>()?,
        })
    }
}
