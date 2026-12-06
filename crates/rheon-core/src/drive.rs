//! What a step driver needs of a model beyond planning and lowering.

use crate::{
    Architecture, Backend, DType, Result,
    backend::Queue,
    ir::{Bindings, Block, StepPlan, ValueId},
    sequence::{Boundary, Cut},
};

/// What a model's plans can do with their scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scoring {
    /// A plan can score only the last row of a chunk ([`Scored::Last`](crate::ir::Scored::Last)) and nothing of one before it
    /// ([`Scored::Nothing`](crate::ir::Scored::Nothing)).
    pub last_only: bool,
    /// A plan can pick each scored row's best token on the device ([`Block::Best`](crate::ir::Block::Best)).
    pub picks: bool,
}

/// How a model's plan makes its own guess of the token after a step's last: the tokens after its rows, which a layer of its own reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draft {
    /// Known before the step, as in a prompt chunk ([`Drive::known_after`]): bound to `after` before it runs. It guesses nothing.
    Known {
        /// The value they are bound to.
        after: ValueId,
    },
    /// Decided in the step: the host cuts it before `stage`, reads what the model picked, keeps what it agrees with, and binds the
    /// tokens after the rows kept ([`Drive::decided_after`]) to `after`. The step then guesses, into `guess`.
    Decided {
        /// Where the host decides.
        stage: usize,
        /// The value the tokens after are bound to.
        after: ValueId,
        /// The guess: the model's pick, or its scores, of the token after the last kept.
        guess: ValueId,
    },
}

/// A model that a step driver runs: its end tokens, its scores, and where its steps are cut and land on the host.
///
/// A model without landings has `type Landing = ()` and no cuts.
pub trait Drive<B: Backend>: Architecture<B> {
    /// Where the host takes part in a step, and what it needs there.
    type Landing;

    /// Tokens that end a reply.
    fn ends(&self) -> &[u32];

    /// The type and width of a row of scores.
    fn scores(&self) -> (DType, usize);

    /// The token input of `plan`, as the passes left it. By default its first input.
    fn input(&self, plan: &StepPlan<B>) -> Option<ValueId> {
        plan.inputs().first().copied()
    }

    /// The result of `plan` that the host reads: the model's own picks if `picked`, else its scores. By default the output of its
    /// first [`Block::Best`] or [`Block::Head`].
    fn result(&self, plan: &StepPlan<B>, picked: bool) -> Option<ValueId> {
        let block = if picked { Block::Best } else { Block::Head };
        let stage = plan.stages().iter().find(|stage| stage.block == block);
        stage.and_then(|stage| stage.outputs.first().copied())
    }

    /// What its plans can do with their scores. By default, every row is scored and the host picks.
    fn scoring(&self) -> Scoring {
        Scoring::default()
    }

    /// Whether `plan` guesses the token after its last, and how. `picked` as for [`result`](Self::result). By default it doesn't.
    fn draft(&self, plan: &StepPlan<B>, picked: bool) -> Option<Draft> {
        let _ = (plan, picked);
        None
    }

    /// The tokens after the rows of a step of `tokens` whose last row waits for its own: a prompt chunk's.
    fn known_after(&self, state: &Self::State, tokens: &[u32]) -> Result<Vec<u32>> {
        let _ = state;
        Ok(tokens.to_vec())
    }

    /// The tokens after the rows of a step of `tokens` that keeps its first `kept`, after which `next` is read.
    fn decided_after(
        &self,
        state: &Self::State,
        tokens: &[u32],
        kept: usize,
        next: u32,
    ) -> Result<Vec<u32>> {
        let _ = state;
        let mut after = tokens.get(..kept).unwrap_or(tokens).to_vec();
        after.push(next);
        Ok(after)
    }

    /// Where `plan`, as the passes left it, is cut, and the landings at its [`Cut::Land`]s, in order. Landings may hold what one
    /// encoding of the plan carries between them, so each encoding asks for its own, even of the same plan.
    fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<Self::Landing>) {
        let _ = plan;
        (Vec::new(), Vec::new())
    }

    /// Does `landing` on the host, at the cut where the step is.
    fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        landing: &Self::Landing,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let _ = (landing, values);
        at.wait()
    }
}
