//! Picks chosen on the device by plan 29's arithmetic, and the engine's slot that lowers [`Block::Choose`] with them or not.

use rheon_core::{
    Backend, DType, Error, Result, SequenceState, TensorDesc,
    ir::{Block, Bound, Stage},
    lower::{Lower, LowerCx},
};
use rheon_sample::Chooser;

/// A pick to choose: the reply's chooser, the token's position in the conversation, and the reply's distinct ids with how many
/// times each occurs, for penalties.
#[derive(Clone, Copy, Debug)]
pub struct Choosing<'a> {
    /// How the reply chooses.
    pub chooser: &'a Chooser,
    /// The position of the token chosen.
    pub position: u64,
    /// The reply's distinct ids and their counts.
    pub counts: &'a [(u32, u32)],
}

/// What a choice on the device gave: the second word [`ChooseTokens`] writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The pick.
    Pick(u32),
    /// The row has a score that isn't a number.
    NotNumbers,
    /// Nothing is left to choose from.
    NothingLeft,
    /// The device can't choose this row as the host would: the host chooses from its scores.
    OnHost,
}

impl Outcome {
    /// The words of a pick and its status, as [`ChooseTokens`] writes them.
    pub const fn words(self) -> [u32; 2] {
        match self {
            Self::Pick(token) => [token, 0],
            Self::NotNumbers => [0, 1],
            Self::NothingLeft => [0, 2],
            Self::OnHost => [0, 3],
        }
    }

    /// The choice that `words` record.
    pub fn from_words([token, status]: [u32; 2]) -> Result<Self> {
        match status {
            0 => Ok(Self::Pick(token)),
            1 => Ok(Self::NotNumbers),
            2 => Ok(Self::NothingLeft),
            3 => Ok(Self::OnHost),
            _ => Err(Error::Shape(format!("a choice of status {status}"))),
        }
    }
}

/// Picks chosen on the device, as `rheon_sample::choose_counted` chooses them, without limits or log probabilities.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't choose picks on the device",
    label = "choosing on the device needs `ChooseTokens`",
    note = "use `OnHost` to choose on the host"
)]
pub trait ChooseTokens: Backend {
    /// Whether it chooses with `chooser` from rows of `width` scores of type `dtype`.
    fn chooses(&self, chooser: &Chooser, dtype: DType, width: usize) -> bool;

    /// Encodes the choice of the last row of `scores`, rows of `width` scores of type `dtype`, into `out`: two little-endian
    /// `u32`, the [words](Outcome::words) of what it gave.
    fn choose_tokens(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        scores: &Self::Buffer,
        choosing: Choosing<'_>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Where an engine chooses picks that the device's best tokens aren't: a slot of the engine.
pub trait ChoosingOn<B: Backend> {
    /// Whether it chooses with `chooser` on the device, from rows of `width` scores of type `dtype`.
    fn chooses(&self, backend: &B, chooser: &Chooser, dtype: DType, width: usize) -> bool;

    /// Encodes the choice, as [`ChooseTokens::choose_tokens`].
    #[expect(clippy::too_many_arguments, reason = "as the op family's")]
    fn choose(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        width: usize,
        scores: &B::Buffer,
        choosing: Choosing<'_>,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// Chooses on the host: needs nothing of the backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnHost;

impl<B: Backend> ChoosingOn<B> for OnHost {
    fn chooses(&self, _: &B, _: &Chooser, _: DType, _: usize) -> bool {
        false
    }

    fn choose(
        &self,
        _: &B,
        _: &mut B::Batch,
        _: DType,
        _: usize,
        _: &B::Buffer,
        _: Choosing<'_>,
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::Unsupported("choosing on the device"))
    }
}

/// Chooses on the device, where the backend does.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnDevice;

impl<B: ChooseTokens> ChoosingOn<B> for OnDevice {
    fn chooses(&self, backend: &B, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        backend.chooses(chooser, dtype, width)
    }

    fn choose(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        width: usize,
        scores: &B::Buffer,
        choosing: Choosing<'_>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.choose_tokens(batch, dtype, width, scores, choosing, out)
    }
}

/// Lowers [`Block::Choose`] after a head of `width` scores of type `dtype`, with `choosing`, by slot `on`.
#[derive(Clone, Copy, Debug)]
pub struct Choices<'a, B, C> {
    /// Where the choice is encoded.
    pub backend: &'a B,
    /// The slot that chooses.
    pub on: &'a C,
    /// The scores' type.
    pub dtype: DType,
    /// Scores a row.
    pub width: usize,
    /// The step's pick, if it chooses one.
    pub choosing: Option<Choosing<'a>>,
}

impl<B: Backend, C: ChoosingOn<B>, S: SequenceState> Lower<B, S> for Choices<'_, B, C> {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Choose
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        let choosing = self
            .choosing
            .ok_or_else(|| Error::InvalidConfig("a choice without its chooser".into()))?;
        let scores = cx.values.buffer(stage.inputs[0])?;
        let mut out = self
            .backend
            .alloc_unset(&TensorDesc::new(DType::U32, [2]))?;
        (self.on).choose(
            self.backend,
            cx.batch,
            self.dtype,
            self.width,
            scores,
            choosing,
            &mut out,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_round_trip_their_words() {
        for chosen in [
            Outcome::Pick(7),
            Outcome::NotNumbers,
            Outcome::NothingLeft,
            Outcome::OnHost,
        ] {
            assert_eq!(Outcome::from_words(chosen.words()).unwrap(), chosen);
        }
        assert!(Outcome::from_words([0, 4]).is_err());
    }
}
