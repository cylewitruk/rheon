//! Picks chosen on the device with the host chooser's arithmetic (`rheon_sample::choose`), and the engine's slot that lowers
//! [`Block::Choose`] with them or not.

use rheon_core::{
    Backend, DType, Error, Result, SequenceState, TensorDesc,
    ir::{Block, Bound, Stage},
    lower::{Lower, LowerCx},
};
use rheon_sample::{Chooser, Mode, Penalties};

/// Choice encoding and execution requirements.
#[derive(Debug, thiserror::Error)]
pub enum ChoiceError {
    /// The device returned an unknown status.
    #[error("a choice of status {status}")]
    Status {
        /// Status word.
        status: u32,
    },
    /// A setting cannot be encoded as a choice word.
    #[error("{value} does not fit a choice word")]
    Field {
        /// Supplied value.
        value: usize,
    },
    /// The backend cannot choose tokens on device.
    #[error("choosing on the device")]
    Device,
    /// No chooser was provided.
    #[error("a choice without its chooser")]
    MissingChooser,
}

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
            _ => Err(Error::contract(ChoiceError::Status { status })),
        }
    }
}

/// Whether a kernel that keeps at most `most` tokens after top-k chooses with `chooser`: a sampled pick with `top_k` from 1 to
/// `most`, or a penalized greedy one, without log probabilities; and every setting zero or a normal `f32`, so that none is flushed.
pub fn kernel_chooses(chooser: &Chooser, most: u32) -> bool {
    let normal = |x: f32| x == 0.0 || x.is_normal();
    let Penalties {
        frequency,
        presence,
    } = chooser.penalties;
    let mode = match chooser.mode {
        Mode::Greedy => chooser.penalties != Penalties::NONE,
        Mode::Sampled(sampling) => {
            sampling.top_k.is_some_and(|k| (1..=most).contains(&k))
                && sampling.temperature.is_normal()
                && sampling.temperature > 0.0
                && normal(sampling.top_p)
                && normal(sampling.min_p)
        }
    };
    mode && chooser.logprobs.is_none() && normal(frequency) && normal(presence)
}

/// The settings of a choice of the last of `rows` rows of `width` scores, as a kernel reads them: 32-bit words in order (`width`,
/// `rows`, `counted`, `sampled`, `top_k`, `frequency`, `presence`, `temperature`, `top_p`, `min_p`, `choice`, then the seed's and
/// the position's low and high halves).
pub fn kernel_settings(width: usize, rows: usize, choosing: &Choosing<'_>) -> Result<[u32; 15]> {
    let word =
        |n: usize| u32::try_from(n).map_err(|_| Error::mismatch(ChoiceError::Field { value: n }));
    let halves = |x: u64| [(x & 0xFFFF_FFFF) as u32, (x >> 32) as u32];
    let chooser = choosing.chooser;
    let (sampled, top_k, temperature, top_p, min_p, seed) = match chooser.mode {
        Mode::Greedy => (0, 0, 1.0_f32, 1.0_f32, 0.0_f32, 0),
        Mode::Sampled(sampling) => (
            1,
            sampling.top_k.unwrap_or(0),
            sampling.temperature,
            sampling.top_p,
            sampling.min_p,
            sampling.seed,
        ),
    };
    let [seed_low, seed_high] = halves(seed);
    let [position_low, position_high] = halves(choosing.position);
    Ok([
        word(width)?,
        word(rows)?,
        word(choosing.counts.len())?,
        sampled,
        top_k,
        chooser.penalties.frequency.to_bits(),
        chooser.penalties.presence.to_bits(),
        temperature.to_bits(),
        top_p.to_bits(),
        min_p.to_bits(),
        chooser.choice,
        seed_low,
        seed_high,
        position_low,
        position_high,
    ])
}

/// The counted pairs of `choosing` as a kernel reads them, at least one, so that their buffer isn't empty.
pub fn kernel_counts(choosing: &Choosing<'_>) -> Vec<u32> {
    (choosing.counts.iter())
        .chain(choosing.counts.is_empty().then_some(&(0, 0)))
        .flat_map(|&(id, count)| [id, count])
        .collect()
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
        Err(Error::capability(ChoiceError::Device))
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

/// Chooses on the device by `C` if there is one, else on the host: a slot chosen when the engine is built.
impl<B: Backend, C: ChoosingOn<B>> ChoosingOn<B> for Option<C> {
    fn chooses(&self, backend: &B, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        self.as_ref()
            .is_some_and(|on| on.chooses(backend, chooser, dtype, width))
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
        match self {
            Some(on) => on.choose(backend, batch, dtype, width, scores, choosing, out),
            None => OnHost.choose(backend, batch, dtype, width, scores, choosing, out),
        }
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
            .ok_or_else(|| Error::contract(ChoiceError::MissingChooser))?;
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
