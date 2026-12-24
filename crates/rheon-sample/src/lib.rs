//! Choosing a reply's tokens from a model's scores, and the interface by which a conversation runner drives an engine that chooses
//! them.
//!
//! A [`Chooser`] is part of every [`TokenEngine::read`] and [`TokenEngine::decode`]: the engine chooses a reply's first token at the
//! end of the prompt's read, so the request's settings have to be there. A [`Limit`] narrows one pick, for tool choice.

#![forbid(unsafe_code)]

mod choose;
mod ends;
mod exp;

pub use choose::{ChooseError, choose, choose_counted, counts, draw, forced_logprobs};
pub use ends::{Fallback, SettingsFileError, checkpoint_ends, ends_after, settings};
pub use exp::exp;
use std::sync::atomic::AtomicBool;

use rheon_core::Result;
pub use rheon_core::{Faults, Health};

/// How a reply's tokens are chosen. One reply keeps one chooser from its first token to its end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chooser {
    /// Greedy or sampled.
    pub mode: Mode,
    /// Penalties over the reply's own ids.
    pub penalties: Penalties,
    /// Which of several choices of one prompt this is; it keys the draws.
    pub choice: u32,
    /// How many of the most likely tokens to report with each pick, besides the pick's own; `None` reports none.
    pub logprobs: Option<u8>,
    /// Where the reply's own ids begin in the conversation (after the generation prefix): what penalties count.
    pub reply_from: usize,
    /// Whether the engine may guess tokens ahead. The runner turns it off for a whole reply whose tool choice sets limits, as the
    /// engine sees only the current pick's limit.
    pub drafts: bool,
}

impl Chooser {
    /// Greedy, without penalties or log probabilities, guessing ahead allowed: today's choosing.
    pub const fn greedy() -> Self {
        Self {
            mode: Mode::Greedy,
            penalties: Penalties::NONE,
            choice: 0,
            logprobs: None,
            reply_from: 0,
            drafts: true,
        }
    }

    /// Whether this is plain greedy: no penalties and no log probabilities, so the device's best token is the pick.
    pub fn plain_greedy(&self) -> bool {
        self.mode == Mode::Greedy && self.penalties == Penalties::NONE && self.logprobs.is_none()
    }

    /// Whether the engine may check guesses with this chooser: plain greedy, and allowed.
    pub fn guesses(&self) -> bool {
        self.drafts && self.plain_greedy()
    }
}

/// Greedy, or sampled with its parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Mode {
    /// The highest score, the lower id of a tie.
    #[default]
    Greedy,
    /// Drawn from the tempered, cut distribution.
    Sampled(Sampling),
}

/// The parameters of a sampled choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Above 0.
    pub temperature: f32,
    /// The most tokens kept; `None` keeps all.
    pub top_k: Option<u32>,
    /// The least probability mass kept, in (0, 1].
    pub top_p: f32,
    /// Tokens below this fraction of the largest probability are dropped; 0 keeps all.
    pub min_p: f32,
    /// The seed of the draws.
    pub seed: u64,
}

/// Penalties over the reply's own ids: `score − frequency × count − presence × (count > 0)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Penalties {
    /// Subtracted once from a token that appeared.
    pub presence: f32,
    /// Subtracted per appearance.
    pub frequency: f32,
}

impl Penalties {
    /// No penalties.
    pub const NONE: Self = Self {
        presence: 0.0,
        frequency: 0.0,
    };
}

/// What one pick may be.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Limit {
    /// Any token.
    #[default]
    None,
    /// Any token but these.
    Banned(Vec<u32>),
    /// Only these.
    Allowed(Vec<u32>),
    /// This one, bound without a choice.
    Forced(u32),
}

/// A token and how likely the model found it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Likely {
    /// The token.
    pub token: u32,
    /// Its log probability in the model's distribution, before penalties, temperature and limits.
    pub logprob: f32,
}

/// A chosen token, with its log probabilities when they were asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    /// The token.
    pub token: u32,
    /// The pick's own log probability and the most likely tokens', if asked for and the row gave them.
    pub logprobs: Option<Logprobs>,
}

/// A pick's log probabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct Logprobs {
    /// The pick's.
    pub chosen: f32,
    /// The most likely tokens, most likely first, the lower id of a tie first.
    pub top: Vec<Likely>,
}

/// What a [`TokenEngine::read`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Read {
    /// Tokens taken from a saved point.
    pub reused: usize,
    /// Tokens read.
    pub read: usize,
    /// Of those, tokens read again to choose a held pick anew with this request's settings.
    pub again: usize,
    /// Whether it stopped when asked, before the end: the conversation is where it stopped, and no [`decode`](TokenEngine::decode)
    /// may follow until a read ends.
    pub stopped: bool,
}

/// How a [`TokenEngine::read_with`] reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading<'a> {
    /// Also save a point after the first this many ids, in the same read and with no choice there, so that a later conversation
    /// that parts after them reuses them.
    pub mark: Option<usize>,
    /// Once this is set, stop after the chunk in flight.
    pub stop: Option<&'a AtomicBool>,
}

/// An engine that reads a conversation and chooses its reply's tokens: what a conversation runner needs of it.
pub trait TokenEngine {
    /// Shared engine health. Implementations record faults before returning and refuse further inference.
    fn health(&self) -> &Health;

    /// Brings the conversation to `ids`, reusing the longest saved point they start with, and chooses the token after them with
    /// `chooser` under `limit`, holding it for [`decode`](Self::decode).
    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> Result<Read>;

    /// The next token: the held one, if it wasn't returned; else the one after the last returned, chosen with `chooser` under
    /// `limit`.
    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> Result<Pick>;

    /// The tokens that end a reply.
    fn ends(&self) -> &[u32];

    /// As [`read`](Self::read), as `how` asks: also saving a point, and stopping when asked. By default, a plain read.
    fn read_with(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
        how: Reading<'_>,
    ) -> Result<Read> {
        let _ = how;
        self.read(ids, chooser, limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_greedy_guesses() {
        assert!(Chooser::greedy().guesses());
        let penalized = Chooser {
            penalties: Penalties {
                presence: 0.5,
                frequency: 0.0,
            },
            ..Chooser::greedy()
        };
        assert!(!penalized.guesses());
        let sampled = Chooser {
            mode: Mode::Sampled(Sampling {
                temperature: 1.0,
                top_k: None,
                top_p: 1.0,
                min_p: 0.0,
                seed: 7,
            }),
            ..Chooser::greedy()
        };
        assert!(!sampled.guesses());
        let limited = Chooser {
            drafts: false,
            ..Chooser::greedy()
        };
        assert!(limited.plain_greedy() && !limited.guesses());
    }
}
