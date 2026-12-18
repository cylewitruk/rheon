//! Text in and out of a built engine: a model's chat format or tokenizer, read from its text files, and the paths over them.
//!
//! The chat path (`with_text`) encodes a conversation through the model's format and reads the reply back as content, reasoning and
//! calls; the raw path (`with_tokenizer`) reads text through the tokenizer alone, with no template. Without either, the engine takes
//! ids.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use rheon_chat::{
    Choosing, Completion, Content, Conversation, Defaults, Error as ChatError, Event, Fallback,
    Format, Message, Reply, Report, Request,
};
use rheon_core::{Error, Result};
use rheon_sample::TokenEngine;
use rheon_tokens::Tokens;

use super::{
    TextFiles,
    family::{ConfigOf, Model},
    tensors::Chosen,
};

/// A model whose text files have a tokenizer.
#[diagnostic::on_unimplemented(
    message = "`{Self}` reads no tokenizer from its text files",
    label = "a model without a tokenizer takes ids only"
)]
pub trait HasTokenizer: Model {
    /// The tokenizer of the text files in `dir`.
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens>;

    /// The tokens that `config` says end a reply: the model's own.
    fn ends(config: &ConfigOf<Self>) -> &[u32];
}

/// A model whose text files have a chat format.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no chat format",
    label = "the chat path needs a model's chat format",
    note = "raw text takes `with_tokenizer`, for a model with a tokenizer"
)]
pub trait HasText: HasTokenizer {
    /// The format.
    type Format: Format;

    /// The format of the text files in `dir`, its end tokens `ends` after `generation_config.json`'s.
    fn format(dir: &Path, ends: Fallback<'_>) -> rheon_chat::Result<Self::Format>;
}

/// The tokenizer of a `tokenizer.json` in `dir`.
pub fn tokenizer_json(dir: &Path) -> rheon_chat::Result<Tokens> {
    Tokens::from_tokenizer_json(dir.join("tokenizer.json")).map_err(ChatError::Tokens)
}

/// The chat path's step: the model's format, from the model's folder or `dir`.
pub struct FromText(pub Option<PathBuf>);

/// The raw path's step: the model's tokenizer, from the model's folder or `dir`.
pub struct FromTokenizer(pub Option<PathBuf>);

impl<M: HasText> TextFiles<M> for FromText {
    type Text = Chat<M::Format>;

    fn read(self, model: &Path, config: &Chosen<ConfigOf<M>>) -> Result<Chat<M::Format>> {
        let dir = self.0.as_deref().unwrap_or(model);
        let ends = config.fallback(M::ends(&config.running));
        let format = M::format(dir, ends).map_err(|error| {
            Error::InvalidConfig(format!(
                "{}'s chat format in {}: {error}; text without a template takes the raw path (`with_tokenizer`), which needs \
                 only the tokenizer",
                M::NAME,
                dir.display()
            ))
        })?;
        Ok(Chat {
            format,
            dir: dir.to_owned(),
        })
    }

    fn agrees(text: &Chat<M::Format>, ends: &[u32]) -> Result<()> {
        ends_agree(ends, text.format.defaults().end_ids(), &text.dir)
    }
}

impl<M: HasTokenizer> TextFiles<M> for FromTokenizer {
    type Text = Raw;

    fn read(self, model: &Path, config: &Chosen<ConfigOf<M>>) -> Result<Raw> {
        let dir = self.0.as_deref().unwrap_or(model);
        let ends = config.fallback(M::ends(&config.running));
        let failed = |error: ChatError| {
            Error::InvalidConfig(format!(
                "{}'s tokenizer in {}: {error}",
                M::NAME,
                dir.display()
            ))
        };
        Ok(Raw {
            tokens: M::tokenizer(dir).map_err(failed)?,
            defaults: Defaults::from_folder(dir, ends).map_err(failed)?,
        })
    }

    fn agrees(_: &Raw, _: &[u32]) -> Result<()> {
        Ok(())
    }
}

/// Fails unless `ends`, an engine's end ids, are `theirs`, a chat format's read from `dir`, as sets.
pub fn ends_agree(ends: &[u32], theirs: &[u32], dir: &Path) -> Result<()> {
    let set = |ids: &[u32]| ids.iter().copied().collect::<BTreeSet<_>>();
    if set(ends) == set(theirs) {
        return Ok(());
    }
    Err(Error::InvalidConfig(format!(
        "the engine ends at {ends:?}, and the chat format in {} at {theirs:?}",
        dir.display()
    )))
}

/// The chat path: a model's format, read from its text files.
#[derive(Debug)]
pub struct Chat<F> {
    format: F,
    dir: PathBuf,
}

/// A reply, and what its run did.
#[derive(Clone, Debug)]
pub struct Answer {
    /// The reply: its content, reasoning and calls, as the format's reader gives them.
    pub reply: Reply,
    /// What the run did.
    pub report: Report,
}

impl<F: Format> Chat<F> {
    /// The format.
    pub const fn format(&self) -> &F {
        &self.format
    }

    /// Runs `request` on `engine`, giving each event to `events` as it is released.
    pub fn run(
        &self,
        engine: &mut impl TokenEngine,
        request: &Request,
        events: impl FnMut(Event),
    ) -> rheon_chat::Result<Report> {
        rheon_chat::run(&self.format, engine, request, events)
    }

    /// The reply on `engine` to one user message, `prompt`, with the format's defaults.
    pub fn reply_to(
        &self,
        engine: &mut impl TokenEngine,
        prompt: &str,
    ) -> rheon_chat::Result<Answer> {
        let request = Request {
            conversation: Conversation {
                messages: vec![Message::User(Content::Text(prompt.to_owned()))],
                ..Conversation::default()
            },
            ..Request::default()
        };
        let mut events = Vec::new();
        let report = self.run(engine, &request, |event| events.push(event))?;
        Ok(Answer {
            reply: Reply::from_events(events),
            report,
        })
    }
}

/// The raw path: a model's tokenizer and its checkpoint's choosing defaults, read from its text files.
#[derive(Debug)]
pub struct Raw {
    tokens: Tokens,
    defaults: Defaults,
}

impl Raw {
    /// The tokenizer.
    pub const fn tokens(&self) -> &Tokens {
        &self.tokens
    }

    /// The checkpoint's choosing defaults and end tokens.
    pub const fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    /// As [`complete`](Self::complete), of `prompt`'s ids.
    pub fn complete_ids(
        &self,
        engine: &mut impl TokenEngine,
        prompt: Vec<u32>,
        choosing: &Choosing,
        max_tokens: Option<usize>,
    ) -> rheon_chat::Result<Completion> {
        rheon_chat::complete_ids(
            &self.tokens,
            &self.defaults,
            engine,
            prompt,
            choosing,
            max_tokens,
        )
    }

    /// Continues `text` on `engine`, choosing as `choosing` asks and the checkpoint's defaults say otherwise, until an end token or
    /// `max_tokens` ids.
    pub fn complete(
        &self,
        engine: &mut impl TokenEngine,
        text: &str,
        choosing: &Choosing,
        max_tokens: Option<usize>,
    ) -> rheon_chat::Result<Completion> {
        rheon_chat::complete(
            &self.tokens,
            &self.defaults,
            engine,
            text,
            choosing,
            max_tokens,
        )
    }
}
