//! Chat formats: conversations to a model's ids, and its replies back to content, reasoning and tool calls.
//!
//! What is right is the model's authors' encoding: the checkpoint's Jinja template as transformers renders and tokenizes it
//! ([`Template`]), or the authors' encoder where they publish code instead, which the family's crate ports. Both implement
//! [`Format`].

#![forbid(unsafe_code)]

use std::{fs, path::Path};

mod blocks;
pub mod json;
mod message;
mod reply;
mod run;
mod template;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod tool;
mod typing;

pub use blocks::{FunctionBlocks, Names, Repeats, Spacing};
pub use message::{
    Arguments, Assistant, Content, Conversation, Message, Part, Phase, Piece, Settings, Tool,
    ToolCall, ToolResult,
};
pub use reply::{Call, Cause, Event, Grammar, Plain, Reader, Region, Reply, Tagged, Tags, Trim};
pub use rheon_sample::Fallback;
pub use run::{
    Choosing, Completion, Defaults, Finish, Listen, Prepared, Raw, Report, Request, complete,
    complete_ids, generate, prepare, prepare_raw, run, run_prepared,
};
pub use template::{Args, DeveloperAs, Template};
pub use tool::{
    HeaderLimits, Headers, Limits, ToolChoice, header_limits, opens_reasoning, permitted,
};
pub use typing::{BySchema, JsonOrText, Typing};

use rheon_tokens::Tokens;

/// What can go wrong encoding a conversation or reading a reply.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A checkpoint settings document could not be read.
    #[error(transparent)]
    Settings(#[from] rheon_sample::SettingsFileError),
    /// The request asks for something the format doesn't take.
    #[error("a request rheon doesn't take: {0}")]
    Request(String),
    /// The template failed to load or render (its `raise_exception` included).
    #[error("the chat template: {0}")]
    Template(String),
    /// The family's encoder refused the conversation.
    #[error("encoding the conversation: {0}")]
    Encode(String),
    /// The tokenizer failed.
    #[error("{0}")]
    Tokens(#[source] rheon_tokens::Error),
    /// The engine failed.
    #[error("the engine: {0}")]
    Engine(#[from] rheon_core::Error),
    /// A setting the family's encoding can't apply, by the request's name for it.
    #[error("`{field}`: {why}")]
    Unsupported {
        /// The setting.
        field: &'static str,
        /// Why.
        why: String,
    },
    /// A prompt longer than the context.
    #[error("a prompt of {prompt} ids, which a context of {context} can't hold")]
    Context {
        /// The prompt's ids.
        prompt: usize,
        /// The context's.
        context: usize,
    },
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// An encoded conversation: the prompt's ids, ending with the generation prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    /// The ids.
    pub ids: Vec<u32>,
    /// Where the generation prefix starts.
    pub prefix: usize,
}

/// A family's chat format.
pub trait Format {
    /// Its reader of one reply.
    type Reader<'a>: Reader
    where
        Self: 'a;

    /// The ids of `conversation`, encoded with `settings`, ending with the generation prefix.
    fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded>;

    /// A reader for the reply after `encoded`, validating calls against `tools`.
    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>>;

    /// Its limits under a tool choice.
    type Limits: Limits + Clone;

    /// Whether its limits can hold `choice` with `parallel_tool_calls` set as `parallel`, tools offered. A request without tools
    /// needs no limit and is always held.
    fn holds(&self, choice: &ToolChoice, parallel: bool) -> bool;

    /// The limits of the reply after `encoded` under `choice`, for the offered `tools`; `None` if it needs none.
    fn limits(
        &self,
        encoded: &Encoded,
        choice: &ToolChoice,
        tools: &[Tool],
        parallel: bool,
    ) -> Result<Option<Self::Limits>>;

    /// The checkpoint's choosing defaults and end tokens.
    fn defaults(&self) -> &Defaults;

    /// Its tokenizer.
    fn tokens(&self) -> &Tokens;

    /// An id's bytes, as its tokenizer spells it; none past the vocabulary.
    fn bytes(&self, id: u32) -> &[u8] {
        self.tokens().bytes(id)
    }
}

/// The id of a token the family's reader needs, by its spelling.
pub fn tag(tokens: &Tokens, spelling: &str) -> Result<u32> {
    tokens
        .added(spelling)
        .ok_or_else(|| Error::Request(format!("the tokenizer has no token {spelling:?}")))
}

/// A format that is a checkpoint's template and its tokenizer.
#[derive(Debug)]
pub struct Templated {
    /// The template.
    pub template: Template,
    /// The tokenizer.
    pub tokens: Tokens,
}

impl Templated {
    /// The format of the checkpoint in `folder`: its template (`chat_template.jinja`, else `tokenizer_config.json`'s), the special
    /// tokens transformers passes to it, and its `tokenizer.json`; with how the family's settings become template arguments and how
    /// its template sees a developer message.
    pub fn from_folder(folder: &Path, args: Args, developer: DeveloperAs) -> Result<Self> {
        let read = |name: &str| {
            fs::read_to_string(folder.join(name))
                .map_err(|error| Error::Request(format!("{name}: {error}")))
        };
        let config: serde_json::Value = serde_json::from_str(&read("tokenizer_config.json")?)
            .map_err(|error| Error::Request(format!("tokenizer_config.json: {error}")))?;
        let source = match read("chat_template.jinja") {
            Ok(source) => source,
            Err(_) => config["chat_template"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| {
                    Error::Request("the checkpoint has no single chat template".into())
                })?,
        };
        let template = Template::new(&source, special_tokens(&config), args, developer)?;
        let tokens =
            Tokens::from_tokenizer_json(folder.join("tokenizer.json")).map_err(Error::Tokens)?;
        Ok(Self { template, tokens })
    }

    /// The ids of `conversation`, encoded with `settings`, ending with the generation prefix.
    pub fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded> {
        self.template.encode(&self.tokens, conversation, settings)
    }
}

/// The special tokens transformers passes to a template (its tokenizer's `special_tokens_map`), from `tokenizer_config.json`: the
/// named ones that are set, in transformers' order, then the named extras.
pub fn special_tokens(config: &serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    let named = [
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    ];
    let mut out: serde_json::Map<_, _> = named
        .iter()
        .filter_map(|&key| {
            let value = config.get(key)?;
            // An `AddedToken` written out keeps its text under `content`.
            let text = value
                .as_str()
                .or_else(|| value.get("content").and_then(serde_json::Value::as_str))?;
            Some((key.to_owned(), text.into()))
        })
        .collect();
    if let Some(extra) = config
        .get("extra_special_tokens")
        .and_then(serde_json::Value::as_object)
    {
        out.extend(extra.clone());
    }
    out
}
