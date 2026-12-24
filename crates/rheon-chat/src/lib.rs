//! Chat formats: conversations to a model's ids, and its replies back to content, reasoning and tool calls.
//!
//! What is right is the model's authors' encoding: the checkpoint's Jinja template as transformers renders and tokenizes it
//! ([`Template`]), or the authors' encoder where they publish code instead, which the family's crate ports. Both implement
//! [`Format`].

#![forbid(unsafe_code)]

use std::{fs, io, path::Path};

mod blocks;
mod error;
pub mod json;
mod message;
mod reply;
mod run;
mod template;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod tool;
mod typing;

pub use blocks::{FunctionBlocks, MarkupError, Names, Repeats, Spacing};
pub use error::{ConfigError, Error, MessageField, RequestError, Unsupported};
pub use message::{
    Arguments, Assistant, Content, Conversation, Message, Part, Phase, Piece, Settings, Tool,
    ToolCall, ToolResult,
};
pub use reply::{
    Call, Cause, Event, Grammar, Plain, Problem, RawCall, Reader, Region, Reply, Tagged, Tags,
    Trim, Violation,
};
pub use rheon_sample::Fallback;
pub use run::{
    Choosing, Completion, Defaults, Finish, Listen, Prepared, Raw, Report, Request, complete,
    complete_ids, generate, prepare, prepare_raw, run, run_prepared,
};
pub use template::{Args, DeveloperAs, Template, TemplateError};
pub use tool::{
    HeaderLimits, Headers, Limits, ToolChoice, header_limits, opens_reasoning, permitted,
};
pub use typing::{ArgumentError, BySchema, JsonOrText, Typing};

use rheon_sample::settings;
use rheon_tokens::Tokens;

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
        .ok_or_else(|| ConfigError::MissingToken(spelling.to_owned()).into())
}

/// A format that is a checkpoint's template and its tokenizer.
#[derive(Debug)]
pub struct Templated {
    /// The template.
    pub template: Template,
    /// The tokenizer.
    pub tokens: Tokens,
}

/// Read the tokenizer settings shared by templated and native chat encoders.
pub fn tokenizer_config(folder: &Path) -> Result<serde_json::Value> {
    settings(folder, "tokenizer_config.json")?
        .ok_or_else(|| ConfigError::MissingConfig(folder.join("tokenizer_config.json")).into())
}

impl Templated {
    /// The format of the checkpoint in `folder`: its template (`chat_template.jinja`, else `tokenizer_config.json`'s), the special
    /// tokens transformers passes to it, and its `tokenizer.json`; with how the family's settings become template arguments and how
    /// its template sees a developer message.
    pub fn from_folder(folder: &Path, args: Args, developer: DeveloperAs) -> Result<Self> {
        let config = tokenizer_config(folder)?;
        let path = folder.join("chat_template.jinja");
        let source = match fs::read_to_string(&path) {
            Ok(source) => source,
            Err(error) if error.kind() == io::ErrorKind::NotFound => config["chat_template"]
                .as_str()
                .map(str::to_owned)
                .ok_or(ConfigError::MissingTemplate)?,
            Err(source) => return Err(ConfigError::Read { path, source }.into()),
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

#[cfg(test)]
mod config_tests {
    use super::*;
    use rheon_sample::SettingsFileError;
    use serde_json::Map;
    use std::assert_matches;

    /// Malformed settings and unreadable templates preserve the file and the cause.
    #[test]
    fn format_sources() {
        let folder = tempfile::tempdir().unwrap();
        let config = folder.path().join("tokenizer_config.json");
        assert_matches!(tokenizer_config(folder.path()),
            Err(Error::Config(ConfigError::MissingConfig(path))) if path == config);

        fs::write(&config, "[]").unwrap();
        assert_matches!(tokenizer_config(folder.path()),
            Err(Error::Settings(SettingsFileError::Object(path))) if path == config);

        fs::write(&config, "{").unwrap();
        assert_matches!(tokenizer_config(folder.path()),
            Err(Error::Settings(SettingsFileError::Json { path, source })) if path == config && source.is_eof());

        fs::write(&config, r#"{"chat_template":"fallback"}"#).unwrap();
        let template = folder.path().join("chat_template.jinja");
        fs::write(&template, [0xff]).unwrap();
        let result =
            Templated::from_folder(folder.path(), |_| Ok(Map::new()), DeveloperAs::Developer);
        assert_matches!(result, Err(Error::Config(ConfigError::Read { path, source }))
            if path == template && source.kind() == io::ErrorKind::InvalidData);
    }
}
