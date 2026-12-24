//! Errors loading a chat format or preparing and running a request.

use super::{TemplateError, ToolChoice};
use std::{fmt, io, path::PathBuf};

/// A request the chat format cannot encode.
#[derive(Debug, thiserror::Error)]
pub enum RequestError {
    /// The prompt contains no tokens.
    #[error("the prompt is empty")]
    EmptyPrompt,
    /// The token does not belong to this vocabulary.
    #[error("prompt token {0} is outside the vocabulary")]
    Token(u32),
    /// The role is absent or unknown.
    #[error("unknown message role {0:?}")]
    Role(String),
    /// A message field must be text.
    #[error("{0} must be text")]
    Text(MessageField),
    /// The message body has an unsupported shape.
    #[error("expected text or a list of content parts")]
    Content,
    /// The format supports text parts only.
    #[error("expected a text content part")]
    Part,
    /// Tool definitions require a name and an object.
    #[error("expected a tool definition with a name")]
    Tool,
    /// The encoder requires JSON tool arguments.
    #[error("tool arguments must be valid JSON")]
    ArgumentJson,
    /// A list of tool arguments contains a non-object.
    #[error("expected an object in the argument list")]
    ArgumentItem,
    /// The format cannot encode this kind of tool argument.
    #[error("unsupported type of tool arguments")]
    Arguments,
    /// No tool was offered for a requested call.
    #[error("this tool choice needs tools")]
    NoTools,
    /// A required set contains no allowed names.
    #[error("a required tool choice must allow at least one tool")]
    EmptyChoice,
    /// The chosen tool is not among those offered.
    #[error("tool choice names an unknown tool {0:?}")]
    UnknownTool(String),
    /// The format cannot enforce these constraints.
    #[error("unsupported tool choice {choice:?} with parallel_tool_calls={parallel}")]
    Choice {
        /// Requested constraint.
        choice: ToolChoice,
        /// Whether parallel calls are enabled.
        parallel: bool,
    },
}

/// A field on an input message.
#[derive(Debug)]
pub enum MessageField {
    /// Identifier of a tool result.
    ResultId,
    /// Reasoning on an assistant turn.
    Reasoning,
    /// Name of the function called.
    Function,
    /// Identifier of the tool call.
    CallId,
}

impl fmt::Display for MessageField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ResultId => "tool_call_id",
            Self::Reasoning => "reasoning",
            Self::Function => "function name",
            Self::CallId => "tool call id",
        })
    }
}

/// A setting the family's encoder cannot apply.
#[derive(Debug, thiserror::Error)]
pub enum Unsupported {
    /// The family requires thinking.
    #[error("thinking cannot be disabled")]
    Thinking,
    /// The family does not offer reasoning effort.
    #[error("reasoning effort is unsupported")]
    Effort,
    /// The requested level is not available.
    #[error("unsupported reasoning effort {0:?}")]
    Level(String),
    /// Two settings disagree.
    #[error("thinking conflicts with reasoning effort")]
    Conflict,
}

/// Invalid or missing files and values needed by a format.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A chat template could not be read.
    #[error("reading {path:?}: {source}")]
    Read {
        /// Affected file.
        path: PathBuf,
        /// File system error.
        source: io::Error,
    },
    /// The tokenizer settings are required for this format.
    #[error("missing tokenizer configuration {0:?}")]
    MissingConfig(PathBuf),
    /// The configuration has no single template to use.
    #[error("the checkpoint has no single chat template")]
    MissingTemplate,
    /// Ranked BPE needs a split pattern.
    #[error("tokenizer_config.json has no pretokenize_regex")]
    MissingPattern,
    /// A required control token is missing.
    #[error("the tokenizer has no token {0:?}")]
    MissingToken(String),
    /// A generation default has the wrong type.
    #[error("generation_config.json: invalid {key} value {value}")]
    Sampling {
        /// Generation setting.
        key: &'static str,
        /// Rejected value.
        value: Box<serde_json::Value>,
    },
}

/// What can go wrong encoding a conversation or reading a reply.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A checkpoint settings document could not be read.
    #[error("{0}")]
    Settings(#[from] rheon_sample::SettingsFileError),
    /// The format is missing or has invalid configuration.
    #[error("{0}")]
    Config(#[from] ConfigError),
    /// The conversation, prompt or tool choice is invalid.
    #[error("{0}")]
    Request(#[from] RequestError),
    /// Loading or rendering the template failed.
    #[error("the chat template: {0}")]
    Template(#[from] TemplateError),
    /// The tokenizer failed.
    #[error("{0}")]
    Tokens(#[from] rheon_tokens::Error),
    /// The engine failed.
    #[error("the engine: {0}")]
    Engine(#[from] rheon_core::Error),
    /// A request setting cannot be applied.
    #[error("{0}")]
    Unsupported(#[from] Unsupported),
    /// A prompt longer than the context.
    #[error("a prompt of {prompt} ids, which a context of {context} can't hold")]
    Context {
        /// The prompt's ids.
        prompt: usize,
        /// The context's.
        context: usize,
    },
}
