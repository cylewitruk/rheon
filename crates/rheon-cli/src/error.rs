//! Command failures with their originating operation and cause.

use rheon::{
    builder::{BuildError, ModelError},
    chat, safetensors, tokens,
};
use rheon_transport_jaccl::RdmaError;
use serde_json::Value;
use std::{
    io,
    num::{ParseIntError, TryFromIntError},
    path::{Path, PathBuf},
    str::Utf8Error,
    sync::Arc,
};

use crate::{args::Role, settings};

/// A command that could not complete.
#[derive(Debug, thiserror::Error)]
pub enum Failure {
    /// The command does not apply to the selected model or platform.
    #[error("{0}")]
    Command(#[from] CommandError),
    /// A host's file was refused.
    #[error("{0}")]
    Config(#[from] ConfigError),
    /// An input was refused.
    #[error("{0}")]
    Input(#[from] InputError),
    /// An output could not be prepared.
    #[error("{0}")]
    Output(#[from] OutputError),
    /// The HTTP server could not run.
    #[error("{0}")]
    Serve(#[from] ServeError),
    /// Command parsing or help.
    #[error("{0}")]
    Usage(#[from] clap::Error),
    /// Loading configuration failed.
    #[error("{0}")]
    Settings(#[from] settings::Error),
    /// The checkpoint could not be read.
    #[error("{0}")]
    Weights(#[from] safetensors::Error),
    /// The chat format or conversation failed.
    #[error("{0}")]
    Chat(#[from] chat::Error),
    /// The tokenizer failed.
    #[error("{0}")]
    Tokens(#[from] tokens::Error),
    /// An engine operation failed.
    #[error("{0}")]
    Execution(#[from] rheon::Error),
    /// Stream I/O failed.
    #[error("{0}")]
    Io(#[from] io::Error),
    /// JSON encoding or decoding failed.
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    /// A task did not finish.
    #[error("{0}")]
    Task(#[from] tokio::task::JoinError),
    /// The engine could not be built.
    #[error("{0}")]
    Build(#[source] Box<BuildError>),
    /// A file operation failed.
    #[error("{}: {source}", .path.display())]
    File {
        /// Affected path.
        path: PathBuf,
        /// Underlying operation.
        source: Box<Failure>,
    },
}

impl From<ModelError> for Failure {
    fn from(error: ModelError) -> Self {
        BuildError::Model(error).into()
    }
}

impl From<BuildError> for Failure {
    fn from(error: BuildError) -> Self {
        Self::Build(Box::new(error))
    }
}

impl Failure {
    /// Attach a file to a failed read, decode or write.
    pub fn at(path: &Path, error: impl Into<Self>) -> Self {
        Self::File {
            path: path.to_owned(),
            source: Box::new(error.into()),
        }
    }
}

/// An unavailable command or unsupported combination.
#[derive(Debug, thiserror::Error)]
pub enum CommandError {
    /// Relay requires the launcher environment.
    #[error(
        "a relay forwards for a routed set: set JACCL_RS_ROUTED with jaccl-rs's environment and RHEON_ROUTED_GENERATION"
    )]
    Routed,
    /// Wrong number of peers.
    #[error("a helper serves one rank, the lead: RHEON_ROUTED_PEERS names {0}")]
    Peers(usize),
    /// CPU affinity is unavailable.
    #[error("link.router_cpu {0}: a router's CPU is chosen on Linux only")]
    Cpu(usize),
    /// The command takes no host's file.
    #[error("only `run`, `serve` and `worker` have --config")]
    Config,
    /// What a worker does isn't in a file.
    #[error("a worker does what its host's file says (--config)")]
    Worker,
    /// The relay command needs no model.
    #[error("`relay` reads no model")]
    Relay,
    /// This family only accepts raw text or IDs.
    #[error(
        "{0} has no chat format: --raw reads a prompt through its tokenizer, and --input-tokens reads ids"
    )]
    Chat(&'static str),
    /// The backend cannot link ranks.
    #[error("a {role} rank runs alone on this backend: lead and helper link hosts on Metal or Linux CUDA, or any host over a routed set (JACCL_RS_ROUTED)",role=.0.name())]
    Link(Role),
    /// No server for this role.
    #[error("a {role} rank doesn't serve on this backend",role=.0.name())]
    Serve(Role),
    /// There are no experts to migrate.
    #[error("{0} is dense: it has no routed experts to migrate")]
    Migrate(&'static str),
    /// No serving format.
    #[error("{0} has no chat format to serve")]
    Format(&'static str),
    /// Dense models have no helper ranks.
    #[error("{0} is dense: it runs alone, as it has no experts for a {role} rank",role=.1.name())]
    Dense(&'static str, Role),
    /// The IDs command requires a token file.
    #[error("the ids path reads --input-tokens")]
    Ids,
    /// Backend unavailable.
    #[error("CUDA requires a Linux build with --features backend-cuda")]
    Cuda,
    /// Vulkan was requested on an unsupported build.
    #[error("Vulkan requires a Linux build with --features backend-vulkan")]
    Vulkan,
    /// A device index belongs to the selected Vulkan backend.
    #[error("--vulkan-device requires --backend vulkan")]
    VulkanDevice,
    /// Vulkan can run alone or serve experts for a routing rank.
    #[error("Vulkan supports standalone inference and `run --role helper` over a routed set")]
    VulkanRole,
    /// A serving-only backend cannot run a decoder.
    #[error("expert serving requires `run --role helper`")]
    ExpertRole,
    /// The helper only accepts affine expert weights.
    #[error("this helper requires affine experts")]
    ExpertFormat,
    /// A serving-only rank needs a routed link to the lead.
    #[error("this helper requires a routed set (JACCL_RS_ROUTED)")]
    ExpertLink,
    /// This model or role needs another backend.
    #[error(
        "off macOS, rheon runs a dense family alone (`run`, on the CPU), or a rank over a routed set (JACCL_RS_ROUTED)"
    )]
    Platform,
}

/// A host's file says something wrong, or too little.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// Keys that nobody reads, by their paths.
    #[error("nothing reads {}", .0.join(", "))]
    Unread(Vec<String>),
    /// The settings aren't a table.
    #[error("settings isn't a table")]
    Settings,
    /// Nothing names the model's folder.
    #[error("nothing names the model's folder: `folder` in [model], or --model")]
    Folder,
    /// The host has no such device.
    #[error("the host has no device {0:?}")]
    Device(String),
    /// The program was built without the backend that a device names, or there is none.
    #[error("device {device:?} is one of {backend:?}, which this program was built without")]
    Backend {
        /// The device.
        device: String,
        /// Its backend.
        backend: String,
    },
    /// The host file assigns the model to a backend that serves only experts through host files.
    #[error(
        "device {device:?} uses {backend:?}, which serves experts in host files. Use --backend {backend} for a standalone model"
    )]
    ExpertsOnly {
        /// The device.
        device: String,
        /// Its backend.
        backend: &'static str,
    },
    /// A device's backend can't run experts as they are stored.
    #[error("device {device:?} is one of {backend:?}, which runs affine experts only")]
    ExpertFormat {
        /// The device.
        device: String,
        /// Its backend.
        backend: &'static str,
    },
    /// A port offers what nothing opens so.
    #[error("port {port:?}: {source}")]
    Port {
        /// The port.
        port: String,
        /// What is wrong there.
        source: RdmaError,
    },
    /// Nothing is to run the experts.
    #[error("experts.over names no device")]
    Nobody,
    /// A device of the host itself needs no port.
    #[error("experts.over reaches {0} through a port, and it is a device of this host")]
    Through(String),
    /// Nobody could join.
    #[error("experts.over names {0}, a device of another host: `listen` says where that joins")]
    Listen(String),
    /// Nobody would join.
    #[error("{0} is said, and experts.over names no device of another host")]
    Listens(&'static str),
    /// A host has several services.
    #[error(
        "a host serves one model's experts, and [[serves]] is there {0} times: its `on` takes a list of devices"
    )]
    Services(usize),
    /// A host is to serve experts from no device.
    #[error("[[serves]] names no device: `on` is empty")]
    Nowhere,
}

/// An invalid input field or token.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// The configured context cannot be represented on this host.
    #[error("max_position_embeddings is out of range: {0}")]
    Context(#[source] TryFromIntError),
    /// A token is not an integer.
    #[error("an id {0:?}: {1}")]
    Id(String, #[source] ParseIntError),
    /// Unknown tool choice.
    #[error("a tool_choice {0}")]
    Tool(Box<Value>),
    /// A later turn was refused.
    #[error("then[{0}]: {1}")]
    Turn(usize, #[source] chat::Error),
    /// Unexpected field type.
    #[error("{path} isn't {expected}")]
    Field {
        /// Field name.
        path: String,
        /// Expected type.
        expected: &'static str,
    },
}

/// An output path or file failed.
#[derive(Debug, thiserror::Error)]
pub enum OutputError {
    /// An output would overwrite a model file.
    #[error("{0} {path} is a file the model is read from", path=.1.display())]
    Read(String, PathBuf),
    /// Two outputs name the same file.
    #[error("{0} and {1} are one file, {path}",path=.2.display())]
    Alias(String, String, PathBuf),
    /// An output failed to open.
    #[error("{0} {path}: {2}",path=.1.display())]
    Open(String, PathBuf, #[source] io::Error),
    /// An output could not be emptied.
    #[error("{0}: {1}")]
    Truncate(String, #[source] io::Error),
}

/// A server resource or worker failed.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    /// The server could not initialize reasoning encryption.
    #[error("{0}")]
    Seal(#[from] rheon_serve::SealError),
    /// The model folder has no name.
    #[error("--id, as the text folder has no name")]
    Id,
    /// The sealing key is malformed.
    #[error("expected 64 hexadecimal digits")]
    Key,
    /// A key byte is invalid.
    #[error("invalid hex digit: {0}")]
    Digit(#[source] ParseIntError),
    /// A key byte pair is invalid.
    #[error("invalid hex encoding: {0}")]
    Encoding(#[source] Utf8Error),
    /// The engine exited at startup.
    #[error("the engine stopped before it was made")]
    Stopped(#[source] std::sync::mpsc::RecvError),
    /// The trace thread panicked.
    #[error("the trace writer panicked")]
    Writer,
    /// The engine thread unwound.
    #[error("the engine panicked")]
    Panicked,
    /// Engine creation failed.
    #[error("{0}")]
    Startup(#[source] Arc<Failure>),
}

/// A failed command releases its peers before returning its original failure.
#[derive(Debug, thiserror::Error)]
#[error("the command was aborted")]
pub struct Aborted;
