//! Benchmark configuration, process, protocol and run failures.

use std::{
    ffi::OsString,
    fmt, io,
    path::{Path, PathBuf},
    process::ExitStatus,
    string::FromUtf8Error,
    sync::Arc,
    time::Duration,
};

use crate::protocol::{Reply, Samples};
use serde_json::Value;

/// A benchmark operation or a narrower result used by the protocol.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A child program and its arguments, excluding its environment.
#[derive(Debug)]
pub struct Invocation {
    /// Program as given to the operating system.
    pub program: OsString,
    /// Arguments in execution order.
    pub arguments: Box<[OsString]>,
}

impl fmt::Display for Invocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.program.display())?;
        for argument in &self.arguments {
            write!(f, " {}", argument.display())?;
        }
        Ok(())
    }
}

/// The boundary of a benchmark command.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Loading settings failed.
    #[error("{0}")]
    Settings(#[from] rheon_settings::Error),
    /// The selected benchmark is invalid.
    #[error("{0}")]
    Config(#[from] ConfigError),
    /// Starting or waiting for a process failed.
    #[error("{0}")]
    Process(#[from] ProcessError),
    /// The run or its stored results are inconsistent.
    #[error("{0}")]
    Run(#[from] RunError),
    /// A protocol operation failed without a running engine.
    #[error("{0}")]
    Protocol(#[from] ProtocolError),
    /// The running engine failed to answer.
    #[error("{source}{prefix}{stderr}",prefix=separator(.stderr))]
    Exchange {
        /// Program and arguments used by the driver.
        command: Arc<Invocation>,
        /// Exit status if already available.
        status: Option<ExitStatus>,
        /// Diagnostic tail of standard error.
        stderr: String,
        /// Protocol failure.
        source: Box<ProtocolError>,
    },
    /// A file operation failed.
    #[error("{}: {source}", .path.display())]
    File {
        /// Affected file or directory.
        path: PathBuf,
        /// File system error.
        source: io::Error,
    },
    /// A JSON file could not be decoded or encoded.
    #[error("{}: {source}", .path.display())]
    Document {
        /// Affected document.
        path: PathBuf,
        /// JSON error.
        source: serde_json::Error,
    },
    /// Reading or writing a stream failed.
    #[error("{0}")]
    Io(#[from] io::Error),
    /// Conversion to or from JSON failed.
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    /// Formatting a report failed.
    #[error("formatting report: {0}")]
    Report(#[from] fmt::Error),
    /// Termination handler installation failed.
    #[error("installing termination handler: {0}")]
    Signal(#[from] ctrlc::Error),
}

/// Keep the path on an I/O error.
pub fn file(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    |source| Error::File {
        path: path.to_owned(),
        source,
    }
}

/// Keep the path on a document error.
pub fn document(path: &Path) -> impl FnOnce(serde_json::Error) -> Error + '_ {
    |source| Error::Document {
        path: path.to_owned(),
        source,
    }
}

/// A benchmark or sweep setting is invalid.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Comparison references an unknown engine.
    #[error("no engine is called {0:?}")]
    Engine(String),
    /// Required time saving is not a fraction.
    #[error("{0} isn't a share of the time")]
    Worth(f64),
    /// Sample counts cannot be run.
    #[error("case {case:?} can't have {samples:?}")]
    Samples {
        /// Case name.
        case: String,
        /// Requested samples.
        samples: Samples,
    },
    /// Requested output IDs repeat or fall outside the case.
    #[error("case {case:?} can't keep samples {ids:?} of {total}")]
    Keep {
        /// Case name.
        case: String,
        /// Requested samples.
        ids: Vec<usize>,
        /// Available samples.
        total: usize,
    },
    /// Two names coincide after expanding sweeps.
    #[error("two cases are called {0:?}")]
    Duplicate(String),
    /// An override refers to a missing field.
    #[error("case {case:?} has no {path}")]
    Missing {
        /// Case name.
        case: String,
        /// Override key.
        path: String,
    },
    /// A swept setting could not be decoded.
    #[error("{path} = {value}: {source}")]
    Override {
        /// Override key.
        path: String,
        /// Supplied value.
        value: Box<Value>,
        /// Decoder error.
        source: serde_json::Error,
    },
}

/// A child process could not run to completion.
#[derive(Debug, thiserror::Error)]
pub enum ProcessError {
    /// No executable was specified.
    #[error("an empty command")]
    Empty,
    /// Process creation was stopped.
    #[error("everything was stopped")]
    Stopped,
    /// The child failed to start.
    #[error("{command}: {source}")]
    Spawn {
        /// Executable and arguments.
        command: Arc<Invocation>,
        /// Spawn failure.
        source: io::Error,
    },
    /// A pipe was not available.
    #[error("a program without its pipes")]
    Pipes,
    /// The exit status could not be read.
    #[error("waiting for {command}: {source}")]
    Wait {
        /// Executable and arguments.
        command: Arc<Invocation>,
        /// Process error.
        source: io::Error,
    },
    /// The child did not finish within its budget.
    #[error("it didn't end in time ({command}){prefix}{stderr}",prefix=separator(.stderr))]
    Timeout {
        /// Executable and arguments.
        command: Arc<Invocation>,
        /// Time allowed.
        timeout: Duration,
        /// Diagnostic tail.
        stderr: String,
    },
    /// The child exited unsuccessfully.
    #[error("it failed ({command}, {status}){prefix}{stderr}",prefix=separator(.stderr))]
    Exit {
        /// Executable and arguments.
        command: Arc<Invocation>,
        /// Native exit status.
        status: ExitStatus,
        /// Diagnostic tail.
        stderr: String,
    },
    /// A child output pipe failed.
    #[error("reading {command}: {source}")]
    Read {
        /// Executable and arguments.
        command: Arc<Invocation>,
        /// Read error.
        source: io::Error,
    },
    /// The output reader disconnected.
    #[error("output reader for {0} stopped")]
    Reader(Arc<Invocation>),
}

/// An engine request or reply failed.
#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    /// The engine could not encode its response.
    #[error("encoding an answer: {0}")]
    Encode(#[source] serde_json::Error),
    /// Reading a line failed.
    #[error("reading a protocol line: {0}")]
    Read(#[source] io::Error),
    /// Writing a request failed.
    #[error("writing a protocol line: {0}")]
    Write(#[source] io::Error),
    /// A reply is not UTF-8.
    #[error("an answer that isn't text: {0}")]
    Text(#[source] FromUtf8Error),
    /// The reply lacked a newline.
    #[error("an answer without an end")]
    Unterminated,
    /// The child closed its stream.
    #[error("the engine has ended")]
    Ended,
    /// No request was pending.
    #[error("it answered what nobody asked")]
    Unsolicited,
    /// The reply deadline elapsed.
    #[error("no answer in time")]
    Timeout(Duration),
    /// The remote peer explicitly failed the request.
    #[error("{0}")]
    Failed(String),
    /// The engine declined to run this case.
    #[error("{0}")]
    NotRun(String),
    /// A request could not be encoded or decoded.
    #[error("invalid request: {0}")]
    Request(#[source] serde_json::Error),
    /// A reply could not be encoded or decoded.
    #[error("an answer that can't be read: {0}")]
    Answer(#[source] serde_json::Error),
    /// The checker returned an invalid verdict.
    #[error("a verdict that can't be read: {0}")]
    Verdict(#[source] serde_json::Error),
    /// The reply did not match the request.
    #[error("an unexpected answer: {0:?}")]
    Unexpected(Box<Reply>),
}

/// The run, its inputs or its results cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// Stored results have an unsupported version.
    #[error("files of version {actual}, not {expected}")]
    Version {
        /// Version field.
        actual: Value,
        /// Supported version.
        expected: u32,
    },
    /// The host load exceeds the selected limit.
    #[error("the host is busy: a load of {load}, above {max}")]
    Busy {
        /// Reported load.
        load: f64,
        /// Configured maximum.
        max: f64,
    },
    /// No load measurement is available.
    #[error("the host doesn't say how busy it is")]
    Load,
    /// The engine returned the wrong set of outputs.
    #[error("outputs of samples {actual:?}, not {expected:?}")]
    Outputs {
        /// Returned sample IDs.
        actual: Vec<usize>,
        /// Requested sample IDs.
        expected: Vec<usize>,
    },
    /// The reported output file is missing.
    #[error("no output in {}", .0.display())]
    Missing(PathBuf),
    /// A timed engine differs from its checked configuration.
    #[error("it isn't, or doesn't run, what was checked")]
    Changed,
    /// A timed run returned unexpected sample IDs.
    #[error("{actual} samples that aren't the {expected} asked for")]
    Samples {
        /// Returned count.
        actual: usize,
        /// Requested count.
        expected: usize,
    },
    /// The stored inputs changed.
    #[error("the inputs in {} have changed",.0.display())]
    Inputs(PathBuf),
    /// No staging directory was available.
    #[error("no folder is free")]
    Folder,
}

/// Introduce stderr only when the program supplied diagnostics.
fn separator(stderr: &str) -> &'static str {
    if stderr.is_empty() { "" } else { ". It said: " }
}
