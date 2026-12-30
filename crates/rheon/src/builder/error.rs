//! Failures before an engine is ready.

use std::{io, path::PathBuf};

use crate::ranks::RoutingError;
use rheon_core::{Error, error::Cause};
use rheon_devices::DevicesError;

use super::{network::StartError, parts::ExpertError, placement::PlacementError};

/// The result of assembling an engine.
pub type BuildResult<T> = Result<T, BuildError>;

/// Failures assembling a model, its backend and its peers.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    /// The assignment of experts to ranks was invalid.
    #[error("{0}")]
    Placement(#[from] PlacementError),
    /// The checkpoint could not be read.
    #[error("{0}")]
    Checkpoint(#[from] rheon_weights_safetensors::Error),
    /// Model selection failed.
    #[error("{0}")]
    Model(#[from] ModelError),
    /// Scheduler settings were invalid.
    #[error("{0}")]
    Scheduler(#[from] rheon_sched_single::SettingsError),
    /// The store could not be prepared.
    #[error("{0}")]
    Store(#[from] StoreError),
    /// The template or tokenizer could not be prepared.
    #[error("{0}")]
    Text(#[from] TextError),
    /// The chosen expert implementation could not run the model.
    #[error("{0}")]
    Expert(#[from] ExpertError),
    /// A device couldn't be used as it was described, such as one whose GPU isn't there.
    #[error("{0}")]
    Device(#[from] DevicesError),
    /// An exchange during setup failed with its peer context.
    #[error("{0}")]
    Rank(#[source] Error),
    /// A start over several hosts was lost, for what this host saw or heard of first.
    #[error("{0}")]
    Start(#[from] StartError),
    /// Other ranks provide experts only over links to them.
    #[error("`LinkedExperts::over` was given no link: a rank that runs alone has no `provided_by`")]
    NoLinks,
    /// Tables on disk need a model folder.
    #[error("tables on disk are read from the files of a folder, which these tensors have none of")]
    TablesWithoutFolder,
    /// A component returned an execution error during construction.
    #[error("{0}")]
    Component(#[source] Error),
}

impl BuildError {
    /// Whether a link to another host was lost.
    pub fn is_lost(&self) -> bool {
        matches!(self, Self::Component(error) | Self::Rank(error) if error.is_lost())
    }
}

impl From<RoutingError> for BuildError {
    fn from(error: RoutingError) -> Self {
        match error {
            RoutingError::Scheduler(settings) => Self::Scheduler(settings),
            RoutingError::Component(error) => error.into(),
        }
    }
}

impl From<Error> for BuildError {
    fn from(source: Error) -> Self {
        match source {
            Error::Rank { .. } => Self::Rank(source),
            Error::Request(cause) => match cause.downcast() {
                Ok(device) => Self::Device(device),
                Err(cause) => Self::Component(Error::Request(cause)),
            },
            _ => Self::Component(source),
        }
    }
}

/// The serving callback uses the transport's execution contract. Preserve a component's fault classification.
pub fn serving_failure(error: BuildError) -> Error {
    match error {
        BuildError::Component(source) | BuildError::Rank(source) => source,
        BuildError::Device(source) => Error::request(source),
        other => Error::request(other),
    }
}

/// Model detection and configuration failures.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// A model's sizes differ from the named release.
    #[error("not {model}: its {name} is {release}, and this config's {config}")]
    Size {
        /// Release name.
        model: &'static str,
        /// Dimension being checked.
        name: &'static str,
        /// Expected size.
        release: usize,
        /// Configured size.
        config: usize,
    },
    /// The model needs tokenizer data to assemble its layers.
    #[error("{model}'s spec reads {path:?}: {source}")]
    Tokenizer {
        /// Family name.
        model: &'static str,
        /// Tokenizer location.
        path: PathBuf,
        /// Tokenizer failure.
        source: rheon_tokens::Error,
    },
    /// Only one folder can be migrated at a time.
    #[error(
        "experts in a folder of their own can't yet be migrated with the model's other weights"
    )]
    SeparateExperts,
    /// The selected folder has an invalid settings document.
    #[error("{0}")]
    Document(#[from] rheon_sample::SettingsFileError),
    /// The configuration file could not be read.
    #[error("{path:?}: {source}")]
    Read {
        /// Source path.
        path: PathBuf,
        /// Original I/O failure.
        source: io::Error,
    },
    /// The configuration document is malformed.
    #[error("{path:?}: {source}")]
    Json {
        /// Source path.
        path: PathBuf,
        /// Original JSON failure.
        source: serde_json::Error,
    },
    /// A family parser refused the document.
    #[error("{path:?}: {family}'s config: {source}")]
    Family {
        /// Source path.
        path: PathBuf,
        /// Family name.
        family: &'static str,
        /// Original architecture error.
        source: Cause,
    },
    /// The requested family is not available.
    #[error("a family {name:?} isn't built in: {available}")]
    Unknown {
        /// Requested family.
        name: String,
        /// Built-in families.
        available: String,
    },
    /// No built-in family recognized the tags.
    #[error(
        "{path:?}: tagged {tag} (`text_config`: {text}), which no family built in is ({available}). `--family` names one"
    )]
    Tags {
        /// Source path.
        path: PathBuf,
        /// Top-level model type.
        tag: Box<serde_json::Value>,
        /// Nested text model type.
        text: Box<serde_json::Value>,
        /// Built-in families.
        available: String,
    },
    /// No model supports the parsed document.
    #[error("{0:?}: no model of the family loads this config")]
    Unsupported(PathBuf),
    /// Several models match.
    #[error("{path:?}: more than one model: {models:?}")]
    Ambiguous {
        /// Source path.
        path: PathBuf,
        /// Matching models.
        models: Vec<&'static str>,
    },
    /// The folder lacks a configuration.
    #[error("{0:?} has no config.json")]
    Missing(PathBuf),
    /// The supplied configuration cannot be compared with the document.
    #[error("{0}. Use `override_config` to supply the config instead")]
    Given(#[source] Box<ModelError>),
    /// The supplied configuration disagrees with the file.
    #[error(
        "the config given isn't what {0:?}'s config.json reads as. `override_config` takes one that differs"
    )]
    Conflict(PathBuf),
    /// The model does not read a separate expert folder.
    #[error("{0} reads no folder of experts of their own")]
    ExpertFolder(&'static str),
    /// A model rejected the selected configuration.
    #[error("{model}: {source}")]
    Validation {
        /// Model name.
        model: &'static str,
        /// Original execution failure.
        source: Error,
    },
}

/// Store creation and recording failures.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// A disk store has no folder.
    #[error(
        "experts read from disks need a folder. Use `EqualSlots::default().read_by(Given)` to read the supplied tensors"
    )]
    Folder,
    /// Slots of a few sizes have none, or more bytes than there can be.
    #[error(
        "slots of a few sizes need sizes that memory can hold: `store.sizes = [{{ kib = 7680, slots = 500 }}, …]`"
    )]
    SlotSizes,
    /// Issued loads have not settled.
    #[error("loads were still under way after {0:?}. The recording isn't saved")]
    Unsettled(std::time::Duration),
    /// The recording file could not be created.
    #[error("creating {path:?}: {source}")]
    Create {
        /// Source path.
        path: PathBuf,
        /// Original I/O failure.
        source: io::Error,
    },
    /// The recording could not be written or flushed.
    #[error("writing {path:?}: {source}")]
    Write {
        /// Source path.
        path: PathBuf,
        /// Original I/O failure.
        source: io::Error,
    },
    /// A serving rank has no store.
    #[error("no store")]
    Missing,
}

/// Template and tokenizer setup failures.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    /// A chat format could not be loaded.
    #[error(
        "{model}'s chat format in {path:?}: {source}. Text without a template takes the raw path (`with_tokenizer`)"
    )]
    Format {
        /// Model name.
        model: &'static str,
        /// Source path.
        path: PathBuf,
        /// Template error.
        source: rheon_chat::Error,
    },
    /// The tokenizer or its defaults could not be loaded.
    #[error("{model}'s tokenizer in {path:?}: {source}")]
    Tokenizer {
        /// Model name.
        model: &'static str,
        /// Source path.
        path: PathBuf,
        /// Tokenizer error.
        source: rheon_chat::Error,
    },
    /// The model and template have different end tokens.
    #[error("the engine ends at {engine:?}, and the chat format in {path:?} at {format:?}")]
    Ends {
        /// Source path.
        path: PathBuf,
        /// Engine end tokens.
        engine: Vec<u32>,
        /// Template end tokens.
        format: Vec<u32>,
    },
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, io};

    use rheon_core::Error;
    use rheon_parallel_expert::of_rank;

    use super::{BuildError, serving_failure};

    /// Setup on a serving rank must not turn a lost device or peer into a request refusal.
    #[test]
    fn serving_keeps_component_faults() {
        let device = Error::device_lost(io::Error::from(io::ErrorKind::NotConnected));
        let local = serving_failure(BuildError::from(device));
        assert_matches!(local.fault(), Some(Error::DeviceLost(_)));

        let peer = of_rank(
            3,
            "connect",
            Error::link_lost(io::Error::from(io::ErrorKind::BrokenPipe)),
        );
        let remote = serving_failure(BuildError::from(peer));
        assert!(remote.is_lost());
        assert_matches!(remote, Error::Rank { rank: 3, .. });
    }
}
