//! Errors.

use std::{error, fmt, io, sync::Arc};

/// Result with [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors raised by rheon crates.
#[derive(Debug)]
pub enum Error {
    /// The backend or model does not support the requested operation.
    Unsupported(&'static str),
    /// Invalid model or engine configuration.
    InvalidConfig(String),
    /// Buffer sizes or shapes don't fit the operation.
    Shape(String),
    /// A slot has no expert assigned.
    Unassigned,
    /// The resource is in use: a slot being filled or leased, or a sequence with outstanding steps.
    Pinned,
    /// A completion's producer was dropped before resolving it.
    Abandoned,
    /// Work this depended on failed.
    Upstream(Arc<Error>),
    /// A backend failure, described by the backend.
    Backend(String),
    /// The link to a peer the engine needs has stopped for good, so the engine can't run again.
    Lost(String),
    /// An I/O failure.
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::Shape(msg) => write!(f, "shape mismatch: {msg}"),
            Self::Unassigned => f.write_str("slot has no expert assigned"),
            Self::Pinned => f.write_str("resource is in use"),
            Self::Abandoned => f.write_str("completion abandoned by its producer"),
            Self::Upstream(err) => write!(f, "upstream failure: {err}"),
            Self::Backend(msg) => write!(f, "backend error: {msg}"),
            Self::Lost(msg) => write!(f, "lost the link to a peer: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl Error {
    /// Whether this is [`Lost`](Self::Lost), itself or as the failure upstream of it.
    pub fn is_lost(&self) -> bool {
        match self {
            Self::Lost(_) => true,
            Self::Upstream(error) => error.is_lost(),
            _ => false,
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Upstream(err) => Some(err.as_ref()),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_peer_is_seen_through_the_failures_it_caused() {
        let lost = Arc::new(Error::Lost("gone".into()));
        assert!(Error::Upstream(Arc::new(Error::Upstream(lost))).is_lost());
        assert!(!Error::Upstream(Arc::new(Error::Backend("gone".into()))).is_lost());
    }
}
