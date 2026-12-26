use std::{io, sync::Arc, time::Duration};

use crate::MissingHost;

/// Why hosts don't come together, or don't stay so. One of them is told on every host, so it can be cloned.
#[derive(Clone, Debug, thiserror::Error)]
pub enum JoinError {
    /// The leader can't listen.
    #[error("listening at {at}: {source}")]
    Listen {
        /// Where.
        at: String,
        /// Why not.
        source: Arc<io::Error>,
    },
    /// Nobody answered before the deadline.
    #[error("nobody listens at {at}: {source}")]
    Unanswered {
        /// Where a leader was looked for.
        at: String,
        /// What came of trying last.
        source: Arc<io::Error>,
    },
    /// This host has no thread for hearing the leader.
    #[error("hearing the leader: {0}")]
    Thread(Arc<io::Error>),
    /// This host was stopped ([`Stopper`](super::Stopper)).
    #[error("it was stopped")]
    Stopped,
    /// Hosts that the leader needs didn't come before the deadline.
    #[error("still waiting for {}", waited(.0))]
    Missing(Vec<MissingHost>),
    /// The other end wants nothing of this host, or of what it asked for.
    #[error("refused: {0}")]
    Refused(String),
    /// The other end isn't rheon's, or speaks otherwise.
    #[error("{0} isn't a rheon host of this version")]
    Foreign(String),
    /// A host failed, and said why.
    #[error("host {host} failed: {why}")]
    Failed {
        /// The host.
        host: String,
        /// Why.
        why: String,
    },
    /// A host went without a word.
    #[error("host {host} has gone: {source}")]
    Gone {
        /// The host.
        host: String,
        /// What came of its connection.
        source: Arc<io::Error>,
    },
    /// A host is connected, and says nothing any more.
    #[error("host {host} has said nothing for {after:?}")]
    Silent {
        /// The host.
        host: String,
        /// For how long.
        after: Duration,
    },
    /// Something didn't come before its deadline.
    #[error("{0} didn't come in time")]
    Late(String),
    /// A host is done with the start, and has nothing more to tell.
    #[error("host {0} is done with the start")]
    Done(String),
    /// A host that isn't in this start, or that this one isn't connected to.
    #[error("host {0} isn't one to talk to here")]
    Unknown(String),
    /// Two hosts describe themselves in ways that don't go together.
    #[error(transparent)]
    Topology(Arc<crate::Error>),
}

/// Which host `error` is a failure of, if it isn't the one called `own`, and why, for others to hear.
pub fn told(error: &JoinError, own: &str) -> (String, String) {
    match error {
        JoinError::Failed { host, why } => (host.clone(), why.clone()),
        JoinError::Gone { host, source } => (host.clone(), format!("it has gone: {source}")),
        JoinError::Silent { host, after } => {
            let why = format!("it has said nothing for {after:?}");
            (host.clone(), why)
        }
        other => (own.to_owned(), other.to_string()),
    }
}

/// Who is waited for, and by whose port.
fn waited(missing: &[MissingHost]) -> String {
    let hosts = missing.iter().map(|MissingHost { host, by }| match by {
        Some(port) => format!("{host}, which {port} leads to"),
        None => host.clone(),
    });
    hosts.collect::<Vec<_>>().join("; ")
}

impl From<crate::Error> for JoinError {
    fn from(error: crate::Error) -> Self {
        Self::Topology(Arc::new(error))
    }
}
