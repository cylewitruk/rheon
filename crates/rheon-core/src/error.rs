//! Execution failures and their effect on the engine.

use std::{error, fmt, io, ops::Range, sync::Arc};

/// Result with [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A concrete implementation's error, boxed only at the execution boundary.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Cause(#[source] Box<dyn error::Error + Send + Sync>);

impl Cause {
    /// Keep the original typed error at an execution boundary.
    pub fn new(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self(Box::new(source))
    }
}

/// The first operation failure and a distinct failure that prevents reuse.
#[derive(Debug, thiserror::Error)]
#[error("{first}")]
pub struct Combined {
    #[source]
    first: Arc<Error>,
    fault: Arc<Error>,
}

/// Failure of one exchange or of the link required for subsequent work.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    /// Only this request failed. The peer's diagnostic is opaque.
    #[error("peer refused the request: {0}")]
    Rejected(String),
    /// The transport isolates any late reply.
    #[error("deadline passed: {0}")]
    Deadline(#[source] Cause),
    /// The endpoint was deliberately stopped.
    #[error("the link was stopped")]
    Stopped,
    /// A deadline ended the required channel or group.
    #[error("link lost on deadline: {0}")]
    DeadlineLost(#[source] Cause),
    /// The peer or a required channel is permanently unavailable.
    #[error("lost the link to a peer: {0}")]
    Lost(#[source] Cause),
}

impl TransportError {
    /// Whether this link can no longer carry another exchange.
    pub const fn is_lost(&self) -> bool {
        match self {
            Self::Rejected(_) | Self::Deadline(_) => false,
            Self::Stopped | Self::DeadlineLost(_) | Self::Lost(_) => true,
        }
    }
}

/// The resource that must become available before the operation can proceed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resource {
    /// A sequence with staged or retiring work.
    Sequence,
    /// A staged sequence with work still outstanding at publication.
    Staged(usize),
    /// An expert slot held by a fill, a lease or outstanding work.
    Slot(u32),
    /// The store has no reusable slot for a demand.
    ExpertStore,
    /// The requested aligned interval of host memory overlaps a live handle.
    Range(Range<usize>),
}

impl fmt::Display for Resource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence => f.write_str("sequence"),
            Self::Staged(index) => write!(f, "staged sequence {index}"),
            Self::Slot(slot) => write!(f, "slot {slot}"),
            Self::ExpertStore => f.write_str("expert store"),
            Self::Range(range) => write!(f, "range {range:?}"),
        }
    }
}

/// Errors raised by rheon crates.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The request is not valid in the current state.
    #[error("{0}")]
    Request(#[source] Cause),
    /// A violated execution contract with no uncertain publication.
    #[error("{0}")]
    Contract(#[source] Cause),
    /// An operand or buffer does not have the required shape.
    #[error("shape mismatch: {0}")]
    Mismatch(#[source] Cause),
    /// The requested capability is unavailable.
    #[error("unsupported: {0}")]
    Capability(#[source] Cause),
    /// The backend or model does not support the requested operation.
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
    /// Invalid model or engine configuration.
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    /// Buffer sizes or shapes don't fit the operation.
    #[error("shape mismatch: {0}")]
    Shape(String),
    /// A slot has no expert assigned.
    #[error("slot {0} has no expert assigned")]
    Unassigned(u32),
    /// A slot is being filled or leased, or a sequence has outstanding steps.
    #[error("resource is in use: {0}")]
    Pinned(Resource),
    /// An unfinished step still holds the sequence.
    #[error("sequence is busy")]
    Busy,
    /// A completion's producer was dropped before resolving it.
    #[error("completion abandoned by its producer")]
    Abandoned,
    /// Work this depended on failed.
    #[error("upstream failure: {0}")]
    Upstream(#[source] Arc<Error>),
    /// A backend failure, described by the backend.
    #[error("backend error: {0}")]
    Backend(String),
    /// A request, channel or collective failed.
    #[error(transparent)]
    Transport(#[from] TransportError),
    /// A failure in a numbered layer.
    #[error("layer {layer}: {source}")]
    Layer {
        /// Layer named by the model.
        layer: u16,
        /// The underlying failure, including any permanent fault.
        #[source]
        source: Box<Error>,
    },
    /// A failure involving a particular rank.
    #[error("rank {rank}: {operation}: {source}")]
    Rank {
        /// The other end of the exchange.
        rank: usize,
        /// Which operation failed, for diagnostics.
        operation: &'static str,
        /// The original failure, including any permanent fault.
        #[source]
        source: Box<Error>,
    },
    /// An I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// The operation failed, leaving the backend usable.
    #[error("backend error: {0}")]
    Operation(#[source] Cause),
    /// A required device is permanently unavailable.
    #[error("device lost: {0}")]
    DeviceLost(#[source] Cause),
    /// A required queue worker is gone.
    #[error("queue worker lost")]
    WorkerLost,
    /// A panic while releasing a batch left resource ownership uncertain.
    #[error("a batch panicked while unpinning")]
    UnpinPanic,
    /// Committed state can no longer be trusted.
    #[error("engine state uncertain: {0}")]
    Integrity(#[source] Cause),
    /// The operation and the engine failed for different reasons.
    #[error(transparent)]
    Combined(Combined),
    /// A prior fault prevents further mutation.
    #[error("engine faulted: {0}")]
    Faulted(#[source] Arc<Error>),
}

impl Error {
    /// A request the engine refuses without changing its health.
    pub fn request(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Request(Cause::new(source))
    }

    /// An operand has the wrong dimensions, type or extent.
    pub fn mismatch(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Mismatch(Cause::new(source))
    }

    /// A capability is unavailable for this operation.
    pub fn capability(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Capability(Cause::new(source))
    }

    /// A broken contract for which committed state is still known.
    pub fn contract(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Contract(Cause::new(source))
    }

    /// An implementation failure confined to this operation.
    pub fn backend(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Operation(Cause::new(source))
    }

    /// Permanent loss of a required device.
    pub fn device_lost(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::DeviceLost(Cause::new(source))
    }

    /// A failure after which state integrity cannot be established.
    pub fn integrity(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Integrity(Cause::new(source))
    }

    /// Permanent loss of a required link.
    pub fn link_lost(source: impl error::Error + Send + Sync + 'static) -> Self {
        TransportError::Lost(Cause::new(source)).into()
    }

    /// Attach the model's layer number without changing the effect on engine health.
    #[must_use]
    pub fn at_layer(self, layer: u16) -> Self {
        Self::Layer {
            layer,
            source: Box::new(self),
        }
    }

    /// The operation error, irrespective of upstream and aggregation wrappers.
    pub fn primary(&self) -> &Self {
        match self {
            Self::Upstream(error) => error.primary(),
            Self::Rank { source, .. } | Self::Layer { source, .. } => source.primary(),
            Self::Combined(errors) => errors.first.primary(),
            _ => self,
        }
    }

    /// The cause that prevents further use, independent of the operation error.
    pub fn fault(&self) -> Option<&Self> {
        match self {
            Self::Request(_)
            | Self::Contract(_)
            | Self::Mismatch(_)
            | Self::Capability(_)
            | Self::Unsupported(_)
            | Self::InvalidConfig(_)
            | Self::Shape(_)
            | Self::Unassigned(_)
            | Self::Pinned(_)
            | Self::Busy
            | Self::Abandoned
            | Self::Backend(_)
            | Self::Io(_)
            | Self::Operation(_) => None,
            Self::Transport(error) => error.is_lost().then_some(self),
            Self::Rank { source, .. } | Self::Layer { source, .. } => source.fault(),
            Self::WorkerLost | Self::DeviceLost(_) | Self::UnpinPanic | Self::Integrity(_) => {
                Some(self)
            }
            Self::Upstream(error) => error.fault(),
            Self::Combined(errors) => errors.fault.fault(),
            Self::Faulted(error) => Some(error.fault().unwrap_or(error)),
        }
    }

    /// Shares the original fault rather than an intervening completion.
    pub fn shared_fault(self: &Arc<Self>) -> Option<Arc<Self>> {
        match self.as_ref() {
            Self::Upstream(error) => error.shared_fault(),
            Self::Combined(errors) => Some(Arc::clone(&errors.fault)),
            Self::Faulted(error) => Some(Arc::clone(error)),
            error => error.fault().map(|_| Arc::clone(self)),
        }
    }

    /// Keep the first diagnostic and any permanent failure discovered later.
    #[must_use]
    pub fn followed_by(self, later: Self) -> Self {
        if self.fault().is_none()
            && let Some(fault) = Arc::new(later).shared_fault()
        {
            return Self::Combined(Combined {
                first: Arc::new(self),
                fault,
            });
        }
        self
    }

    /// Whether a required link was lost, including upstream.
    pub fn is_lost(&self) -> bool {
        matches!(self.primary(), Self::Transport(error) if error.is_lost())
            || matches!(self.fault(), Some(Self::Transport(error)) if error.is_lost())
    }
}

/// Reduces failures by operation order and, independently, by observation order.
#[derive(Debug, Default)]
pub struct Failures {
    first: Option<(usize, Arc<Error>)>,
    fault: Option<Arc<Error>>,
}

impl Failures {
    /// Ties at the same position keep the first observed failure.
    pub fn record(&mut self, at: usize, error: Arc<Error>) {
        if self.fault.is_none() {
            self.fault = error.shared_fault();
        }
        if self
            .first
            .as_ref()
            .is_none_or(|(earliest, _)| at < *earliest)
        {
            self.first = Some((at, error));
        }
    }

    /// Keeps the original shared error unless two different causes must travel together.
    pub fn into_error(self) -> Option<Arc<Error>> {
        let (_, first) = self.first?;
        if let Some(fault) = self.fault
            && !first
                .shared_fault()
                .is_some_and(|cause| Arc::ptr_eq(&cause, &fault))
        {
            return Some(Arc::new(Error::Combined(Combined { first, fault })));
        }
        Some(first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_link_loss_survives_an_earlier_observed_worker_fault() {
        let mut failures = Failures::default();
        failures.record(1, Arc::new(Error::WorkerLost));
        failures.record(0, Arc::new(Error::link_lost(io::Error::other("gone"))));
        let result = Error::Upstream(failures.into_error().unwrap());
        assert!(result.is_lost());
        std::assert_matches!(result.fault(), Some(Error::WorkerLost));
    }

    #[test]
    fn a_lost_peer_is_seen_through_the_failures_it_caused() {
        let lost = Arc::new(Error::link_lost(io::Error::other("gone")));
        assert!(Error::Upstream(Arc::new(Error::Upstream(lost))).is_lost());
        assert!(
            !Error::Upstream(Arc::new(TransportError::Rejected("gone".into()).into())).is_lost()
        );
    }
}
