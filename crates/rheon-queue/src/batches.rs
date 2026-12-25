//! Device batches of commands and waits, without host checks.

use std::{convert::Infallible, sync::Arc};

use rheon_core::{
    Backend, BatchId, Lease, QueueId, Result, backend,
    host::{Completion, Signal},
};

use crate::{
    device,
    kept::Kept,
    worker::{Commits, HandOver, Step},
};

/// What a batch holds until it resolves.
type Pins<B> = (Vec<Lease<B>>, Kept);

/// Commands and leases recorded for one commit.
pub struct Batch<B: Backend, C> {
    id: BatchId,
    steps: Vec<Step<C>>,
    leases: Vec<Lease<B>>,
    kept: Kept,
}

impl<B: Backend, C> Batch<B, C> {
    /// Append a device command after the batch's earlier commands and waits.
    pub fn launch(&mut self, command: C) {
        self.steps.push(Step::Run(command));
    }
}

impl<B: Backend<Completion = Completion, Signal = Signal>, C: Send + 'static> backend::Batch<B>
    for Batch<B, C>
{
    fn id(&self) -> BatchId {
        self.id
    }

    fn wait(&mut self, completion: &Completion) {
        self.steps.push(Step::Wait(completion.clone()));
    }

    fn hand_over(&mut self, work: impl FnOnce(Result<()>, Signal) + Send + 'static) -> Completion {
        let (work, done) = HandOver::new(work);
        self.steps.push(Step::HandOver(work));
        done
    }

    fn retain(&mut self, lease: Lease<B>) {
        self.leases.push(lease);
    }

    /// Kept until the device has finished all of the batch, or it has failed.
    fn keep(&mut self, value: impl Send + 'static) {
        self.kept.0.push(Box::new(value));
    }

    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (steps, leases, kept) = (self.steps.len(), self.leases.len(), self.kept.0.len());
        let done = record(self);
        if done.is_err() {
            self.steps.truncate(steps);
            self.leases.truncate(leases);
            self.kept.0.truncate(kept);
        }
        done
    }
}

/// A queue whose worker resolves host completions in submission order.
#[derive(Debug)]
pub struct Queue<B: Backend, C> {
    id: QueueId,
    commits: Commits<C, Infallible, Pins<B>>,
}

impl<B: Backend, C> Queue<B, C> {
    /// Start a stream worker and completer, sleeping on an empty queue.
    ///
    /// # Errors
    ///
    /// If either thread cannot start or bind its device.
    pub fn spawn<S: device::Stream>(stream: Arc<S>, names: [&str; 2]) -> Result<Self>
    where
        C: device::Command<S>,
    {
        let commits = device::spawn(stream, names)?;
        Ok(Self {
            id: QueueId::unique(),
            commits,
        })
    }
}

impl<B: Backend<Batch = Batch<B, C>, Completion = Completion, Signal = Signal>, C: Send + 'static>
    backend::Queue<B> for Queue<B, C>
{
    fn id(&self) -> QueueId {
        self.id
    }

    fn batch(&self) -> Batch<B, C> {
        Batch {
            id: BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
            kept: Kept::default(),
        }
    }

    fn commit(&self, batch: Batch<B, C>) -> Completion {
        let Batch {
            id,
            steps,
            leases,
            kept,
        } = batch;
        self.commits.commit(id, steps, (leases, kept))
    }
}
