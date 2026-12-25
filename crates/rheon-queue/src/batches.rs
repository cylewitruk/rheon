//! Device batches of commands and waits, with optional host checks.

use std::{convert::Infallible, sync::Arc};

use rheon_core::{
    Backend, BatchId, Lease, QueueId, Result, backend,
    host::{Completion, Signal},
};

use crate::{
    device,
    kept::Kept,
    worker::{Commits, HandOver, HostCheck, Step},
};

/// What a batch holds until it resolves.
type Pins<B> = (Vec<Lease<B>>, Kept);

/// Commands and leases recorded for one commit.
pub struct Batch<B: Backend, C, K = Infallible> {
    id: BatchId,
    steps: Vec<Step<C, K>>,
    leases: Vec<Lease<B>>,
    kept: Kept,
}

impl<B: Backend, C, K> Batch<B, C, K> {
    /// Run a check after earlier commands have completed and released their memory.
    pub fn check(&mut self, check: K) {
        self.steps.push(Step::Check(check));
    }

    /// Append a device command after the batch's earlier commands and waits.
    pub fn launch(&mut self, command: C) {
        self.steps.push(Step::Run(command));
    }
}

impl<B: Backend<Completion = Completion, Signal = Signal>, C: Send + 'static, K: Send + 'static>
    backend::Batch<B> for Batch<B, C, K>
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
pub struct Queue<B: Backend, C, K = Infallible> {
    id: QueueId,
    commits: Commits<C, K, Pins<B>>,
}

impl<B: Backend, C, K> Queue<B, C, K> {
    /// Start a stream worker and completer, sleeping on an empty queue.
    ///
    /// # Errors
    ///
    /// If either thread cannot start or bind its device.
    pub fn spawn<S: device::Stream>(stream: Arc<S>, names: [&str; 2]) -> Result<Self>
    where
        C: device::Command<S>,
        K: HostCheck + Send + 'static,
    {
        let commits = device::spawn(stream, names)?;
        Ok(Self {
            id: QueueId::unique(),
            commits,
        })
    }
}

impl<
    B: Backend<Batch = Batch<B, C, K>, Completion = Completion, Signal = Signal>,
    C: Send + 'static,
    K: Send + 'static,
> backend::Queue<B> for Queue<B, C, K>
{
    fn id(&self) -> QueueId {
        self.id
    }

    fn batch(&self) -> Batch<B, C, K> {
        Batch {
            id: BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
            kept: Kept::default(),
        }
    }

    fn commit(&self, batch: Batch<B, C, K>) -> Completion {
        let Batch {
            id,
            steps,
            leases,
            kept,
        } = batch;
        self.commits.commit(id, steps, (leases, kept))
    }
}
