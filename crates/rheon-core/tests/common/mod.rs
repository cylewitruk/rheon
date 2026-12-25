//! A backend that holds and runs nothing, for what uses one only as a type: plans, passes and their checks.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::sync::atomic::{AtomicU64, Ordering};

use rheon_core::{
    BatchId, BufferId, BufferWriter, DeviceBuffer, Error, Faults, Lease, QueueId, Result,
    TensorDesc, TensorView, backend,
};

/// What the stand-in answers to anything that would hold or run something.
#[derive(Debug, thiserror::Error)]
#[error("a stand-in backend holds and runs nothing")]
struct Nothing;

/// Gives out no memory, queues or completions.
#[derive(Debug)]
pub struct Backend;

/// A handle to no memory: its id alone tells it from others.
#[derive(Debug)]
pub struct Buffer(BufferId);

impl Buffer {
    /// A handle whose id no other has.
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(BufferId::new(NEXT.fetch_add(1, Ordering::Relaxed)))
    }
}

/// Writes nothing.
#[derive(Debug)]
pub struct Writer;

/// What there never is: a queue, batch, completion or signal.
#[derive(Debug, Clone)]
pub enum Never {}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Never;
    type Batch = Never;
    type Completion = Never;
    type Signal = Never;

    fn alloc(&self, _: &TensorDesc) -> Result<Buffer> {
        Err(Error::capability(Nothing))
    }

    fn upload(&self, _: &TensorView<'_>) -> Result<Buffer> {
        Err(Error::capability(Nothing))
    }

    fn new_queue(&self) -> Result<Never> {
        Err(Error::capability(Nothing))
    }

    fn host_completion(&self) -> Result<(Never, Never)> {
        Err(Error::capability(Nothing))
    }
}

impl DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        0
    }

    fn id(&self) -> BufferId {
        self.0
    }

    fn writer(&mut self) -> Writer {
        Writer
    }

    fn in_use(&self) -> bool {
        false
    }
}

impl BufferWriter for Writer {
    fn byte_len(&self) -> usize {
        0
    }

    fn write(&self, _: usize, _: &[u8]) -> Result<()> {
        Err(Error::capability(Nothing))
    }
}

impl backend::Queue<Backend> for Never {
    fn id(&self) -> QueueId {
        match *self {}
    }

    fn batch(&self) -> Never {
        match *self {}
    }

    fn commit(&self, _: Never) -> Never {
        match *self {}
    }
}

impl backend::Batch<Backend> for Never {
    fn id(&self) -> BatchId {
        match *self {}
    }

    fn wait(&mut self, _: &Never) {
        match *self {}
    }

    fn hand_over(&mut self, _: impl FnOnce(Result<()>, Never) + Send + 'static) -> Never {
        match *self {}
    }

    fn retain(&mut self, _: Lease<Backend>) {
        match *self {}
    }

    fn keep(&mut self, _: impl Send + 'static) {
        match *self {}
    }

    fn atomically<T>(&mut self, _: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        match *self {}
    }
}

impl backend::Completion for Never {
    fn report_fault_to(&self, _: &Faults) {
        match *self {}
    }

    fn poll(&self) -> Option<Result<()>> {
        match *self {}
    }

    fn wait_host(&self) -> Result<()> {
        match *self {}
    }

    fn then(&self, _: impl FnOnce(Result<()>) + Send + 'static) {
        match *self {}
    }
}

impl backend::Signal for Never {
    fn complete(self, _: Result<()>) {
        match self {}
    }
}
