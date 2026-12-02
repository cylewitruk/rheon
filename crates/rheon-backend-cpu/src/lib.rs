//! Reference CPU backend.
//!
//! Each [`Queue`] runs its batches in commit order on a worker thread. Committing never blocks, so a batch
//! may wait on a completion whose producer is committed or signalled later. Commands are a closed `enum`;
//! the execution path has no trait objects. Each crate of op families is behind a cargo feature: `attn`,
//! `base`, `ffn`, `moe`, `residual` and `ssm`. Activations are `bf16` or `f32`; buffers are little-endian.
//!
//! Buffers can't be cloned outside this crate, so a reference borrowed from a [`Lease`] can't outlive it:
//!
//! ```compile_fail
//! let buffer = rheon_backend_cpu::Buffer::from_f32s(&[1.0]);
//! let alias = buffer.clone();
//! ```

#[cfg(feature = "base")]
use std::sync::RwLockReadGuard;
use std::{
    collections::HashMap,
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Condvar, Mutex, PoisonError, RwLock, mpsc},
    thread,
};

use rheon_core::{
    BatchId, DType, Error, ExpertKey, ExpertStore, Lease, Priority, Result, Slot, TensorDesc,
    TensorView,
    backend::{self, DeviceBuffer as _},
};

#[cfg(feature = "attn")]
mod attn;
#[cfg(feature = "base")]
mod base;
#[cfg(feature = "base")]
mod element;
#[cfg(feature = "ffn")]
mod ffn;
#[cfg(feature = "base")]
mod math;
#[cfg(feature = "moe")]
mod moe;
#[cfg(feature = "residual")]
mod residual;
#[cfg(feature = "ssm")]
mod ssm;

#[cfg(feature = "base")]
pub use base::Matrix;

/// The CPU backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct Backend;

impl Backend {
    /// Creates the backend.
    pub const fn new() -> Self {
        Self
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        let len = desc
            .checked_byte_len()
            .ok_or_else(|| Error::Shape(format!("{desc:?} is too large")))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|e| Error::Backend(format!("can't allocate {desc:?}: {e}")))?;
        bytes.resize(len, 0);
        Ok(Buffer::from_bytes(bytes))
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<Buffer> {
        Ok(Buffer::from_bytes(tensor.bytes().to_vec()))
    }

    fn new_queue(&self) -> Result<Queue> {
        Queue::spawn()
    }

    fn host_completion(&self) -> Result<(Signal, Completion)> {
        Ok(Signal::new())
    }
}

type Bytes = Arc<RwLock<Vec<u8>>>;

/// Host memory. Not `Clone`: aliases exist only inside this crate, for queued commands.
#[derive(Debug, Default)]
pub struct Buffer(Bytes);

impl Buffer {
    /// Wraps `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(Arc::new(RwLock::new(bytes)))
    }

    /// A buffer holding `values`.
    pub fn from_f32s(values: &[f32]) -> Self {
        Self::from_bytes(values.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// The contents as `f32`. Trailing bytes short of a whole value are ignored.
    pub fn to_f32s(&self) -> Vec<f32> {
        read_f32s(&self.0)
    }

    /// The contents.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Overwrites the contents with `values`, which must fill the buffer exactly.
    pub fn write_f32s(&mut self, values: &[f32]) -> Result<()> {
        write_f32s(&self.0, values)
    }

    #[cfg(feature = "base")]
    fn lock(&self) -> RwLockReadGuard<'_, Vec<u8>> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Overwrites the contents with `bytes`, which must fill the buffer exactly.
    #[cfg(feature = "base")]
    fn overwrite(&self, bytes: &[u8]) -> Result<()> {
        let mut to = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if to.len() != bytes.len() {
            return Err(Error::Shape(format!(
                "{} bytes into a {}-byte buffer",
                bytes.len(),
                to.len()
            )));
        }
        to.copy_from_slice(bytes);
        Ok(())
    }

    fn alias(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl backend::DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        self.0.read().unwrap_or_else(PoisonError::into_inner).len()
    }

    fn writer(&mut self) -> Writer {
        Writer(Arc::clone(&self.0))
    }

    /// Writers and queued commands each hold an alias; a command drops its aliases once it has run.
    fn in_use(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

/// Write access to a [`Buffer`], from [`DeviceBuffer::writer`](backend::DeviceBuffer::writer).
#[derive(Debug)]
pub struct Writer(Bytes);

impl Writer {
    /// Overwrites the contents with `values`, which must fill the buffer exactly.
    pub fn write_f32s(&self, values: &[f32]) -> Result<()> {
        write_f32s(&self.0, values)
    }
}

fn read_f32s(bytes: &Bytes) -> Vec<f32> {
    let bytes = bytes.read().unwrap_or_else(PoisonError::into_inner);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn write_f32s(bytes: &Bytes, values: &[f32]) -> Result<()> {
    let mut bytes = bytes.write().unwrap_or_else(PoisonError::into_inner);
    if bytes.len() != values.len() * 4 {
        return Err(Error::Shape(format!(
            "{} f32 values into a {}-byte buffer",
            values.len(),
            bytes.len()
        )));
    }
    for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *dst = v.to_le_bytes();
    }
    Ok(())
}

/// Outcome shared by a completion's handles. Failures are shared, not re-wrapped, along a chain of waits.
type Outcome = std::result::Result<(), Arc<Error>>;

/// A one-shot completion point, created only with its producer.
#[derive(Clone, Debug)]
pub struct Completion(Arc<CompletionState>);

#[derive(Debug, Default)]
struct CompletionState {
    outcome: Mutex<Option<Outcome>>,
    resolved: Condvar,
}

impl Completion {
    fn resolve(&self, outcome: Outcome) {
        let mut slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(outcome);
            self.0.resolved.notify_all();
        }
    }

    fn wait_outcome(&self) -> Outcome {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let slot = self
            .0
            .resolved
            .wait_while(slot, |o| o.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().unwrap_or(Ok(()))
    }
}

impl backend::Completion for Completion {
    fn poll(&self) -> Option<Result<()>> {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().map(|o| o.map_err(Error::Upstream))
    }

    fn wait_host(&self) -> Result<()> {
        self.wait_outcome().map_err(Error::Upstream)
    }
}

/// The single producer of a completion. Dropping it unresolved fails the completion with
/// [`Error::Abandoned`]; queued batches hold one, so a stopped queue fails them rather than hanging.
#[derive(Debug)]
pub struct Signal(Option<Completion>);

impl Signal {
    fn new() -> (Self, Completion) {
        let completion = Completion(Arc::default());
        (Self(Some(completion.clone())), completion)
    }

    fn resolve(mut self, outcome: Outcome) {
        if let Some(completion) = self.0.take() {
            completion.resolve(outcome);
        }
    }
}

impl backend::Signal for Signal {
    fn complete(self, outcome: Result<()>) {
        self.resolve(outcome.map_err(Arc::new));
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        if let Some(completion) = self.0.take() {
            completion.resolve(Err(Arc::new(Error::Abandoned)));
        }
    }
}

/// A command run by the queue worker.
enum Command {
    /// Overwrites `dst`.
    Write { dst: Buffer, values: Vec<f32> },
    #[cfg(feature = "attn")]
    Attn(Box<attn::Op>),
    #[cfg(feature = "base")]
    Base(base::Op),
    #[cfg(feature = "ffn")]
    Ffn(ffn::Op),
    #[cfg(feature = "moe")]
    Moe(moe::Op),
    #[cfg(feature = "residual")]
    Residual(residual::Op),
    #[cfg(feature = "ssm")]
    Ssm(Box<ssm::Op>),
    #[cfg(test)]
    Panic,
}

impl Command {
    fn run(self) -> Result<()> {
        match self {
            Self::Write { dst, values } => write_f32s(&dst.0, &values),
            #[cfg(feature = "attn")]
            Self::Attn(op) => op.run(),
            #[cfg(feature = "base")]
            Self::Base(op) => op.run(),
            #[cfg(feature = "ffn")]
            Self::Ffn(op) => op.run(),
            #[cfg(feature = "moe")]
            Self::Moe(op) => op.run(),
            #[cfg(feature = "residual")]
            Self::Residual(op) => op.run(),
            #[cfg(feature = "ssm")]
            Self::Ssm(op) => op.run(),
            #[cfg(test)]
            Self::Panic => panic!("test command"),
        }
    }
}

enum Step {
    Wait(Completion),
    Run(Box<Command>),
}

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step>,
    leases: Vec<Lease<Backend>>,
}

impl Batch {
    /// Encodes an overwrite of `dst` with `values`, which must fill it exactly.
    pub fn write_f32s(&mut self, dst: &mut Buffer, values: Vec<f32>) -> Result<()> {
        if dst.byte_len() != values.len() * 4 {
            return Err(Error::Shape(format!(
                "{} f32 values into a {}-byte buffer",
                values.len(),
                dst.byte_len()
            )));
        }
        self.steps.push(Step::Run(Box::new(Command::Write {
            dst: dst.alias(),
            values,
        })));
        Ok(())
    }

    #[cfg(any(test, feature = "base"))]
    fn run(&mut self, command: Command) {
        self.steps.push(Step::Run(Box::new(command)));
    }

    /// Runs the steps in order, stopping at the first failure. Unrun commands drop here.
    fn execute(steps: Vec<Step>) -> Outcome {
        for step in steps {
            match step {
                Step::Wait(completion) => completion.wait_outcome()?,
                Step::Run(command) => command.run().map_err(Arc::new)?,
            }
        }
        Ok(())
    }
}

impl backend::Batch<Backend> for Batch {
    fn id(&self) -> BatchId {
        self.id
    }

    fn wait(&mut self, completion: &Completion) {
        self.steps.push(Step::Wait(completion.clone()));
    }

    fn retain(&mut self, lease: Lease<Backend>) {
        self.leases.push(lease);
    }
}

/// In-order queue backed by a worker thread.
#[derive(Debug)]
pub struct Queue {
    submit: mpsc::Sender<(Batch, Signal)>,
}

impl Queue {
    fn spawn() -> Result<Self> {
        let (submit, batches) = mpsc::channel::<(Batch, Signal)>();
        thread::Builder::new()
            .name("rheon-cpu-queue".into())
            .spawn(move || {
                for (Batch { steps, leases, .. }, done) in batches {
                    let outcome = panic::catch_unwind(AssertUnwindSafe(|| Batch::execute(steps)))
                        .unwrap_or_else(|_| {
                            Err(Arc::new(Error::Backend("CPU command panicked".into())))
                        });
                    // Unpin before resolving, so observers of `done` see the slots free.
                    drop(leases);
                    done.resolve(outcome);
                }
            })?;
        Ok(Self { submit })
    }
}

impl backend::Queue<Backend> for Queue {
    fn batch(&self) -> Batch {
        Batch {
            id: BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
        }
    }

    fn commit(&self, batch: Batch) -> Completion {
        let (signal, done) = Signal::new();
        // If the worker is gone, the returned batch and its signal drop here and fail `done`.
        drop(self.submit.send((batch, signal)));
        done
    }
}

/// Reference resident store: every expert's `f32` weights are supplied up front and loaded on demand into
/// a fixed set of slots.
#[derive(Debug)]
pub struct ResidentStore {
    backend: Backend,
    params: HashMap<ExpertKey, Vec<f32>>,
    slots: Mutex<Vec<Arc<Slot<Backend>>>>,
}

impl ResidentStore {
    /// A store with `slots` slots over `params`. All experts must have the same size.
    pub fn new(
        slots: u32,
        params: impl IntoIterator<Item = (ExpertKey, Vec<f32>)>,
    ) -> Result<Self> {
        let params: HashMap<_, _> = params.into_iter().collect();
        let mut lens = params.values().map(Vec::len);
        let len = lens.next().unwrap_or(0);
        if lens.any(|l| l != len) {
            return Err(Error::Shape("experts differ in size".into()));
        }
        let backend = Backend;
        let desc = TensorDesc::new(DType::F32, [len]);
        let slots = (0..slots)
            .map(|i| Slot::new(&backend, i, &desc))
            .collect::<Result<_>>()?;
        Ok(Self {
            backend,
            params,
            slots: Mutex::new(slots),
        })
    }
}

impl ExpertStore<Backend> for ResidentStore {
    fn request(&self, layer: u16, ids: &[u16], _prio: Priority) -> Result<Vec<Lease<Backend>>> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        let mut leases = Vec::with_capacity(ids.len());
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            if let Some(hit) = Slot::serving(&slots, key) {
                leases.push(Slot::lease(hit)?);
                continue;
            }
            let params = self
                .params
                .get(&key)
                .ok_or_else(|| Error::InvalidConfig(format!("no weights for {key:?}")))?;
            // Leases taken earlier in this request keep their slots busy, so each pick gets its own slot.
            let free = slots
                .iter_mut()
                .find(|s| !Slot::is_busy(s))
                .ok_or(Error::Pinned)?;
            let fill = Slot::assign(free, key, &self.backend)?;
            let outcome = fill.writer().write_f32s(params);
            fill.finish(outcome);
            leases.push(Slot::lease(free)?);
        }
        Ok(leases)
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Completion as _, Queue as _};

    use super::*;

    #[test]
    fn panicking_command_fails_its_batch_and_the_queue_keeps_running() {
        let queue = Queue::spawn().unwrap();
        let mut batch = queue.batch();
        batch.run(Command::Panic);
        assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));

        let mut out = Buffer::from_f32s(&[0.0]);
        let mut batch = queue.batch();
        batch.write_f32s(&mut out, vec![2.0]).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(out.to_f32s(), [2.0]);
    }
}
