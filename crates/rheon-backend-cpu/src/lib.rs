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

use std::{
    fmt,
    ops::{Deref, Range},
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

#[cfg(feature = "base")]
use rheon_core::CacheRows;
use rheon_core::{
    BatchId, Error, Frozen, Lease, QueueId, Result, TensorDesc, TensorView,
    backend::{self, DeviceBuffer as _},
    host::{Outcome, Reach},
};

pub use rheon_core::host::{Completion, Signal};

#[cfg(feature = "attn")]
mod attend;
#[cfg(feature = "attn")]
mod attn;
#[cfg(feature = "base")]
mod base;
#[cfg(feature = "ssm")]
mod conv;
#[cfg(feature = "base")]
mod element;
#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "ffn")]
mod ffn;
#[cfg(feature = "ssm")]
mod gated;
#[cfg(feature = "attn")]
mod index;
#[cfg(any(feature = "embed", feature = "ssm"))]
mod kept;
#[cfg(feature = "base")]
mod math;
#[cfg(feature = "moe")]
mod moe;
#[cfg(feature = "moe")]
mod parts;
#[cfg(feature = "residual")]
mod residual;
#[cfg(feature = "ssm")]
mod ssm;

#[cfg(feature = "base")]
pub use base::{Matrix, Stored};

/// The CPU backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct Backend;

impl Backend {
    /// Creates the backend.
    pub const fn new() -> Self {
        Self
    }
}

impl backend::ReadBack for Backend {
    fn read_back(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }

    fn read_with<T>(&self, buffer: &Buffer, look: impl FnOnce(&[u8]) -> T) -> Result<T> {
        Ok(look(&buffer.0.read()))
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
        Ok(Buffer::from_bytes(zeros(len)?))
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

    fn row_align(&self) -> Option<usize> {
        cfg!(feature = "base").then_some(1)
    }

    fn alloc_with_room(&self, desc: &TensorDesc, room: usize) -> Result<Buffer> {
        let too_large = || Error::Shape(format!("{desc:?} and {room} bytes are too large"));
        let len = desc.checked_byte_len().ok_or_else(too_large)?;
        let all = len.checked_add(room).ok_or_else(too_large)?;
        Ok(Buffer::new(zeros(all)?, 0..len))
    }

    fn alloc_after(&self, before: &Buffer, desc: &TensorDesc) -> Result<Option<Buffer>> {
        let len = desc.checked_byte_len();
        let len = len.ok_or_else(|| Error::Shape(format!("{desc:?} is too large")))?;
        let (memory, start) = (&before.0.memory, before.0.range.end);
        Ok(memory.reach.add_after(start, len).map(|end| {
            let memory = Arc::clone(memory);
            Buffer::of(Part {
                memory,
                range: start..end,
            })
        }))
    }

    fn freeze(
        &self,
        before: Option<&Frozen<Buffer>>,
        buffer: Buffer,
        bytes: usize,
    ) -> Result<Frozen<Buffer>, Buffer> {
        let part = &buffer.0;
        let mut start = part.range.start;
        if let Some(before) = before {
            let follows =
                Arc::ptr_eq(&before.0.memory, &part.memory) && before.0.range.end == start;
            if !follows {
                return Err(buffer);
            }
            start = before.0.range.start;
        }
        if buffer.in_use() || bytes > part.range.len() {
            return Err(buffer);
        }
        let end = part.range.start + bytes;
        // Before the buffer gives up its own.
        part.memory.reach.add(end);
        Frozen::new(Buffer::of(Part {
            memory: Arc::clone(&part.memory),
            range: start..end,
        }))
    }

    #[cfg(feature = "base")]
    fn move_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_layers_base::CopyRows::copy_rows(self, batch, width, from, out)
    }
}

/// `len` zeros, if there are that many.
fn zeros(len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| Error::Backend(format!("can't allocate {len} bytes: {e}")))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

/// Host memory that buffers are parts of.
struct Memory {
    bytes: RwLock<Vec<u8>>,
    reach: Reach,
}

/// Bytes of a memory. No command holds a lock on one part while it takes another's, which may be of the same memory.
struct Part {
    memory: Arc<Memory>,
    range: Range<usize>,
}

/// Not the bytes, which others may be beside.
impl fmt::Debug for Part {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Part").field(&self.range).finish()
    }
}

impl Part {
    fn read(&self) -> Locked<'_> {
        Locked {
            all: self
                .memory
                .bytes
                .read()
                .unwrap_or_else(PoisonError::into_inner),
            range: self.range.clone(),
        }
    }

    /// Changes the bytes.
    fn change<T>(&self, change: impl FnOnce(&mut [u8]) -> T) -> T {
        let mut all = self
            .memory
            .bytes
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        change(&mut all[self.range.clone()])
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        self.memory.reach.release(self.range.end);
    }
}

/// A part's bytes, which nobody writes meanwhile.
struct Locked<'a> {
    all: RwLockReadGuard<'a, Vec<u8>>,
    range: Range<usize>,
}

impl Deref for Locked<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.all[self.range.clone()]
    }
}

/// Host memory. Not `Clone`: aliases exist only inside this crate, for queued commands.
#[derive(Debug)]
pub struct Buffer(Arc<Part>, backend::BufferId);

impl Default for Buffer {
    fn default() -> Self {
        Self::from_bytes(Vec::new())
    }
}

impl Buffer {
    /// Wraps `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        let range = 0..bytes.len();
        Self::new(bytes, range)
    }

    /// The bytes `range` of a memory of its own.
    fn new(bytes: Vec<u8>, range: Range<usize>) -> Self {
        let reach = Reach::new(bytes.len());
        reach.add(range.end);
        let bytes = RwLock::new(bytes);
        let memory = Arc::new(Memory { bytes, reach });
        Self::of(Part { memory, range })
    }

    /// A handle of its own.
    fn of(part: Part) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(Arc::new(part), backend::BufferId::new(id))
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
        self.0.read().to_vec()
    }

    /// Overwrites the contents with `values`, which must fill the buffer exactly.
    pub fn write_f32s(&mut self, values: &[f32]) -> Result<()> {
        write_f32s(&self.0, values)
    }

    #[cfg(feature = "base")]
    fn lock(&self) -> Locked<'_> {
        self.0.read()
    }

    /// Overwrites the contents with `bytes`, which must fill the buffer exactly.
    #[cfg(feature = "base")]
    fn overwrite(&self, bytes: &[u8]) -> Result<()> {
        let len = self.0.range.len();
        if len != bytes.len() {
            return Err(Error::Shape(format!(
                "{} bytes into a {len}-byte buffer",
                bytes.len()
            )));
        }
        self.0.change(|to| to.copy_from_slice(bytes));
        Ok(())
    }

    fn alias(&self) -> Self {
        Self(Arc::clone(&self.0), self.1)
    }
}

impl backend::DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        self.0.range.len()
    }

    fn id(&self) -> backend::BufferId {
        self.1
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
pub struct Writer(Arc<Part>);

impl backend::BufferWriter for Writer {
    fn byte_len(&self) -> usize {
        self.0.range.len()
    }

    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.0.change(|to| {
            let len = to.len();
            let range = offset.checked_add(bytes.len()).map(|end| offset..end);
            let to = range.and_then(|range| to.get_mut(range));
            to.ok_or_else(|| Error::Shape(format!("{} bytes at {offset} of {len}", bytes.len())))?
                .copy_from_slice(bytes);
            Ok(())
        })
    }
}

fn read_f32s(part: &Part) -> Vec<f32> {
    part.read()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn write_f32s(part: &Part, values: &[f32]) -> Result<()> {
    let len = part.range.len();
    if len != values.len() * 4 {
        return Err(Error::Shape(format!(
            "{} f32 values into a {len}-byte buffer",
            values.len()
        )));
    }
    part.change(|bytes| {
        for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *dst = v.to_le_bytes();
        }
    });
    Ok(())
}

/// A command run by the queue worker.
enum Command {
    /// Overwrites `dst`.
    Write { dst: Buffer, values: Vec<f32> },
    #[cfg(feature = "attn")]
    Attn(Box<attn::Op>),
    #[cfg(feature = "attn")]
    Attend(attend::Op),
    #[cfg(feature = "attn")]
    Index(index::Op),
    #[cfg(feature = "base")]
    Base(base::Op),
    #[cfg(feature = "ssm")]
    Conv(conv::Op),
    #[cfg(feature = "embed")]
    Embed(embed::Op),
    #[cfg(feature = "ffn")]
    Ffn(ffn::Op),
    #[cfg(feature = "moe")]
    Moe(Box<moe::Op>),
    #[cfg(feature = "moe")]
    Parts(parts::Op),
    #[cfg(feature = "residual")]
    Residual(residual::Op),
    #[cfg(feature = "ssm")]
    Ssm(Box<ssm::Op>),
    #[cfg(feature = "ssm")]
    GatedDelta(Box<gated::Op>),
    #[cfg(test)]
    Panic,
}

impl Command {
    fn run(self) -> Result<()> {
        match self {
            Self::Write { dst, values } => write_f32s(&dst.0, &values),
            #[cfg(feature = "attn")]
            Self::Attn(op) => op.run(),
            #[cfg(feature = "attn")]
            Self::Attend(op) => op.run(),
            #[cfg(feature = "attn")]
            Self::Index(op) => op.run(),
            #[cfg(feature = "base")]
            Self::Base(op) => op.run(),
            #[cfg(feature = "ssm")]
            Self::Conv(op) => op.run(),
            #[cfg(feature = "embed")]
            Self::Embed(op) => op.run(),
            #[cfg(feature = "ffn")]
            Self::Ffn(op) => op.run(),
            #[cfg(feature = "moe")]
            Self::Moe(op) => op.run(),
            #[cfg(feature = "moe")]
            Self::Parts(op) => op.run(),
            #[cfg(feature = "residual")]
            Self::Residual(op) => op.run(),
            #[cfg(feature = "ssm")]
            Self::Ssm(op) => op.run(),
            #[cfg(feature = "ssm")]
            Self::GatedDelta(op) => op.run(),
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

    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (steps, leases) = (self.steps.len(), self.leases.len());
        let done = record(self);
        if done.is_err() {
            self.steps.truncate(steps);
            self.leases.truncate(leases);
        }
        done
    }
}

/// In-order queue backed by a worker thread.
#[derive(Debug)]
pub struct Queue {
    id: QueueId,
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
        Ok(Self {
            id: QueueId::unique(),
            submit,
        })
    }
}

impl backend::Queue<Backend> for Queue {
    fn id(&self) -> QueueId {
        self.id
    }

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
