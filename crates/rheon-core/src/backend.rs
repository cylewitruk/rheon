//! Backend traits: device memory, queues, batches and completion points.
//!
//! Lanes are joined by [`Completion`]s. Each completion has exactly one producer: a committed [`Batch`] or a
//! host [`Signal`] (I/O, network). It resolves once, to success or failure, and failure propagates to every
//! batch that waits on it. Independent producers never share a completion, so an out-of-order finish can't
//! satisfy a wait for unfinished work.

use std::{
    fmt,
    ops::{Deref, Range},
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{Error, Faults, Lease, Result, TensorDesc, TensorView};

/// Buffer operations refused by a backend.
#[derive(Debug, thiserror::Error)]
pub enum BufferError {
    /// The backend cannot move rows.
    #[error("rows that move")]
    MoveRows,
    /// The write exceeds the allocation.
    #[error("{len} bytes at {offset} of {held}")]
    Write {
        /// Offset in bytes.
        offset: usize,
        /// Requested length.
        len: usize,
        /// Available bytes.
        held: usize,
    },
}

/// A compute backend, used as a generic parameter. There is no `dyn Backend`.
///
/// Op families are separate traits with `Backend` as a supertrait, in `rheon-layers`, so a model
/// that needs an op the backend lacks fails to compile.
pub trait Backend: Send + Sync + Sized + 'static {
    /// Handle to device memory. Contents are read and written when batches run, not when they are encoded.
    type Buffer: DeviceBuffer;
    /// In-order command queue.
    type Queue: Queue<Self>;
    /// Commands being encoded for one commit.
    type Batch: Batch<Self>;
    /// One-shot completion point.
    type Completion: Completion;
    /// Producer side of a host-signalled completion.
    type Signal: Signal;

    /// Allocates a zeroed buffer large enough for `desc`.
    fn alloc(&self, desc: &TensorDesc) -> Result<Self::Buffer>;
    /// Allocates a buffer large enough for `desc` that holds anything, also what other work left in memory that was freed. For what is
    /// written whole before any of it is read, or given to somebody.
    fn alloc_unset(&self, desc: &TensorDesc) -> Result<Self::Buffer> {
        self.alloc(desc)
    }
    /// A buffer holding a copy of `tensor`, ready to use.
    fn upload(&self, tensor: &TensorView<'_>) -> Result<Self::Buffer>;
    /// Creates a command queue.
    fn new_queue(&self) -> Result<Self::Queue>;
    /// Asks for buffers' memory to be kept where the device can use it at once, or no longer: each with whether. A memory is kept so
    /// while any of its buffers asks, and what a buffer asks goes with it. Only a hint: it never changes an answer, and a backend
    /// without such memory does nothing.
    fn keep_ready(&self, _changes: &[(&Self::Buffer, bool)]) {}
    /// Creates a completion resolved from the host, with its single producer.
    fn host_completion(&self) -> Result<(Self::Signal, Self::Completion)>;

    /// What the bytes of a row have to be a multiple of, for rows to be put behind each other: see
    /// [`alloc_after`](Self::alloc_after). `None` if the backend doesn't do that.
    fn row_align(&self) -> Option<usize> {
        None
    }
    /// Allocates a zeroed buffer for `desc`, in a memory that has room for `room` more bytes behind it.
    fn alloc_with_room(&self, desc: &TensorDesc, _room: usize) -> Result<Self::Buffer> {
        self.alloc(desc)
    }
    /// A buffer for `desc` right behind `before`, in the same memory; `None` if there is no room, or any live handle reaches further.
    /// It holds anything.
    fn alloc_after(
        &self,
        _before: &Self::Buffer,
        _desc: &TensorDesc,
    ) -> Result<Option<Self::Buffer>> {
        Ok(None)
    }
    /// Gives up writing a buffer for good, and keeps its first `bytes`: a handle that reads `before`, and then those. Hands it back if it
    /// isn't right behind `before`, if it [is in use](DeviceBuffer::in_use), or if it can't be cut there.
    fn freeze(
        &self,
        before: Option<&Frozen<Self::Buffer>>,
        buffer: Self::Buffer,
        bytes: usize,
    ) -> Result<Frozen<Self::Buffer>, Self::Buffer> {
        if before.is_none() && bytes == buffer.byte_len() {
            Frozen::new(buffer)
        } else {
            Err(buffer)
        }
    }
    /// Encodes the rows of `from`, each `width` bytes, one after another into `out`, which they fill. A backend that puts buffers behind
    /// each other has to have this.
    fn move_rows(
        &self,
        _batch: &mut Self::Batch,
        _width: usize,
        _from: &[CacheRows<'_, Self>],
        _out: &mut Self::Buffer,
    ) -> Result<()> {
        Err(Error::capability(BufferError::MoveRows))
    }
}

/// A backend whose memory its user may divide: a block of it, and parts of that, each a buffer as any other, wherever the user puts
/// it. What is where, what is cleared for what, and what is done about gaps is the user's; that no two buffers have the same bytes is
/// the backend's, which counts what its handles have.
#[diagnostic::on_unimplemented(
    message = "`{Self}` gives out no memory in blocks",
    label = "asked to divide its memory",
    note = "a backend whose memory a store may lay out implements `rheon_core::Blocks`"
)]
pub trait Blocks: Backend {
    /// A block of memory. It goes once it and every part of it have.
    type Block: fmt::Debug + Send + Sync + 'static;

    /// The bytes of the largest block there can be, were there memory for it.
    fn largest_block(&self) -> usize;

    /// A block of `len` bytes that hold anything. It starts at a multiple of [`COPY_BLOCK`](crate::records::COPY_BLOCK) in memory, as a
    /// record does in a copy of experts.
    fn block(&self, len: usize) -> Result<Self::Block>;

    /// Bytes `range` of `block` as a buffer, whose [id](DeviceBuffer::id) no other ever had. They hold anything.
    ///
    /// They are its own up to the next multiple of [`RECORD_ALIGN`](crate::records::RECORD_ALIGN), where another may start, until the
    /// last handle, writer or command that uses any of them has gone, what was [frozen](Backend::freeze) of them or
    /// [put behind them](Backend::alloc_after) too: then they can be taken again. Work on a part waits for none on another part, and
    /// threads that write other bytes of one part don't wait for each other.
    ///
    /// Fails with [`Error::Pinned`] while any of them are another buffer's, and with [`Error::Mismatch`] if there can't be such a part:
    /// one that is empty, doesn't start at a multiple of `RECORD_ALIGN`, or isn't within the block.
    fn take(block: &Self::Block, range: Range<usize>) -> Result<Self::Buffer>;

    /// Asks for all of `block` to be [kept ready](Backend::keep_ready), or no longer, whatever its parts ask, until the block goes: once
    /// for all parts, those to come too.
    fn keep_block_ready(&self, _block: &Self::Block, _ready: bool) {}
}

/// A buffer that is only read from now on.
#[derive(Debug)]
pub struct Frozen<T>(T);

impl<T: DeviceBuffer> Frozen<T> {
    /// Gives up writing `buffer` for good. Hands it back if it [is in use](DeviceBuffer::in_use): somebody may write it.
    pub fn new(buffer: T) -> Result<Self, T> {
        if buffer.in_use() {
            Err(buffer)
        } else {
            Ok(Self(buffer))
        }
    }
}

impl<T> Deref for Frozen<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Device memory owned by a backend.
///
/// Write access follows Rust's borrow rules: ops take outputs as `&mut`, and a [`Writer`](Self::Writer) can
/// only be created from `&mut`. Shared references (such as a [`Lease`]'s) are read-only. Implementations
/// must not offer a public way to clone a handle; aliasing during encoding stays inside the backend, and
/// [`in_use`](Self::in_use) reports it.
pub trait DeviceBuffer: fmt::Debug + Send + Sync + 'static {
    /// Write access detached from the borrow, for loads that complete on another thread.
    type Writer: BufferWriter;

    /// Size in bytes.
    fn byte_len(&self) -> usize;
    /// Tells this memory from all other, of any backend, also from what was freed.
    fn id(&self) -> BufferId;
    /// Write access to this buffer.
    fn writer(&mut self) -> Self::Writer;
    /// Whether a writer or an encoded command that hasn't finished still references the memory. Owners
    /// that recycle memory (expert slots, KV page pools) must not reuse it while this is true.
    fn in_use(&self) -> bool;
}

/// Tells device memory from all other of this process, whichever backend's, also from what was freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(u64);

impl BufferId {
    /// The id that a backend gives to one allocation, and nobody to another: a number of [`unique_id`](crate::host::unique_id).
    pub const fn new(id: u64) -> Self {
        Self(id)
    }
}

/// Write access to a buffer, from [`DeviceBuffer::writer`].
pub trait BufferWriter: fmt::Debug + Send + Sync + 'static {
    /// Size of the buffer in bytes.
    fn byte_len(&self) -> usize;

    /// Overwrites the bytes from `offset` on with `bytes`. Fails, writing nothing, if they don't fit.
    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()>;

    /// Lets `fill` write the `len` bytes from `offset` on, where they are, if the backend can. They hold anything before. If it fails, they
    /// hold anything after. Fails, without calling it, if they don't fit. Meanwhile, `fill` may use no buffer but through the slice,
    /// nor wait, itself or through other work, for anything that waits for what it holds: these bytes, or a lock of their memory.
    /// Other threads may write other bytes of the buffer meanwhile.
    fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let held = self.byte_len();
        if offset.checked_add(len).is_none_or(|end| end > held) {
            return Err(Error::mismatch(BufferError::Write { offset, len, held }));
        }
        let mut bytes = vec![0; len];
        fill(&mut bytes)?;
        self.write(offset, &bytes)
    }
}

/// An in-order command queue. Batches run in commit order; committing never blocks the caller.
pub trait Queue<B: Backend>: Send + Sync {
    /// This queue's identity.
    fn id(&self) -> QueueId;
    /// Opens an empty batch.
    fn batch(&self) -> B::Batch;
    /// Commits `batch`. The returned completion fails if an awaited completion or a command failed, in which
    /// case the batch's remaining commands are skipped and their outputs are left untouched, unless the operation says otherwise.
    /// Commands already submitted behind a command that fails may still run: their outputs aren't known. It also fails,
    /// rather than staying unresolved, if the queue stops or a command panics.
    fn commit(&self, batch: B::Batch) -> B::Completion;
}

/// Identity of one queue, assigned by the backend when the queue is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueueId(u64);

impl QueueId {
    /// A fresh id, distinct from every other in this process.
    pub fn unique() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Its number, as diagnostics name it.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Identity of one batch, assigned by the backend when the batch is opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchId(u64);

impl BatchId {
    /// A fresh id, distinct from every other in this process. Backends call this in [`Queue::batch`].
    pub fn unique() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Its number, as diagnostics name it.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Commands encoded for one commit. Batches are only opened by [`Queue::batch`].
pub trait Batch<B: Backend>: Send + 'static {
    /// This batch's identity.
    fn id(&self) -> BatchId;
    /// Later commands in this batch start once `completion` has succeeded.
    fn wait(&mut self, completion: &B::Completion);
    /// Hands over to `work`, such as for another device, once the commands before have finished and what they waited for has
    /// succeeded, or one of them has failed: it is told which, and given a signal, whose completion this returns. Later commands go on
    /// beside it, up to where the batch is told to [`wait`](Self::wait) for that. The batch resolves after the signal has, whatever
    /// else fails, and fails if that did, also if nothing waits for it. Batches behind this one may run before then, also if it fails: what
    /// `work` leads to has to write memory that they don't use.
    ///
    /// `work` runs on a thread of the queue, so it may only pass on what it is told. If the batch is dropped, or this is
    /// [taken back](Self::atomically), it is dropped instead, and the completion fails.
    fn hand_over(
        &mut self,
        work: impl FnOnce(Result<()>, B::Signal) + Send + 'static,
    ) -> B::Completion
    where
        Self: Sized;
    /// Keeps `lease` pinned until this batch's completion resolves.
    fn retain(&mut self, lease: Lease<B>);
    /// Keeps `value` until this batch's completion resolves, also when it fails: for what another device's driver mustn't use
    /// again while the work may still read it.
    fn keep(&mut self, value: impl Send + 'static)
    where
        Self: Sized;
    /// Runs `record`. If it returns an error, takes back everything that it recorded, waited for, retained and kept, also in calls
    /// inside it that succeeded.
    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T>
    where
        Self: Sized;
}

/// A one-shot completion point. Clones observe the same outcome. Completions are only created with their
/// producer ([`Queue::commit`], [`Backend::host_completion`]), so every completion resolves.
pub trait Completion: fmt::Debug + Clone + Send + Sync + 'static {
    /// Reports any permanent fault to this record now or at resolution, without waiting.
    /// Publish the fault before exposing readiness, then wake observers outside internal locks.
    fn report_fault_to(&self, faults: &Faults);
    /// The outcome, if resolved.
    fn poll(&self) -> Option<Result<()>>;
    /// Blocks the calling thread until resolved. Control plane only.
    fn wait_host(&self) -> Result<()>;
    /// Tells `tell` of the outcome, once: when resolved, on the thread that resolves it, or now if it already is. No lock of the
    /// completion's is held meanwhile. `tell` may only pass it on; a panic in it goes no further.
    fn then(&self, tell: impl FnOnce(Result<()>) + Send + 'static);
}

/// The single producer of a host completion. Dropping it unresolved fails the completion with
/// [`Error::Abandoned`](crate::Error::Abandoned).
pub trait Signal: Send + Sync + 'static {
    /// Resolves the completion. Batches that waited for no more than this, and what they keep, may end on this thread.
    fn complete(self, outcome: Result<()>);
}

/// Rows `start..start + rows` of a cache buffer.
#[derive(Debug)]
pub struct CacheRows<'a, B: Backend> {
    /// The buffer.
    pub buffer: &'a B::Buffer,
    /// First row used.
    pub start: usize,
    /// Rows used.
    pub rows: usize,
}

/// A backend whose buffers the host can read, once the work that wrote them has completed.
pub trait ReadBack: Backend {
    /// `buffer`'s bytes.
    fn read_back(&self, buffer: &Self::Buffer) -> Result<Vec<u8>>;

    /// Lets `look` read `buffer`'s bytes: where they are if the backend can, else a copy. Meanwhile, `look` may use no buffer but
    /// through the slice, nor wait, itself or through other work, for anything that waits for what it holds: these bytes, or a lock
    /// of their memory.
    fn read_with<T>(&self, buffer: &Self::Buffer, look: impl FnOnce(&[u8]) -> T) -> Result<T> {
        Ok(look(&self.read_back(buffer)?))
    }
}
