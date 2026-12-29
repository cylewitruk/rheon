//! Reference CPU backend.
//!
//! Each [`Queue`] runs its batches in commit order on a worker thread, in parts between their waits; a part holds the memory its
//! commands use while it runs. Committing never blocks, so a batch may wait on a completion whose producer is committed or signalled
//! later. Commands are a closed `enum`;
//! the execution path has no trait objects. A weight format is behind a cargo feature: `quant-mlx` and
//! `quant-fp`. Activations are `bf16` or `f32`; buffers are little-endian.
//!
//! Buffers can't be cloned outside this crate, so a reference borrowed from a [`Lease`] can't outlive it:
//!
//! ```compile_fail
//! let buffer = rheon_backend_cpu::Buffer::from_f32s(&[1.0]);
//! let alias = buffer.clone();
//! ```

use std::{
    alloc::{self, Layout, LayoutError},
    collections::TryReserveError,
    convert::Infallible,
    fmt,
    ops::{Deref, Range},
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use rheon_core::{
    BatchId, Blocks, CacheRows, Error, Frozen, Lease, Pins, QueueId, Result, TensorDesc,
    TensorView,
    backend::{self, DeviceBuffer as _},
    host::Reach,
    records::COPY_BLOCK,
};
use rheon_queue::{
    access::{self, Access, Claim, Held, Use, User},
    grant::{Claimed, Wanted},
    worker::{Commits, HandOver, Job, Parts, Step, run_batch, strongest},
};

pub use rheon_core::host::{Completion, Signal};

mod attend;
mod attn;
mod back;
mod base;
#[cfg(debug_assertions)]
mod checked;
mod conv;
mod cores;
mod driver;
mod element;
mod embed;
mod ffn;
mod gated;
mod index;
mod kept;
mod math;
mod moe;
mod parts;
mod residual;
mod ssm;
mod term;
#[cfg(feature = "testing")]
pub mod testing;

pub use back::{Fold, GradientError};
pub use base::{Matrix, MatrixError, RowsError, StorageError, Stored, Weights};
pub use driver::Cpu;
pub use moe::ExpertError;
pub use parts::RecordProductError;
pub use term::{LowRankCounts, TermError, low_rank_counts};

/// Reserving storage for a CPU buffer failed.
#[derive(Debug, thiserror::Error)]
pub enum AllocationError {
    /// The tensor and additional capacity have no representable size.
    #[error("{desc:?} and {room} bytes are too large")]
    Room {
        /// Tensor descriptor.
        desc: TensorDesc,
        /// Additional capacity in bytes.
        room: usize,
    },
    /// Reserving the requested bytes failed.
    #[error("cannot allocate {bytes} bytes: {source}")]
    Reserve {
        /// Byte count.
        bytes: usize,
        /// Original failure.
        source: TryReserveError,
    },
    /// The allocator returned a null pointer.
    #[error("cannot allocate {bytes} aligned bytes")]
    Aligned {
        /// Byte count.
        bytes: usize,
    },
    /// The alignment or size cannot describe an aligned allocation.
    #[error("invalid layout for {bytes} aligned bytes: {source}")]
    Layout {
        /// Byte count.
        bytes: usize,
        /// Original failure.
        source: LayoutError,
    },
}

/// A CPU buffer view or write is invalid.
#[derive(Debug, thiserror::Error)]
pub enum BufferError {
    /// A view extends beyond its backing storage.
    #[error("{len} bytes at {offset} of {held}")]
    Range {
        /// Offset in bytes.
        offset: usize,
        /// Requested length.
        len: usize,
        /// Available bytes.
        held: usize,
    },
    /// The write must fill the view exactly.
    #[error("{actual} bytes into a {expected}-byte buffer")]
    Write {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The number of values does not fill the output.
    #[error("{values} f32 values into a {bytes}-byte buffer")]
    Floats {
        /// Number of values.
        values: usize,
        /// Byte count.
        bytes: usize,
    },
    /// The pinned range must be within the allocation and word-aligned.
    #[error("bytes {range:?} of a pinned memory of {len}")]
    Pinned {
        /// Requested range.
        range: Range<usize>,
        /// Requested length.
        len: usize,
    },
}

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
        Ok(look(&buffer.0.seen()))
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        Ok(Buffer::from_bytes(zeros(desc.try_byte_len()?)?))
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<Buffer> {
        let mut bytes = reserved(tensor.bytes().len())?;
        bytes.extend_from_slice(tensor.bytes());
        Ok(Buffer::from_bytes(bytes))
    }

    fn new_queue(&self) -> Result<Queue> {
        Queue::spawn()
    }

    fn host_completion(&self) -> Result<(Signal, Completion)> {
        Ok(Signal::new())
    }

    fn row_align(&self) -> Option<usize> {
        Some(1)
    }

    fn alloc_with_room(&self, desc: &TensorDesc, room: usize) -> Result<Buffer> {
        let too_large = || {
            Error::mismatch(AllocationError::Room {
                desc: desc.clone(),
                room,
            })
        };
        let len = desc.checked_byte_len().ok_or_else(too_large)?;
        let all = len.checked_add(room).ok_or_else(too_large)?;
        Ok(Buffer::new(zeros(all)?, 0..len))
    }

    fn alloc_after(&self, before: &Buffer, desc: &TensorDesc) -> Result<Option<Buffer>> {
        let len = desc.try_byte_len()?;
        let (memory, start) = (&before.0.memory, before.0.range.end);
        // Pinned memory is the other device's beyond its parts.
        if matches!(memory.bytes, Bytes::Pinned(_)) {
            return Ok(None);
        }
        Ok(memory.reach.add_after(start, len).map(|end| {
            let memory = Arc::clone(memory);
            Buffer::of(Part::new(memory, start..end))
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
        if matches!(part.memory.bytes, Bytes::Pinned(_)) {
            return Err(buffer);
        }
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
        let kept = start..part.range.start + bytes;
        // Before the buffer gives up its own.
        part.memory.reach.add(&kept);
        Frozen::new(Buffer::of(Part::new(Arc::clone(&part.memory), kept)))
    }

    fn move_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_layers::base::CopyRows::copy_rows(self, batch, width, from, out)
    }
}

/// `len` zeros, if there are that many.
fn zeros(len: usize) -> Result<Vec<u8>> {
    let mut bytes = reserved(len)?;
    bytes.resize(len, 0);
    Ok(bytes)
}

/// Reserves the complete buffer before any bytes are written.
fn reserved(len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|e| {
        Error::backend(AllocationError::Reserve {
            bytes: len,
            source: e,
        })
    })?;
    Ok(bytes)
}

/// Host memory that buffers are parts of.
struct Memory {
    bytes: Bytes,
    reach: Reach,
    /// Who uses which of its bytes: parts of batches, and the host's reads and writes.
    uses: Access,
    /// Orders grants: no other memory has it.
    id: u64,
}

impl Memory {
    fn new(bytes: Bytes, reach: Reach) -> Self {
        Self {
            bytes,
            reach,
            uses: Access::default(),
            id: access::unique_id(),
        }
    }
}

/// A memory's bytes.
enum Bytes {
    Owned(RwLock<Vec<u8>>),
    /// A [`Block`]'s, whose uses wait for each other only where they have bytes in common: never one slice, but a slice of what a use
    /// has, while it has it.
    Divided(Raw, Access),
    /// Pinned for another device, which may write some of them while the CPU reads others: read and written by range through raw
    /// pointers, never as one slice.
    Pinned(Raw),
}

/// Zeroed bytes of their own, from a multiple of [`COPY_BLOCK`] on, which stay where they are until dropped.
struct Raw {
    base: NonNull<u8>,
    len: usize,
}

impl Raw {
    /// The allocation of `len` bytes, if there can be one that large.
    fn layout(len: usize) -> Result<Layout, LayoutError> {
        Layout::from_size_align(len.max(1), COPY_BLOCK)
    }

    fn zeroed(len: usize) -> Result<Self> {
        let failed = || Error::backend(AllocationError::Aligned { bytes: len });
        let layout = Self::layout(len)
            .map_err(|source| Error::backend(AllocationError::Layout { bytes: len, source }))?;
        // SAFETY: it has a byte at least.
        let base = unsafe { alloc::alloc_zeroed(layout) };
        Ok(Self {
            base: NonNull::new(base).ok_or_else(failed)?,
            len,
        })
    }

    /// Where bytes `range` start.
    fn at(&self, range: &Range<usize>) -> *mut u8 {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "within the memory"
        );
        // SAFETY: within the allocation, or at its end.
        unsafe { self.base.as_ptr().add(range.start) }
    }

    /// A copy of bytes `range`, within the memory.
    fn read(&self, range: &Range<usize>) -> Vec<u8> {
        let from = self.at(range);
        let mut copy = vec![0; range.len()];
        // SAFETY: the range is within the allocation, which lives as long as `self`; whoever writes these bytes meanwhile breaks
        // `Pins::part`'s contract.
        unsafe { ptr::copy_nonoverlapping(from, copy.as_mut_ptr(), copy.len()) };
        copy
    }

    /// Writes `bytes` to `range`, as long, within the memory.
    fn write(&self, range: &Range<usize>, bytes: &[u8]) {
        assert_eq!(range.len(), bytes.len(), "as long");
        // SAFETY: as for `read`.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.at(range), bytes.len()) };
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        if let Ok(layout) = Self::layout(self.len) {
            // SAFETY: allocated with this layout in `zeroed`, and given back once.
            unsafe { alloc::dealloc(self.base.as_ptr(), layout) };
        }
    }
}

// SAFETY: it owns its allocation, and its users touch it only by range: as `Pins` says, or while `Access` gives them the bytes.
unsafe impl Send for Raw {}
// SAFETY: as for `Send`.
unsafe impl Sync for Raw {}

/// Bytes of a memory. No command holds a lock on one part while it takes another's, which may be of the same memory.
struct Part {
    memory: Arc<Memory>,
    /// Tells its uses apart from those of other bytes of its memory.
    id: u64,
    range: Range<usize>,
    /// What the memory counts for it: its range, or for a part of a block, up to where the next may start.
    counted: Range<usize>,
    /// Kept as long as the part: for a part of pinned memory, what keeps another device from writing it.
    _owner: Option<Arc<dyn Send + Sync>>,
}

/// Not the bytes, which others may be beside.
impl fmt::Debug for Part {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Part").field(&self.range).finish()
    }
}

impl Part {
    /// Bytes `range` of `memory`, which counts them.
    fn new(memory: Arc<Memory>, range: Range<usize>) -> Self {
        Self::of(memory, range.clone(), range, None)
    }

    /// Bytes `range` of `memory`, which counts `counted` for them, kept with `owner`.
    fn of(
        memory: Arc<Memory>,
        range: Range<usize>,
        counted: Range<usize>,
        owner: Option<Arc<dyn Send + Sync>>,
    ) -> Self {
        let id = access::unique_id();
        #[cfg(debug_assertions)]
        checked::made(id);
        Self {
            memory,
            id,
            range,
            counted,
            _owner: owner,
        }
    }

    /// Waits until the host can use bytes `range` of the memory with `mode`, and holds them until what this returns is dropped.
    fn hold(&self, range: Range<usize>, mode: Use) -> Held<'_> {
        self.memory.uses.hold(range, mode)
    }

    /// Its bytes, for the host: held from parts that write them, then locked.
    fn seen(&self) -> Seen<'_> {
        let held = self.hold(self.range.clone(), Use::Read);
        Seen {
            locked: self.read(),
            _held: held,
        }
    }

    fn read(&self) -> Locked<'_> {
        #[cfg(debug_assertions)]
        checked::used(self.id, Use::Read);
        match &self.memory.bytes {
            Bytes::Owned(bytes) => Locked::Held {
                all: bytes.read().unwrap_or_else(PoisonError::into_inner),
                range: self.range.clone(),
            },
            Bytes::Divided(raw, uses) => Locked::Used {
                _held: uses.hold(self.range.clone(), Use::Read),
                raw,
                range: self.range.clone(),
            },
            Bytes::Pinned(raw) => Locked::Copied(raw.read(&self.range)),
        }
    }

    /// Changes all its bytes.
    fn change<T>(&self, change: impl FnOnce(&mut [u8]) -> T) -> T {
        self.change_at(&self.range, change)
    }

    /// Changes bytes `range` of the memory, which are its own.
    fn change_at<T>(&self, range: &Range<usize>, change: impl FnOnce(&mut [u8]) -> T) -> T {
        #[cfg(debug_assertions)]
        checked::used(self.id, Use::Write);
        match &self.memory.bytes {
            Bytes::Owned(bytes) => {
                let mut all = bytes.write().unwrap_or_else(PoisonError::into_inner);
                change(&mut all[range.clone()])
            }
            Bytes::Divided(raw, uses) => {
                let _held = uses.hold(range.clone(), Use::Write);
                // SAFETY: initialized bytes within the allocation, which nobody else uses while they are held: the slice can't leave
                // `change`.
                change(unsafe { slice::from_raw_parts_mut(raw.at(range), range.len()) })
            }
            Bytes::Pinned(raw) => {
                let mut bytes = raw.read(range);
                let changed = change(&mut bytes);
                raw.write(range, &bytes);
                changed
            }
        }
    }

    /// Where the memory has its `len` bytes from `offset` on. Fails if it hasn't as many.
    fn within(&self, offset: usize, len: usize) -> Result<Range<usize>> {
        let held = self.range.len();
        if offset.checked_add(len).is_none_or(|end| end > held) {
            return Err(Error::mismatch(BufferError::Range { offset, len, held }));
        }
        let start = self.range.start + offset;
        Ok(start..start + len)
    }
}

impl Claimed for Part {
    fn memory_id(&self) -> u64 {
        self.memory.id
    }

    fn claim(&self, user: User, mode: Use) -> Claim {
        let bytes = self.range.clone();
        Claim { user, mode, bytes }
    }

    fn access(&self) -> &Access {
        &self.memory.uses
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        self.memory.reach.release(&self.counted);
    }
}

/// A part's bytes, which nobody writes meanwhile: held, used, or a copy of pinned ones.
enum Locked<'a> {
    Held {
        all: RwLockReadGuard<'a, Vec<u8>>,
        range: Range<usize>,
    },
    /// Of a block. Not a slice, which would have to last as long as this does, and others may write the bytes as it ends.
    Used {
        raw: &'a Raw,
        range: Range<usize>,
        _held: Held<'a>,
    },
    Copied(Vec<u8>),
}

impl Deref for Locked<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Held { all, range } => &all[range.clone()],
            // SAFETY: initialized bytes within the allocation, which nobody writes while they are held.
            Self::Used { raw, range, .. } => unsafe {
                slice::from_raw_parts(raw.at(range), range.len())
            },
            Self::Copied(bytes) => bytes,
        }
    }
}

/// A part's bytes as the host sees them: no part of a batch writes them meanwhile.
struct Seen<'a> {
    /// Dropped first: a lock is never held without the hold.
    locked: Locked<'a>,
    _held: Held<'a>,
}

impl Deref for Seen<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.locked
    }
}

/// Host memory. Not `Clone`: aliases exist only inside this crate, for queued commands, which take them through [`Uses`].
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
        reach.add(&range);
        let bytes = Bytes::Owned(RwLock::new(bytes));
        Self::of(Part::new(Arc::new(Memory::new(bytes, reach)), range))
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

    /// The contents as `f32`, once no part of a batch writes them. Trailing bytes short of a whole value are ignored.
    pub fn to_f32s(&self) -> Vec<f32> {
        f32s(&self.0.seen())
    }

    /// The contents, once no part of a batch writes them.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.seen().to_vec()
    }

    /// Overwrites the contents with `values`, which must fill the buffer exactly, once no part of a batch uses them.
    pub fn write_f32s(&mut self, values: &[f32]) -> Result<()> {
        let _held = self.0.hold(self.0.range.clone(), Use::Write);
        write_f32s(&self.0, values)
    }

    /// Its bytes, for a command: its part holds them.
    fn lock(&self) -> Locked<'_> {
        self.0.read()
    }

    /// Its contents as `f32`, for a command. Trailing bytes short of a whole value are ignored.
    fn f32s(&self) -> Vec<f32> {
        f32s(&self.lock())
    }

    /// Its contents, for a command.
    fn bytes(&self) -> Vec<u8> {
        self.lock().to_vec()
    }

    /// This buffer, for a command that reads it: recorded in `uses`.
    fn read_by(&self, uses: &mut Uses) -> Self {
        uses.take(self, Use::Read)
    }

    /// This buffer, for a command that writes it, or changes it in place: recorded in `uses`.
    fn written_by(&mut self, uses: &mut Uses) -> Self {
        uses.take(self, Use::Write)
    }

    /// Overwrites the contents with `bytes`, which must fill the buffer exactly.
    fn overwrite(&self, bytes: &[u8]) -> Result<()> {
        let len = self.0.range.len();
        if len != bytes.len() {
            return Err(Error::mismatch(BufferError::Write {
                actual: bytes.len(),
                expected: len,
            }));
        }
        self.0.change(|to| to.copy_from_slice(bytes));
        Ok(())
    }

    /// Overwrites the bytes from `offset` with `bytes`, which must fit.
    fn overwrite_at(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        let range = self.0.within(offset, bytes.len())?;
        self.0.change_at(&range, |to| to.copy_from_slice(bytes));
        Ok(())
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
        let range = self.0.within(offset, bytes.len())?;
        let _held = self.0.hold(range.clone(), Use::Write);
        self.0.change_at(&range, |to| to.copy_from_slice(bytes));
        Ok(())
    }

    /// `fill` writes the bytes of a part of a block where they are, and others beside them, which are then copied there.
    fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let range = self.0.within(offset, len)?;
        let _held = self.0.hold(range.clone(), Use::Write);
        if matches!(self.0.memory.bytes, Bytes::Divided(..)) {
            return self.0.change_at(&range, fill);
        }
        let mut bytes = vec![0; len];
        fill(&mut bytes)?;
        self.0.change_at(&range, |to| to.copy_from_slice(&bytes));
        Ok(())
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn write_f32s(part: &Part, values: &[f32]) -> Result<()> {
    let len = part.range.len();
    if len != values.len() * 4 {
        return Err(Error::mismatch(BufferError::Floats {
            values: values.len(),
            bytes: len,
        }));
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
    Write {
        dst: Buffer,
        values: Vec<f32>,
    },
    Attend(attend::Op),
    Index(index::Op),
    Back(back::Op),
    Base(base::Op),
    Conv(conv::Op),
    Embed(embed::Op),
    Ffn(ffn::Op),
    FfnBack(ffn::Back),
    Moe(Box<moe::Op>),
    Parts(parts::Op),
    Residual(residual::Op),
    Ssm(Box<ssm::Op>),
    GatedDelta(Box<gated::Op>),
    Term(term::Op),
    #[cfg(test)]
    Panic,
    /// Fails.
    #[cfg(test)]
    Fail,
}

impl Command {
    fn run(self) -> Result<()> {
        match self {
            Self::Write { dst, values } => write_f32s(&dst.0, &values),
            Self::Attend(op) => op.run(),
            Self::Index(op) => op.run(),
            Self::Back(op) => op.run(),
            Self::Base(op) => op.run(),
            Self::Conv(op) => op.run(),
            Self::Embed(op) => op.run(),
            Self::Ffn(op) => op.run(),
            Self::FfnBack(op) => op.run(),
            Self::Moe(op) => op.run(),
            Self::Parts(op) => op.run(),
            Self::Residual(op) => op.run(),
            Self::Ssm(op) => op.run(),
            Self::GatedDelta(op) => op.run(),
            Self::Term(op) => op.run(),
            #[cfg(test)]
            Self::Panic => panic!("test command"),
            #[cfg(test)]
            Self::Fail => Err(Error::Unassigned(0)),
        }
    }
}

/// The buffers a command uses, and how: each recorded as the command takes it.
#[derive(Default)]
struct Uses(Vec<(Arc<Part>, Use)>);

impl Uses {
    /// A read of `buffer` that the command makes through what else it holds, such as an expert's record through its lease.
    fn reads(&mut self, buffer: &Buffer) {
        self.0.push((Arc::clone(&buffer.0), Use::Read));
    }

    fn take(&mut self, buffer: &Buffer, mode: Use) -> Buffer {
        self.0.push((Arc::clone(&buffer.0), mode));
        Buffer(Arc::clone(&buffer.0), buffer.1)
    }
}

/// A command, and the buffers it uses.
struct Recorded {
    command: Box<Command>,
    uses: Uses,
}

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step<Recorded>>,
    leases: Vec<Lease<Backend>>,
    /// Kept until the batch's outcome.
    kept: Vec<Box<dyn Send>>,
}

impl Batch {
    /// Encodes an overwrite of `dst` with `values`, which must fill it exactly.
    pub fn write_f32s(&mut self, dst: &mut Buffer, values: Vec<f32>) -> Result<()> {
        if dst.byte_len() != values.len() * 4 {
            return Err(Error::mismatch(BufferError::Floats {
                values: values.len(),
                bytes: dst.byte_len(),
            }));
        }
        let mut uses = Uses::default();
        let dst = dst.written_by(&mut uses);
        self.run(Command::Write { dst, values }, uses);
        Ok(())
    }

    /// Records `command`, which uses `uses`.
    fn run(&mut self, command: Command, uses: Uses) {
        let command = Box::new(command);
        self.steps.push(Step::Run(Recorded { command, uses }));
    }
}

impl backend::Batch<Backend> for Batch {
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

    fn retain(&mut self, lease: Lease<Backend>) {
        self.leases.push(lease);
    }

    fn keep(&mut self, value: impl Send + 'static) {
        self.kept.push(Box::new(value));
    }

    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (steps, leases, kept) = (self.steps.len(), self.leases.len(), self.kept.len());
        let done = record(self);
        if done.is_err() {
            self.steps.truncate(steps);
            self.leases.truncate(leases);
            self.kept.truncate(kept);
        }
        done
    }
}

/// Memory of its own, pinned for another device: [`Pins`]' memory on the CPU.
#[derive(Clone)]
pub struct Pinning(Arc<Memory>);

impl fmt::Debug for Pinning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Pinning")
            .field(&Backend::bytes(self).1)
            .finish()
    }
}

impl Pinning {
    /// The bytes `range`, read now, zero past the end.
    fn read(&self, range: Range<usize>) -> Vec<u8> {
        let Bytes::Pinned(raw) = &self.0.bytes else {
            unreachable!("pinned memory");
        };
        let mut bytes = raw.read(&(range.start.min(raw.len)..range.end.min(raw.len)));
        bytes.resize(range.len(), 0);
        bytes
    }
}

// SAFETY: pinned memory is a zeroed allocation of its own that stays where it is while a clone lives; parts are exactly their
// bytes; the backend reads and writes it only by range, never as one slice.
unsafe impl Pins for Backend {
    type Pinned = Pinning;

    fn pinned(&self, len: usize) -> Result<Pinning> {
        let len = len.max(1);
        let memory = Memory::new(Bytes::Pinned(Raw::zeroed(len)?), Reach::new(len));
        Ok(Pinning(Arc::new(memory)))
    }

    fn bytes(pinned: &Pinning) -> (NonNull<u8>, usize) {
        match &pinned.0.bytes {
            Bytes::Pinned(raw) => (raw.base, raw.len),
            Bytes::Owned(_) | Bytes::Divided(..) => unreachable!("pinned memory"),
        }
    }

    unsafe fn part(
        pinned: &Pinning,
        range: Range<usize>,
        owner: impl Send + Sync + 'static,
    ) -> Result<Buffer> {
        let len = Self::bytes(pinned).1;
        let words = range.start.is_multiple_of(4) && range.end.is_multiple_of(4);
        if range.start > range.end || range.end > len || !words {
            return Err(Error::mismatch(BufferError::Pinned { range, len }));
        }
        pinned.0.reach.add(&range);
        let owner: Arc<dyn Send + Sync> = Arc::new(owner);
        let memory = Arc::clone(&pinned.0);
        Ok(Buffer::of(Part::of(
            memory,
            range.clone(),
            range,
            Some(owner),
        )))
    }
}

/// A block of host memory: [`Blocks`]' on the CPU.
pub struct Block(Arc<Memory>);

impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Block").finish_non_exhaustive()
    }
}

impl Blocks for Backend {
    type Block = Block;

    fn largest_block(&self) -> usize {
        isize::MAX.unsigned_abs() - COPY_BLOCK
    }

    fn block(&self, len: usize) -> Result<Block> {
        let bytes = Bytes::Divided(Raw::zeroed(len)?, Access::default());
        let memory = Memory::new(bytes, Reach::new(len));
        Ok(Block(Arc::new(memory)))
    }

    fn take(block: &Block, range: Range<usize>) -> Result<Buffer> {
        let counted = block.0.reach.take(&range)?;
        Ok(Buffer::of(Part::of(
            Arc::clone(&block.0),
            range,
            counted,
            None,
        )))
    }
}

/// What a batch holds until it resolves: its leases, and the values it keeps.
type Pinned = (Vec<Lease<Backend>>, Vec<Box<dyn Send>>);

/// In-order queue backed by a worker thread.
#[derive(Debug)]
pub struct Queue {
    id: QueueId,
    commits: Commits<Recorded, Infallible, Pinned>,
}

impl Queue {
    fn spawn() -> Result<Self> {
        let (commits, jobs) = Commits::new();
        let user = User::Queue(access::unique_id());
        thread::Builder::new()
            .name("rheon-cpu-queue".into())
            .spawn(move || {
                for Job { steps, owner, .. } in jobs {
                    run_batch(steps, &mut Running { user }, &owner);
                }
            })?;
        Ok(Self {
            id: QueueId::unique(),
            commits,
        })
    }
}

/// A queue's worker, running the parts of its batches.
struct Running {
    /// Whose their grants are.
    user: User,
}

/// A part's commands, and the grants they need, set out.
struct Prepared {
    commands: Vec<Command>,
    wanted: Wanted<Part>,
    /// What the commands may use, by part id.
    #[cfg(debug_assertions)]
    held: Vec<(u64, Use)>,
}

impl Parts<Recorded> for Running {
    type Prepared = Prepared;

    fn prepare(&mut self, part: Vec<Recorded>) -> Result<Prepared> {
        let (mut commands, mut uses) = (Vec::with_capacity(part.len()), Vec::new());
        for Recorded {
            command,
            uses: used,
        } in part
        {
            commands.push(*command);
            uses.extend(used.0);
        }
        let uses = strongest(uses.into_iter().map(|(part, mode)| (part.id, part, mode)));
        let uses: Vec<_> = uses.collect();
        Ok(Prepared {
            commands,
            #[cfg(debug_assertions)]
            held: uses.iter().map(|(part, mode)| (part.id, *mode)).collect(),
            wanted: Wanted::new(self.user, uses),
        })
    }

    /// Runs the part's commands in order, holding what they use meanwhile. The first that fails fails the batch here: nothing after
    /// it runs.
    fn commit(&mut self, prepared: Prepared, _at: usize) -> Result<Completion> {
        // Declared first, so dropped last: every grant ends before a part may go, whose owner may run code of its own.
        let mut parts = Vec::new();
        let grants = prepared.wanted.grant();
        parts.extend(grants.iter().map(|grant| Arc::clone(grant.held())));
        let commands = prepared.commands;
        let run = || commands.into_iter().try_for_each(Command::run);
        #[cfg(debug_assertions)]
        let run = || checked::holding(prepared.held, run);
        run()?;
        let (signal, done) = Signal::new();
        signal.resolve(Ok(()));
        Ok(done)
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
            kept: Vec::new(),
        }
    }

    fn commit(&self, batch: Batch) -> Completion {
        let Batch {
            id,
            steps,
            leases,
            kept,
        } = batch;
        self.commits.commit(id, steps, (leases, kept))
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Batch as _, Completion as _, Queue as _};

    use super::*;

    #[test]
    fn panicking_command_fails_its_batch_and_the_queue_keeps_running() {
        let queue = Queue::spawn().unwrap();
        let mut batch = queue.batch();
        batch.run(Command::Panic, Uses::default());
        assert_matches!(
            queue.commit(batch).wait_host(),
            Err(Error::Upstream(e))
                if matches!(*e, Error::Operation(_))
        );

        let mut out = Buffer::from_f32s(&[0.0]);
        let mut batch = queue.batch();
        batch.write_f32s(&mut out, vec![2.0]).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(out.to_f32s(), [2.0]);
    }

    /// A command that fails stops its batch, though a later wait has succeeded before the earlier one: what follows that wait never
    /// runs.
    #[test]
    fn a_failed_command_stops_its_batch_past_waits_that_succeeded() {
        let queue = Queue::spawn().unwrap();
        let ((a, after_a), (b, after_b)) = (Signal::new(), Signal::new());
        let mut out = Buffer::from_f32s(&[1.0]);
        let mut batch = queue.batch();
        batch.wait(&after_a);
        batch.run(Command::Fail, Uses::default());
        batch.wait(&after_b);
        batch.write_f32s(&mut out, vec![2.0]).unwrap();
        let done = queue.commit(batch);
        b.resolve(Ok(()));
        a.resolve(Ok(()));
        assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Unassigned(0)));
        assert_eq!(out.to_f32s(), [1.0]);
    }
}
