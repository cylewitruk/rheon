//! Shared memory and the uses of it.

use std::{
    iter,
    ops::Range,
    ptr, slice,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice as _, MTLResource as _, MTLResourceOptions};
use rheon_core::{DType, Error, Result, TensorDesc, host::Reach, records::COPY_BLOCK};

use rheon_queue::{
    access::{self, Access, Claim, Use, User},
    freed::Freed,
    grant::Claimed,
};

use crate::{
    Backend,
    ready::{Ready, Wish},
};

/// Metal could not allocate, pin or access a buffer.
#[derive(Debug, thiserror::Error)]
pub enum AllocationError {
    /// The device cannot allocate this many bytes.
    #[error("cannot allocate {bytes} bytes")]
    Reserve {
        /// Byte count.
        bytes: usize,
    },
    /// The padded size overflows with the requested capacity.
    #[error("can't allocate {len} and {room} bytes")]
    Room {
        /// Requested length.
        len: usize,
        /// Additional capacity in bytes.
        room: usize,
    },
    /// A shared allocation cannot be pinned independently.
    #[error("only a buffer with a memory of its own is pinned")]
    Shared,
    /// The write exceeds the allocation.
    #[error("{len} bytes at {offset} of {held}")]
    Bounds {
        /// Requested length.
        len: usize,
        /// Offset in bytes.
        offset: usize,
        /// Available bytes.
        held: usize,
    },
    /// The view extends beyond the available bytes.
    #[error("bytes {range:?} of {held}")]
    View {
        /// Requested range.
        range: Range<usize>,
        /// Available bytes.
        held: usize,
    },
    /// The requested range does not fit the pinned allocation.
    #[error("bytes {range:?} of a pinned buffer of {held}")]
    Pinned {
        /// Requested range.
        range: Range<usize>,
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
}

/// What Metal copies, and binds, whole.
pub const WORD: usize = 4;

/// One Metal buffer and who uses it.
#[derive(Debug)]
struct Memory {
    id: u64,
    raw: Raw,
    /// Where in the Metal buffer its allocations count their bytes from.
    base: usize,
    access: Access,
    reach: Reach,
    /// Where the buffer goes.
    freed: Arc<Freed<Raw>>,
    ready: Arc<Ready>,
    /// How many allocations wish it ready.
    wishes: AtomicUsize,
    /// Pins for another device that live: while there are any, the memory is the other device's beyond the parts cut of it.
    pinned: AtomicUsize,
}

impl Memory {
    /// A memory of `len` bytes, the first of which are `zeroed`.
    fn new(backend: &Backend, len: usize, zeroed: usize) -> Result<Self> {
        let device = &backend.device;
        let failed = || Error::backend(AllocationError::Reserve { bytes: len });
        if len > device.maxBufferLength() {
            return Err(failed());
        }
        let raw = if let Some(raw) = backend.freed.take(len) {
            raw
        } else {
            let options = MTLResourceOptions::StorageModeShared;
            let raw = device.newBufferWithLength_options(len, options);
            Raw(raw.ok_or_else(failed)?)
        };
        let start = raw.0.contents().cast::<u8>();
        // SAFETY: shared memory of `len` bytes, which no one else has yet.
        unsafe { ptr::write_bytes(start.as_ptr(), 0, zeroed.min(len)) };
        Ok(Self {
            id: access::unique_id(),
            raw,
            base: 0,
            access: Access::default(),
            reach: Reach::new(len),
            freed: Arc::clone(&backend.freed),
            ready: Arc::clone(&backend.ready),
            wishes: AtomicUsize::default(),
            pinned: AtomicUsize::default(),
        })
    }
}

/// Neither a handle nor a [`Grant`] is left, so nothing uses the memory any more.
impl Drop for Memory {
    fn drop(&mut self) {
        let cost = self.raw.0.allocatedSize();
        self.freed.keep(self.raw.0.length(), cost, self.raw.clone());
    }
}

/// Bytes of a memory: all, or a part that has others beside it.
#[derive(Debug)]
pub struct Allocation {
    id: u64,
    memory: Arc<Memory>,
    start: usize,
    /// Bytes asked for. There may be more; see [`padded`](Self::padded).
    len: usize,
    /// What the memory counts for it: its padded bytes, or for a part of a block, up to where the next may start.
    counted: Range<usize>,
    /// Whether it wishes the memory ready.
    is_ready: AtomicBool,
    /// Kept as long as the allocation: for a part of pinned memory, what keeps another device from writing it.
    owner: Option<Owner>,
}

/// What an allocation keeps as long as it lives.
struct Owner(#[expect(dead_code, reason = "only kept")] Arc<dyn Send + Sync>);

impl std::fmt::Debug for Owner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Owner")
    }
}

impl Allocation {
    /// `len` bytes of `memory` from `start` on, of which it counts `counted`.
    fn counted(memory: Arc<Memory>, (start, len): (usize, usize), counted: Range<usize>) -> Self {
        Self {
            id: access::unique_id(),
            memory,
            start,
            len,
            counted,
            is_ready: AtomicBool::default(),
            owner: None,
        }
    }

    /// Allocates `len` zeroed bytes, in a memory of their own.
    pub fn new(backend: &Backend, len: usize) -> Result<Self> {
        Self::with_room(backend, len, 0)
    }

    /// The same, with room for `room` more bytes behind them, which hold anything.
    pub fn with_room(backend: &Backend, len: usize, room: usize) -> Result<Self> {
        Self::zeroed(backend, len, room, padded(len).unwrap_or(0))
    }

    /// Allocates `len` bytes that hold anything, in a memory of their own.
    pub fn unset(backend: &Backend, len: usize) -> Result<Self> {
        Self::zeroed(backend, len, 0, 0)
    }

    /// Allocates `len` bytes, with room for `room` more behind them. The memory starts with `zeros` zeros, and holds anything after.
    fn zeroed(backend: &Backend, len: usize, room: usize, zeros: usize) -> Result<Self> {
        let failed = || Error::backend(AllocationError::Room { len, room });
        let own = padded(len).ok_or_else(failed)?;
        let all = own.checked_add(room).and_then(padded).ok_or_else(failed)?;
        let memory = Memory::new(backend, all, zeros)?;
        memory.reach.add(&(0..own));
        Ok(Self::counted(Arc::new(memory), (0, len), 0..own))
    }

    /// `len` bytes right behind these, if nothing else is there. They hold anything. Only whole words can be.
    pub fn after(&self, len: usize) -> Option<Self> {
        if !self.len.is_multiple_of(WORD) || !len.is_multiple_of(WORD) {
            return None;
        }
        let start = self.start + self.len;
        // Metal's empty buffers have a word; pinned memory is the other device's beyond its parts.
        (self.len > 0 && len > 0 && !self.lent()).then_some(())?;
        let end = self.memory.reach.add_after(start, len)?;
        let memory = Arc::clone(&self.memory);
        Some(Self::counted(memory, (start, len), start..end))
    }

    /// The first `bytes` of `last`, with what `before` has before it, as one. `None` if they aren't next to each other, or can't be cut
    /// there.
    pub fn joined(before: Option<&Self>, last: &Self, bytes: usize) -> Option<Self> {
        let whole = bytes == last.len;
        if bytes > last.len || (!whole && !bytes.is_multiple_of(WORD)) || bytes == 0 {
            return None;
        }
        // Nor with a part another device lent, whose owner the joined allocation wouldn't keep.
        if last.lent() || before.is_some_and(Self::lent) {
            return None;
        }
        let start = match before {
            Some(before) if !before.precedes(last) => return None,
            Some(before) => before.start,
            None => last.start,
        };
        let len = last.start + bytes - start;
        Some(Self::among(&last.memory, (start, len)))
    }

    /// Bytes `range` of these, as an allocation of their own, if they are whole words.
    fn part(&self, range: Range<usize>) -> Option<Self> {
        let words = range.start.is_multiple_of(WORD) && range.len().is_multiple_of(WORD);
        if !words || range.is_empty() || range.end > self.len {
            return None;
        }
        let start = self.start + range.start;
        Some(Self::among(&self.memory, (start, range.len())))
    }

    /// `len` bytes of `memory` from `start` on, which allocations that live have, and are now this one's too.
    fn among(memory: &Arc<Memory>, (start, len): (usize, usize)) -> Self {
        let counted = start..start + len.max(1).next_multiple_of(WORD);
        memory.reach.add(&counted);
        Self::counted(Arc::clone(memory), (start, len), counted)
    }

    /// Whether `next` is right behind these bytes.
    pub fn precedes(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &next.memory) && self.start + self.len == next.start
    }

    /// Allocates a zeroed tensor.
    pub fn for_desc(backend: &Backend, desc: &TensorDesc) -> Result<Self> {
        Self::new(backend, desc.try_byte_len()?)
    }

    /// Tells these bytes from others.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Tells the memory from others, and orders them, so that several can be taken without deadlock.
    pub fn memory_id(&self) -> u64 {
        self.memory.id
    }

    /// Size in bytes.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Where they start in the Metal buffer.
    pub fn start(&self) -> usize {
        self.memory.base + self.start
    }

    /// Bytes that are theirs alone.
    pub fn padded(&self) -> usize {
        self.len.max(1).next_multiple_of(WORD)
    }

    /// Their bytes in the memory, those that are theirs alone too.
    fn bytes(&self) -> Range<usize> {
        self.start..self.start + self.padded()
    }

    /// The Metal buffer, for encoding. Its contents may only be used by work that holds a [`Grant`].
    pub fn metal(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.memory.raw.0
    }

    /// Wishes the memories of allocations kept ready for the GPU, or no longer: each with whether, one after another. A memory is while
    /// any of its allocations wishes it, and a wish goes with its allocation.
    pub fn keep_ready(changes: &[(&Self, bool)]) {
        let set = |of: &Self| Arc::as_ptr(&of.memory.ready);
        for of_one in changes.chunk_by(|(a, _), (b, _)| set(a) == set(b)) {
            let wishes = of_one.iter().map(|(of, ready)| Wish {
                buffer: of.metal(),
                all: &of.memory.wishes,
                own: &of.is_ready,
                ready: *ready,
            });
            of_one[0].0.memory.ready.change(wishes);
        }
    }

    /// Where the GPU has the buffer, for launches that [reach](crate::dispatch::Arguments::reached) it.
    pub fn address(&self) -> u64 {
        self.memory.raw.0.gpuAddress() + self.start() as u64
    }

    /// The use of all of them by `user`.
    pub fn claim(&self, user: User, mode: Use) -> Claim {
        let bytes = self.bytes();
        Claim { user, mode, bytes }
    }

    /// Its memory's bytes, kept where they are, and neither freed nor used again, until what this returns is dropped: it holds
    /// the allocation, which is then in use. Only for an allocation that has its memory to itself, as no part of a block has.
    pub fn pin(self: &Arc<Self>) -> Result<Pinned> {
        let whole = self.start == 0 && self.memory.raw.0.length() == padded(self.len).unwrap_or(0);
        if !whole {
            return Err(Error::backend(AllocationError::Shared));
        }
        self.memory.pinned.fetch_add(1, Ordering::AcqRel);
        Ok(Pinned {
            base: self.contents(),
            len: self.memory.raw.0.length(),
            allocation: Arc::clone(self),
            _pin: Arc::new(Pin(Arc::clone(&self.memory))),
        })
    }

    /// Whether another device may use the memory beyond these bytes: it is pinned, or these are a part of it that another device
    /// lent.
    fn lent(&self) -> bool {
        self.owner.is_some() || self.memory.pinned.load(Ordering::Acquire) > 0
    }

    fn contents(&self) -> ptr::NonNull<u8> {
        let start = self.memory.raw.0.contents().cast::<u8>();
        // SAFETY: the bytes are within the Metal buffer.
        unsafe { start.add(self.start()) }
    }

    /// The contents, once no submitted work writes them.
    pub fn read(&self) -> Vec<u8> {
        self.read_with(<[u8]>::to_vec)
    }

    /// Lets `look` read the contents, once no submitted work writes them, without a copy.
    pub fn read_with<T>(&self, look: impl FnOnce(&[u8]) -> T) -> T {
        let _held = self.memory.access.hold(self.bytes(), Use::Read);
        // SAFETY: shared memory of at least `len` initialized bytes, and the host's read access keeps writers out until the slice is gone:
        // it can't leave `look`.
        look(unsafe { slice::from_raw_parts(self.contents().as_ptr(), self.len) })
    }

    /// The host's write access to all its bytes, once nothing uses them, until it is dropped.
    pub fn reserve(self: &Arc<Self>) -> Reserved {
        Reserved(Grant::one(User::Host, Arc::clone(self), Use::Write))
    }

    /// Overwrites the bytes from `offset` on, once nothing uses the allocation. Fails, writing nothing, if they don't fit.
    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.write_with(offset, bytes.len(), |to| {
            to.copy_from_slice(bytes);
            Ok(())
        })
    }

    /// Lets `fill` overwrite the `len` bytes from `offset` on, once nothing uses the allocation. Fails, without calling it, if they don't
    /// fit.
    pub fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::mismatch(AllocationError::Bounds {
                len,
                offset,
                held: self.len,
            }));
        }
        if len == 0 {
            return fill(&mut []);
        }
        let bytes = self.start + offset..self.start + offset + len;
        let _held = self.memory.access.hold(bytes, Use::Write);
        // SAFETY: the range is within the buffer's shared memory, whose bytes are initialized, and the host's write access keeps everyone
        // else out of it until the slice is gone: it can't leave `fill`.
        let to = unsafe {
            let start = self.contents().add(offset);
            slice::from_raw_parts_mut(start.as_ptr(), len)
        };
        fill(to)
    }
}

/// Nothing uses them any more. What is behind them may be given out.
impl Drop for Allocation {
    fn drop(&mut self) {
        if *self.is_ready.get_mut() {
            Self::keep_ready(&[(&*self, false)]);
        }
        self.memory.reach.release(&self.counted);
    }
}

/// An allocation from an offset on.
#[derive(Clone, Debug)]
pub struct View {
    allocation: Arc<Allocation>,
    /// What is read beyond it, if anything: it's right behind it.
    next: Option<Arc<Allocation>>,
    /// From the allocation's start.
    offset: usize,
    /// How many bytes are used, if that is known.
    len: Option<usize>,
}

impl View {
    /// The allocation.
    pub const fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }

    /// What the view may use: its allocation, and the one behind it, if it reads that.
    pub fn allocations(&self) -> impl Iterator<Item = &Arc<Allocation>> {
        [&self.allocation].into_iter().chain(&self.next)
    }

    /// Bytes that are the view's, from its allocation's start.
    fn held(&self) -> usize {
        let next = self.next.as_ref().map_or(0, |next| next.len());
        self.allocation.len() + next
    }

    /// `bytes` bytes of the view, and then `more` bytes of `next`, if those are right behind.
    pub fn joined(&self, bytes: usize, next: &Self, more: usize) -> Option<Self> {
        let all = self.offset + bytes == self.allocation.len();
        let follows = self.allocation.precedes(&next.allocation) && next.offset == 0;
        let alone = self.next.is_none() && next.next.is_none();
        (all && follows && alone && more <= next.allocation.len()).then(|| Self {
            allocation: Arc::clone(&self.allocation),
            next: Some(Arc::clone(&next.allocation)),
            offset: self.offset,
            len: Some(bytes + more),
        })
    }

    /// The view without its first `values` values of type `dtype`.
    ///
    /// # Panics
    ///
    /// If it has fewer.
    pub fn skip(mut self, dtype: DType, values: usize) -> Self {
        self.offset += values * dtype.size_bytes();
        assert!(self.offset <= self.held(), "checked when recorded");
        // It may have been less.
        self.len = None;
        self
    }

    /// `values` values of type `dtype` of the view, after its first `skipped`. What is done with it has to stay within them.
    ///
    /// # Panics
    ///
    /// If it has fewer.
    pub fn part(self, dtype: DType, skipped: usize, values: usize) -> Self {
        let mut part = self.skip(dtype, skipped);
        let len = values * dtype.size_bytes();
        assert!(len <= part.held() - part.offset, "checked when recorded");
        part.len = Some(len);
        part
    }

    /// Whether how much is used is known.
    pub const fn is_part(&self) -> bool {
        self.len.is_some()
    }

    /// The bytes of the Metal buffer that may be used: all of the view's, if it isn't known.
    pub fn bytes(&self) -> Range<usize> {
        let start = self.allocation.start();
        match (self.len, &self.next) {
            (Some(len), _) => self.offset()..self.offset() + len,
            (None, Some(next)) => start..next.start() + next.padded(),
            (None, None) => start..start + self.allocation.padded(),
        }
    }

    /// Bytes `range` of the view on. Fails unless it holds them.
    pub fn range(&self, range: &Range<usize>) -> Result<Self> {
        let held = self.held() - self.offset;
        if range.start > range.end || range.end > held {
            return Err(Error::mismatch(AllocationError::View {
                range: range.clone(),
                held,
            }));
        }
        Ok(Self {
            allocation: Arc::clone(&self.allocation),
            next: self.next.clone(),
            offset: self.offset + range.start,
            len: None,
        })
    }

    /// Where the GPU has the view. See [`Allocation::address`].
    pub fn address(&self) -> u64 {
        self.allocation.address() + self.offset as u64
    }

    /// Bytes of the Metal buffer before the view.
    pub fn offset(&self) -> usize {
        self.allocation.start() + self.offset
    }

    /// Where the view is bound: at its offset, or for a part of no bytes at its allocation's start, as Metal binds no buffer at its
    /// end. A kernel must not depend on an empty part's address.
    pub fn binding(&self) -> usize {
        if self.len == Some(0) {
            self.allocation.start()
        } else {
            self.offset()
        }
    }
}

/// The whole allocation.
impl From<Arc<Allocation>> for View {
    fn from(allocation: Arc<Allocation>) -> Self {
        Self {
            allocation,
            next: None,
            offset: 0,
            len: None,
        }
    }
}

/// Size of the Metal buffer for `len` bytes, if it doesn't overflow: Metal has no empty buffers, and copies whole words.
fn padded(len: usize) -> Option<usize> {
    len.max(1).checked_next_multiple_of(WORD)
}

/// A memory that its user divides into allocations: [`Blocks`](rheon_core::Blocks)' on Metal.
#[derive(Debug)]
pub struct Block {
    memory: Arc<Memory>,
    /// Whether it wishes the memory ready, beside its parts.
    is_ready: AtomicBool,
}

impl Block {
    /// The bytes of the largest there can be.
    pub fn largest(backend: &Backend) -> usize {
        backend.device.maxBufferLength().saturating_sub(COPY_BLOCK)
    }

    /// A block of `len` bytes that hold anything, from a multiple of [`COPY_BLOCK`] on.
    pub fn new(backend: &Backend, len: usize) -> Result<Self> {
        let all = len.checked_add(COPY_BLOCK).and_then(padded);
        let all = all.ok_or_else(|| {
            Error::backend(AllocationError::Room {
                len,
                room: COPY_BLOCK,
            })
        })?;
        let mut memory = Memory::new(backend, all, 0)?;
        let start = memory.raw.0.contents().addr().get();
        memory.base = start.next_multiple_of(COPY_BLOCK) - start;
        memory.reach = Reach::new(len);
        Ok(Self {
            memory: Arc::new(memory),
            is_ready: AtomicBool::default(),
        })
    }

    /// Bytes `range` of it, if no other allocation has any of them.
    pub fn take(&self, range: &Range<usize>) -> Result<Allocation> {
        let counted = self.memory.reach.take(range)?;
        let bytes = (range.start, range.len());
        Ok(Allocation::counted(
            Arc::clone(&self.memory),
            bytes,
            counted,
        ))
    }

    /// Wishes it kept ready for the GPU, or no longer, as [`Allocation::keep_ready`] does for a part. The wish goes with the block.
    pub fn keep_ready(&self, ready: bool) {
        let wish = Wish {
            buffer: &self.memory.raw.0,
            all: &self.memory.wishes,
            own: &self.is_ready,
            ready,
        };
        self.memory.ready.change(iter::once(wish));
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if *self.is_ready.get_mut() {
            self.keep_ready(false);
        }
    }
}

/// A use of an allocation, held until it has ended: a queue's, when the GPU has finished.
pub type Grant = rheon_queue::grant::Grant<Allocation>;

/// Uses of allocations, set out before they are granted, so that granting only waits for them.
pub type Wanted = rheon_queue::grant::Wanted<Allocation>;

impl Claimed for Allocation {
    fn memory_id(&self) -> u64 {
        Self::memory_id(self)
    }

    fn claim(&self, user: User, mode: Use) -> Claim {
        Self::claim(self, user, mode)
    }

    fn access(&self) -> &Access {
        &self.memory.access
    }
}

/// A memory's bytes, kept where they are while this, or a clone, lives: for another device's driver, such as a network card's, to
/// use too.
#[derive(Clone, Debug)]
pub struct Pinned {
    base: ptr::NonNull<u8>,
    len: usize,
    allocation: Arc<Allocation>,
    /// Counted among the memory's pins while a clone lives.
    _pin: Arc<Pin>,
}

/// A pin of a memory, counted while it lives.
#[derive(Debug)]
struct Pin(Arc<Memory>);

impl Drop for Pin {
    fn drop(&mut self) {
        self.0.pinned.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pinned {
    /// Where the bytes are, and how many.
    pub const fn bytes(&self) -> (ptr::NonNull<u8>, usize) {
        (self.base, self.len)
    }

    /// Bytes `range` of the pinned buffer, as a buffer of their own, which keeps `owner` as long as it or work on it lives: for work
    /// on what another device writes there, or reads from there. The range starts and ends on whole words. rheon orders work on the
    /// part like work on other buffers, but not with work on the pinned buffer, other parts, or what the other device does.
    ///
    /// # Safety
    ///
    /// The caller owns the bytes for what is done with the part, until that work has completed: nothing else writes them meanwhile,
    /// and nothing else reads them while the work writes them. That holds even if the pinned buffer was frozen.
    pub unsafe fn part(
        &self,
        range: Range<usize>,
        owner: Option<Arc<dyn Send + Sync>>,
    ) -> Result<crate::Buffer> {
        let part = self.allocation.part(range.clone());
        let mut part = part.ok_or_else(|| {
            Error::mismatch(AllocationError::Pinned {
                range: range.clone(),
                held: self.len,
            })
        })?;
        part.owner = owner.map(Owner);
        Ok(crate::Buffer(Arc::new(part)))
    }
}

// SAFETY: it only keeps the memory, which is shared storage, and says where it is; it touches no bytes.
unsafe impl Send for Pinned {}
// SAFETY: as above.
unsafe impl Sync for Pinned {}

/// The host's write access to an allocation: nothing else uses it until this is dropped.
#[derive(Debug)]
pub struct Reserved(Grant);

impl Reserved {
    /// Where its bytes are, and how many: writable while this lives, by whoever it is given to.
    pub fn bytes(&self) -> (ptr::NonNull<u8>, usize) {
        let allocation = self.0.held();
        (allocation.contents(), allocation.len)
    }
}

/// A Metal buffer in shared memory.
#[derive(Clone, Debug)]
pub struct Raw(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: a Metal buffer may be retained, released, encoded and asked for its length and address from any thread.
// Its contents are guarded by the allocation's `Access`.
unsafe impl Send for Raw {}
// SAFETY: as for `Send`.
unsafe impl Sync for Raw {}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        ops::Range,
        panic::{self, AssertUnwindSafe},
        sync::{Arc, Barrier, mpsc},
        thread,
        time::Duration,
    };

    use objc2_metal::MTLResource as _;
    use rheon_core::{DType, Error};
    use rheon_queue::access::{self, Use, User};

    use crate::Backend;

    use super::{Allocation, Block, Grant, View, padded};

    #[test]
    fn views_stay_within_their_allocation() {
        let backend = Backend::new().unwrap();
        let view = View::from(Arc::new(Allocation::new(&backend, 16).unwrap()));
        let part = view.range(&(4..12)).unwrap();
        assert_eq!(part.offset(), 4);
        assert_eq!(part.range(&(2..12)).unwrap().offset(), 6);
        #[expect(clippy::reversed_empty_ranges, reason = "refused")]
        for range in [0..13, 13..13, 3..2] {
            assert_matches!(part.range(&range), Err(Error::Mismatch(_)), "{range:?}");
        }
    }

    #[test]
    fn parts_of_no_bytes_bind_at_their_allocations_start() {
        // The second half of an allocation, so that it starts within its Metal buffer.
        let backend = Backend::new().unwrap();
        let whole = Allocation::new(&backend, 32).unwrap();
        let view = View::from(Arc::new(whole.part(16..32).unwrap()));
        let start = view.offset();
        assert!(start >= 16);

        let part = view.clone().part(DType::F32, 1, 2);
        assert_eq!(part.binding(), start + 4);

        // Empty, at the end and before it.
        for skipped in [4, 2] {
            let empty = view.clone().part(DType::F32, skipped, 0);
            assert_eq!(empty.offset(), start + skipped * 4);
            assert_eq!(empty.binding(), start, "{skipped}");
        }
    }

    #[test]
    fn a_part_is_the_bytes_that_it_says_and_any_other_view_all() {
        let backend = Backend::new().unwrap();
        let view = View::from(Arc::new(Allocation::new(&backend, 18).unwrap()));
        assert_eq!((view.bytes(), view.is_part()), (0..20, false));
        let later = view.clone().skip(DType::BF16, 2);
        assert_eq!((later.bytes(), later.is_part()), (0..20, false));
        let part = later.clone().part(DType::BF16, 1, 3);
        assert_eq!(
            (part.bytes(), part.offset(), part.is_part()),
            (6..12, 6, true)
        );
        // What comes of a part isn't one.
        let after = part.skip(DType::BF16, 1);
        assert_eq!(
            (after.bytes(), after.offset(), after.is_part()),
            (0..20, 8, false)
        );
        let last = later.part(DType::U8, 0, 14);
        assert_eq!(last.bytes(), 4..18);
        assert!(!last.range(&(0..2)).unwrap().is_part());
        for (skipped, values) in [(0, 10), (9, 1), (10, 0)] {
            let view = view.clone();
            let part = panic::catch_unwind(AssertUnwindSafe(move || {
                view.part(DType::BF16, skipped, values)
            }));
            assert!(part.is_err(), "{skipped} {values}");
        }
    }

    /// The host reads the bytes where they are, and a reservation keeps a reader out until it is dropped.
    #[test]
    fn a_reservation_holds_the_bytes_until_it_is_dropped() {
        let backend = Backend::new().unwrap();
        let allocation = Arc::new(Allocation::new(&backend, 16).unwrap());
        allocation.write(0, &[3; 16]).unwrap();
        assert_eq!(allocation.read_with(<[u8]>::to_vec), [3; 16]);
        let reserved = allocation.reserve();
        let (at, len) = reserved.bytes();
        assert_eq!(len, 16);
        let read = Arc::new(Barrier::new(2));
        let reader = {
            let (allocation, read) = (Arc::clone(&allocation), Arc::clone(&read));
            thread::spawn(move || {
                read.wait();
                allocation.read()
            })
        };
        read.wait();
        // SAFETY: the reservation gives the host the bytes until it is dropped.
        unsafe { at.as_ptr().write_bytes(5, len) };
        drop(reserved);
        assert_eq!(reader.join().unwrap(), [5; 16]);
    }

    /// Memory that is used again is zeros, and another allocation.
    #[test]
    fn freed_memory_is_used_again() {
        let backend = Backend::new().unwrap();
        let new = |len| Allocation::new(&backend, len).unwrap();
        let first = new(64);
        let cost = first.metal().allocatedSize();
        drop(new(64));
        assert_eq!(backend.kept_bytes(), 0);
        backend.keep_freed(cost);
        first.write(0, &[7; 64]).unwrap();
        let (id, at) = (first.id(), first.address());
        drop(first);
        assert_eq!(backend.kept_bytes(), cost);
        let other = new(32);
        assert_ne!(other.address(), at);
        let again = new(62);
        assert_eq!((again.address(), again.padded(), again.len()), (at, 64, 62));
        assert_ne!(again.id(), id);
        assert_eq!(again.read(), [0; 62]);
        // While it is used.
        assert_ne!(new(64).address(), at);
        // Also by a clone of the backend.
        backend.clone().keep_freed(0);
        assert_eq!(backend.kept_bytes(), 0);
        drop(again);
        assert_eq!(backend.kept_bytes(), 0);
    }

    /// What is asked for with anything in it isn't cleared, and what is asked for next is.
    #[test]
    fn memory_is_cleared_unless_it_may_hold_anything() {
        let backend = Backend::new().unwrap();
        backend.keep_freed(1 << 20);
        let first = Allocation::new(&backend, 64).unwrap();
        let at = first.address();
        first.write(0, &[7; 64]).unwrap();
        drop(first);
        let again = Allocation::unset(&backend, 62).unwrap();
        assert_eq!((again.address(), again.padded(), again.len()), (at, 64, 62));
        assert_eq!(again.read(), [7; 62]);
        drop(again);
        let cleared = Allocation::with_room(&backend, 32, 32).unwrap();
        assert_eq!(cleared.address(), at);
        assert_eq!(cleared.read(), [0; 32]);
        for len in [0, 1, 63] {
            assert_eq!(Allocation::unset(&backend, len).unwrap().len(), len);
        }
        assert!(Allocation::unset(&backend, usize::MAX).is_err());
    }

    /// Each thread waits for the other inside its own part.
    #[test]
    fn threads_write_other_parts_at_the_same_time() {
        let backend = Backend::new().unwrap();
        let one = Allocation::new(&backend, 12).unwrap();
        let both = Barrier::new(2);
        thread::scope(|scope| {
            for (at, len) in [(0, 5), (5, 7)] {
                let (one, both) = (&one, &both);
                scope.spawn(move || {
                    one.write_with(at, len, |to| {
                        both.wait();
                        to.fill(u8::try_from(len).unwrap());
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(one.read(), [5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7]);
    }

    #[test]
    fn what_is_written_in_place_has_to_fit() {
        let backend = Backend::new().unwrap();
        let one = Allocation::new(&backend, 10).unwrap();
        let fill = |to: &mut [u8]| {
            to.fill(3);
            Ok(())
        };
        one.write_with(2, 5, fill).unwrap();
        assert_eq!(one.read(), [0, 0, 3, 3, 3, 3, 3, 0, 0, 0]);
        for (offset, len) in [(6, 5), (11, 0), (usize::MAX, 2)] {
            let got = one.write_with(offset, len, |_| panic!("called"));
            assert!(got.is_err(), "{offset} {len}");
        }
        let failed = one.write_with(0, 2, |to| {
            to.fill(9);
            Err(Error::Unassigned(0))
        });
        assert!(failed.is_err());
        // Whoever writes next may.
        one.write(0, &[1, 2]).unwrap();
        assert_eq!(one.read()[..3], [1, 2, 3]);
    }

    /// Until it's said otherwise, or the memory is freed. Freed memory that is used again isn't ready.
    #[test]
    fn memory_is_ready_while_it_is_wanted() {
        let backend = Backend::new().unwrap();
        backend.keep_freed(1 << 20);
        // A virtual GPU has no set, and asking does nothing there.
        let has = backend.ready.count().is_some();
        let of = |backend: &Backend| backend.ready.count().unwrap_or(0);
        let count = || of(&backend);
        let want = |ready: usize| if has { ready } else { 0 };
        let [one, two] = [64, 64].map(|len| Allocation::new(&backend, len).unwrap());
        assert_eq!(count(), want(0));
        let keep = Allocation::keep_ready;
        keep(&[(&one, true), (&one, true), (&two, true)]);
        assert_eq!(count(), want(2));
        keep(&[(&one, true), (&two, false)]);
        keep(&[(&two, false)]);
        assert_eq!(count(), want(1));
        drop(one);
        assert_eq!(count(), want(0));
        let again = Allocation::new(&backend, 64).unwrap();
        assert_eq!(count(), want(0));
        keep(&[(&again, true)]);
        assert_eq!(count(), want(1));
        // The last one counts.
        keep(&[(&again, false), (&again, true), (&two, true), (&two, false)]);
        assert_eq!(count(), want(1));
        keep(&[(&again, true), (&again, false)]);
        assert_eq!(count(), want(0));
        // Each backend has its own.
        let other = Backend::new().unwrap();
        let theirs = Allocation::new(&other, 64).unwrap();
        keep(&[(&again, true), (&theirs, true), (&two, true)]);
        assert_eq!((count(), of(&other)), (want(2), want(1)));
        drop((theirs, again));
        assert_eq!((count(), of(&other)), (want(1), want(0)));
    }

    /// Whoever comes last decides, and a buffer that is gone isn't in the set.
    #[test]
    fn threads_that_disagree_leave_no_buffer_behind() {
        let backend = Backend::new().unwrap();
        let one = Allocation::new(&backend, 64).unwrap();
        thread::scope(|scope| {
            for ready in [true, false, true, false] {
                let one = &one;
                scope.spawn(move || {
                    for _ in 0..50 {
                        Allocation::keep_ready(&[(one, ready)]);
                    }
                });
            }
        });
        // Unless it's a virtual GPU, which has no set.
        let count = || backend.ready.count();
        assert!(count().is_none_or(|ready| ready < 2));
        Allocation::keep_ready(&[(&one, true)]);
        assert!(count().is_none_or(|ready| ready == 1), "{:?}", count());
        drop(one);
        assert!(count().is_none_or(|ready| ready == 0), "{:?}", count());
    }

    #[test]
    fn buffers_are_whole_words() {
        let sizes = [0, 1, 2, 3, 4, 5, 8].map(padded);
        assert_eq!(sizes, [4, 4, 4, 4, 4, 8, 8].map(Some));
        assert_eq!(padded(usize::MAX), None);
    }

    /// A block is ready from the first of its parts that wishes it until none does, also those that went without taking theirs back;
    /// what is made of a part wishes nothing.
    #[test]
    fn a_block_is_ready_while_a_part_wishes_it() {
        let backend = Backend::new().unwrap();
        // Unless it's a virtual GPU, which has no set.
        let is = |ready: usize| {
            let count = backend.ready.count();
            assert!(count.is_none_or(|count| count == ready), "{count:?}");
        };
        let block = Block::new(&backend, 1 << 16).unwrap();
        let take = |range: Range<usize>| Arc::new(block.take(&range).unwrap());
        let [one, two, three] = [0..64, 64..130, 144..256].map(take);
        let keep = Allocation::keep_ready;
        keep(&[(&one, true), (&two, true), (&two, true)]);
        is(1);
        keep(&[(&one, false), (&one, false), (&three, false)]);
        is(1);
        keep(&[(&three, true)]);
        // While anything uses the part, it is there, and so is its wish.
        let writer = Arc::clone(&two);
        drop((two, three));
        is(1);
        drop(writer);
        is(0);
        let part = take(64..128);
        keep(&[(&part, true), (&one, true)]);
        let joined = Allocation::joined(Some(&*one), &part, 32).unwrap();
        drop((one, part));
        is(0);
        drop(joined);
        // Threads that take parts, wish and let go leave none behind.
        thread::scope(|scope| {
            for at in 0..4 {
                let (block, keep) = (&block, &keep);
                scope.spawn(move || {
                    for round in 0..50 {
                        let part = block.take(&(at * 64..at * 64 + 64)).unwrap();
                        keep(&[(&part, true)]);
                        if round % 2 == 0 {
                            keep(&[(&part, false)]);
                        }
                    }
                });
            }
        });
        is(0);
        let last = take(0..1 << 16);
        keep(&[(&last, true)]);
        drop(block);
        is(1);
        drop(last);
        is(0);
    }

    /// A block's own wish holds while its parts come and go, and theirs once it has gone.
    #[test]
    fn a_block_that_wishes_it_is_ready_whatever_its_parts_do() {
        let backend = Backend::new().unwrap();
        // Unless it's a virtual GPU, which has no set.
        let is = |ready: usize| {
            let count = backend.ready.count();
            assert!(count.is_none_or(|count| count == ready), "{count:?}");
        };
        let block = Block::new(&backend, 1 << 16).unwrap();
        block.keep_ready(true);
        block.keep_ready(true);
        is(1);

        let part = block.take(&(0..64)).unwrap();
        Allocation::keep_ready(&[(&part, true)]);
        Allocation::keep_ready(&[(&part, false)]);
        is(1);
        Allocation::keep_ready(&[(&part, true)]);
        block.keep_ready(false);
        is(1);
        drop(part);
        is(0);

        // Each may outlive the other.
        block.keep_ready(true);
        let [quiet, wishing] = [0..64, 64..128].map(|range| block.take(&range).unwrap());
        Allocation::keep_ready(&[(&wishing, true)]);
        drop(block);
        is(1);
        drop(wishing);
        is(0);
        drop(quiet);
    }

    /// While a queue reads a part, the host loads those beside it, and not that one.
    #[test]
    fn a_part_is_loaded_while_a_queue_reads_its_neighbour() {
        let backend = Backend::new().unwrap();
        let block = Block::new(&backend, 256).unwrap();
        let take = |range: Range<usize>| Arc::new(block.take(&range).unwrap());
        let [before, read, after] = [0..18, 32..50, 64..82].map(take);
        let queue = User::Queue(access::unique_id());
        let reading = Grant::one(queue, Arc::clone(&read), Use::Read);
        for part in [&before, &after] {
            part.write(0, &[1; 18]).unwrap();
        }
        let (tell, told) = mpsc::channel();
        let writer = thread::spawn(move || {
            read.write(17, &[2]).unwrap();
            tell.send(()).unwrap();
        });
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err());
        drop(reading);
        writer.join().unwrap();
    }
}
