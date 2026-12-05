//! Shared memory and the uses of it.

use std::{
    ops::Range,
    ptr, slice,
    sync::{Arc, atomic::AtomicBool},
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice as _, MTLResource as _, MTLResourceOptions};
use rheon_core::{DType, Error, Result, TensorDesc, host::Reach};

use crate::{
    Backend,
    access::{self, Access, Claim, Use, User},
    byte_len,
    freed::Freed,
    ready::Ready,
};

/// What Metal copies, and binds, whole.
pub const WORD: usize = 4;

/// One Metal buffer and who uses it.
#[derive(Debug)]
struct Memory {
    id: u64,
    raw: Raw,
    access: Access,
    reach: Reach,
    /// Where the buffer goes.
    freed: Arc<Freed<Raw>>,
    ready: Arc<Ready>,
    /// Whether it is among those.
    is_ready: AtomicBool,
}

impl Memory {
    /// A memory of `len` bytes, the first of which are `zeroed`.
    fn new(backend: &Backend, len: usize, zeroed: usize) -> Result<Self> {
        let device = &backend.device;
        let failed = || Error::Backend(format!("can't allocate {len} bytes"));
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
            access: Access::default(),
            reach: Reach::new(len),
            freed: Arc::clone(&backend.freed),
            ready: Arc::clone(&backend.ready),
            is_ready: AtomicBool::default(),
        })
    }

    fn keep_ready(changes: &[(&Self, bool)]) {
        for of_one in changes.chunk_by(|(a, _), (b, _)| Arc::ptr_eq(&a.ready, &b.ready)) {
            let changes = of_one.iter();
            let changes = changes.map(|(of, wanted)| (&*of.raw.0, &of.is_ready, *wanted));
            of_one[0].0.ready.change(changes);
        }
    }
}

/// Neither a handle nor a [`Grant`] is left, so nothing uses the memory any more.
impl Drop for Memory {
    fn drop(&mut self) {
        Self::keep_ready(&[(&*self, false)]);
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
}

impl Allocation {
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
        let failed = || Error::Backend(format!("can't allocate {len} and {room} bytes"));
        let own = padded(len).ok_or_else(failed)?;
        let all = own.checked_add(room).and_then(padded).ok_or_else(failed)?;
        let memory = Memory::new(backend, all, zeros)?;
        memory.reach.add(own);
        Ok(Self {
            id: access::unique_id(),
            memory: Arc::new(memory),
            start: 0,
            len,
        })
    }

    /// `len` bytes right behind these, if nothing else is there. They hold anything. Only whole words can be.
    pub fn after(&self, len: usize) -> Option<Self> {
        if !self.len.is_multiple_of(WORD) || !len.is_multiple_of(WORD) {
            return None;
        }
        let start = self.start + self.len;
        // Metal's empty buffers have a word.
        (self.len > 0 && len > 0).then_some(())?;
        self.memory.reach.add_after(start, len)?;
        Some(Self {
            id: access::unique_id(),
            memory: Arc::clone(&self.memory),
            start,
            len,
        })
    }

    /// The first `bytes` of `last`, with what `before` has before it, as one. `None` if they aren't next to each other, or can't be cut
    /// there.
    pub fn joined(before: Option<&Self>, last: &Self, bytes: usize) -> Option<Self> {
        let whole = bytes == last.len;
        if bytes > last.len || (!whole && !bytes.is_multiple_of(WORD)) || bytes == 0 {
            return None;
        }
        let start = match before {
            Some(before) if !before.precedes(last) => return None,
            Some(before) => before.start,
            None => last.start,
        };
        let len = last.start + bytes - start;
        let joined = Self {
            id: access::unique_id(),
            memory: Arc::clone(&last.memory),
            start,
            len,
        };
        joined.memory.reach.add(joined.end());
        Some(joined)
    }

    /// Bytes `range` of these, as an allocation of their own, if they are whole words.
    fn part(&self, range: Range<usize>) -> Option<Self> {
        let words = range.start.is_multiple_of(WORD) && range.len().is_multiple_of(WORD);
        if !words || range.is_empty() || range.end > self.len {
            return None;
        }
        let part = Self {
            id: access::unique_id(),
            memory: Arc::clone(&self.memory),
            start: self.start + range.start,
            len: range.len(),
        };
        part.memory.reach.add(part.end());
        Some(part)
    }

    /// Whether `next` is right behind these bytes.
    pub fn precedes(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &next.memory) && self.start + self.len == next.start
    }

    /// Allocates a zeroed tensor.
    pub fn for_desc(backend: &Backend, desc: &TensorDesc) -> Result<Self> {
        Self::new(backend, byte_len(desc)?)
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
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Bytes that are theirs alone.
    pub fn padded(&self) -> usize {
        self.len.max(1).next_multiple_of(WORD)
    }

    fn end(&self) -> usize {
        self.start + self.padded()
    }

    /// The Metal buffer, for encoding. Its contents may only be used by work that holds a [`Grant`].
    pub fn metal(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.memory.raw.0
    }

    /// Keeps the memories of buffers ready for the GPU, or no longer: each with whether, one after another.
    pub fn keep_ready(changes: &[(&Self, bool)]) {
        let changes: Vec<_> = changes
            .iter()
            .map(|(of, wanted)| (&*of.memory, *wanted))
            .collect();
        Memory::keep_ready(&changes);
    }

    /// Where the GPU has the buffer, for launches that [reach](crate::dispatch::Arguments::reached) it.
    #[cfg_attr(not(all(feature = "moe", feature = "quant-mlx")), allow(dead_code))]
    pub fn address(&self) -> u64 {
        self.memory.raw.0.gpuAddress() + self.start as u64
    }

    /// The use of all of them by `user`.
    pub fn claim(&self, user: User, mode: Use) -> Claim {
        let bytes = self.start..self.end();
        Claim { user, mode, bytes }
    }

    /// Its memory's bytes, kept where they are, and neither freed nor used again, until what this returns is dropped: it holds
    /// the allocation, which is then in use. Only for an allocation that has its memory to itself.
    pub fn pin(self: &Arc<Self>) -> Result<Pinned> {
        let whole = self.start == 0 && self.memory.raw.0.length() == padded(self.len).unwrap_or(0);
        if !whole {
            return Err(Error::Backend(
                "only a buffer with a memory of its own is pinned".into(),
            ));
        }
        Ok(Pinned {
            base: self.contents(),
            len: self.memory.raw.0.length(),
            allocation: Arc::clone(self),
        })
    }

    fn contents(&self) -> ptr::NonNull<u8> {
        let start = self.memory.raw.0.contents().cast::<u8>();
        // SAFETY: the bytes are within the Metal buffer.
        unsafe { start.add(self.start) }
    }

    /// The contents, once no submitted work writes them.
    pub fn read(&self) -> Vec<u8> {
        self.read_with(<[u8]>::to_vec)
    }

    /// Lets `look` read the contents, once no submitted work writes them, without a copy.
    pub fn read_with<T>(&self, look: impl FnOnce(&[u8]) -> T) -> T {
        let _held = Held::new(self, Use::Read);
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
            return Err(Error::Shape(format!(
                "{len} bytes at {offset} of {}",
                self.len
            )));
        }
        if len == 0 {
            return fill(&mut []);
        }
        let _held = Held::part(self, offset..offset + len, Use::Write);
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
        self.memory.reach.release(self.end());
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
    #[cfg_attr(not(feature = "attn"), allow(dead_code))]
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
    #[cfg_attr(not(feature = "moe"), allow(dead_code))]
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
    #[cfg_attr(not(feature = "moe"), allow(dead_code))]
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

    /// The bytes of the memory that may be used: all of the view's, if it isn't known.
    pub fn bytes(&self) -> Range<usize> {
        let start = self.allocation.start();
        match (self.len, &self.next) {
            (Some(len), _) => self.offset()..self.offset() + len,
            (None, Some(next)) => start..next.end(),
            (None, None) => start..self.allocation.end(),
        }
    }

    /// Bytes `range` of the view on. Fails unless it holds them.
    pub fn range(&self, range: &Range<usize>) -> Result<Self> {
        let held = self.held() - self.offset;
        if range.start > range.end || range.end > held {
            return Err(Error::Shape(format!("bytes {range:?} of {held}")));
        }
        Ok(Self {
            allocation: Arc::clone(&self.allocation),
            next: self.next.clone(),
            offset: self.offset + range.start,
            len: None,
        })
    }

    /// Where the GPU has the view. See [`Allocation::address`].
    #[cfg_attr(not(all(feature = "moe", feature = "quant-mlx")), allow(dead_code))]
    pub fn address(&self) -> u64 {
        self.allocation.address() + self.offset as u64
    }

    /// Bytes of the Metal buffer before the view.
    pub fn offset(&self) -> usize {
        self.allocation.start() + self.offset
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

/// A host use of an allocation.
struct Held<'a>(&'a Allocation, Claim);

impl<'a> Held<'a> {
    fn new(allocation: &'a Allocation, mode: Use) -> Self {
        Self::claimed(allocation, allocation.claim(User::Host, mode))
    }

    /// A use of some of its bytes.
    fn part(allocation: &'a Allocation, bytes: Range<usize>, mode: Use) -> Self {
        let claim = Claim {
            bytes: allocation.start + bytes.start..allocation.start + bytes.end,
            ..allocation.claim(User::Host, mode)
        };
        Self::claimed(allocation, claim)
    }

    fn claimed(allocation: &'a Allocation, claim: Claim) -> Self {
        allocation.memory.access.begin(slice::from_ref(&claim));
        Self(allocation, claim)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.memory.access.end(&self.1);
    }
}

/// A use of an allocation, held until it has ended: a queue's, when the GPU has finished.
#[derive(Debug)]
pub struct Grant {
    allocation: Arc<Allocation>,
    claim: Claim,
}

impl Grant {
    /// Waits until `user` can use the allocations, each once, with its use. Those of a memory are taken at once, and memories in order.
    pub fn all(user: User, wanted: Vec<(Arc<Allocation>, Use)>) -> Vec<Self> {
        Wanted::new(user, wanted).grant()
    }

    /// Waits until `user` can use `allocation` with `mode`.
    pub fn one(user: User, allocation: Arc<Allocation>, mode: Use) -> Self {
        let claim = allocation.claim(user, mode);
        allocation.memory.access.begin(slice::from_ref(&claim));
        Self { allocation, claim }
    }

    /// The allocation.
    pub const fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        self.allocation.memory.access.end(&self.claim);
    }
}

/// Uses of allocations, set out before they are granted, so that granting only waits for them.
#[derive(Debug)]
pub struct Wanted {
    /// Each allocation, in order of memories.
    allocations: Vec<Arc<Allocation>>,
    /// The use of each, in the same order.
    claims: Vec<Claim>,
    /// Where the uses of each memory end.
    ends: Vec<usize>,
    /// Room for the grants.
    grants: Vec<Grant>,
}

impl Wanted {
    /// `user`'s use of each allocation, which is there once.
    pub fn new(user: User, mut allocations: Vec<(Arc<Allocation>, Use)>) -> Self {
        allocations.sort_by_key(|(allocation, _)| allocation.memory_id());
        let claims = allocations
            .iter()
            .map(|(allocation, mode)| allocation.claim(user, *mode))
            .collect();
        let mut ends: Vec<_> = (1..allocations.len())
            .filter(|&at| allocations[at - 1].0.memory_id() != allocations[at].0.memory_id())
            .collect();
        if !allocations.is_empty() {
            ends.push(allocations.len());
        }
        Self {
            grants: Vec::with_capacity(allocations.len()),
            allocations: allocations
                .into_iter()
                .map(|(allocation, _)| allocation)
                .collect(),
            claims,
            ends,
        }
    }

    /// Waits until each use can begin. Those of a memory are taken at once, and memories in order.
    pub fn grant(self) -> Vec<Grant> {
        let Self {
            allocations,
            claims,
            ends,
            mut grants,
        } = self;
        let (mut allocations, mut start) = (allocations.into_iter(), 0);
        for end in ends {
            let of_one = &claims[start..end];
            allocations.as_slice()[0].memory.access.begin(of_one);
            // Held at once, so that an unwind ends what has begun.
            let of_one = allocations.by_ref().zip(of_one.iter().cloned());
            grants.extend(
                of_one
                    .take(end - start)
                    .map(|(allocation, claim)| Grant { allocation, claim }),
            );
            start = end;
        }
        grants
    }
}

/// A memory's bytes, kept where they are while this, or a clone, lives: for another device's driver, such as a network card's, to
/// use too.
#[derive(Clone, Debug)]
pub struct Pinned {
    base: ptr::NonNull<u8>,
    len: usize,
    allocation: Arc<Allocation>,
}

impl Pinned {
    /// Where the bytes are, and how many.
    pub const fn bytes(&self) -> (ptr::NonNull<u8>, usize) {
        (self.base, self.len)
    }

    /// Bytes `range` of the pinned buffer, as a buffer of their own: for work on what another device writes there, or reads from
    /// there. The range starts and ends on whole words. rheon orders work on the part like work on other buffers, but not with work on
    /// the pinned buffer, other parts, or what the other device does.
    ///
    /// # Safety
    ///
    /// The caller owns the bytes for what is done with the part, until that work has completed: nothing else writes them meanwhile,
    /// and nothing else reads them while the work writes them. That holds even if the pinned buffer was frozen.
    pub unsafe fn part(&self, range: Range<usize>) -> Result<crate::Buffer> {
        let part = self.allocation.part(range.clone());
        let part = part.ok_or_else(|| {
            Error::Shape(format!(
                "bytes {range:?} of a pinned buffer of {}",
                self.len
            ))
        })?;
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
        let allocation = &self.0.allocation;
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
        panic::{self, AssertUnwindSafe},
        sync::{Arc, Barrier},
        thread,
    };

    use objc2_metal::MTLResource as _;
    use rheon_core::{DType, Error};

    use crate::Backend;

    use super::{Allocation, View, padded};

    #[test]
    fn views_stay_within_their_allocation() {
        let backend = Backend::new().unwrap();
        let view = View::from(Arc::new(Allocation::new(&backend, 16).unwrap()));
        let part = view.range(&(4..12)).unwrap();
        assert_eq!(part.offset(), 4);
        assert_eq!(part.range(&(2..12)).unwrap().offset(), 6);
        #[expect(clippy::reversed_empty_ranges, reason = "refused")]
        for range in [0..13, 13..13, 3..2] {
            assert_matches!(part.range(&range), Err(Error::Shape(_)), "{range:?}");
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
            Err(Error::Unassigned)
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
}
