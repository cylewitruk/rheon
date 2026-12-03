//! Shared memory and the uses of it.

use std::{
    ops::Range,
    ptr, slice,
    sync::{Arc, atomic::AtomicBool},
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice as _, MTLResource as _, MTLResourceOptions};
use rheon_core::{DType, Error, Result, TensorDesc};

use crate::{
    Backend,
    access::{self, Access, Use, User},
    freed::Freed,
    ready::Ready,
};

/// One Metal buffer and who uses it.
#[derive(Debug)]
pub struct Allocation {
    id: u64,
    /// Bytes asked for. The Metal buffer may be longer; see [`padded`](Self::padded).
    len: usize,
    raw: Raw,
    access: Access,
    /// Where the buffer goes.
    freed: Arc<Freed<Raw>>,
    ready: Arc<Ready>,
    /// Whether it is among those.
    is_ready: AtomicBool,
}

impl Allocation {
    /// Allocates `len` zeroed bytes.
    pub fn new(backend: &Backend, len: usize) -> Result<Self> {
        let device = &backend.device;
        let failed = || Error::Backend(format!("can't allocate {len} bytes"));
        let padded = padded(len)
            .filter(|&padded| padded <= device.maxBufferLength())
            .ok_or_else(failed)?;
        let raw = if let Some(raw) = backend.freed.take(padded) {
            raw
        } else {
            let options = MTLResourceOptions::StorageModeShared;
            let raw = device.newBufferWithLength_options(padded, options);
            Raw(raw.ok_or_else(failed)?)
        };
        let allocation = Self {
            id: access::unique_id(),
            len,
            raw,
            access: Access::default(),
            freed: Arc::clone(&backend.freed),
            ready: Arc::clone(&backend.ready),
            is_ready: AtomicBool::default(),
        };
        let start = allocation.raw.0.contents().cast::<u8>();
        // SAFETY: shared memory of `padded` bytes, which no one else has yet.
        unsafe { ptr::write_bytes(start.as_ptr(), 0, padded) };
        Ok(allocation)
    }

    /// Allocates a zeroed tensor.
    pub fn for_desc(backend: &Backend, desc: &TensorDesc) -> Result<Self> {
        let len = desc
            .checked_byte_len()
            .ok_or_else(|| Error::Shape(format!("{desc:?} is too large")))?;
        Self::new(backend, len)
    }

    /// Orders allocations, so that several can be taken without deadlock.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Size in bytes.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Size of the Metal buffer in bytes.
    pub fn padded(&self) -> usize {
        self.raw.0.length()
    }

    /// The Metal buffer, for encoding. Its contents may only be used by work that holds a [`Grant`].
    pub fn metal(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw.0
    }

    /// Keeps buffers ready for the GPU, or no longer: each with whether, one after another.
    pub fn keep_ready(changes: &[(&Self, bool)]) {
        for of_one in changes.chunk_by(|(a, _), (b, _)| Arc::ptr_eq(&a.ready, &b.ready)) {
            let changes = of_one.iter();
            let changes = changes.map(|(of, wanted)| (of.metal(), &of.is_ready, *wanted));
            of_one[0].0.ready.change(changes);
        }
    }

    /// Where the GPU has the buffer, for launches that [reach](crate::dispatch::Arguments::reached) it.
    #[cfg_attr(not(all(feature = "moe", feature = "quant-mlx")), allow(dead_code))]
    pub fn address(&self) -> u64 {
        self.raw.0.gpuAddress()
    }

    /// The contents, once no submitted work writes them.
    pub fn read(&self) -> Vec<u8> {
        let _held = Held::new(self, Use::Read);
        let start = self.raw.0.contents().cast::<u8>();
        // SAFETY: shared memory of at least `len` initialized bytes, and the host's read access keeps writers out.
        unsafe { slice::from_raw_parts(start.as_ptr(), self.len) }.to_vec()
    }

    /// Overwrites the bytes from `offset` on, once nothing uses the allocation. Fails, writing nothing, if they don't fit.
    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        if offset
            .checked_add(bytes.len())
            .is_none_or(|end| end > self.len)
        {
            return Err(Error::Shape(format!(
                "{} bytes at {offset} of {}",
                bytes.len(),
                self.len
            )));
        }
        let _held = Held::new(self, Use::Write);
        let start = self.raw.0.contents().cast::<u8>();
        // SAFETY: the range is within the buffer's shared memory, and the host's write access keeps everyone else out.
        // `bytes` can't overlap it: no reference to the memory leaves this type.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), start.add(offset).as_ptr(), bytes.len());
        }
        Ok(())
    }
}

/// Neither a handle nor a [`Grant`] is left, so nothing uses the memory any more.
impl Drop for Allocation {
    fn drop(&mut self) {
        Self::keep_ready(&[(&*self, false)]);
        let cost = self.raw.0.allocatedSize();
        self.freed.keep(self.padded(), cost, self.raw.clone());
    }
}

/// An allocation from an offset on.
#[derive(Clone, Debug)]
pub struct View {
    allocation: Arc<Allocation>,
    offset: usize,
    /// How many bytes are used, if that is known.
    len: Option<usize>,
}

impl View {
    /// The allocation.
    pub const fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }

    /// The view without its first `values` values of type `dtype`.
    ///
    /// # Panics
    ///
    /// If it has fewer.
    #[cfg_attr(not(feature = "moe"), allow(dead_code))]
    pub fn skip(mut self, dtype: DType, values: usize) -> Self {
        self.offset += values * dtype.size_bytes();
        assert!(
            self.offset <= self.allocation.len(),
            "checked when recorded"
        );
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
        assert!(
            len <= part.allocation.len() - part.offset,
            "checked when recorded"
        );
        part.len = Some(len);
        part
    }

    /// Whether how much is used is known.
    pub const fn is_part(&self) -> bool {
        self.len.is_some()
    }

    /// The bytes of the allocation that may be used: all, if it isn't known.
    pub fn bytes(&self) -> Range<usize> {
        match self.len {
            Some(len) => self.offset..self.offset + len,
            None => 0..self.allocation.padded(),
        }
    }

    /// Bytes `range` of the view on. Fails unless it holds them.
    pub fn range(&self, range: &Range<usize>) -> Result<Self> {
        let held = self.allocation.len() - self.offset;
        if range.start > range.end || range.end > held {
            return Err(Error::Shape(format!("bytes {range:?} of {held}")));
        }
        Ok(Self {
            allocation: Arc::clone(&self.allocation),
            offset: self.offset + range.start,
            len: None,
        })
    }

    /// Where the GPU has the view. See [`Allocation::address`].
    #[cfg_attr(not(all(feature = "moe", feature = "quant-mlx")), allow(dead_code))]
    pub fn address(&self) -> u64 {
        self.allocation.address() + self.offset as u64
    }

    /// Bytes before the view.
    pub const fn offset(&self) -> usize {
        self.offset
    }
}

/// The whole allocation.
impl From<Arc<Allocation>> for View {
    fn from(allocation: Arc<Allocation>) -> Self {
        Self {
            allocation,
            offset: 0,
            len: None,
        }
    }
}

/// Size of the Metal buffer for `len` bytes, if it doesn't overflow: Metal has no empty buffers, and copies whole words.
fn padded(len: usize) -> Option<usize> {
    len.max(1).checked_next_multiple_of(4)
}

/// A host use of an allocation.
struct Held<'a>(&'a Allocation, Use);

impl<'a> Held<'a> {
    fn new(allocation: &'a Allocation, mode: Use) -> Self {
        allocation.access.begin(User::Host, mode);
        Self(allocation, mode)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.access.end(User::Host, self.1);
    }
}

/// A use of an allocation, held until it has ended: a queue's, when the GPU has finished.
#[derive(Debug)]
pub struct Grant {
    allocation: Arc<Allocation>,
    user: User,
    mode: Use,
}

impl Grant {
    /// Waits until `user` can use `allocation` as `mode`.
    pub fn new(allocation: Arc<Allocation>, user: User, mode: Use) -> Self {
        allocation.access.begin(user, mode);
        Self {
            allocation,
            user,
            mode,
        }
    }
}

impl Grant {
    /// The allocation.
    pub const fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        self.allocation.access.end(self.user, self.mode);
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
        sync::Arc,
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

    /// Memory that is used again is zeros, and another allocation.
    #[test]
    fn freed_memory_is_used_again() {
        let backend = Backend::new().unwrap();
        let new = |len| Allocation::new(&backend, len).unwrap();
        let first = new(64);
        let cost = first.raw.0.allocatedSize();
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
