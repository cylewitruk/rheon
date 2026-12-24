//! Device memory and the uses of it.

use std::{mem, ops::Range, sync::Arc};

use cudarc::driver::{result, sys};
use rheon_core::{Error, Result, host::Reach, records::COPY_BLOCK};
use rheon_queue::{
    access::{self, Access, Claim, Held, Use, User},
    freed::Freed,
    grant::Claimed,
};

use crate::device::{Device, DriverOperation, failed};

/// The requested CUDA buffer or range is invalid.
#[derive(Debug, thiserror::Error)]
pub enum AllocationError {
    /// The padded allocation size overflows.
    #[error("can't allocate {len} and {room} bytes")]
    Room {
        /// Requested length.
        len: usize,
        /// Additional capacity in bytes.
        room: usize,
    },
    /// The requested range exceeds the allocation.
    #[error("{len} bytes at {offset} of {held}")]
    Range {
        /// Offset in bytes.
        offset: usize,
        /// Requested length.
        len: usize,
        /// Available bytes.
        held: usize,
    },
    /// The supplied bytes must fill the destination.
    #[error("{actual} bytes into a {expected}-byte buffer")]
    Write {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// What the device's memory is counted in: allocations are this many bytes at least, and kernels may use whole ones.
pub const WORD: usize = 4;

/// Bytes of device memory, freed when dropped.
#[derive(Debug)]
pub struct Raw {
    device: Arc<Device>,
    address: sys::CUdeviceptr,
    len: usize,
}

impl Raw {
    fn new(device: &Arc<Device>, len: usize) -> Result<Self> {
        device.bind()?;
        // SAFETY: allocates; `len` is at least a word.
        let address = unsafe { result::malloc_sync(len) }
            .map_err(|e| device.observe(failed(DriverOperation::Allocate { bytes: len }, e)))?;
        Ok(Self {
            device: Arc::clone(device),
            address,
            len,
        })
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        // A failure leaks the memory: nothing may panic out of a drop.
        if self.device.bind_thread().is_ok() {
            // SAFETY: the memory came from `malloc_sync`, and nothing uses it any more: see `Memory`'s drop.
            let _ = unsafe { result::free_sync(self.address) };
        }
    }
}

/// One allocation of device memory and who uses it.
#[derive(Debug)]
struct Memory {
    id: u64,
    /// Taken when the memory is dropped.
    raw: Option<Raw>,
    /// Where in those bytes its allocations count theirs from.
    base: usize,
    access: Access,
    reach: Reach,
    /// Where it goes once nobody uses it.
    freed: Arc<Freed<Raw>>,
}

impl Memory {
    /// A memory of `len` bytes, the first `zeros` of which are zero.
    fn new(
        device: &Arc<Device>,
        freed: &Arc<Freed<Raw>>,
        len: usize,
        zeros: usize,
    ) -> Result<Self> {
        device.check()?;
        let raw = match freed.take(len) {
            Some(raw) => raw,
            None => Raw::new(device, len)?,
        };
        let zeros = zeros.min(len);
        if zeros > 0 {
            // Queues' streams don't wait for the default stream, which zeroing may still be on: fenced.
            device.zero(|| {
                // SAFETY: `zeros` bytes of device memory that no one else has yet.
                unsafe { result::memset_d8_sync(raw.address, 0, zeros) }
                    .map_err(|e| failed(DriverOperation::Zero, e))
            })?;
        }
        Ok(Self {
            id: access::unique_id(),
            raw: Some(raw),
            base: 0,
            access: Access::default(),
            reach: Reach::new(len),
            freed: Arc::clone(freed),
        })
    }

    fn raw(&self) -> &Raw {
        self.raw
            .as_ref()
            .expect("a memory has its bytes until it's dropped")
    }
}

/// Neither a handle nor a grant is left, so nothing uses the memory any more: work that used it has finished.
impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            self.freed.keep(raw.len, raw.len, raw);
        }
    }
}

/// Bytes of a memory.
#[derive(Debug)]
pub struct Allocation {
    id: u64,
    memory: Arc<Memory>,
    start: usize,
    /// Bytes asked for. There may be more; see [`padded`](Self::padded).
    len: usize,
    /// What the memory counts for it: its padded bytes, or for a part of a block, up to where the next may start.
    counted: Range<usize>,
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
        }
    }

    /// Allocates `len` bytes in a memory of their own, zeroed or holding anything, with room for `room` more behind them, which
    /// hold anything.
    pub fn new(
        device: &Arc<Device>,
        freed: &Arc<Freed<Raw>>,
        (len, room): (usize, usize),
        zeroed: bool,
    ) -> Result<Self> {
        let failed = || Error::backend(AllocationError::Room { len, room });
        let own = padded(len).ok_or_else(failed)?;
        let all = own.checked_add(room).and_then(padded).ok_or_else(failed)?;
        let memory = Memory::new(device, freed, all, if zeroed { own } else { 0 })?;
        memory.reach.add(&(0..own));
        Ok(Self::counted(Arc::new(memory), (0, len), 0..own))
    }

    /// `len` bytes right behind these, if nothing else is there. They hold anything. Only whole words can be.
    pub fn after(&self, len: usize) -> Option<Self> {
        if !self.len.is_multiple_of(WORD) || !len.is_multiple_of(WORD) || self.len == 0 || len == 0
        {
            return None;
        }
        let start = self.start + self.len;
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
        let start = match before {
            Some(before) if !before.precedes(last) => return None,
            Some(before) => before.start,
            None => last.start,
        };
        let end = last.start + bytes;
        let counted = start..end.next_multiple_of(WORD);
        last.memory.reach.add(&counted);
        let memory = Arc::clone(&last.memory);
        Some(Self::counted(memory, (start, end - start), counted))
    }

    /// Whether `next` starts where these end, in the same memory.
    fn precedes(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &next.memory) && self.start + self.len == next.start
    }

    /// Whether `other` is bytes of the same memory.
    pub fn shares_memory(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &other.memory)
    }

    /// Tells these bytes from others.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Size in bytes.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Bytes that are theirs alone.
    pub fn padded(&self) -> usize {
        padded(self.len).unwrap_or(WORD)
    }

    /// Where the device has them.
    pub fn address(&self) -> sys::CUdeviceptr {
        self.memory.raw().address + (self.memory.base + self.start) as u64
    }

    /// The device it is on.
    pub fn device(&self) -> &Arc<Device> {
        &self.memory.raw().device
    }

    /// The contents, once no submitted work writes them.
    pub fn read(&self) -> Result<Vec<u8>> {
        let _held = self.hold(Use::Read, 0..self.len);
        let mut bytes = vec![0; self.len];
        if self.len > 0 {
            self.device().transfer(false, || {
                // SAFETY: `len` bytes of device memory, which the host's read access keeps writers out of.
                unsafe { result::memcpy_dtoh_sync(&mut bytes, self.address()) }
                    .map_err(|e| failed(DriverOperation::Read, e))
            })?;
        }
        Ok(bytes)
    }

    /// Overwrites the bytes from `offset` on, once nothing uses them. Fails, writing nothing, if they don't fit.
    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.fits(offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        let _held = self.hold(Use::Write, offset..offset + bytes.len());
        // A copy from pageable memory may return once the bytes are staged, before the device has them: fenced.
        self.device().transfer(true, || {
            // SAFETY: the range is within the allocation, and the host's write access keeps everyone else out of it.
            unsafe { result::memcpy_htod_sync(self.address() + offset as u64, bytes) }
                .map_err(|e| failed(DriverOperation::Write, e))
        })
    }

    /// Lets `fill` write the `len` bytes from `offset` on, in pinned host memory that is then copied there, once nothing uses them.
    /// Fails, without calling it, if they don't fit.
    pub fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.fits(offset, len)?;
        if len == 0 {
            return fill(&mut []);
        }
        let device = self.device();
        device.check()?;
        let mut staging = device.staging(len)?;
        fill(staging.bytes_mut())?;
        let _held = self.hold(Use::Write, offset..offset + len);
        let copied = device.try_transfer(false, || {
            // SAFETY: as in `write`; a copy from pinned memory is synchronous, so the staging bytes may be used again after it.
            unsafe { result::memcpy_htod_sync(self.address() + offset as u64, staging.bytes()) }
                .map_err(|e| failed(DriverOperation::Write, e))
        });
        match copied {
            Ok(()) => {
                device.give_back(staging);
                Ok(())
            }
            Err((error, false)) => {
                device.give_back(staging);
                Err(error)
            }
            // The device may still read the staging bytes: they are never used again.
            Err((error, true)) => {
                mem::forget(staging);
                Err(error)
            }
        }
    }

    /// The host's use of bytes `range` of it, until it is dropped.
    fn hold(&self, mode: Use, range: Range<usize>) -> Held<'_> {
        let bytes = self.start + range.start..self.start + range.end;
        self.memory.access.hold(bytes, mode)
    }

    fn fits(&self, offset: usize, len: usize) -> Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::mismatch(AllocationError::Range {
                offset,
                len,
                held: self.len,
            }));
        }
        Ok(())
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.memory.reach.release(&self.counted);
    }
}

impl Claimed for Allocation {
    fn memory_id(&self) -> u64 {
        self.memory.id
    }

    fn claim(&self, user: User, mode: Use) -> Claim {
        let bytes = self.start..self.start + self.padded();
        Claim { user, mode, bytes }
    }

    fn access(&self) -> &Access {
        &self.memory.access
    }
}

/// A use of an allocation, held until it has ended: a queue's, when the device has finished.
pub type Grant = rheon_queue::grant::Grant<Allocation>;

/// Uses of allocations, set out before they are granted, so that granting only waits for them.
pub type Wanted = rheon_queue::grant::Wanted<Allocation>;

/// `len` rounded up to whole words, at least one.
fn padded(len: usize) -> Option<usize> {
    len.max(1).checked_next_multiple_of(WORD)
}

/// A memory that its user divides into allocations: [`Blocks`](rheon_core::Blocks)' on CUDA.
#[derive(Debug)]
pub struct Block(Arc<Memory>);

impl Block {
    /// A block of `len` bytes that hold anything, from a multiple of [`COPY_BLOCK`] on.
    pub fn new(device: &Arc<Device>, freed: &Arc<Freed<Raw>>, len: usize) -> Result<Self> {
        let all = len.checked_add(COPY_BLOCK).and_then(padded);
        let all = all.ok_or_else(|| {
            Error::backend(AllocationError::Room {
                len,
                room: COPY_BLOCK,
            })
        })?;
        let mut memory = Memory::new(device, freed, all, 0)?;
        let past = memory.raw().address % COPY_BLOCK as u64;
        // Less than a block.
        memory.base = usize::try_from(past).map_or(0, |past| (COPY_BLOCK - past) % COPY_BLOCK);
        memory.reach = Reach::new(len);
        Ok(Self(Arc::new(memory)))
    }

    /// Bytes `range` of it, if no other allocation has any of them.
    pub fn take(&self, range: &Range<usize>) -> Result<Allocation> {
        let counted = self.0.reach.take(range)?;
        let bytes = (range.start, range.len());
        Ok(Allocation::counted(Arc::clone(&self.0), bytes, counted))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use rheon_core::{Backend as _, Blocks as _, DType, Frozen, TensorDesc};
    use rheon_queue::{
        access::{self, Use, User},
        grant::Grant,
    };

    use crate::{Backend, Buffer};

    /// While a queue holds the write of the rows behind a frozen buffer, another queue is granted its read of the frozen rows.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn neighbors_are_read_while_the_rows_behind_them_are_written() {
        let backend = Backend::new().unwrap();
        let desc = TensorDesc::new(DType::U8, [1 << 16]);
        let head = backend.alloc_with_room(&desc, desc.byte_len()).unwrap();
        let head: Frozen<Buffer> = backend.freeze(None, head, desc.byte_len()).unwrap();
        let next = backend.alloc_after(&head, &desc).unwrap().unwrap();
        let [writer, reader] = [(); 2].map(|()| User::Queue(access::unique_id()));
        let writing = Grant::one(writer, Arc::clone(&next.0), Use::Write);
        let (granted, read) = mpsc::channel();
        let head = Arc::clone(&head.0);
        thread::spawn(move || granted.send(Grant::one(reader, head, Use::Read)).unwrap());
        let read = read
            .recv_timeout(Duration::from_secs(5))
            .expect("the read waited for the write behind it");
        drop((writing, read));
    }

    /// While the write of one piece of a part is granted, the host writes another, in place and through pinned memory.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_piece_is_written_while_another_of_its_part_is() {
        let backend = Backend::new().unwrap();
        let block = backend.block(256).unwrap();
        let part = Backend::take(&block, 32..66).unwrap();
        // Not whole words.
        let writing = part.0.hold(Use::Write, 0..7);
        let (tell, told) = mpsc::channel();
        let other = Arc::clone(&part.0);
        thread::spawn(move || {
            other.write(7, &[1; 13]).unwrap();
            let fill = |to: &mut [u8]| {
                to.fill(2);
                Ok(())
            };
            other.write_with(20, 14, fill).unwrap();
            tell.send(()).unwrap();
        });
        told.recv_timeout(Duration::from_secs(5))
            .expect("the writes waited for that of another piece");
        drop(writing);
        assert_eq!(
            part.0.read().unwrap()[7..],
            [vec![1; 13], vec![2; 14]].concat()
        );
    }

    /// While a queue holds the read of a part, the host loads those beside it.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_part_is_loaded_while_a_queue_reads_its_neighbour() {
        let backend = Backend::new().unwrap();
        let block = backend.block(256).unwrap();
        let [before, read, after] =
            [0..18, 32..50, 64..82].map(|range| Backend::take(&block, range).unwrap());
        let queue = User::Queue(access::unique_id());
        let reading = Grant::one(queue, Arc::clone(&read.0), Use::Read);
        let (tell, told) = mpsc::channel();
        thread::spawn(move || {
            for part in [&before, &after] {
                part.0.write(0, &[1; 18]).unwrap();
            }
            tell.send(()).unwrap();
        });
        told.recv_timeout(Duration::from_secs(5))
            .expect("the writes waited for the read between them");
        drop(reading);
    }
}
