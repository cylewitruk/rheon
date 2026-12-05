//! Device memory and the uses of it.

use std::{mem, slice, sync::Arc};

use cudarc::driver::{result, sys};
use rheon_core::{Error, Result, host::Reach};
use rheon_queue::{
    access::{self, Access, Claim, Use, User},
    freed::Freed,
    grant::Claimed,
};

use crate::device::{Device, failed};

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
            .map_err(|e| failed(&format!("allocating {len} bytes"), e))?;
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
        if self.device.bind().is_ok() {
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
                    .map_err(|e| failed("zeroing", e))
            })?;
        }
        Ok(Self {
            id: access::unique_id(),
            raw: Some(raw),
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
}

impl Allocation {
    /// Allocates `len` bytes in a memory of their own, zeroed or holding anything, with room for `room` more behind them, which
    /// hold anything.
    pub fn new(
        device: &Arc<Device>,
        freed: &Arc<Freed<Raw>>,
        (len, room): (usize, usize),
        zeroed: bool,
    ) -> Result<Self> {
        let failed = || Error::Backend(format!("can't allocate {len} and {room} bytes"));
        let own = padded(len).ok_or_else(failed)?;
        let all = own.checked_add(room).and_then(padded).ok_or_else(failed)?;
        let memory = Memory::new(device, freed, all, if zeroed { own } else { 0 })?;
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
        if !self.len.is_multiple_of(WORD) || !len.is_multiple_of(WORD) || self.len == 0 || len == 0
        {
            return None;
        }
        let start = self.start + self.len;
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
        let joined = Self {
            id: access::unique_id(),
            memory: Arc::clone(&last.memory),
            start,
            len: last.start + bytes - start,
        };
        joined.memory.reach.add(joined.end());
        Some(joined)
    }

    /// Whether `next` starts where these end, in the same memory.
    fn precedes(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &next.memory) && self.start + self.len == next.start
    }

    /// Whether `other` is bytes of the same memory.
    #[cfg(feature = "attn")]
    pub fn shares_memory(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &other.memory)
    }

    /// Where the bytes that are theirs alone end.
    fn end(&self) -> usize {
        self.start + self.padded()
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
        self.memory.raw().address + self.start as u64
    }

    /// The device it is on.
    pub fn device(&self) -> &Arc<Device> {
        &self.memory.raw().device
    }

    /// The contents, once no submitted work writes them.
    pub fn read(&self) -> Result<Vec<u8>> {
        let _held = Held::new(self, Use::Read, 0..self.len);
        let mut bytes = vec![0; self.len];
        if self.len > 0 {
            self.device().transfer(false, || {
                // SAFETY: `len` bytes of device memory, which the host's read access keeps writers out of.
                unsafe { result::memcpy_dtoh_sync(&mut bytes, self.address()) }
                    .map_err(|e| failed("reading", e))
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
        let _held = Held::new(self, Use::Write, offset..offset + bytes.len());
        // A copy from pageable memory may return once the bytes are staged, before the device has them: fenced.
        self.device().transfer(true, || {
            // SAFETY: the range is within the allocation, and the host's write access keeps everyone else out of it.
            unsafe { result::memcpy_htod_sync(self.address() + offset as u64, bytes) }
                .map_err(|e| failed("writing", e))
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
        let _held = Held::new(self, Use::Write, offset..offset + len);
        let copied = device.try_transfer(false, || {
            // SAFETY: as in `write`; a copy from pinned memory is synchronous, so the staging bytes may be used again after it.
            unsafe { result::memcpy_htod_sync(self.address() + offset as u64, staging.bytes()) }
                .map_err(|e| failed("writing", e))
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

    fn fits(&self, offset: usize, len: usize) -> Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::Shape(format!(
                "{len} bytes at {offset} of {}",
                self.len
            )));
        }
        Ok(())
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.memory.reach.release(self.end());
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

/// A host use of bytes of an allocation, until it is dropped.
struct Held<'a>(&'a Allocation, Claim);

impl<'a> Held<'a> {
    /// The host's use of bytes `range` of `allocation`.
    fn new(allocation: &'a Allocation, mode: Use, range: std::ops::Range<usize>) -> Self {
        let start = allocation.start + range.start;
        let end = allocation.start + range.end.max(range.start + 1);
        let claim = Claim {
            user: User::Host,
            mode,
            bytes: start..end,
        };
        allocation.access().begin(slice::from_ref(&claim));
        Self(allocation, claim)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.access().end(&self.1);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use rheon_core::{Backend as _, DType, Frozen, TensorDesc};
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
}
