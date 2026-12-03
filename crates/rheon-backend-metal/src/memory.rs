//! Shared memory and the uses of it.

use std::{ops::Range, ptr, slice, sync::Arc};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use rheon_core::{DType, Error, Result, TensorDesc};

use crate::access::{self, Access, Use, User};

/// One Metal buffer and who uses it.
#[derive(Debug)]
pub struct Allocation {
    id: u64,
    /// Bytes asked for. The Metal buffer may be longer; see [`padded`](Self::padded).
    len: usize,
    raw: Raw,
    access: Access,
}

impl Allocation {
    /// Allocates `len` zeroed bytes.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, len: usize) -> Result<Self> {
        let failed = || Error::Backend(format!("can't allocate {len} bytes"));
        let padded = padded(len)
            .filter(|&padded| padded <= device.maxBufferLength())
            .ok_or_else(failed)?;
        let raw = device
            .newBufferWithLength_options(padded, MTLResourceOptions::StorageModeShared)
            .ok_or_else(failed)?;
        let allocation = Self {
            id: access::unique_id(),
            len,
            raw: Raw(raw),
            access: Access::default(),
        };
        let start = allocation.raw.0.contents().cast::<u8>();
        // SAFETY: shared memory of `padded` bytes, which no one else has yet.
        unsafe { ptr::write_bytes(start.as_ptr(), 0, padded) };
        Ok(allocation)
    }

    /// Allocates a zeroed tensor.
    pub fn for_desc(device: &ProtocolObject<dyn MTLDevice>, desc: &TensorDesc) -> Result<Self> {
        let len = desc
            .checked_byte_len()
            .ok_or_else(|| Error::Shape(format!("{desc:?} is too large")))?;
        Self::new(device, len)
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

/// An allocation from an offset on.
#[derive(Clone, Debug)]
pub struct View {
    allocation: Arc<Allocation>,
    offset: usize,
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
        self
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
        })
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

/// A queue's use of an allocation, held until the GPU has finished with it.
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

impl Drop for Grant {
    fn drop(&mut self) {
        self.allocation.access.end(self.user, self.mode);
    }
}

#[derive(Debug)]
struct Raw(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: a Metal buffer may be retained, released, encoded and asked for its length and address from any thread.
// Its contents are guarded by the allocation's `Access`.
unsafe impl Send for Raw {}
// SAFETY: as for `Send`.
unsafe impl Sync for Raw {}

#[cfg(test)]
mod tests {
    use std::{assert_matches, sync::Arc};

    use rheon_core::Error;

    use crate::Backend;

    use super::{Allocation, View, padded};

    #[test]
    fn views_stay_within_their_allocation() {
        let backend = Backend::new().unwrap();
        let view = View::from(Arc::new(Allocation::new(&backend.device, 16).unwrap()));
        let part = view.range(&(4..12)).unwrap();
        assert_eq!(part.offset(), 4);
        assert_eq!(part.range(&(2..12)).unwrap().offset(), 6);
        #[expect(clippy::reversed_empty_ranges, reason = "refused")]
        for range in [0..13, 13..13, 3..2] {
            assert_matches!(part.range(&range), Err(Error::Shape(_)), "{range:?}");
        }
    }

    #[test]
    fn buffers_are_whole_words() {
        let sizes = [0, 1, 2, 3, 4, 5, 8].map(padded);
        assert_eq!(sizes, [4, 4, 4, 4, 4, 8, 8].map(Some));
        assert_eq!(padded(usize::MAX), None);
    }
}
