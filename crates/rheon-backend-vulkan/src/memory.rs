//! Coherent mapped buffers. A grant covers only the range a command reads or writes.

use std::{
    collections::BTreeMap,
    mem::MaybeUninit,
    ops::Range,
    os::fd::{FromRawFd as _, OwnedFd},
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicU32, AtomicUsize, Ordering},
    },
    thread,
};

use ash::vk;
use rheon_core::{
    Error, Result,
    backend::BufferError,
    host::Reach,
    records::{COPY_BLOCK, RECORD_ALIGN},
};
use rheon_queue::{
    access::{self, Access, Claim, Use, User},
    freed::Freed,
    grant::Claimed,
};

use crate::{
    device::{Device, VulkanError, failed},
    i915::{DMA_BUF, Hint, Node},
};

/// Exact usage shared by buffer creation and the external-memory capability query.
pub const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// Only a recoverable failure of optional setup may fall back to the ordinary table.
fn export_error(error: vk::Result) -> Error {
    if error == vk::Result::ERROR_DEVICE_LOST {
        failed(error)
    } else {
        Error::capability(error)
    }
}

/// Bytes that a thread clears at a time: fewer aren't worth another thread.
const CLEARED: usize = 64 << 20;

/// Keep independently granted host and device writes on separate cache lines.
const COHERENT_SLOT_ALIGN: usize = 64;

/// Fill `memory` with zeros on up to `threads` threads, or as many as can be started. Every page is touched, so that first
/// loads don't wait for them.
fn clear(memory: &mut [MaybeUninit<u8>], threads: usize) {
    let others = (memory.len() / CLEARED).min(threads).saturating_sub(1);
    let chunks = Mutex::new(memory.chunks_mut(CLEARED));
    let work = || {
        loop {
            let next = chunks.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some(chunk) = next else {
                return;
            };
            chunk.fill(MaybeUninit::new(0));
        }
    };

    thread::scope(|scope| {
        for _ in 0..others {
            // This one does what those that can't be started would have.
            if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
}

/// Free byte ranges, keyed by their starts. Neighbours are coalesced on return.
#[derive(Debug, Default)]
struct Space(BTreeMap<usize, usize>);

impl Space {
    /// Reserve one contiguous interval.
    fn take(&mut self, size: usize) -> Option<Range<usize>> {
        let (&start, &end) = self.0.iter().find(|&(s, e)| e - s >= size)?;
        self.0.remove(&start);
        if start + size < end {
            self.0.insert(start + size, end);
        }
        Some(start..start + size)
    }

    /// Return a reservation to the free list.
    fn release(&mut self, mut range: Range<usize>) {
        if let Some((&start, &end)) = self.0.range(..range.start).next_back()
            && end == range.start
        {
            self.0.remove(&start);
            range.start = start;
        }
        if let Some(end) = self.0.remove(&range.end) {
            range.end = end;
        }
        self.0.insert(range.start, range.end);
    }
}

/// What `allocate` gives of the first of `types` that has room, once `let_go` has let go of what is kept, if it kept any. Fails with the first
/// type's failure if none has, and at once with one that isn't for want of room.
fn first_with_room<T>(
    types: &[u32],
    allocate: impl Fn(u32) -> Result<T, vk::Result>,
    let_go: impl FnOnce() -> bool,
) -> Result<T, vk::Result> {
    let full = |error: &vk::Result| {
        matches!(
            *error,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_TOO_MANY_OBJECTS
        )
    };
    let (&best, others) = types.split_first().ok_or(vk::Result::ERROR_UNKNOWN)?;
    let mut first = match allocate(best) {
        Err(error) if full(&error) => error,
        result => return result,
    };
    // What is kept may be all that is in the way of the best.
    if let_go() {
        first = match allocate(best) {
            Err(error) if full(&error) => error,
            result => return result,
        };
    }
    for &other in others {
        match allocate(other) {
            Err(error) if full(&error) => {}
            result => return result,
        }
    }
    Err(first)
}

/// One Vulkan allocation, including partially constructed states for cleanup.
#[derive(Debug)]
struct Raw {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host: Option<NonNull<u8>>,
    address: u64,
    bytes: usize,
    cost: usize,
    count: Arc<AtomicU32>,
}

// SAFETY: the mapping is valid across threads. Access is confined to disjoint reservations under grants.
unsafe impl Send for Raw {}
// SAFETY: sharing the handle grants no access to the mapped contents.
unsafe impl Sync for Raw {}

impl Raw {
    /// The coherent types supported by this buffer, cached memory first, for readback.
    fn memory_types(device: &Device, req: vk::MemoryRequirements) -> Result<Vec<u32>> {
        let visible =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = &device.memory.memory_types[..device.memory.memory_type_count as usize];
        let mut usable: Vec<_> = (0..)
            .zip(types)
            .filter(|(i, t)| {
                req.memory_type_bits & (1 << i) != 0
                    && t.property_flags.contains(visible)
                    && !t
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD)
                    && req.size <= device.memory.memory_heaps[t.heap_index as usize].size
            })
            .collect();
        if usable.is_empty() {
            return Err(Error::capability(VulkanError::MemoryType));
        }
        let cached = vk::MemoryPropertyFlags::HOST_CACHED;
        usable.sort_by_key(|(_, t)| !t.property_flags.contains(cached));
        Ok(usable.into_iter().map(|(i, _)| i).collect())
    }

    /// Allocate and map one host-visible buffer.
    fn new(device: &Arc<Device>, bytes: usize, pool: &Pool, export: bool) -> Result<Self> {
        let map_error = |error: vk::Result| {
            if export {
                export_error(error)
            } else {
                failed(error)
            }
        };
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(DMA_BUF);
        let mut desc = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if export {
            desc = desc.push_next(&mut external);
        }
        let mut raw = Self {
            device: Arc::clone(device),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            host: None,
            address: 0,
            bytes,
            cost: 0,
            count: Arc::clone(&pool.count),
        };
        let driver = &device.raw;
        // SAFETY: the size is positive and within the device buffer limit.
        raw.buffer = unsafe { driver.create_buffer(&desc, None) }.map_err(map_error)?;
        // SAFETY: this buffer belongs to the device.
        let req = unsafe { driver.get_buffer_memory_requirements(raw.buffer) };
        let types = Self::memory_types(device, req)?;
        raw.cost = usize::try_from(req.size)
            .map_err(|_| Error::capability(VulkanError::AllocationSize))?;
        if pool.count.load(Ordering::Relaxed) >= device.limits.allocations {
            pool.freed.clear();
        }
        if raw.cost > device.limits.buffer
            || pool.count.load(Ordering::Relaxed) >= device.limits.allocations
        {
            return Err(if export {
                Error::capability(VulkanError::AllocationLimit)
            } else {
                Error::backend(VulkanError::AllocationLimit)
            });
        }
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(raw.buffer);
        let mut exported = vk::ExportMemoryAllocateInfo::default().handle_types(DMA_BUF);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .push_next(&mut flags)
            .push_next(&mut dedicated);
        if export {
            info = info.push_next(&mut exported);
        }
        let allocate = |index: u32| {
            let info = info.memory_type_index(index);
            // SAFETY: allocation is serialized by the pool, with a type and the size required by this buffer.
            unsafe { driver.allocate_memory(&info, None) }
        };
        raw.memory = first_with_room(&types, allocate, || {
            let kept = pool.freed.cost() != 0;
            pool.freed.clear();
            kept
        })
        .map_err(map_error)?;
        pool.count.fetch_add(1, Ordering::Relaxed);
        // SAFETY: one binding at offset zero, one coherent mapping, valid until the last reservation is gone.
        unsafe {
            driver
                .bind_buffer_memory(raw.buffer, raw.memory, 0)
                .map_err(map_error)?;
            let address = driver
                .map_memory(raw.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(map_error)?;
            raw.host = Some(
                NonNull::new(address.cast())
                    .ok_or_else(|| Error::capability(VulkanError::Mapping))?,
            );
            raw.address = driver.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(raw.buffer),
            );
        }
        if raw.address == 0
            || !raw.address.is_multiple_of(RECORD_ALIGN as u64)
            || raw.address.checked_add(bytes as u64).is_none()
        {
            return Err(Error::capability(VulkanError::Address));
        }
        Ok(raw)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        let driver = &self.device.raw;
        // SAFETY: no reservations survive. Only owned handles or null handles reach destruction.
        unsafe {
            if self.host.is_some() {
                driver.unmap_memory(self.memory);
            }
            driver.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                driver.free_memory(self.memory, None);
                self.count.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

/// How the ranges of a page are given out.
#[derive(Debug)]
enum Room {
    /// Wherever they fit, by the pool.
    Pooled(Mutex<Space>),
    /// Where the user of a [`Block`] says, from byte `base` on.
    Divided { base: usize, reach: Reach },
}

impl Room {
    /// Reserve `size` bytes where the pool finds them first.
    fn first(&self, size: usize) -> Option<Range<usize>> {
        match self {
            Self::Pooled(space) => {
                let mut space = space.lock().unwrap_or_else(PoisonError::into_inner);
                space.take(size)
            }
            Self::Divided { .. } => None,
        }
    }

    /// Return a reservation.
    fn release(&self, range: Range<usize>) {
        match self {
            Self::Pooled(space) => {
                let mut space = space.lock().unwrap_or_else(PoisonError::into_inner);
                space.release(range);
            }
            Self::Divided { base, reach } => reach.release(&(range.start - base..range.end - base)),
        }
    }
}

/// Active reservations share one mapping and one range tracker.
#[derive(Debug)]
struct Page {
    id: u64,
    access: Access,
    /// Highest reserved end on this page. First-fit always takes the start of a free range.
    initialized: AtomicUsize,
    room: Room,
    raw: Option<Raw>,
    freed: Option<Arc<Freed<Raw>>>,
}

impl Page {
    /// Reserve the first slot. Only ordinary pages can return to the cache.
    fn new(raw: Raw, size: usize, freed: Option<Arc<Freed<Raw>>>) -> Arc<Self> {
        let bytes = raw.bytes;
        let mut space = Space::default();
        if size < bytes {
            space.release(size..bytes);
        }
        Self::of(raw, Room::Pooled(Mutex::new(space)), freed)
    }

    fn of(raw: Raw, room: Room, freed: Option<Arc<Freed<Raw>>>) -> Arc<Self> {
        Arc::new(Self {
            id: access::unique_id(),
            access: Access::default(),
            initialized: AtomicUsize::new(0),
            room,
            raw: Some(raw),
            freed,
        })
    }

    fn raw(&self) -> &Raw {
        self.raw
            .as_ref()
            .expect("mapped until the last slot is returned")
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        if let (Some(raw), Some(freed)) = (self.raw.take(), &self.freed) {
            freed.keep(raw.bytes, raw.cost, raw);
        }
    }
}

/// Keep frequent small reservations away from slabs full of expert records.
#[derive(Debug, Default)]
struct Pages {
    small: Vec<Weak<Page>>,
    large: Vec<Weak<Page>>,
}

/// Pages are retained while in use, then cached within the backend's freed-memory budget.
#[derive(Debug, Default)]
pub struct Pool {
    /// Both size classes share the same allocation-count limit.
    pages: Mutex<Pages>,
    freed: Arc<Freed<Raw>>,
    count: Arc<AtomicU32>,
}

impl Pool {
    /// Set how many bytes of fully free pages may stay mapped.
    pub fn keep(&self, bytes: usize) {
        self.freed.limit(bytes);
    }

    /// Bytes retained in wholly free pages.
    pub fn kept_bytes(&self) -> usize {
        self.freed.cost()
    }

    /// Keep the permanent SiLU table out of the transient tensor slabs.
    /// Otherwise the slab containing it can never return to the free pool.
    pub fn permanent(&self, device: &Arc<Device>, len: usize) -> Result<Arc<Allocation>> {
        let raw = Raw::new(device, len, self, false)?;
        // SAFETY: the new mapping exclusively owns all len bytes. Initialize
        // before exposing any of them through a Rust reference.
        unsafe {
            ptr::write_bytes(raw.host.expect("mapped table").as_ptr(), 0, len);
        }
        Ok(Allocation::dedicated(raw, len))
    }

    /// Keep a private copy outside both page lists. A DMA-BUF must never cover unrelated data.
    pub fn export_table(&self, source: &Allocation) -> Result<Option<Arc<Hint>>> {
        let device = source.device();
        device.health.check()?;
        let Some(file) = device.render.and_then(Node::open) else {
            return Ok(None);
        };
        let len = source.len;
        let raw = {
            let _held = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            Raw::new(device, len, self, true)?
        };

        // SAFETY: the fresh, coherent mapping has exactly len writable bytes and no aliases.
        source.read_with(|bytes| unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                raw.host.expect("mapped table").as_ptr(),
                len,
            );
        })?;
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(raw.memory)
            .handle_type(DMA_BUF);
        // SAFETY: this dedicated allocation was created for DMA-BUF export. Success transfers fd ownership.
        let shared = unsafe {
            OwnedFd::from_raw_fd(device.export().get_memory_fd(&info).map_err(export_error)?)
        };
        let table = Allocation::dedicated(raw, len);
        Ok(Hint::import(file, table, &shared))
    }

    /// Allocate a block of `len` bytes, all zero, for its user to divide.
    pub fn block(&self, device: &Arc<Device>, len: usize) -> Result<Block> {
        device.health.check()?;
        let bytes = (len.checked_add(COPY_BLOCK))
            .and_then(|n| n.checked_next_multiple_of(RECORD_ALIGN))
            .filter(|&n| n <= device.limits.buffer)
            .ok_or_else(|| Error::backend(VulkanError::BufferSize))?;
        let raw = {
            let _held = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            Raw::new(device, bytes, self, false).map_err(|e| device.health.observe(e))?
        };

        // Records are read straight to where the host has them. The device needs them at multiples of `RECORD_ALIGN` only.
        let host = raw.host.expect("mapped block").as_ptr();
        let base = host.align_offset(COPY_BLOCK);
        // SAFETY: the fresh mapping has `bytes` writable bytes and no aliases.
        let mapped = unsafe { slice::from_raw_parts_mut(host.cast::<MaybeUninit<u8>>(), bytes) };
        // No uninitialized bytes may become visible to Rust.
        clear(
            mapped,
            thread::available_parallelism()
                .map_or(1, usize::from)
                .min(8),
        );

        let reach = Reach::new(len);
        // It is too large to keep for other allocations.
        Ok(Block(Page::of(raw, Room::Divided { base, reach }, None)))
    }

    /// Suballocate a slot. Unset slots may keep initialized bytes from an earlier use.
    pub fn allocate(
        &self,
        device: &Arc<Device>,
        len: usize,
        zero: bool,
    ) -> Result<Arc<Allocation>> {
        device.health.check()?;
        // A small tensor should not pin a fraction of a discrete device's entire heap.
        let target = (device.limits.buffer / 128).min(32 << 20);
        let target = target / RECORD_ALIGN * RECORD_ALIGN;
        let large = len > target / 8;
        let alignment = if large {
            COPY_BLOCK
        } else {
            COHERENT_SLOT_ALIGN
        };
        let size = len
            .max(1)
            .checked_next_multiple_of(alignment)
            .filter(|&n| n <= device.limits.buffer)
            .ok_or_else(|| Error::capability(VulkanError::BufferSize))?;
        let mut held = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        let pages = if large {
            &mut held.large
        } else {
            &mut held.small
        };
        pages.retain(|page| page.strong_count() != 0);
        let mut slot = None;
        for page in pages.iter().rev().filter_map(Weak::upgrade) {
            if let Some(range) = page.room.first(size) {
                slot = Some((page, range));
                break;
            }
        }

        let (page, range) = if let Some(found) = slot {
            found
        } else {
            // Size ordinary slabs as a fraction of the largest buffer. Fit an integral number of large records.
            let bytes = if size > target / 2 {
                size
            } else if size > target / 8 {
                target / size * size
            } else {
                target
            };
            // Do not pin a previously freed, oversized record slab for a small tensor.
            let cached = if large {
                self.freed.take_at_least(size)
            } else {
                self.freed.take(bytes)
            };
            let raw = match cached {
                Some(raw) => raw,
                None => {
                    Raw::new(device, bytes, self, false).map_err(|e| device.health.observe(e))?
                }
            };
            let page = Page::new(raw, size, Some(Arc::clone(&self.freed)));
            pages.push(Arc::downgrade(&page));
            (page, 0..size)
        };
        // Under the pool lock a first-fit reservation cannot skip virgin bytes. Zero padding too, as future
        // reservations can split a returned slot differently. The reservation stays exclusive until initialized.
        let initialized = page.initialized.fetch_max(range.end, Ordering::Relaxed);
        drop(held);
        let slot = Arc::new(Allocation {
            page,
            range,
            len,
            id: access::unique_id(),
            parent: None,
        });
        if zero || slot.range.end > initialized {
            // SAFETY: the slot is exclusively ours and no uninitialized bytes may become visible to Rust.
            unsafe {
                ptr::write_bytes(slot.host(), 0, slot.range.len());
            }
        }
        Ok(slot)
    }
}

/// Memory that its user divides into allocations.
#[derive(Debug)]
pub struct Block(Arc<Page>);

impl Block {
    /// The most bytes that one can have on `device`, less what it may take to align it: a multiple of what drivers round sizes up to, so
    /// that they stay within its limits.
    pub fn largest(device: &Device) -> usize {
        const ROUNDED: usize = 2 << 20;
        (device.limits.buffer / ROUNDED * ROUNDED).saturating_sub(COPY_BLOCK)
    }

    /// Bytes `range` of it, if no other allocation has any of them.
    pub fn take(&self, range: &Range<usize>) -> Result<Allocation> {
        let page = &self.0;
        page.raw().device.health.check()?;
        let Room::Divided { base, reach } = &page.room else {
            unreachable!("the user divides a block's page")
        };
        let counted = reach.take(range)?;
        Ok(Allocation {
            page: Arc::clone(page),
            range: base + counted.start..base + counted.end,
            len: range.len(),
            id: access::unique_id(),
            parent: None,
        })
    }
}

/// One independently tracked slot. Commands and grants keep it alive.
#[derive(Debug)]
pub struct Allocation {
    page: Arc<Page>,
    range: Range<usize>,
    pub len: usize,
    pub id: u64,
    /// Holds the reservation when this is a view of its memory.
    parent: Option<Arc<Allocation>>,
}

impl Allocation {
    /// One initialized allocation owns this entire mapping.
    fn dedicated(raw: Raw, len: usize) -> Arc<Self> {
        Arc::new(Self {
            page: Page::new(raw, len, None),
            range: 0..len,
            len,
            id: access::unique_id(),
            parent: None,
        })
    }

    /// A read-only view for an internal matrix in a record.
    pub fn view(self: &Arc<Self>, range: Range<usize>) -> Result<Arc<Self>> {
        if range.start > range.end || range.end > self.len {
            return Err(Error::mismatch(BufferError::Write {
                offset: range.start,
                len: range.len(),
                held: self.len,
            }));
        }
        Ok(Arc::new(Self {
            page: Arc::clone(&self.page),
            range: self.range.start + range.start..self.range.start + range.end,
            len: range.len(),
            id: access::unique_id(),
            parent: Some(Arc::clone(self)),
        }))
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.page.raw().device
    }
    pub fn address(&self) -> u64 {
        self.page.raw().address + self.range.start as u64
    }

    fn host(&self) -> *mut u8 {
        self.page
            .raw()
            .host
            .expect("mapped slot")
            .as_ptr()
            .wrapping_add(self.range.start)
    }

    /// Borrow the initialized contents only under a host read grant.
    pub fn read_with<T>(&self, look: impl FnOnce(&[u8]) -> T) -> Result<T> {
        let _held = self.page.access.hold(self.range.clone(), Use::Read);
        self.device().health.check()?;
        // SAFETY: a granted, initialized range. Device and host writes are excluded.
        Ok(look(unsafe {
            slice::from_raw_parts(self.host(), self.len)
        }))
    }

    /// Write only the granted interval. Independent SSD reads may proceed concurrently.
    pub fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::mismatch(BufferError::Write {
                offset,
                len,
                held: self.len,
            }));
        }
        if len == 0 {
            self.device().health.check()?;
            return fill(&mut []);
        }
        let start = self.range.start + offset;
        let _held = self.page.access.hold(start..start + len, Use::Write);
        self.device().health.check()?;
        // SAFETY: the bounds check and the write grant make this slice exclusive.
        fill(unsafe { slice::from_raw_parts_mut(self.host().add(offset), len) })
    }

    pub fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.write_with(offset, bytes.len(), |dest| {
            dest.copy_from_slice(bytes);
            Ok(())
        })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.parent.is_none() {
            self.page.room.release(self.range.clone());
        }
    }
}

impl Claimed for Allocation {
    fn memory_id(&self) -> u64 {
        self.page.id
    }
    fn claim(&self, user: User, mode: Use) -> Claim {
        Claim {
            user,
            mode,
            bytes: self.range.clone(),
        }
    }
    fn access(&self) -> &Access {
        &self.page.access
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, cell::RefCell};

    use super::{CLEARED, Error, MaybeUninit, Space, clear, export_error, first_with_room, vk};

    /// Missing support permits fallback. Device loss must reach the caller.
    #[test]
    fn export_failures() {
        assert_matches!(
            export_error(vk::Result::ERROR_DEVICE_LOST),
            Error::DeviceLost(_)
        );
        assert_matches!(
            export_error(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE),
            Error::Capability(_)
        );
    }

    /// A recycled hole fits exactly and may coalesce with both neighbours.
    #[test]
    fn slots_do_not_overlap() {
        let mut free = Space::default();
        free.release(0..96);
        assert_eq!(free.take(32), Some(0..32));
        assert_eq!(free.take(16), Some(32..48));
        assert_eq!(free.take(32), Some(48..80));
        free.release(32..48);
        assert_eq!(free.take(32), None);
        free.release(0..32);
        free.release(48..80);
        assert_eq!(free.take(96), Some(0..96));
        assert_eq!(free.take(1), None);
    }

    /// A type without room gives way to the next, once what is kept has gone; any other failure ends it.
    #[test]
    fn memory_comes_from_the_first_type_with_room() {
        let full = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let lost = vk::Result::ERROR_DEVICE_LOST;
        let tried = RefCell::new(Vec::new());
        let run = |answers: &[Result<u8, vk::Result>], kept: bool| {
            tried.borrow_mut().clear();
            let answer = |index: u32| {
                let mut tried = tried.borrow_mut();
                tried.push(index);
                answers[tried.len() - 1]
            };
            let got = first_with_room(&[4, 1, 2], answer, || kept);
            (got, tried.borrow().clone())
        };
        assert_eq!(run(&[Ok(7)], true), (Ok(7), vec![4]));
        assert_eq!(run(&[Err(full), Ok(7)], true), (Ok(7), vec![4, 4]));
        assert_eq!(run(&[Err(full), Ok(7)], false), (Ok(7), vec![4, 1]));
        assert_eq!(run(&[Err(full); 4], true), (Err(full), vec![4, 4, 1, 2]));
        assert_eq!(run(&[Err(lost)], true), (Err(lost), vec![4]));
        assert_eq!(run(&[Err(full), Err(lost)], false), (Err(lost), vec![4, 1]));
    }

    /// All of a memory is cleared, whatever its size and however many threads there are.
    #[test]
    fn all_is_cleared() {
        let sizes = [0, 1, CLEARED, CLEARED + 1, 3 * CLEARED - 5];
        for (len, threads) in sizes
            .into_iter()
            .flat_map(|len| [(len, 0), (len, 1), (len, 5)])
        {
            let mut memory = vec![MaybeUninit::new(7_u8); len];
            clear(&mut memory, threads);
            // SAFETY: made of values.
            assert!(memory.iter().all(|byte| unsafe { byte.assume_init() } == 0));
        }
    }
}
