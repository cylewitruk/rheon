//! The device: its context, streams, events, and pinned host memory for copies.

#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::{
    collections::BTreeMap,
    fmt, mem,
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc, Mutex, PoisonError, RwLockReadGuard, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use cudarc::driver::{
    CudaContext,
    result::{self, DriverError, stream::StreamKind},
    sys::{self, CUresult as Code},
};
use rheon_core::{Error, Result};
use rheon_devices::{GpuChoice, GpuInfo};
use rheon_queue::{device::Health, freed::Freed};

/// The CUDA device or its bindings are unavailable.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    /// The driver library could not be loaded.
    #[error("no CUDA driver")]
    Driver,
    /// The driver predates the required bindings.
    #[error("CUDA driver {version} is older than {DRIVER}")]
    Version {
        /// Version reported by the driver.
        version: i32,
    },
    /// Opening the backend panicked while resolving driver or compiler functions.
    #[error("the CUDA driver or compiler lacks functions this backend needs")]
    Bindings,
    /// The host allocator returned null.
    #[error("CUDA returned null for {bytes} pinned bytes")]
    Null {
        /// Byte count.
        bytes: usize,
    },
}

/// The driver call whose native result is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverOperation {
    /// Query the driver version.
    Version,
    /// List the devices.
    List,
    /// Open the primary context.
    Open {
        /// Requested device ordinal.
        ordinal: usize,
    },
    /// Query the grid limit.
    GridLimit,
    /// Query device memory.
    Memory,
    /// Read the compute capability.
    Architecture,
    /// Bind the current thread to the context.
    Bind,
    /// Load the compiled module.
    Load,
    /// Look up a kernel by entry point.
    Lookup {
        /// Device entry point.
        name: &'static str,
    },
    /// Submit a kernel.
    Launch {
        /// Device entry point.
        name: &'static str,
        /// Blocks in the grid.
        blocks: u32,
        /// Threads per block.
        threads: u32,
    },
    /// Allocate device memory.
    Allocate {
        /// Requested bytes.
        bytes: usize,
    },
    /// Allocate pinned host memory.
    Pin {
        /// Requested bytes.
        bytes: usize,
    },
    /// Initialize device storage.
    Zero,
    /// Read from device memory.
    Read,
    /// Write to device memory.
    Write,
    /// Copy between device buffers.
    Copy,
    /// Wait for the default stream.
    Fence,
    /// Create a non-blocking stream.
    Stream,
    /// Wait for a submission stream.
    Synchronize,
    /// Create a completion event.
    Event,
    /// Record an event on a stream.
    Record,
    /// Wait for a completion event.
    Complete,
    /// Enqueue a host function.
    Callback,
}

/// The failing driver call and its original CUDA result.
#[derive(thiserror::Error)]
#[error("CUDA {operation:?}: {code:?}", code = .source.0)]
pub struct DriverFailure {
    /// The operation that returned the error.
    pub operation: DriverOperation,
    /// The original driver error.
    #[source]
    pub source: DriverError,
}

// DriverError's Debug calls the driver again, which may no longer be available.
impl fmt::Debug for DriverFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DriverFailure")
            .field("operation", &self.operation)
            .field("code", &self.source.0)
            .finish()
    }
}

/// Codes that invalidate an established context or leave the process unable to launch work.
pub fn failed(operation: DriverOperation, source: DriverError) -> Error {
    let failure = DriverFailure { operation, source };
    match source.0 {
        Code::CUDA_ERROR_DEINITIALIZED
        | Code::CUDA_ERROR_CONTEXT_IS_DESTROYED
        // Uncorrectable memory errors leave device data untrustworthy.
        | Code::CUDA_ERROR_ECC_UNCORRECTABLE
        | Code::CUDA_ERROR_CONTAINED
        | Code::CUDA_ERROR_ILLEGAL_ADDRESS
        | Code::CUDA_ERROR_LAUNCH_TIMEOUT
        | Code::CUDA_ERROR_ASSERT
        | Code::CUDA_ERROR_HARDWARE_STACK_ERROR
        | Code::CUDA_ERROR_ILLEGAL_INSTRUCTION
        | Code::CUDA_ERROR_MISALIGNED_ADDRESS
        | Code::CUDA_ERROR_INVALID_ADDRESS_SPACE
        | Code::CUDA_ERROR_INVALID_PC
        | Code::CUDA_ERROR_LAUNCH_FAILED
        | Code::CUDA_ERROR_TENSOR_MEMORY_LEAK
        | Code::CUDA_ERROR_MPS_CLIENT_TERMINATED
        | Code::CUDA_ERROR_EXTERNAL_DEVICE => Error::device_lost(failure),
        _ => Error::backend(failure),
    }
}

/// The oldest driver this backend binds to: CUDA 12.8.
const DRIVER: i32 = 12080;

/// The devices open in this process, by ordinal. Backends opened on one device share its state, as they share its context.
static OPEN: Mutex<BTreeMap<usize, Weak<Device>>> = Mutex::new(BTreeMap::new());

/// The ordinal of the device that `choice` names. Fails if there is none, or if the driver is older than [`DRIVER`].
fn find(choice: GpuChoice) -> Result<usize> {
    let mut version = 0;
    // SAFETY: it writes one integer, which is there.
    unsafe { sys::cuDriverGetVersion(&raw mut version) }
        .result()
        .map_err(|e| failed(DriverOperation::Version, e))?;
    if version < DRIVER {
        return Err(Error::capability(DeviceError::Version { version }));
    }

    let count = match result::init().and_then(|()| result::device::get_count()) {
        Err(DriverError(Code::CUDA_ERROR_NO_DEVICE)) => 0,
        count => count.map_err(|e| failed(DriverOperation::List, e))?,
    };
    resolve(choice, count, |number| {
        let device = answered(result::device::get(number))?;
        let name = device.map(|device| answered(result::device::get_name(device)));
        let name = name.transpose()?.flatten();
        let uuid = device.map(|device| answered(uuid_of(device)));
        let uuid = uuid.transpose()?.flatten();
        Ok(GpuInfo {
            ordinal: number.unsigned_abs() as usize,
            name: name.unwrap_or_else(|| "unknown".to_owned()),
            kind: None,
            uuid: uuid.map(Into::into),
            driver: format!("CUDA {}.{}", version / 1000, version % 1000 / 10),
        })
    })
}

/// What the driver returned about a device, or none if it couldn't. Fails if the failure leaves this process unable to use CUDA.
fn answered<T>(answer: Result<T, DriverError>) -> Result<Option<T>> {
    match answer.map_err(|e| failed(DriverOperation::List, e)) {
        Err(error) if error.fault().is_none() => Ok(None),
        answer => answer.map(Some),
    }
}

/// The ordinal, of `count` devices, that `choice` names. Only a choice that isn't one of these ordinals has `info` describe the devices, so that one that
/// doesn't answer keeps nobody from another.
fn resolve(choice: GpuChoice, count: i32, info: impl Fn(i32) -> Result<GpuInfo>) -> Result<usize> {
    match choice {
        GpuChoice::Ordinal(ordinal) if i32::try_from(ordinal).is_ok_and(|it| it < count) => {
            Ok(ordinal)
        }
        _ => {
            let listed = (0..count).map(info).collect::<Result<_>>()?;
            let chosen = choice.among(listed);
            Ok(chosen.map_err(Error::request)?.ordinal)
        }
    }
}

/// The UUID of `device`. The bindings' own function returns that of the whole GPU for an instance of one.
fn uuid_of(device: sys::CUdevice) -> Result<[u8; 16], DriverError> {
    let mut uuid = sys::CUuuid { bytes: [0; 16] };
    // SAFETY: the driver listed the device, and writes a UUID, which is there.
    unsafe { sys::cuDeviceGetUuid_v2(&raw mut uuid, device) }.result()?;
    // Its bytes are C's `char`, which is signed on some targets.
    Ok(uuid.bytes.map(|byte| byte.to_ne_bytes()[0]))
}

/// A context on one device, and the pinned host memory kept for copies to it.
#[derive(Debug)]
pub struct Device {
    context: Arc<CudaContext>,
    staging: Freed<Staging>,
    /// Whether work on the device failed in a way that leaves it unknown what is still running: nothing may use it any more.
    health: Health,
    /// The most blocks a launch's grid has.
    max_grid: u32,
    /// Bytes of its memory.
    memory: usize,
    /// Bytes copied from device memory to device memory, transfers that the host waited for, and memories zeroed.
    traffic: [AtomicU64; 3],
}

/// Where traffic is counted.
const COPIED: usize = 0;
const TRANSFERS: usize = 1;
const ZEROED: usize = 2;

/// What a device has moved since it was opened: by every backend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Bytes copied from device memory to device memory.
    pub copied: u64,
    /// Copies between the host and the device that the host waited for.
    pub transfers: u64,
    /// Memories zeroed when they were allocated.
    pub zeroed: u64,
}

impl Device {
    /// Opens the device that `choice` names, or gives the one already open. Fails, rather than panicking, if there is no driver, an older
    /// one, or no such device.
    pub fn new(choice: GpuChoice) -> Result<Arc<Self>> {
        // SAFETY: it only tries to load the driver's library.
        if !unsafe { sys::is_culib_present() } {
            return Err(Error::capability(DeviceError::Driver));
        }
        let ordinal = contained(|| find(choice))?;

        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(device) = open.get(&ordinal).and_then(Weak::upgrade) {
            return Ok(device);
        }
        let device = contained(|| Self::open(ordinal))?;
        open.insert(ordinal, Arc::downgrade(&device));
        Ok(device)
    }

    fn open(ordinal: usize) -> Result<Arc<Self>> {
        let context =
            CudaContext::new(ordinal).map_err(|e| failed(DriverOperation::Open { ordinal }, e))?;
        let max_grid = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)
            .map_err(|e| failed(DriverOperation::GridLimit, e))?;
        let memory = context
            .total_mem()
            .map_err(|e| failed(DriverOperation::Memory, e))?;
        Ok(Arc::new(Self {
            context,
            staging: Freed::default(),
            health: Health::default(),
            max_grid: u32::try_from(max_grid).unwrap_or(u32::MAX),
            memory,
            traffic: Default::default(),
        }))
    }

    /// Counts `len` bytes copied on the device.
    pub fn copied(&self, len: usize) {
        self.traffic[COPIED].fetch_add(len as u64, Ordering::Relaxed);
    }

    /// What it has moved.
    pub fn traffic(&self) -> Traffic {
        let [copied, transfers, zeroed] = self
            .traffic
            .each_ref()
            .map(|count| count.load(Ordering::Relaxed));
        Traffic {
            copied,
            transfers,
            zeroed,
        }
    }

    /// Makes the context current on this thread, for the driver's calls. Fails once the device is [broken](Self::check).
    pub fn bind(&self) -> Result<()> {
        self.bind_thread().map_err(|error| self.observe(error))
    }

    /// Binds without publishing under the submission gate. Event recording publishes after release.
    pub fn bind_thread(&self) -> Result<()> {
        self.check()?;
        self.context
            .bind_to_thread()
            .map_err(|e| failed(DriverOperation::Bind, e))
    }

    /// Fails once the device is broken.
    pub fn check(&self) -> Result<()> {
        self.health.check()
    }

    /// Publish driver loss once the submission guard has been released.
    pub fn observe(&self, error: Error) -> Error {
        self.health.observe(error)
    }

    /// Leave to put work on the device, until it is dropped. Fails once the device is broken.
    pub fn submitting(&self) -> Result<RwLockReadGuard<'_, ()>> {
        self.health.submitting()
    }

    /// The most blocks a launch's grid has.
    pub const fn max_grid(&self) -> u32 {
        self.max_grid
    }

    /// Bytes of its memory, used or not.
    pub const fn memory(&self) -> usize {
        self.memory
    }

    /// Runs `copy`, a transfer between the host and the device, with leave to put work on the device and its context bound; then,
    /// if `fence`, waits until what the host put on the default stream has run: zeroing, and copies from pageable memory, may return
    /// before the device has done them. If the transfer or the wait fails, what is still running isn't known: the device breaks,
    /// once that leave has ended.
    pub fn transfer<T>(&self, fence: bool, copy: impl FnOnce() -> Result<T>) -> Result<T> {
        self.try_transfer(fence, copy).map_err(|(error, _)| error)
    }

    /// The same, saying with an error whether the copy was put to the driver: if not, nothing it reads or writes is in use.
    pub fn try_transfer<T>(
        &self,
        fence: bool,
        copy: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<T, (Error, bool)> {
        self.run(fence, TRANSFERS, copy)
    }

    /// Runs `zero`, which zeroes device memory, as [`transfer`](Self::transfer) runs a transfer, and waits until it has run.
    pub fn zero<T>(&self, zero: impl FnOnce() -> Result<T>) -> Result<T> {
        self.run(true, ZEROED, zero).map_err(|(error, _)| error)
    }

    /// Runs `copy` as [`try_transfer`](Self::try_transfer) says, counted as `count` of the traffic once it is put to the driver.
    fn run<T>(
        &self,
        fence: bool,
        count: usize,
        copy: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<T, (Error, bool)> {
        let mut issued = false;
        let done = (|| {
            let _submitting = self.submitting()?;
            self.context
                .bind_to_thread()
                .map_err(|e| failed(DriverOperation::Bind, e))?;
            issued = true;
            self.traffic[count].fetch_add(1, Ordering::Relaxed);
            let copied = copy()?;
            if fence {
                // SAFETY: the default stream of the context just bound always exists.
                unsafe { result::stream::synchronize(result::stream::null()) }
                    .map_err(|e| failed(DriverOperation::Fence, e))?;
            }
            Ok(copied)
        })();
        // A failure before the copy changes nothing on the device; after it, what runs isn't known.
        match done {
            Ok(copied) => Ok(copied),
            Err(error) if issued => Err((Error::Upstream(self.health.fail(error)), true)),
            Err(error) => Err((self.observe(error), false)),
        }
    }

    /// The context.
    pub const fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// Pinned host memory of `len` bytes, kept or new.
    pub fn staging(&self, len: usize) -> Result<Staging> {
        match self.staging.take(len) {
            Some(staging) => Ok(staging),
            None => Staging::new(Arc::clone(&self.context), len).map_err(|e| self.observe(e)),
        }
    }

    /// Keeps `staging` to be used again, if there is room.
    pub fn give_back(&self, staging: Staging) {
        self.staging.keep(staging.len, staging.len, staging);
    }

    /// Keeps pinned host memory that copies are done with: at most `most` bytes. At first, none is kept.
    pub fn keep_staging(&self, most: usize) {
        self.staging.limit(most);
    }
}

/// `open`'s result; a panic, such as a binding's for a function the driver lacks, as an error.
pub fn contained<T>(open: impl FnOnce() -> Result<T>) -> Result<T> {
    rheon_queue::contain(open).unwrap_or_else(|| Err(Error::capability(DeviceError::Bindings)))
}

/// Pinned host memory, which copies to and from the device read and write without another copy.
#[derive(Debug)]
pub struct Staging {
    context: Arc<CudaContext>,
    bytes: NonNull<u8>,
    len: usize,
}

// SAFETY: the memory is owned by this value alone, and the driver's calls on it may come from any thread.
unsafe impl Send for Staging {}
// SAFETY: as above; shared references only read the pointer and length.
unsafe impl Sync for Staging {}

impl Staging {
    fn new(context: Arc<CudaContext>, len: usize) -> Result<Self> {
        context
            .bind_to_thread()
            .map_err(|e| failed(DriverOperation::Bind, e))?;
        // SAFETY: allocates host memory; the driver has no empty allocations, so there is at least a byte.
        let bytes = unsafe { result::malloc_host(len.max(1), 0) }
            .map_err(|e| failed(DriverOperation::Pin { bytes: len }, e))?;
        let bytes = NonNull::new(bytes.cast::<u8>())
            .ok_or_else(|| Error::backend(DeviceError::Null { bytes: len }))?;
        // SAFETY: `len` bytes that only this value has; they hold anything until written, and a slice of them must be initialized.
        unsafe { ptr::write_bytes(bytes.as_ptr(), 0, len) };
        Ok(Self {
            context,
            bytes,
            len,
        })
    }

    /// The bytes, to fill.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `len` bytes of host memory that only this value owns, and the borrow keeps others out.
        unsafe { slice::from_raw_parts_mut(self.bytes.as_ptr(), self.len) }
    }

    /// The bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: as above, read-only.
        unsafe { slice::from_raw_parts(self.bytes.as_ptr(), self.len) }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        // Nothing may panic out of a drop: a failure leaks the memory.
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: the memory came from `malloc_host`, and no copy uses it any more: copies from it are synchronous.
            let _ = unsafe { result::free_host(self.bytes.as_ptr().cast()) };
        }
    }
}

/// A stream of the device's work, in order.
#[derive(Debug)]
pub struct Stream {
    device: Arc<Device>,
    raw: sys::CUstream,
    /// Makes recording the next part's event fail, once.
    #[cfg(test)]
    pub fail_event: Arc<AtomicBool>,
}

// SAFETY: a stream's handle may be used from any thread that has its context bound, which every use here does first.
unsafe impl Send for Stream {}

impl Stream {
    /// A stream that doesn't wait for the device's default stream.
    pub fn new(device: &Arc<Device>) -> Result<Self> {
        device.bind()?;
        let raw = result::stream::create(StreamKind::NonBlocking)
            .map_err(|e| device.observe(failed(DriverOperation::Stream, e)))?;
        Ok(Self {
            device: Arc::clone(device),
            raw,
            #[cfg(test)]
            fail_event: Arc::default(),
        })
    }

    /// The handle, for work put on it.
    pub const fn raw(&self) -> sys::CUstream {
        self.raw
    }

    /// Its device.
    pub const fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Waits until the work so far has run. Unlike [`Device::bind`], it waits even on a broken device: work may still run there.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .context
            .bind_to_thread()
            .map_err(|e| failed(DriverOperation::Bind, e))?;
        // SAFETY: the stream is alive.
        unsafe { result::stream::synchronize(self.raw) }
            .map_err(|e| failed(DriverOperation::Synchronize, e))
    }
}

// SAFETY: each thread binds the stream's context before use. Only the worker submits to the
// stream. The completer waits on recorded events, and both threads keep the stream alive.
unsafe impl Sync for Stream {}

impl rheon_queue::device::Stream for Stream {
    type Event = Event;

    fn health(&self) -> &Health {
        &self.device.health
    }

    fn bind(&self) -> Result<()> {
        self.device.bind_thread()
    }

    fn synchronize(&self) -> Result<()> {
        Self::synchronize(self)
    }

    fn record(&self) -> Result<Event> {
        #[cfg(test)]
        if self.fail_event.swap(false, Ordering::Relaxed) {
            return Err(Error::backend(crate::QueueError::Injected));
        }
        Event::record(self)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.device.bind_thread().is_ok() {
            // SAFETY: the stream is alive and dropped once. Work still on it runs, and its resources go after.
            let _ = unsafe { result::stream::destroy(self.raw) };
        } else if self.device.check().is_err() {
            // The stream outlives both queue threads' work. Even a command without an allocation
            // may still need its context after a failed wait.
            mem::forget(Arc::clone(&self.device));
        }
    }
}

/// A point in a stream's work.
#[derive(Debug)]
pub struct Event {
    device: Arc<Device>,
    raw: sys::CUevent,
}

// SAFETY: an event's handle may be used from any thread that has its context bound, which every use here does first.
unsafe impl Send for Event {}

impl Event {
    /// An event at the end of the work put on `stream` so far.
    pub fn record(stream: &Stream) -> Result<Self> {
        let device = Arc::clone(&stream.device);
        device.bind_thread()?;
        let mut raw = ptr::null_mut();
        // A thread that waits for it sleeps; it keeps no times.
        let flags = sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC as u32
            | sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        // SAFETY: it writes one handle, which is there.
        unsafe { sys::cuEventCreate(&raw mut raw, flags) }
            .result()
            .map_err(|e| failed(DriverOperation::Event, e))?;
        let event = Self { device, raw };
        // SAFETY: both are alive.
        unsafe { result::event::record(event.raw, stream.raw) }
            .map_err(|e| failed(DriverOperation::Record, e))?;
        Ok(event)
    }

    /// Waits until the work before it has run. Fails if the device failed meanwhile.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .context
            .bind_to_thread()
            .map_err(|e| failed(DriverOperation::Bind, e))?;
        // SAFETY: the event is alive and recorded.
        unsafe { result::event::synchronize(self.raw) }
            .map_err(|e| failed(DriverOperation::Complete, e))
    }
}

impl rheon_queue::device::Event for Event {
    fn synchronize(&self) -> Result<()> {
        Self::synchronize(self)
    }

    fn health(&self) -> &Health {
        &self.device.health
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.device.bind_thread().is_ok() {
            // SAFETY: the event is alive and dropped once.
            let _ = unsafe { result::event::destroy(self.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_devices::{GpuError, GpuUuid};
    use rheon_testing::cause;

    use super::*;

    /// A device with a number needs no answer from any other. The rest are asked for a UUID, and to say what is there.
    #[test]
    fn a_device_is_found_beside_one_that_doesnt_answer() {
        let silent = |_| panic!("no device is to be described");
        for ordinal in [0, 1] {
            assert_eq!(resolve(ordinal.into(), 2, silent).unwrap(), ordinal);
        }

        let uuid = GpuUuid::from([7; 16]);
        let info = |number: i32| {
            Ok(GpuInfo {
                ordinal: number.unsigned_abs() as usize,
                name: "made up".to_owned(),
                kind: None,
                uuid: (number == 1).then_some(uuid),
                driver: "CUDA 12.8".to_owned(),
            })
        };
        assert_eq!(resolve(GpuChoice::Uuid(uuid), 2, info).unwrap(), 1);

        for (choice, count) in [
            (GpuChoice::Ordinal(2), 2),
            (GpuChoice::Ordinal(usize::MAX), 2),
            (GpuChoice::Uuid(GpuUuid::from([8; 16])), 2),
            (GpuChoice::Ordinal(0), 0),
        ] {
            let error = resolve(choice, count, info).unwrap_err();
            let listed = usize::try_from(count).unwrap();
            assert_matches!(cause(&error), GpuError::NotFound { found, .. } if found.len() == listed);
        }
    }

    /// A device that can't be asked is listed without an answer. A driver that can't go on is no missing device.
    #[test]
    fn a_driver_that_fails_for_good_is_told_as_that() {
        assert_eq!(answered(Ok(7)).unwrap(), Some(7));
        let invalid = DriverError(Code::CUDA_ERROR_INVALID_DEVICE);
        assert_eq!(answered::<i32>(Err(invalid)).unwrap(), None);

        let gone = || answered::<GpuInfo>(Err(DriverError(Code::CUDA_ERROR_DEINITIALIZED)));
        assert_matches!(gone(), Err(Error::DeviceLost(_)));
        let info = |_| gone().map(Option::unwrap);
        let uuid = GpuChoice::Uuid(GpuUuid::from([7; 16]));
        assert_matches!(resolve(uuid, 1, info), Err(Error::DeviceLost(_)));
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn each_real_gpu_is_opened_by_its_uuid() {
        // A number that no GPU has returns the driver's list.
        let error = Device::new(usize::MAX.into()).unwrap_err();
        let GpuError::NotFound { found, .. } = cause(&error) else {
            panic!("{error}");
        };
        assert_ne!(found.as_slice(), []);

        for gpu in found {
            let uuid = gpu.uuid.expect("a UUID");
            let by_ordinal = Device::new(gpu.ordinal.into()).unwrap();
            let by_uuid = Device::new(GpuChoice::Uuid(uuid)).unwrap();
            assert!(Arc::ptr_eq(&by_ordinal, &by_uuid), "{gpu}");
        }
    }
}
