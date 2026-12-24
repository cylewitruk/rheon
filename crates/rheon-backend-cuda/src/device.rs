//! The device: its context, streams, events, and pinned host memory for copies.

use std::{
    collections::BTreeMap,
    fmt,
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use cudarc::driver::{
    CudaContext,
    result::{self, DriverError, stream::StreamKind},
    sys::{self, CUresult as Code},
};
use rheon_core::{
    Error, Result,
    host::{Completion, Signal},
};
use rheon_queue::freed::Freed;

/// The CUDA device or its bindings are unavailable.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    /// The driver library could not be loaded.
    #[error("no CUDA driver")]
    Driver,
    /// The ordinal cannot be represented.
    #[error("CUDA device ordinal {ordinal} exceeds the driver range")]
    Ordinal {
        /// Requested device ordinal.
        ordinal: usize,
    },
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

/// A context on one device, and the pinned host memory kept for copies to it.
#[derive(Debug)]
pub struct Device {
    context: Arc<CudaContext>,
    staging: Freed<Staging>,
    /// Whether work on the device failed in a way that leaves it unknown what is still running: nothing may use it any more.
    broken: OnceLock<Arc<Error>>,
    /// Held to put work on the device, and taken whole to mark it broken, so nothing is put there after.
    gate: RwLock<()>,
    /// Fails when the device breaks, for those who wait for something else meanwhile.
    failure: (Mutex<Option<Signal>>, Completion),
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
    /// Opens device `ordinal`, or gives the one already open. Fails, rather than panicking, if there is no driver, an older one, or
    /// no such device.
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        // SAFETY: it only tries to load the driver's library.
        if !unsafe { sys::is_culib_present() } {
            return Err(Error::capability(DeviceError::Driver));
        }
        // The driver numbers devices with an `i32`; a larger ordinal would name another device.
        if i32::try_from(ordinal).is_err() {
            return Err(Error::request(DeviceError::Ordinal { ordinal }));
        }
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(device) = open.get(&ordinal).and_then(Weak::upgrade) {
            return Ok(device);
        }
        let device = contained(|| Self::open(ordinal))?;
        open.insert(ordinal, Arc::downgrade(&device));
        Ok(device)
    }

    fn open(ordinal: usize) -> Result<Arc<Self>> {
        let mut version = 0;
        // SAFETY: it writes one integer, which is there.
        unsafe { sys::cuDriverGetVersion(&raw mut version) }
            .result()
            .map_err(|e| failed(DriverOperation::Version, e))?;
        if version < DRIVER {
            return Err(Error::capability(DeviceError::Version { version }));
        }
        let context =
            CudaContext::new(ordinal).map_err(|e| failed(DriverOperation::Open { ordinal }, e))?;
        let max_grid = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)
            .map_err(|e| failed(DriverOperation::GridLimit, e))?;
        let memory = context
            .total_mem()
            .map_err(|e| failed(DriverOperation::Memory, e))?;
        let (signal, failure) = Signal::new();
        Ok(Arc::new(Self {
            context,
            staging: Freed::default(),
            broken: OnceLock::new(),
            gate: RwLock::new(()),
            failure: (Mutex::new(Some(signal)), failure),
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
        if let Some(error) = self.broken.get() {
            return Err(Error::Upstream(Arc::clone(error)));
        }
        Ok(())
    }

    /// Publish permanent driver failures to the other queues sharing this context.
    /// Call only after releasing submission permission.
    pub fn observe(&self, error: Error) -> Error {
        match error {
            Error::DeviceLost(_) => Error::Upstream(self.fail(error)),
            other => other,
        }
    }

    /// Waits for active submissions and stops further work after loss or uncertain retirement.
    pub fn fail(&self, error: Error) -> Arc<Error> {
        let gate = self.gate.write().unwrap_or_else(PoisonError::into_inner);
        let cause = self.broken.get_or_init(|| {
            Arc::new(match error {
                Error::DeviceLost(_) => error,
                other => Error::device_lost(other),
            })
        });
        drop(gate);

        let signal = self
            .failure
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(signal) = signal {
            signal.resolve(Err(Arc::clone(cause)));
        }
        Arc::clone(cause)
    }

    /// Leave to put work on the device, until it is dropped. Fails once the device is broken.
    pub fn submitting(&self) -> Result<RwLockReadGuard<'_, ()>> {
        let gate = self.gate.read().unwrap_or_else(PoisonError::into_inner);
        self.check()?;
        Ok(gate)
    }

    /// Fails when the device breaks.
    pub fn failure(&self) -> Completion {
        self.failure.1.clone()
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
            Err(error) if issued => Err((Error::Upstream(self.fail(error)), true)),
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

impl Drop for Stream {
    fn drop(&mut self) {
        if self.device.bind_thread().is_ok() {
            // SAFETY: the stream is alive and dropped once. Work still on it runs, and its resources go after.
            let _ = unsafe { result::stream::destroy(self.raw) };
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

    /// Its device.
    pub const fn device(&self) -> &Arc<Device> {
        &self.device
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

impl Drop for Event {
    fn drop(&mut self) {
        if self.device.bind_thread().is_ok() {
            // SAFETY: the event is alive and dropped once.
            let _ = unsafe { result::event::destroy(self.raw) };
        }
    }
}
