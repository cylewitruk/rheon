//! Metal backend, for macOS. The crate is empty elsewhere.
//!
//! Each [`Queue`] has a Metal command queue and a worker thread. Committing never blocks: the worker waits for
//! what a batch waits on, then encodes and submits the commands that follow. Buffers are in shared memory, and
//! each one tracks who uses it, so the host never reads or writes memory that the GPU is using.
//!
//! Buffers can't be cloned outside this crate, so a reference borrowed from a [`Lease`](rheon_core::Lease)
//! can't outlive it:
//!
//! ```compile_fail
//! fn alias(buffer: &rheon_backend_metal::Buffer) -> rheon_backend_metal::Buffer {
//!     buffer.clone()
//! }
//! ```

#![cfg(target_os = "macos")]

mod attend;
mod attn;
#[macro_use]
mod base;
#[cfg(feature = "quant-mlx")]
mod affine;
mod awake;
mod backward;
mod barrier;
mod blocks;
mod choose;
mod conv;
mod dispatch;
mod driver;
mod elementwise;
mod embed;
mod escaped;
mod ffn;
#[cfg(feature = "quant-fp")]
mod fp;
mod gated;
mod gated_delta;
mod gemm;
#[cfg(test)]
#[path = "../tests/rows/gpu.rs"]
mod gpu;
mod index;
mod kernels;
mod memory;
mod moe;
mod noted;
mod products;
mod queue;
mod ready;
mod residual;
mod rotate;
mod routed;
mod ssm;
mod steps;
mod term;
#[cfg(feature = "testing")]
pub mod testing;

use std::{ops::Range, path::Path, sync::Arc};

use kernels::Kernels;
use memory::{Allocation, Raw, WORD};
use noted::Sink;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use queue::{Kept, Leases, Step};
use ready::Ready;
use rheon_core::{
    BatchId, Blocks, CacheRows, DType, Error, Frozen, Pins, Result, TensorDesc, TensorView, backend,
};
use rheon_queue::{access, freed::Freed};

#[cfg(feature = "quant-mlx")]
pub use affine::AffineError;
pub use attend::{AttentionError, ReadForm, attend_picked_in};
pub use awake::Awake;
pub use base::{Format, Matrix, MatrixError, ProductError, SizeError, Stored, tiles};
pub use blocks::BlockError;
pub use choose::ChoiceError;
pub use dispatch::{Grid, LaunchError, ValidationError};
pub use driver::Metal;
pub use escaped::EscapeError;
pub use ffn::FeedForwardError;
#[cfg(feature = "quant-fp")]
pub use fp::{BlockProductError, Form, product_in};
pub use gated::StreamError;
pub use index::{IndexError, PickForm, pick_best_in};
pub use kernels::{CompileStage, KernelError};
pub use memory::{AllocationError, Block, Pinned, Reserved};
pub use moe::ExpertError;
pub use products::RecordError;
pub use queue::{CommandError, Queue, Ran, host_time};
pub use rheon_core::host::{Completion, Signal};
pub use routed::RouteError;

// `MTLCreateSystemDefaultDevice` needs it.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// The Metal device could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    /// There is no default Metal device.
    #[error("no Metal device")]
    Missing,
}

/// The architecture of the system's default GPU, as Metal names it, such as `applegpu_g16s`. Fails if there is none.
pub fn architecture() -> Result<String> {
    let device =
        MTLCreateSystemDefaultDevice().ok_or_else(|| Error::backend(DeviceError::Missing))?;
    Ok(device.architecture().name().to_string())
}

/// The Metal backend, on one device.
#[derive(Clone, Debug)]
pub struct Backend {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    kernels: Arc<Kernels>,
    freed: Arc<Freed<Raw>>,
    ready: Arc<Ready>,
    /// Whether each launch is a command buffer of its own.
    apart: bool,
    /// Where every queue's command buffers' times are written, if anywhere.
    gpu_times: Option<Arc<Sink>>,
    /// Rows from which a forward product decodes an escaped matrix first, rather than reading it in place; none reads it in place.
    decode_from: Option<usize>,
}

impl Backend {
    /// Creates the backend on the system's default device. Fails if there is none.
    pub fn new() -> Result<Self> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| Error::backend(DeviceError::Missing))?;
        Ok(Self {
            kernels: Arc::new(Kernels::new(device.clone())),
            ready: Arc::new(Ready::new(&device)),
            device,
            freed: Arc::default(),
            apart: false,
            gpu_times: None,
            decode_from: None,
        })
    }

    /// The same backend, whose queues, plain and timed, write their command buffers' times to the file at `path`, made anew: a line
    /// of the clocks, then a line a command buffer as it completes, with its [`Ran`] and its queue's and batch's ids. For
    /// diagnostics. Its clones share the file: when the last of them goes, it waits until the file has the line of every command buffer
    /// whose completion has been waited for, unless writing it failed, which standard error says. Work still running then writes its
    /// lines later.
    pub fn with_gpu_times(mut self, path: &Path) -> Result<Self> {
        self.gpu_times = Some(Arc::new(Sink::open(path)?));
        Ok(self)
    }

    /// A queue that notes when the GPU runs what it's given: [`Queue::take_times`].
    pub fn new_timed_queue(&self) -> Result<Queue> {
        let lines = self.gpu_times.as_deref().map(Sink::lines);
        queue::spawn(&self.device, &self.ready, true, lines)
    }

    /// The same backend, which commits each launch as a command buffer of its own if `apart`, so that a timed queue tells each one's
    /// time ([`Ran::launches`]). For diagnostics: it costs time.
    #[must_use]
    pub const fn with_launches_apart(mut self, apart: bool) -> Self {
        self.apart = apart;
        self
    }

    /// The same backend, whose forward products of `rows` rows or more launched for one matrix (an expert's own launch, as experts of
    /// 3 rows or more have) decode an escaped matrix into scratch first and read it plain, rather than reading it in place: the same
    /// bytes, a choice of speed. Listed and routed products read it in place. None reads every one in place.
    #[must_use]
    pub const fn with_escaped_decoded_from(mut self, rows: Option<usize>) -> Self {
        self.decode_from = rows;
        self
    }

    /// Bytes of threadgroup memory a threadgroup of its GPU may hold.
    #[must_use]
    pub fn threadgroup_memory(&self) -> usize {
        self.device.maxThreadgroupMemoryLength()
    }

    /// Whether its GPU reads by address, which listed products (experts', groups that take turns) need.
    pub fn reads_addresses(&self) -> bool {
        self.kernels.read_addresses()
    }

    /// The same backend, as on a device that reads nothing by address.
    #[cfg(test)]
    #[must_use]
    pub fn without_addresses(mut self) -> Self {
        self.kernels = Arc::new(self.kernels.without_addresses());
        self
    }

    /// Keeps memory that is freed, to be used for buffers of the same size: at most `most` bytes, as Metal counts them, for this
    /// backend and its clones. At first, none is kept.
    pub fn keep_freed(&self, most: usize) {
        self.freed.limit(most);
    }

    /// Bytes of memory that are kept, and not used.
    pub fn kept_bytes(&self) -> usize {
        self.freed.cost()
    }
}

impl backend::ReadBack for Backend {
    fn read_back(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }

    fn read_with<T>(&self, buffer: &Buffer, look: impl FnOnce(&[u8]) -> T) -> Result<T> {
        Ok(buffer.read_with(look))
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        Ok(Buffer(Arc::new(Allocation::for_desc(self, desc)?)))
    }

    fn alloc_unset(&self, desc: &TensorDesc) -> Result<Buffer> {
        Ok(Buffer(Arc::new(Allocation::unset(
            self,
            desc.try_byte_len()?,
        )?)))
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<Buffer> {
        let mut buffer = self.alloc(tensor.desc())?;
        buffer.overwrite(tensor.bytes())?;
        Ok(buffer)
    }

    fn new_queue(&self) -> Result<Queue> {
        let lines = self.gpu_times.as_deref().map(Sink::lines);
        queue::spawn(&self.device, &self.ready, false, lines)
    }

    fn keep_ready(&self, changes: &[(&Buffer, bool)]) {
        let changes: Vec<_> = changes.iter().map(|(b, ready)| (&*b.0, *ready)).collect();
        Allocation::keep_ready(&changes);
    }

    fn host_completion(&self) -> Result<(Signal, Completion)> {
        Ok(Signal::new())
    }

    fn row_align(&self) -> Option<usize> {
        Some(WORD)
    }

    fn alloc_with_room(&self, desc: &TensorDesc, room: usize) -> Result<Buffer> {
        let len = desc.try_byte_len()?;
        Ok(Buffer(Arc::new(Allocation::with_room(self, len, room)?)))
    }

    fn alloc_after(&self, before: &Buffer, desc: &TensorDesc) -> Result<Option<Buffer>> {
        let next = before.0.after(desc.try_byte_len()?);
        Ok(next.map(|next| Buffer(Arc::new(next))))
    }

    fn freeze(
        &self,
        before: Option<&Frozen<Buffer>>,
        buffer: Buffer,
        bytes: usize,
    ) -> Result<Frozen<Buffer>, Buffer> {
        if backend::DeviceBuffer::in_use(&buffer) {
            return Err(buffer);
        }
        let before = before.map(|before| &*before.0);
        match Allocation::joined(before, &buffer.0, bytes) {
            Some(joined) => Frozen::new(Buffer(Arc::new(joined))),
            None => Err(buffer),
        }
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

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step>,
    leases: Leases,
    kept: Kept,
}

#[cfg(test)]
impl Batch {
    /// The allocations that each launch uses, and how, with how many checks come before it.
    fn launches(&self) -> Vec<(usize, Vec<(u64, access::Use)>)> {
        let mut checks = 0;
        let mut launches = Vec::new();
        for step in &self.steps {
            match step {
                Step::Check(_) => checks += 1,
                Step::Run(queue::Command::Dispatch(dispatch)) => {
                    let uses = dispatch.uses().into_iter();
                    launches.push((checks, uses.map(|(a, mode)| (a.id(), mode)).collect()));
                }
                _ => {}
            }
        }
        launches
    }
}

/// A buffer of values, for a test.
#[cfg(test)]
fn buffer<const N: usize>(backend: &Backend, dtype: DType, shape: [usize; N]) -> Buffer {
    backend::Backend::alloc(backend, &TensorDesc::new(dtype, shape)).unwrap()
}

/// Device memory in shared storage. Not `Clone`: aliases exist only inside this crate, for recorded commands and
/// submitted work.
#[derive(Debug)]
pub struct Buffer(Arc<Allocation>);

/// Device memory that its user divides.
impl Blocks for Backend {
    type Block = Block;

    fn largest_block(&self) -> usize {
        Block::largest(self)
    }

    fn block(&self, len: usize) -> Result<Block> {
        Block::new(self, len)
    }

    fn take(block: &Block, range: Range<usize>) -> Result<Buffer> {
        Ok(Buffer(Arc::new(block.take(&range)?)))
    }

    fn keep_block_ready(&self, block: &Block, ready: bool) {
        block.keep_ready(ready);
    }
}

/// A buffer of memory of its own, pinned for another device's driver: [`Pins`]' memory on Metal.
#[derive(Clone, Debug)]
pub struct Pinning {
    buffer: Arc<Buffer>,
    pin: Pinned,
}

impl Pinning {
    /// The whole buffer, for work that reads it as another device left it.
    fn whole(&self) -> &Buffer {
        &self.buffer
    }
}

// SAFETY: a pinned buffer is zeroed shared storage of its own, which stays where it is while the pin lives (`Pinned`); parts are
// exactly their bytes of it; and the backend touches it only through parts, or when work recorded on the whole buffer runs.
unsafe impl Pins for Backend {
    type Pinned = Pinning;

    fn pinned(&self, len: usize) -> Result<Pinning> {
        let words = len.div_ceil(WORD).max(1);
        let buffer = backend::Backend::alloc(self, &TensorDesc::new(DType::U32, [words]))?;
        let pin = buffer.pin()?;
        Ok(Pinning {
            buffer: Arc::new(buffer),
            pin,
        })
    }

    fn bytes(pinned: &Pinning) -> (std::ptr::NonNull<u8>, usize) {
        pinned.pin.bytes()
    }

    unsafe fn part(
        pinned: &Pinning,
        range: Range<usize>,
        owner: impl Send + Sync + 'static,
    ) -> Result<Buffer> {
        // SAFETY: forwarded caller contract.
        unsafe { pinned.pin.part(range, Some(Arc::new(owner))) }
    }
}

impl Buffer {
    /// The contents, once no submitted work writes them.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.read()
    }

    /// Lets `look` read the contents, once no submitted work writes them, without a copy.
    pub fn read_with<T>(&self, look: impl FnOnce(&[u8]) -> T) -> T {
        self.0.read_with(look)
    }

    /// Keeps the buffer's memory where it is, neither freed nor used for another buffer, until what this returns is dropped, even
    /// once the buffer is: for another device's driver to use too. The buffer is [in use](backend::DeviceBuffer::in_use)
    /// meanwhile. Only a buffer with a memory of its own, such as one just allocated, is pinned. Work that rheon records on the
    /// buffer and writes by another device aren't ordered by rheon.
    pub fn pin(&self) -> Result<Pinned> {
        self.0.pin()
    }

    /// Overwrites the contents with `bytes`, once nothing uses them. Fails unless `bytes` fill the buffer exactly.
    pub fn overwrite(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.0.len() {
            return Err(Error::mismatch(AllocationError::Write {
                actual: bytes.len(),
                expected: self.0.len(),
            }));
        }
        self.0.write(0, bytes)
    }
}

impl backend::DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        self.0.len()
    }

    fn id(&self) -> backend::BufferId {
        backend::BufferId::new(self.0.id())
    }

    fn writer(&mut self) -> Writer {
        Writer(Arc::clone(&self.0))
    }

    /// Writers, recorded commands and submitted work each hold an alias.
    fn in_use(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

/// Write access to a [`Buffer`], from [`DeviceBuffer::writer`](backend::DeviceBuffer::writer). A write waits until
/// nothing uses the buffer.
#[derive(Debug)]
pub struct Writer(Arc<Allocation>);

impl Writer {
    /// Holds write access to all of the buffer, once nothing uses it, until the reservation is dropped: for a writer that the host
    /// can't call back into, such as a network card's. Work that uses the buffer waits for it.
    pub fn reserve(&self) -> Reserved {
        self.0.reserve()
    }
}

impl backend::BufferWriter for Writer {
    fn byte_len(&self) -> usize {
        self.0.len()
    }

    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.0.write(offset, bytes)
    }

    fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.0.write_with(offset, len, fill)
    }
}
