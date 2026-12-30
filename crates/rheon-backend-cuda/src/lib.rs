//! CUDA backend, for a GPU with memory of its own.
//!
//! The driver is loaded when the backend starts, so the crate builds on any host, and [`Backend::new`] fails, without panicking, where
//! there is none. Each [`Queue`] has a stream, a worker that puts batches on it, and a completer that waits for them. Buffers are in
//! device memory; the host reads and writes them by copies, and each tracks who uses it, so the host never touches bytes that the
//! device is using.
//!
//! Buffers can't be cloned outside this crate, so a reference borrowed from a [`Lease`](rheon_core::Lease) can't outlive it:
//!
//! ```compile_fail
//! fn alias(buffer: &rheon_backend_cuda::Buffer) -> rheon_backend_cuda::Buffer {
//!     buffer.clone()
//! }
//! ```

#[cfg(feature = "quant-mlx")]
mod affine;
mod attn;
mod backward;
mod base;
mod blocks;
#[cfg(all(test, feature = "quant-mlx"))]
mod candidates;
mod choose;
mod device;
mod driver;
mod embed;
mod escaped;
mod ffn;
#[cfg(feature = "quant-fp")]
mod fp;
mod index;
mod kernels;
mod latent;
mod matrix;
mod memory;
mod moe;
mod projections;
mod ptx;
mod queue;
mod residual;
mod routed;
mod ssm;
mod tables;
#[cfg(feature = "quant-mlx")]
mod warp;

use std::{ops::Range, sync::Arc};

use device::Device;
use memory::{Allocation, Raw, WORD};
use queue::{Kept, Leases, Step};
use rheon_core::{
    BatchId, Blocks, CacheRows, Error, Frozen, Result, TensorDesc, TensorView, backend,
    records::COPY_BLOCK,
};
use rheon_devices::GpuChoice;
use rheon_queue::freed::Freed;
use serde::{Deserialize, Serialize};

#[cfg(feature = "quant-mlx")]
pub use affine::AffineError;
pub use attn::AttentionError;
pub use base::OperandError;
pub use choose::ChoiceError;
pub use device::{DeviceError, DriverFailure, DriverOperation, Traffic};
pub use driver::Cuda;
pub use escaped::EscapeError;
#[cfg(feature = "quant-fp")]
pub use fp::BlockError;
pub use kernels::LaunchError;
pub use matrix::{Matrix, MatrixError, Stored};
pub use memory::{AllocationError, Block};
pub use moe::ExpertError;
pub use ptx::CompileError;
pub use queue::{Queue, QueueError};
pub use rheon_core::host::{Completion, Signal};
pub use routed::RouteError;
pub use ssm::RecurrentError;
#[cfg(feature = "quant-mlx")]
pub use warp::{WarpError, WarpExperts};

/// One family of kernels to compare with the default on the same device.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Candidate {
    /// Existing kernels.
    #[default]
    Control,
    /// Packed affine products and batched dense maps.
    Projections,
    /// Share each dense weight across four independent forward rows.
    Rows,
    /// Score ordinary attention in parallel within a head.
    Attention,
    /// Warp norms and greedy token selection.
    Reductions,
    /// Score index keys with heads in parallel.
    Index,
    /// Stream one latent head per warp.
    Stream,
    /// Stream up to two heads sharing each latent.
    Paired,
}

/// The CUDA backend, on one device.
#[derive(Clone, Debug)]
pub struct Backend {
    device: Arc<Device>,
    freed: Arc<Freed<Raw>>,
    kernels: Arc<kernels::Kernels>,
    candidate: Candidate,
    packed_scratch: Option<usize>,
}

impl Backend {
    /// Opens the first device. Fails if there is no driver or device.
    pub fn new() -> Result<Self> {
        Self::on(0)
    }

    /// Opens `gpu`, by its number or as another [`GpuChoice`] names it. CUDA
    /// supports numbers and UUIDs, but no kinds. Fails if there is no driver or no such device.
    pub fn on(gpu: impl Into<GpuChoice>) -> Result<Self> {
        let backend = Self {
            device: Device::new(gpu.into())?,
            freed: Arc::default(),
            kernels: Arc::default(),
            candidate: Candidate::Control,
            packed_scratch: None,
        };
        device::contained(|| backend.kernels.prewarm(&backend.device))?;
        Ok(backend)
    }

    /// Select an experimental family for this handle. Existing clones keep their choice.
    #[must_use]
    pub fn with_candidate(mut self, candidate: Candidate) -> Self {
        self.candidate = candidate;
        self
    }

    /// Bound temporary F32 terms and activation sums of each packed call, in bytes.
    /// A call requiring more than the budget for a single row or pick fails before submission.
    #[must_use]
    pub fn with_packed_scratch(mut self, bytes: usize) -> Self {
        self.packed_scratch = Some(bytes);
        self
    }

    /// Keeps device memory that is freed, to be used for buffers of the same size: at most `most` bytes, for this backend and its
    /// clones. At first, none is kept.
    pub fn keep_freed(&self, most: usize) {
        self.freed.limit(most);
    }

    /// Bytes of device memory that are kept, and not used.
    pub fn kept_bytes(&self) -> usize {
        self.freed.cost()
    }

    /// Keeps pinned host memory that writes have been staged in: at most `most` bytes. At first, none is kept.
    pub fn keep_staging(&self, most: usize) {
        self.device.keep_staging(most);
    }

    /// What the device has moved since it was opened, by every backend on it: for measurements.
    pub fn traffic(&self) -> Traffic {
        self.device.traffic()
    }

    fn allocate(&self, len: usize, room: usize, zeroed: bool) -> Result<Buffer> {
        let allocation = Allocation::new(&self.device, &self.freed, (len, room), zeroed)?;
        Ok(Buffer(Arc::new(allocation)))
    }
}

impl backend::ReadBack for Backend {
    fn read_back(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        buffer.to_bytes()
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        self.allocate(desc.try_byte_len()?, 0, true)
    }

    fn alloc_unset(&self, desc: &TensorDesc) -> Result<Buffer> {
        self.allocate(desc.try_byte_len()?, 0, false)
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<Buffer> {
        let mut buffer = self.alloc_unset(tensor.desc())?;
        buffer.overwrite(tensor.bytes())?;
        Ok(buffer)
    }

    fn new_queue(&self) -> Result<Queue> {
        queue::spawn(&self.device)
    }

    fn host_completion(&self) -> Result<(Signal, Completion)> {
        Ok(Signal::new())
    }

    fn row_align(&self) -> Option<usize> {
        Some(WORD)
    }

    fn alloc_with_room(&self, desc: &TensorDesc, room: usize) -> Result<Buffer> {
        self.allocate(desc.try_byte_len()?, room, true)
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

/// Device memory that its user divides.
impl Blocks for Backend {
    type Block = Block;

    /// All of the device's memory, but for what a block may need to start where it does.
    fn largest_block(&self) -> usize {
        self.device.memory().saturating_sub(COPY_BLOCK)
    }

    fn block(&self, len: usize) -> Result<Block> {
        Block::new(&self.device, &self.freed, len)
    }

    fn take(block: &Block, range: Range<usize>) -> Result<Buffer> {
        Ok(Buffer(Arc::new(block.take(&range)?)))
    }
}

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step>,
    leases: Leases,
    kept: Kept,
    /// Sticky device error shared by the resident routes since the last that was checked.
    route_error: Option<Arc<Allocation>>,
}

/// Device memory. Not `Clone`: aliases exist only inside this crate, for recorded commands and submitted work.
#[derive(Debug)]
pub struct Buffer(Arc<Allocation>);

impl Buffer {
    /// The contents, once no submitted work writes them.
    ///
    /// # Errors
    ///
    /// If the copy from the device fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.0.read()
    }

    /// Overwrites the contents with `bytes`, once nothing uses them. Fails unless `bytes` fill the buffer exactly.
    ///
    /// # Errors
    ///
    /// If `bytes` don't fill the buffer, or the copy to the device fails.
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

/// Write access to a [`Buffer`], from [`DeviceBuffer::writer`](backend::DeviceBuffer::writer). A write waits until nothing uses the
/// bytes it writes.
#[derive(Debug)]
pub struct Writer(Arc<Allocation>);

impl backend::BufferWriter for Writer {
    fn byte_len(&self) -> usize {
        self.0.len()
    }

    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.0.write(offset, bytes)
    }

    /// `fill` writes pinned host memory, which is then copied to the device.
    fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.0.write_with(offset, len, fill)
    }
}

#[cfg(test)]
mod tests {
    use cudarc::{driver, nvrtc};

    use super::Backend;

    /// Open the backend, compile and load all kernels, and identify the device and libraries used.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn startup_on_device() {
        let backend = Backend::new().unwrap();
        let context = backend.device.context();
        let (major, minor) = context.compute_capability().unwrap();
        let (mut driver_version, mut compiler_major, mut compiler_minor) = (0, 0, 0);
        // SAFETY: Both libraries have been loaded. Each output points to a separate live integer.
        unsafe {
            driver::sys::cuDriverGetVersion(&raw mut driver_version)
                .result()
                .unwrap();
            nvrtc::sys::nvrtcVersion(&raw mut compiler_major, &raw mut compiler_minor)
                .result()
                .unwrap();
        }

        println!(
            "{} (compute {major}.{minor}, {} bytes), CUDA driver API {driver_version}, NVRTC {compiler_major}.{compiler_minor}",
            context.name().unwrap(),
            context.total_mem().unwrap()
        );
    }
}
