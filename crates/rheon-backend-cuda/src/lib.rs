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
#[cfg(feature = "attn")]
mod attn;
#[cfg(feature = "base")]
mod base;
#[cfg(feature = "base")]
mod blocks;
#[cfg(feature = "base")]
mod choose;
mod device;
#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "base")]
mod escaped;
#[cfg(feature = "ffn")]
mod ffn;
#[cfg(feature = "quant-fp")]
mod fp;
#[cfg(feature = "attn")]
mod index;
#[cfg(feature = "base")]
mod kernels;
#[cfg(feature = "attn")]
mod latent;
#[cfg(feature = "base")]
mod matrix;
mod memory;
#[cfg(feature = "moe")]
mod moe;
mod queue;
#[cfg(feature = "residual")]
mod residual;
#[cfg(feature = "ssm")]
mod ssm;
#[cfg(feature = "base")]
mod tables;

use std::sync::Arc;

use device::Device;
use memory::{Allocation, Raw, WORD};
use queue::{Kept, Leases, Step};
#[cfg(feature = "base")]
use rheon_core::CacheRows;
use rheon_core::{BatchId, Error, Frozen, Result, TensorDesc, TensorView, backend};
use rheon_queue::freed::Freed;

pub use device::Traffic;
#[cfg(feature = "base")]
pub use matrix::{Matrix, Stored};
pub use queue::Queue;
pub use rheon_core::host::{Completion, Signal};

/// The CUDA backend, on one device.
#[derive(Clone, Debug)]
pub struct Backend {
    device: Arc<Device>,
    freed: Arc<Freed<Raw>>,
    #[cfg(feature = "base")]
    kernels: Arc<kernels::Kernels>,
}

impl Backend {
    /// Opens the first device. Fails if there is no driver or device.
    pub fn new() -> Result<Self> {
        Self::on(0)
    }

    /// Opens device `ordinal`. Fails if there is no driver or no such device.
    pub fn on(ordinal: usize) -> Result<Self> {
        let backend = Self {
            device: Device::new(ordinal)?,
            freed: Arc::default(),
            #[cfg(feature = "base")]
            kernels: Arc::default(),
        };
        #[cfg(feature = "base")]
        device::contained(|| backend.kernels.prewarm(&backend.device))?;
        Ok(backend)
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
        self.allocate(byte_len(desc)?, 0, true)
    }

    fn alloc_unset(&self, desc: &TensorDesc) -> Result<Buffer> {
        self.allocate(byte_len(desc)?, 0, false)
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
        cfg!(feature = "base").then_some(WORD)
    }

    fn alloc_with_room(&self, desc: &TensorDesc, room: usize) -> Result<Buffer> {
        self.allocate(byte_len(desc)?, room, true)
    }

    fn alloc_after(&self, before: &Buffer, desc: &TensorDesc) -> Result<Option<Buffer>> {
        let next = before.0.after(byte_len(desc)?);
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

    #[cfg(feature = "base")]
    fn move_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_layers_base::CopyRows::copy_rows(self, batch, width, from, out)
    }
}

fn byte_len(desc: &TensorDesc) -> Result<usize> {
    let len = desc.checked_byte_len();
    len.ok_or_else(|| Error::Shape(format!("{desc:?} is too large")))
}

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step>,
    leases: Leases,
    kept: Kept,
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
            return Err(Error::Shape(format!(
                "{} bytes into a {}-byte buffer",
                bytes.len(),
                self.0.len()
            )));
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
