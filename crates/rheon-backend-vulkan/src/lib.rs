//! Vulkan inference and expert serving on Linux. Buffers live in coherent, mapped device memory.
//! Each batch retains all its expert leases until completion.
//!
//! A lease cannot be copied into an untracked alias.
//!
//! ```compile_fail
//! fn alias(buffer: &rheon_backend_vulkan::Buffer) -> rheon_backend_vulkan::Buffer {
//!     buffer.clone()
//! }
//! ```

#![cfg(target_os = "linux")]

mod attn;
mod base;
mod blocks;
mod device;
mod dispatch;
mod i915;
mod index;
mod matrix;
mod memory;
mod moe;
mod picked;
mod queue;
mod resident;
mod route;
mod ssm;
mod streams;

use std::sync::Arc;

use half::bf16;
use rheon_core::{
    Error, Result, TensorDesc, TensorView, backend,
    prepare::{BackendSettings, Prepare},
};
use rheon_layers::ffn::scalar;
use rheon_queue::batches;
use rheon_settings::{self as settings, Section, Settings};
use serde::{Deserialize, Deserializer, Serialize, de};

use device::Device;
pub use device::{Adapter, VulkanError};
use dispatch::{Check, Command};
use memory::{Allocation, Pool};

pub use rheon_core::host::{Completion, Signal};

/// Commands and leases recorded for one commit.
pub type Batch = batches::Batch<Backend, Command, Check>;
/// An in-order worker, sharing the device's compute queue with the other workers.
pub type Queue = batches::Queue<Backend, Command, Check>;

/// Dense projection schedule. All schedules accumulate in channel order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Projection {
    /// Independent output elements.
    #[default]
    Scalar,
    /// Reuse each weight across a pair of input rows.
    PairRows,
    /// Reuse each input across a pair of output channels.
    PairColumns,
}

/// A Vulkan device and its mapped memory pool.
#[derive(Clone, Debug)]
pub struct Backend {
    device: Arc<Device>,
    pool: Arc<Pool>,
    /// Schedule for ordinary dense products.
    projection: Projection,
    /// SiLU of every BF16 input, indexed by its bits.
    silu: Arc<Allocation>,
    /// Private activation table when short-submission hints are enabled and available.
    hint: Option<Arc<i915::Hint>>,
    /// Minimum occupancy for grouped projections, measured per serving device.
    min_picks_per_tile: Option<usize>,
}

impl Backend {
    /// Open the first hardware GPU.
    pub fn new() -> Result<Self> {
        Self::on(0)
    }

    /// Open GPU `index`, checking shader support and coherent mapped storage.
    pub fn on(index: usize) -> Result<Self> {
        Self::with_device(Device::new(index)?)
    }

    /// Open GPU `index` and check the full forward kernel set before loading weights.
    /// Expert-only ranks can use [`Self::on`] to compile just what they serve.
    ///
    /// # Errors
    ///
    /// Returns the first missing device capability or pipeline creation error.
    pub fn inference(index: usize) -> Result<Self> {
        let backend = Self::on(index)?;
        for kernel in dispatch::Kernel::ALL {
            backend.device.forward(kernel)?;
        }
        Ok(backend)
    }

    /// Use this dense schedule on the returned handle. Clones share device resources.
    #[must_use]
    pub const fn with_projection(mut self, projection: Projection) -> Self {
        self.projection = projection;
        self
    }

    /// Initialize shared resources once after selecting a compute device.
    fn with_device(device: Arc<Device>) -> Result<Self> {
        let pool = Arc::new(Pool::default());
        let silu = pool.permanent(&device, 4 << 16)?;
        silu.write_with(0, 4 << 16, |bytes| {
            for (bits, value) in (0..=u16::MAX).zip(bytes.as_chunks_mut::<4>().0) {
                value.copy_from_slice(&scalar::silu(bf16::from_bits(bits).to_f32()).to_le_bytes());
            }
            Ok(())
        })?;
        Ok(Self {
            device,
            pool,
            silu,
            projection: Projection::default(),
            hint: None,
            min_picks_per_tile: None,
        })
    }

    /// The physical device and driver used by this backend.
    pub fn adapter(&self) -> &Adapter {
        &self.device.adapter
    }

    /// Bytes retained in wholly free pages.
    pub fn kept_bytes(&self) -> usize {
        self.pool.kept_bytes()
    }

    /// Keep up to `bytes` of freed memory mapped for subsequent calls.
    pub fn keep_freed(&self, bytes: usize) {
        self.pool.keep(bytes);
    }
}

impl backend::ReadBack for Backend {
    fn read_back(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        buffer.0.read_with(<[u8]>::to_vec)
    }

    fn read_with<T>(&self, buffer: &Buffer, look: impl FnOnce(&[u8]) -> T) -> Result<T> {
        buffer.0.read_with(look)
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        self.pool
            .allocate(&self.device, desc.try_byte_len()?, true)
            .map(Buffer)
    }

    fn alloc_unset(&self, desc: &TensorDesc) -> Result<Buffer> {
        self.pool
            .allocate(&self.device, desc.try_byte_len()?, false)
            .map(Buffer)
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
}

/// Memory that the host and the device both address. Not `Clone`: aliases exist only inside this crate, for recorded commands and
/// submitted work.
#[derive(Debug)]
pub struct Buffer(Arc<Allocation>);

impl Buffer {
    /// The contents, once no submitted work uses them.
    ///
    /// # Errors
    ///
    /// If the device broke, as work may still use them.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.0.read_with(<[u8]>::to_vec)
    }

    /// Overwrites the contents with `bytes`, once nothing uses them. Fails unless `bytes` fill the buffer exactly.
    ///
    /// # Errors
    ///
    /// If `bytes` don't fill the buffer.
    pub fn overwrite(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.0.len {
            return Err(Error::mismatch(backend::BufferError::Write {
                offset: 0,
                len: bytes.len(),
                held: self.0.len,
            }));
        }
        self.0.write(0, bytes)
    }
}

impl backend::DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        self.0.len
    }

    fn id(&self) -> backend::BufferId {
        backend::BufferId::new(self.0.id)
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
        self.0.len
    }

    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.0.write(offset, bytes)
    }

    /// `fill` writes the bytes where they are.
    fn write_with(
        &self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.0.write_with(offset, len, fill)
    }
}

/// Projection tuning for the selected Vulkan device.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct VulkanSettings {
    /// Request a nonblocking i915 wait for short submissions where available.
    #[serde(default)]
    i915_wait: bool,
    /// Minimum average picks per tile, or no grouping if omitted.
    #[serde(default, deserialize_with = "minimum_picks")]
    min_picks_per_tile: Option<usize>,
}

/// Validate occupancy at the field so the settings reader includes its full path.
fn minimum_picks<'de, D: Deserializer<'de>>(input: D) -> Result<Option<usize>, D::Error> {
    let minimum = Option::<usize>::deserialize(input)?;
    if minimum.is_some_and(|n| !(1..=moe::TILE_PICKS).contains(&n)) {
        return Err(de::Error::custom(format_args!(
            "expected 1..={}",
            moe::TILE_PICKS
        )));
    }
    Ok(minimum)
}

impl Section for VulkanSettings {
    const NAME: &'static str = "vulkan";
}

impl Prepare for Backend {
    type Hold = ();
    type Settings = (BackendSettings, VulkanSettings);

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        let common = BackendSettings::read(settings, experts)?;
        let tuning = settings.section::<VulkanSettings>()?;
        Ok((common, tuning))
    }

    fn prepare(mut self, (common, tuning): &Self::Settings) -> Result<(Arc<Self>, ())> {
        self.keep_freed(common.keep_freed()?);
        self.min_picks_per_tile = tuning.min_picks_per_tile;
        self.hint = if tuning.i915_wait {
            match self.pool.export_table(&self.silu) {
                Err(Error::Capability(_)) => None,
                result => result.map_err(|e| self.device.health.observe(e))?,
            }
        } else {
            None
        };
        self.device.health.check()?;
        Ok((Arc::new(self), ()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use rheon_backend_cpu::Backend as Cpu;
    use rheon_core::prepare::Prepare as _;
    use rheon_quant_mlx::testing::experts;
    use rheon_settings::{Layers, Settings};

    use super::{Arc, Backend, Device};

    /// The original path is the default and occupancy counts live picks within an eight-pick tile.
    #[test]
    fn grouping_is_opt_in() {
        let (_, defaults) = Backend::settings(&mut Settings::default(), true).unwrap();
        assert_eq!(defaults.min_picks_per_tile, None);
        assert!(!defaults.i915_wait);

        let mut typo = Layers::new()
            .change("vulkan.min_pick_per_tile=4")
            .unwrap()
            .settings()
            .unwrap();
        let (_, tuning) = Backend::settings(&mut typo, true).unwrap();
        assert_eq!(tuning.min_picks_per_tile, None);
        assert_eq!(typo.unread(), ["vulkan.min_pick_per_tile"]);

        for n in [0, 1, 5, 8, 9] {
            let mut settings = Layers::new()
                .change(&format!("vulkan.min_picks_per_tile={n}"))
                .unwrap()
                .settings()
                .unwrap();
            let result = Backend::settings(&mut settings, true);
            assert_eq!(result.is_ok(), (1..=8).contains(&n));
        }
    }

    /// A missing render device keeps the original table even with an explicit request.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn unavailable_hint_falls_back() {
        let mut device = Device::new(0).unwrap();
        Arc::get_mut(&mut device).unwrap().render = None;
        let backend = Backend::with_device(device).unwrap();
        let mut options = Backend::settings(&mut Settings::default(), true).unwrap();
        options.1.i915_wait = true;
        let (prepared, ()) = backend.prepare(&options).unwrap();
        assert!(prepared.hint.is_none());
        experts::experts_on(&prepared, &Arc::new(Cpu::new()));
    }

    /// A two-row window triggers a real wait. The original backend still shares only its normal table.
    #[test]
    #[ignore = "needs an i915 Vulkan device with DMA-BUF export"]
    fn requests_boost() {
        let mut device = Device::new(0).unwrap();
        Arc::get_mut(&mut device).unwrap().limits.groups[1] = 2;
        let backend = Backend::with_device(device).unwrap();
        let mut settings = Layers::new()
            .change("vulkan.i915_wait=true")
            .unwrap()
            .settings()
            .unwrap();
        let options = Backend::settings(&mut settings, true).unwrap();
        let (prepared, ()) = backend.clone().prepare(&options).unwrap();
        let hint = prepared.hint.as_ref().expect("i915 table");
        assert!(backend.hint.is_none());
        assert_ne!(hint.table.address(), backend.silu.address());
        experts::experts_on(&prepared, &Arc::new(Cpu::new()));
        assert!(hint.attempted.load(Ordering::Relaxed));
    }

    /// Force the six picks over three input rows to use multiple windows, including a partial final one.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn tiled_outputs_keep_their_order() {
        for capacity in [2, 4] {
            let mut device = Device::new(0).unwrap();
            Arc::get_mut(&mut device).unwrap().limits.groups[1] = capacity;
            let mut backend = Backend::with_device(device).unwrap();
            let cpu = Arc::new(Cpu::new());
            for minimum in [None, Some(1)] {
                backend.min_picks_per_tile = minimum;
                experts::experts_on(&Arc::new(backend.clone()), &cpu);
            }
        }
    }
}
