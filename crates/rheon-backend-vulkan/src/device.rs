//! Vulkan 1.3 compute device and the pipelines shared by its queues.

use std::{
    ffi::{CStr, c_void},
    fmt,
    io::Cursor,
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

use ash::{Entry, Instance, ext, khr, util, vk};
use rheon_core::{Error, Result};
use rheon_devices::{GpuChoice, GpuInfo, GpuKind, GpuUuid};
use rheon_queue::device::Health;
use serde::Serialize;

use crate::{dispatch::Kernel, i915::Node};

/// Complete pipeline sets in dispatch order. Each uses its own scratch layout.
const MODULES: [[&[u8]; 4]; 2] = [
    [
        include_bytes!(concat!(env!("OUT_DIR"), "/prep.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/input.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/act.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/down.spv")),
    ],
    [
        include_bytes!(concat!(env!("OUT_DIR"), "/grouped-prep.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/grouped-input.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/grouped-act.spv")),
        include_bytes!(concat!(env!("OUT_DIR"), "/grouped-down.spv")),
    ],
];

#[cfg(test)]
#[path = "manifest.rs"]
mod manifest;

/// Seven device addresses and six scalar words.
pub const PUSH_BYTES: u32 = 80;

/// Device requirements and command failures of this backend.
#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    /// No Vulkan compute queue.
    #[error("no Vulkan compute queue")]
    Queue,
    /// Missing Vulkan 1.3 or `VK_KHR_shader_fma`.
    #[error("Vulkan 1.3 and VK_KHR_shader_fma required")]
    Features,
    /// No coherent Vulkan heap.
    #[error("no coherent Vulkan heap")]
    Heap,
    /// Vulkan expert shaders need device addresses, strict f32 and full eight-lane compute subgroups.
    #[error(
        "Vulkan expert shaders need device addresses, strict f32 and full eight-lane compute subgroups"
    )]
    Shader,
    /// No host-visible coherent Vulkan memory for device addresses.
    #[error("no host-visible coherent Vulkan memory for device addresses")]
    MemoryType,
    /// Vulkan allocation exceeds address space.
    #[error("Vulkan allocation exceeds address space")]
    AllocationSize,
    /// Vulkan allocation limit reached.
    #[error("Vulkan allocation limit reached")]
    AllocationLimit,
    /// Null Vulkan mapping.
    #[error("null Vulkan mapping")]
    Mapping,
    /// Invalid or unaligned Vulkan device address.
    #[error("invalid or unaligned Vulkan device address")]
    Address,
    /// Tensor exceeds Vulkan buffer limits.
    #[error("tensor exceeds Vulkan buffer limits")]
    BufferSize,
    /// unsupported Vulkan weight arithmetic for this layout.
    #[error("unsupported Vulkan weight arithmetic for this layout")]
    Arithmetic,
    /// Vulkan requires whole 256-value tiles.
    #[error("Vulkan requires whole 256-value tiles")]
    Tiles,
    /// Expert width exceeds Vulkan dispatch limits.
    #[error("expert width exceeds Vulkan dispatch limits")]
    Width,
    /// No room for one Vulkan expert tile.
    #[error("no room for one Vulkan expert tile")]
    TileSpace,
    /// The requested shader needs narrow buffer storage.
    #[error("Vulkan storage width unavailable for {0}")]
    Storage(&'static str),
    /// The driver could not compile an optional module.
    #[error("Vulkan forward pipeline failed: {0}")]
    Pipeline(String),
    /// Unsupported activation or weight format.
    #[error("Vulkan does not support {0:?} for this operand")]
    Type(rheon_core::DType),
    /// Operand size or addressing is inconsistent with the operation.
    #[error("invalid Vulkan {0}")]
    Operand(&'static str),
    /// An operand belongs to another logical device.
    #[error("foreign Vulkan buffer")]
    Foreign,
    /// Requested replay arithmetic is unavailable.
    #[error("Vulkan requires Native arithmetic for this operation")]
    Replay,
    /// Invalid Vulkan recording state.
    #[error("invalid Vulkan recording state")]
    Discarded,
    /// No complete Vulkan recording.
    #[error("no complete Vulkan recording")]
    Incomplete,
}

/// Convert driver failures without losing the Vulkan result code.
pub fn failed(error: vk::Result) -> Error {
    if error == vk::Result::ERROR_DEVICE_LOST {
        Error::device_lost(error)
    } else {
        Error::backend(error)
    }
}

/// `VkPhysicalDeviceShaderFmaFeaturesKHR`, newer than ash 0.38's headers.
#[repr(C)]
struct ShaderFma {
    kind: vk::StructureType,
    next: *mut c_void,
    half: vk::Bool32,
    single: vk::Bool32,
    double: vk::Bool32,
}

impl ShaderFma {
    const NAME: &CStr = c"VK_KHR_shader_fma";

    /// Query or enable only single precision.
    fn new(single: vk::Bool32) -> Self {
        Self {
            kind: vk::StructureType::from_raw(1_000_579_000),
            next: ptr::null_mut(),
            half: vk::FALSE,
            single,
            double: vk::FALSE,
        }
    }
}

// SAFETY: the C layout and structure type above are the extension's feature query.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFma {}
// SAFETY: the same feature structure is accepted in the device creation chain.
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFma {}

/// Keep the loader alive until the instance and all children have been destroyed.
struct Context {
    _entry: Entry,
    instance: Instance,
}

/// A physical device and its properties.
type Physical = (vk::PhysicalDevice, vk::PhysicalDeviceProperties);

/// The integrated and discrete GPUs of `devices`. Software adapters aren't among them, and take no number.
fn hardware(devices: impl Iterator<Item = Physical>) -> Vec<Physical> {
    devices
        .filter(|(_, props)| {
            matches!(
                props.device_type,
                vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::DISCRETE_GPU
            )
        })
        .collect()
}

/// Whether a GPU of the type `device_type` is integrated or discrete.
fn kind_of(device_type: vk::PhysicalDeviceType) -> Option<GpuKind> {
    match device_type {
        vk::PhysicalDeviceType::INTEGRATED_GPU => Some(GpuKind::Integrated),
        vk::PhysicalDeviceType::DISCRETE_GPU => Some(GpuKind::Discrete),
        _ => None,
    }
}

impl Context {
    /// Select a hardware device before checking its capabilities, so that a failed check can't change the choice. Returns its number too.
    fn select(&self, choice: GpuChoice) -> Result<(usize, Physical)> {
        // SAFETY: the instance is live and owned by this context.
        let devices = unsafe { self.instance.enumerate_physical_devices() }.map_err(failed)?;
        let gpus = hardware(devices.into_iter().map(|handle| {
            // SAFETY: the handle was enumerated by this instance.
            (handle, unsafe {
                self.instance.get_physical_device_properties(handle)
            })
        }));

        let infos = gpus.iter().enumerate();
        let infos = infos.map(|(ordinal, gpu)| self.info(ordinal, gpu));
        let chosen = choice.among(infos.collect()).map_err(Error::request)?;
        Ok((chosen.ordinal, gpus[chosen.ordinal]))
    }

    /// Describe the GPU with the number `ordinal`, whether or not this backend can run on it.
    fn info(&self, ordinal: usize, (handle, properties): &Physical) -> GpuInfo {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();

        // A device of an older version than a structure's knows neither the structure nor, before 1.1, the query.
        let version = properties.api_version;
        if version >= vk::API_VERSION_1_1 {
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            if version >= vk::API_VERSION_1_2 {
                props = props.push_next(&mut driver);
            }
            // SAFETY: the handle was enumerated by this instance, and the device supports every structure in the chain.
            unsafe {
                self.instance
                    .get_physical_device_properties2(*handle, &mut props);
            }
        }

        let text = |text: std::result::Result<&CStr, _>| {
            let text: &CStr = text.unwrap_or_default();
            text.to_string_lossy().into_owned()
        };
        let driver = if version >= vk::API_VERSION_1_2 {
            let named = text(driver.driver_name_as_c_str());
            let detail = text(driver.driver_info_as_c_str());
            format!("{named} {detail}").trim().to_owned()
        } else {
            format!("version {}", properties.driver_version)
        };
        GpuInfo {
            ordinal,
            name: text(properties.device_name_as_c_str()),
            kind: kind_of(properties.device_type),
            uuid: (version >= vk::API_VERSION_1_1).then(|| id.device_uuid.into()),
            driver,
        }
    }

    fn open() -> Result<Self> {
        // SAFETY: use the system Vulkan loader. Its library stays in the context.
        let entry = unsafe { Entry::load() }.map_err(Error::backend)?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the application info outlives the call. No layers or extensions requested.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(failed)?;
        Ok(Self {
            _entry: entry,
            instance,
        })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the device, if created, was destroyed before this field drops.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// The limits relevant to mapped slabs, scratch and dispatch.
#[derive(Debug)]
pub struct Limits {
    /// Largest possible buffer, also bounded by an allocation and a Rust slice.
    pub buffer: usize,
    /// Maximum work group counts along each axis.
    pub groups: [u32; 3],
    /// Maximum number of live memory objects on the device.
    pub allocations: u32,
}

/// Identity of the selected physical device. Ordinals can change between invocations.
#[derive(Debug, Serialize)]
pub struct Adapter {
    /// Zero-based ordinal among integrated and discrete GPUs.
    pub index: usize,
    /// Physical device identifier supplied by Vulkan.
    pub uuid: GpuUuid,
    /// Name from the selected device's properties.
    pub name: String,
    /// Hardware class.
    pub kind: &'static str,
    /// Vendor identifier.
    pub vendor_id: u32,
    /// Vendor's product identifier.
    pub device_id: u32,
    /// Raw Vulkan API version.
    pub api_version: u32,
    /// Name of the Vulkan driver.
    pub driver_name: String,
    /// Raw vendor-defined driver version.
    pub driver_version: u32,
}

/// A pipeline compiled on first use, including a recorded compiler failure.
type LazyPipeline = OnceLock<std::result::Result<vk::Pipeline, String>>;

/// The forward kernel slots present on this device.
#[derive(Default)]
pub struct ForwardPipelines {
    kernels: Vec<Option<LazyPipeline>>,
}

impl ForwardPipelines {
    /// Set up slots for the storage widths supported by the device.
    fn new(short: bool, byte: bool) -> Self {
        Self {
            kernels: Kernel::ALL
                .into_iter()
                .map(|kernel| kernel.available(short, byte).then(OnceLock::new))
                .collect(),
        }
    }

    /// Check whether a kernel's operands are supported, without invoking the driver compiler.
    pub fn require(&self, kernel: Kernel) -> Result<()> {
        self.slot(kernel).map(|_| ())
    }

    /// The 16-bit and 8-bit storage capabilities that determine matrix layout support.
    pub fn matrix_read_key(&self) -> u32 {
        u32::from(self.kernels[Kernel::Base as usize].is_some())
            | (u32::from(self.kernels[Kernel::Copy as usize].is_some()) << 1)
    }

    /// The kernel's lazy compilation slot, if its operands can be read.
    fn slot(&self, kernel: Kernel) -> Result<&LazyPipeline> {
        self.kernels[kernel as usize]
            .as_ref()
            .ok_or_else(|| Error::capability(VulkanError::Storage(kernel.storage())))
    }
}

/// A compute device with one externally synchronized queue and both projection paths.
pub struct Device {
    /// The selected device and driver.
    pub adapter: Adapter,
    context: Context,
    pub render: Option<Node>,
    pub raw: ash::Device,
    pub family: u32,
    pub queue: Mutex<vk::Queue>,
    pub limits: Limits,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub layout: vk::PipelineLayout,
    pub pipelines: [Vec<vk::Pipeline>; 2],
    /// Kernels whose operand widths the device can read.
    pub forward_pipelines: ForwardPipelines,
    pub health: Health,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Open the physical GPU that `gpu` chooses, excluding software devices.
    pub fn new(gpu: impl Into<GpuChoice>) -> Result<Arc<Self>> {
        let context = Context::open()?;
        let instance = &context.instance;
        let (index, (gpu, props)) = context.select(gpu.into())?;

        // SAFETY: the device is live for both queries.
        let (families, extensions) = unsafe {
            (
                instance.get_physical_device_queue_family_properties(gpu),
                instance
                    .enumerate_device_extension_properties(gpu)
                    .map_err(failed)?,
            )
        };
        let family = families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .and_then(|i| u32::try_from(i).ok())
            .ok_or_else(|| Error::capability(VulkanError::Queue))?;
        if props.api_version < vk::API_VERSION_1_3
            || !extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ShaderFma::NAME))
        {
            return Err(Error::capability(VulkanError::Features));
        }
        let (mut limits, adapter, short, byte) = Self::check(instance, gpu, index)?;
        // SAFETY: the memory properties belong to this GPU.
        let memory = unsafe { instance.get_physical_device_memory_properties(gpu) };

        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let heap = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .filter(|kind| kind.property_flags.contains(coherent))
            .map(|kind| memory.memory_heaps[kind.heap_index as usize].size)
            .max()
            .ok_or_else(|| Error::capability(VulkanError::Heap))?;
        limits.buffer = limits
            .buffer
            .min(usize::try_from(heap).unwrap_or(usize::MAX));

        let mut fma = ShaderFma::new(vk::TRUE);
        let mut v11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(short);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .storage_buffer8_bit_access(byte);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .maintenance4(true);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        // `Backend::with_i915_wait` opts in later. Enabling these extensions alone exports no memory.
        let mut render = Node::probe(instance, gpu, &extensions);
        let extensions = [
            ShaderFma::NAME.as_ptr(),
            khr::external_memory_fd::NAME.as_ptr(),
            ext::external_memory_dma_buf::NAME.as_ptr(),
        ];
        let required = &extensions[..1];
        let info = vk::DeviceCreateInfo::default()
            .enabled_extension_names(if render.is_some() {
                &extensions
            } else {
                required
            })
            .queue_create_infos(&queues)
            .enabled_features(&features)
            .push_next(&mut fma)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // SAFETY: each requested feature and queue was checked above, the chain lives until creation returns.
        let raw = match unsafe { instance.create_device(gpu, &info, None) } {
            Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT) if render.is_some() => {
                render = None;
                let info = info.enabled_extension_names(required);
                // SAFETY: same checked features and queues, with only the required extension.
                unsafe { instance.create_device(gpu, &info, None) }.map_err(failed)?
            }
            result => result.map_err(failed)?,
        };
        // SAFETY: queue zero in this family was requested at creation.
        let queue = Mutex::new(unsafe { raw.get_device_queue(family, 0) });
        let mut device = Self {
            adapter,
            context,
            render,
            raw,
            family,
            queue,
            limits,
            memory,
            layout: vk::PipelineLayout::null(),
            pipelines: MODULES.map(|stages| Vec::with_capacity(stages.len())),
            forward_pipelines: ForwardPipelines::default(),
            health: Health::default(),
        };
        device.compile(short, byte)?;
        Ok(Arc::new(device))
    }

    /// Load the export dispatch table for the device with external memory enabled.
    pub fn export(&self) -> khr::external_memory_fd::Device {
        khr::external_memory_fd::Device::new(&self.context.instance, &self.raw)
    }

    /// Check the capabilities used even by rare branches in the shaders.
    fn check(
        instance: &Instance,
        gpu: vk::PhysicalDevice,
        index: usize,
    ) -> Result<(Limits, Adapter, bool, bool)> {
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut fp = ShaderFma::new(vk::FALSE);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut fp)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // SAFETY: all queried versions and the extension are supported, and the output chains are disjoint.
        unsafe {
            instance.get_physical_device_features2(gpu, &mut features);
            instance.get_physical_device_properties2(gpu, &mut props);
        }
        let properties = props.properties;
        let limits = properties.limits;
        let compute = vk::ShaderStageFlags::COMPUTE;
        if [
            features.features.shader_int64,
            f12.buffer_device_address,
            f13.maintenance4,
            f13.subgroup_size_control,
            f13.compute_full_subgroups,
            fp.single,
            v12.shader_denorm_preserve_float32,
            v12.shader_signed_zero_inf_nan_preserve_float32,
            v12.shader_rounding_mode_rte_float32,
        ]
        .contains(&vk::FALSE)
            || !v11.subgroup_supported_stages.contains(compute)
            || !v11
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::SHUFFLE)
            || !v13.required_subgroup_size_stages.contains(compute)
            || v13.min_subgroup_size > 8
            || v13.max_subgroup_size < 8
            || v13.max_compute_workgroup_subgroups < 8
        {
            return Err(Error::capability(VulkanError::Shader));
        }
        // Vulkan 1.3 guarantees the 64 invocations, 3 KiB shared memory and push range used here.
        let limits = Limits {
            buffer: usize::try_from(v13.max_buffer_size.min(v11.max_memory_allocation_size))
                .unwrap_or(usize::MAX)
                .min(isize::MAX.unsigned_abs()),
            groups: limits.max_compute_work_group_count,
            allocations: limits.max_memory_allocation_count,
        };

        let adapter = Adapter {
            index,
            uuid: v11.device_uuid.into(),
            name: properties
                .device_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            kind: match properties.device_type {
                vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
                vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
                vk::PhysicalDeviceType::CPU => "cpu",
                _ => "other",
            },
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            api_version: properties.api_version,
            driver_name: v12
                .driver_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            driver_version: properties.driver_version,
        };
        Ok((
            limits,
            adapter,
            f11.storage_buffer16_bit_access != 0,
            f12.storage_buffer8_bit_access != 0,
        ))
    }

    /// Compile the stages once. Keep partially created handles under the device's destructor.
    fn compile(&mut self, short: bool, byte: bool) -> Result<()> {
        let compute = vk::ShaderStageFlags::COMPUTE;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(compute)
            .size(128)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: the range covers the expert and forward push blocks.
        self.layout = unsafe { self.raw.create_pipeline_layout(&info, None) }.map_err(failed)?;
        for (set, modules) in self.pipelines.iter_mut().zip(MODULES) {
            for (index, binary) in modules.into_iter().enumerate() {
                Self::pipeline(&self.raw, self.layout, set, binary, matches!(index, 1 | 3))?;
            }
        }
        self.forward_pipelines = ForwardPipelines::new(short, byte);
        Ok(())
    }

    /// Compile on first use. An optional kernel cannot prevent opening an expert-only device.
    pub fn forward(&self, kernel: Kernel) -> Result<vk::Pipeline> {
        let slot = self.forward_pipelines.slot(kernel)?;
        let result = slot.get_or_init(|| {
            let mut handles = Vec::new();
            match Self::pipeline(&self.raw, self.layout, &mut handles, kernel.module(), false) {
                Ok(()) => Ok(handles[0]),
                Err(error) => {
                    for pipeline in handles {
                        // SAFETY: only unsubmitted partial results of this call.
                        unsafe {
                            self.raw.destroy_pipeline(pipeline, None);
                        }
                    }
                    Err(self.health.observe(error).to_string())
                }
            }
        });
        if result.is_err() {
            self.health.check()?;
        }
        result
            .as_ref()
            .copied()
            .map_err(|message| Error::capability(VulkanError::Pipeline(message.clone())))
    }

    /// Build a module with the shared push layout. Retain partial results for cleanup.
    fn pipeline(
        raw: &ash::Device,
        layout: vk::PipelineLayout,
        set: &mut Vec<vk::Pipeline>,
        binary: &[u8],
        subgroup: bool,
    ) -> Result<()> {
        let compute = vk::ShaderStageFlags::COMPUTE;
        let code = util::read_spv(&mut Cursor::new(binary))?;
        let shader = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: compile.py validated these modules for the enabled features.
        let module = unsafe { raw.create_shader_module(&shader, None) }.map_err(failed)?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(8);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .name(c"main")
            .stage(compute);
        // Only the two projections use subgroup shuffles and depend on lane order.
        if subgroup {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: the stage uses this layout and no descriptors. The module can be destroyed once creation returns.
        let created = unsafe {
            let result = raw.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            raw.destroy_shader_module(module, None);
            result
        };
        match created {
            Ok(handles) => set.extend(handles),
            Err((partial, error)) => {
                set.extend(partial);
                return Err(failed(error));
            }
        }
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: all child resources and submissions hold this device. Unknown completion keeps it alive.
        unsafe {
            let forward = self
                .forward_pipelines
                .kernels
                .iter()
                .flatten()
                .filter_map(OnceLock::get)
                .filter_map(|v| v.as_ref().ok());
            for &pipeline in self.pipelines.iter().flatten().chain(forward) {
                self.raw.destroy_pipeline(pipeline, None);
            }
            self.raw.destroy_pipeline_layout(self.layout, None);
            self.raw.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ForwardPipelines, GpuKind, Kernel, hardware, kind_of};
    use ash::vk::{self, Handle as _};

    /// Matrix support has a stable key before or after a pipeline is compiled.
    #[test]
    fn matrix_read_keys_describe_storage_support() {
        for (short, byte, key) in [
            (false, false, 0),
            (true, false, 1),
            (false, true, 2),
            (true, true, 3),
        ] {
            let forward = ForwardPipelines::new(short, byte);
            assert_eq!(forward.matrix_read_key(), key);
            assert_eq!(forward.require(Kernel::Base).is_ok(), short);
            assert_eq!(forward.require(Kernel::Copy).is_ok(), byte);
            assert_eq!(forward.require(Kernel::Matrix).is_ok(), short && byte);
        }
    }

    /// Software adapters take no number, even between GPUs of one kind.
    #[test]
    fn hardware_selection() {
        let cpu = vk::PhysicalDeviceType::CPU;
        let discrete = vk::PhysicalDeviceType::DISCRETE_GPU;
        let integrated = vk::PhysicalDeviceType::INTEGRATED_GPU;
        assert!(hardware(std::iter::empty()).is_empty());

        for (first, second) in [
            (integrated, discrete),
            (discrete, integrated),
            (discrete, discrete),
        ] {
            let devices = [
                vk::PhysicalDeviceType::VIRTUAL_GPU,
                first,
                cpu,
                second,
                vk::PhysicalDeviceType::OTHER,
            ];
            let devices = (1..).zip(devices).map(|(id, device_type)| {
                let properties = vk::PhysicalDeviceProperties::default().device_type(device_type);
                (vk::PhysicalDevice::from_raw(id), properties)
            });

            let gpus = hardware(devices);
            let gpus = gpus
                .iter()
                .map(|(handle, props)| (handle.as_raw(), props.device_type));
            assert_eq!(gpus.collect::<Vec<_>>(), [(2, first), (4, second)]);
        }

        assert_eq!(kind_of(integrated), Some(GpuKind::Integrated));
        assert_eq!(kind_of(discrete), Some(GpuKind::Discrete));
        assert_eq!(kind_of(cpu), None);
    }
}
