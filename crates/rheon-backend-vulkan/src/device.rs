//! Vulkan 1.3 compute device and the pipelines shared by its queues.

use std::{
    ffi::{CStr, c_void},
    fmt,
    io::Cursor,
    ptr,
    sync::{Arc, Mutex},
};

use ash::{Entry, Instance, ext, khr, util, vk};
use rheon_core::{Error, Result};
use rheon_queue::device::Health;

use crate::i915::Node;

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

/// Seven device addresses and six scalar words.
pub const PUSH_BYTES: u32 = 80;

/// Device requirements and command failures of this backend.
#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    /// No such Vulkan GPU.
    #[error("no such Vulkan GPU")]
    Gpu,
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
    /// Vulkan requires fused products on BF16 rows.
    #[error("Vulkan requires fused products on BF16 rows")]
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
    /// Vulkan only serves experts.
    #[error("Vulkan only serves experts")]
    Combine,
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

impl Context {
    /// Select a hardware device, skipping software adapters.
    fn hardware(&self, index: usize) -> Result<vk::PhysicalDevice> {
        // SAFETY: all queried handles belong to this live instance.
        let devices = unsafe { self.instance.enumerate_physical_devices() }.map_err(failed)?;
        devices
            .into_iter()
            .filter(|&handle| {
                // SAFETY: handle was enumerated by this instance.
                let props = unsafe { self.instance.get_physical_device_properties(handle) };
                matches!(
                    props.device_type,
                    vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::DISCRETE_GPU
                )
            })
            .nth(index)
            .ok_or_else(|| Error::capability(VulkanError::Gpu))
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

/// A compute device with one externally synchronized queue and both projection paths.
pub struct Device {
    context: Context,
    pub render: Option<Node>,
    pub raw: ash::Device,
    pub family: u32,
    pub queue: Mutex<vk::Queue>,
    pub limits: Limits,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub layout: vk::PipelineLayout,
    pub pipelines: [Vec<vk::Pipeline>; 2],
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
    /// Open a physical GPU by enumeration index, excluding software devices.
    pub fn new(index: usize) -> Result<Arc<Self>> {
        let context = Context::open()?;
        let instance = &context.instance;
        let gpu = context.hardware(index)?;

        // SAFETY: the device is live for all three queries.
        let (props, families, extensions) = unsafe {
            (
                instance.get_physical_device_properties(gpu),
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
        let mut limits = Self::check(instance, gpu)?;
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
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .maintenance4(true);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        // Prepare reads the opt-in later. Enabling these extensions alone exports no memory.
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
            context,
            render,
            raw,
            family,
            queue,
            limits,
            memory,
            layout: vk::PipelineLayout::null(),
            pipelines: MODULES.map(|stages| Vec::with_capacity(stages.len())),
            health: Health::default(),
        };
        device.compile()?;
        Ok(Arc::new(device))
    }

    /// Load the export dispatch table for the device with external memory enabled.
    pub fn export(&self) -> khr::external_memory_fd::Device {
        khr::external_memory_fd::Device::new(&self.context.instance, &self.raw)
    }

    /// Check the capabilities used even by rare branches in the shaders.
    fn check(instance: &Instance, gpu: vk::PhysicalDevice) -> Result<Limits> {
        let mut fp = ShaderFma::new(vk::FALSE);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut fp)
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
        let limits = props.properties.limits;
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
        Ok(Limits {
            buffer: usize::try_from(v13.max_buffer_size.min(v11.max_memory_allocation_size))
                .unwrap_or(usize::MAX)
                .min(isize::MAX.unsigned_abs()),
            groups: limits.max_compute_work_group_count,
            allocations: limits.max_memory_allocation_count,
        })
    }

    /// Compile the stages once. Keep partially created handles under the device's destructor.
    fn compile(&mut self) -> Result<()> {
        let compute = vk::ShaderStageFlags::COMPUTE;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(compute)
            .size(PUSH_BYTES)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: the range covers exactly the scalar push block the modules declare.
        self.layout = unsafe { self.raw.create_pipeline_layout(&info, None) }.map_err(failed)?;
        for (set, modules) in self.pipelines.iter_mut().zip(MODULES) {
            for (index, binary) in modules.into_iter().enumerate() {
                let code = util::read_spv(&mut Cursor::new(binary))?;
                let shader = vk::ShaderModuleCreateInfo::default().code(&code);
                // SAFETY: compile.py validated these modules for the enabled features.
                let module =
                    unsafe { self.raw.create_shader_module(&shader, None) }.map_err(failed)?;
                let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(8);
                let mut stage = vk::PipelineShaderStageCreateInfo::default()
                    .module(module)
                    .name(c"main")
                    .stage(compute);
                // Only the two projections use subgroup shuffles and depend on lane order.
                if matches!(index, 1 | 3) {
                    stage = stage
                        .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                        .push_next(&mut size);
                }
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(self.layout);
                // SAFETY: the stage uses this layout and no descriptors. The module can be destroyed once creation returns.
                let created = unsafe {
                    let result =
                        self.raw
                            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
                    self.raw.destroy_shader_module(module, None);
                    result
                };
                match created {
                    Ok(handles) => set.extend(handles),
                    Err((partial, error)) => {
                        set.extend(partial);
                        return Err(failed(error));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: all child resources and submissions hold this device. Unknown completion keeps it alive.
        unsafe {
            for &pipeline in self.pipelines.iter().flatten() {
                self.raw.destroy_pipeline(pipeline, None);
            }
            self.raw.destroy_pipeline_layout(self.layout, None);
            self.raw.destroy_device(None);
        }
    }
}
