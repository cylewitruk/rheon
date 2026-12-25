//! Optional zero-timeout wait on a table read by a short submission.
//! The private render file owns one imported handle. Only Vulkan fences decide completion.

use std::{
    fs::{File, OpenOptions},
    io,
    os::{
        fd::{AsRawFd as _, OwnedFd},
        unix::fs::{FileTypeExt as _, MetadataExt as _, OpenOptionsExt as _},
    },
    ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use ash::{Instance, ext, khr, vk};

use crate::memory::{Allocation, USAGE};

/// The only external handle type used by this backend.
pub const DMA_BUF: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

/// Device numbers reported by Vulkan, independent of GPU enumeration order.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    major: u32,
    minor: u32,
}

impl Node {
    /// Check both external memory and render-node identity before enabling the extensions.
    pub fn probe(
        instance: &Instance,
        gpu: vk::PhysicalDevice,
        extensions: &[vk::ExtensionProperties],
    ) -> Option<Self> {
        if ![
            ext::physical_device_drm::NAME,
            khr::external_memory_fd::NAME,
            ext::external_memory_dma_buf::NAME,
        ]
        .iter()
        .all(|&name| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
        }) {
            return None;
        }
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(USAGE)
            .handle_type(DMA_BUF);
        let mut buffer = vk::ExternalBufferProperties::default();
        // SAFETY: this live physical device advertises the DRM and DMA-BUF extensions.
        unsafe {
            instance.get_physical_device_properties2(gpu, &mut props);
            instance.get_physical_device_external_buffer_properties(gpu, &info, &mut buffer);
        }
        let caps = buffer.external_memory_properties;
        if drm.has_render != vk::TRUE
            || !caps.compatible_handle_types.contains(DMA_BUF)
            || !caps
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        {
            return None;
        }
        Some(Self {
            major: drm.render_major.try_into().ok()?,
            minor: drm.render_minor.try_into().ok()?,
        })
    }

    /// Check the opened file itself before using any driver-specific request.
    pub fn open(self) -> Option<File> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(format!("/dev/dri/renderD{}", self.minor))
            .ok()?;
        let meta = file.metadata().ok()?;
        (meta.file_type().is_char_device()
            && libc::major(meta.rdev()) == self.major
            && libc::minor(meta.rdev()) == self.minor
            && is_i915(&file))
        .then_some(file)
    }
}

/// Linux `drm_version`. The three string lengths are in/out fields of native width.
#[repr(C)]
struct Version {
    numbers: [libc::c_int; 3],
    name_len: usize,
    name: *mut u8,
    date_len: usize,
    date: *mut u8,
    desc_len: usize,
    desc: *mut u8,
}

/// Require the entire driver name, including the reported untruncated length.
fn is_i915(file: &File) -> bool {
    let mut name = [0; 4];
    let mut version = Version {
        numbers: [0; 3],
        name_len: name.len(),
        name: name.as_mut_ptr(),
        date_len: 0,
        date: ptr::null_mut(),
        desc_len: 0,
        desc: ptr::null_mut(),
    };
    let request = libc::_IOWR::<Version>(u32::from(b'd'), 0);
    // SAFETY: DRM_IOCTL_VERSION receives live writable storage for all requested bytes.
    let result = unsafe { libc::ioctl(file.as_raw_fd(), request, &mut version) };
    result == 0 && version.name_len == name.len() && &name == b"i915"
}

/// Linux `drm_prime_handle` for importing a DMA-BUF.
#[repr(C)]
struct Prime {
    handle: u32,
    flags: u32,
    fd: libc::c_int,
}

/// Linux `drm_i915_gem_wait`. The kernel can update the remaining timeout.
#[repr(C)]
struct Wait {
    handle: u32,
    flags: u32,
    timeout_ns: i64,
}

/// One activation table and its corresponding GEM handle, shared by a prepared backend's calls.
#[derive(Debug)]
pub struct Hint {
    pub table: Arc<Allocation>,
    file: File,
    handle: u32,
    disabled: AtomicBool,
    #[cfg(test)]
    pub attempted: AtomicBool,
}

impl Hint {
    /// Import once. Closing the private file releases the only handle even if setup fails.
    pub fn import(file: File, table: Arc<Allocation>, shared: &OwnedFd) -> Option<Arc<Self>> {
        let mut prime = Prime {
            handle: 0,
            flags: 0,
            fd: shared.as_raw_fd(),
        };
        let request = libc::_IOWR::<Prime>(u32::from(b'd'), 0x2e);
        // SAFETY: DRM_IOCTL_PRIME_FD_TO_HANDLE takes a writable drm_prime_handle and live fds.
        if unsafe { libc::ioctl(file.as_raw_fd(), request, &mut prime) } != 0 {
            return None;
        }
        Some(Arc::new(Self {
            table,
            file,
            handle: prime.handle,
            disabled: AtomicBool::new(false),
            #[cfg(test)]
            attempted: AtomicBool::new(false),
        }))
    }

    /// A pending fence can prompt the driver to raise clocks between bursts.
    pub fn boost(&self) {
        if self.disabled.load(Ordering::Relaxed) {
            return;
        }
        let mut wait = Wait {
            handle: self.handle,
            flags: 0,
            timeout_ns: 0,
        };
        let request = libc::_IOWR::<Wait>(u32::from(b'd'), 0x6c);
        // SAFETY: DRM_IOCTL_I915_GEM_WAIT on the i915 file that owns this handle.
        let result = unsafe { libc::ioctl(self.file.as_raw_fd(), request, &mut wait) };
        if result != 0
            && !matches!(
                io::Error::last_os_error().raw_os_error(),
                Some(libc::ETIME | libc::EINTR | libc::EBUSY)
            )
        {
            self.disabled.store(true, Ordering::Relaxed);
        }
        #[cfg(test)]
        self.attempted
            .store(!self.disabled.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{File, is_i915};

    /// A character device alone does not establish a driver match.
    #[test]
    fn rejects_non_drm_file() {
        assert!(!is_i915(&File::open("/dev/null").unwrap()));
    }

    /// Check the C ABI sizes and request encodings on 64-bit x86 Linux.
    #[test]
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    fn request_layouts() {
        let drm = u32::from(b'd');
        assert_eq!(libc::_IOWR::<super::Version>(drm, 0), 0xc040_6400);
        assert_eq!(libc::_IOWR::<super::Prime>(drm, 0x2e), 0xc00c_642e);
        assert_eq!(libc::_IOWR::<super::Wait>(drm, 0x6c), 0xc010_646c);
    }
}
