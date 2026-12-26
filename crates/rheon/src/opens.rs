//! What rheon's own drivers open, each where the feature of its backend is on.

#[cfg(feature = "backend-cpu")]
mod cpu {
    use rheon_backend_cpu::Backend;
    use rheon_core::Result;
    use rheon_devices::Opens;

    use crate::cluster::Cpu;

    impl Opens for Cpu {
        type Backend = Backend;

        fn open(&self) -> Result<Backend> {
            Ok(Backend::new())
        }
    }
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
mod metal {
    use rheon_backend_metal::Backend;
    use rheon_core::Result;
    use rheon_devices::Opens;

    use crate::cluster::Metal;

    impl Opens for Metal {
        type Backend = Backend;

        fn open(&self) -> Result<Backend> {
            Backend::new()
        }
    }
}

#[cfg(feature = "backend-cuda")]
mod cuda {
    use rheon_backend_cuda::Backend;
    use rheon_core::Result;
    use rheon_devices::Opens;

    use crate::cluster::Cuda;

    impl Opens for Cuda {
        type Backend = Backend;

        fn open(&self) -> Result<Backend> {
            Backend::on(self.number() as usize)
        }
    }
}

#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
mod vulkan {
    use rheon_backend_vulkan::Backend;
    use rheon_core::Result;
    use rheon_devices::Opens;

    use crate::cluster::Vulkan;

    impl Opens for Vulkan {
        type Backend = Backend;

        fn open(&self) -> Result<Backend> {
            if self.preflight() {
                Backend::inference(self.number())
            } else {
                Backend::on(self.number())
            }
        }
    }
}
