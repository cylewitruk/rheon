//! DeepSeek-V4.1 loads, and the builder builds it, its matrices in FP8 and its experts in FP4, on each backend: checked by the
//! compiler, and run nowhere. On a backend that lacks an op it asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Engine,
    builder::BuildResult,
    family::Tensors,
    quant_fp::BlockFloat,
    safetensors::Checkpoint,
    testing::{device_of, loads_routed, slots},
};
use rheon_arch_deepseek4::family::DeepSeek4;

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over DeepSeek-V4.1 on a backend, alone, taking ids. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_routed::<$backend, DeepSeek4, BlockFloat>();
            let ids = Engine::for_model::<DeepSeek4>()
                .with_tensors(folder.clone().stored_as::<BlockFloat>())
                .on(&device_of(backend))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .build()?;
            ids.finish(Ok(())).map_err(Into::into)
        };
    };
}

builds_on!(rheon::cpu::Backend);
builds_on!(rheon::cuda::Backend);
#[cfg(target_os = "macos")]
builds_on!(rheon::metal::Backend);
