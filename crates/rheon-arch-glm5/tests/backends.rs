//! GLM-5 loads, and the builder builds it, alone as GLM-5.3-Flash too, on each backend whose ops meet its bounds: checked by the compiler, and run
//! nowhere. On a backend that lacks an op it asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Dense, Engine,
    builder::{BuildResult, LinkedExperts, ServedExperts},
    family::Tensors,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    testing::{device_of, loads_routed, slots, worker},
    transport::inproc,
};
use rheon_arch_glm5::family::{Glm5, Glm53Flash};

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over GLM-5 on a backend: alone, taking ids, raw text and conversations, and as each rank of two over a link
/// in one process, its tensors in a format. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_routed::<$backend, Glm5, $form>();
            let ids = Engine::for_model::<Glm5>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(15)))
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Glm5>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(15)))
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let release = Engine::for_model::<Glm53Flash>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(15)))
                .with_text()
                .build()?;
            release.finish(Ok(()))?;
            let chat = Engine::for_model::<Glm5>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(15)))
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::for_model::<Glm5>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(15)))
                .with_text()
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .build()?;
            routing.finish(Ok(()))?;
            worker(
                &device_of(backend),
                ServedExperts::of_model::<Glm5>(folder.clone().stored_as::<$form>())
                    .cached_in(slots(15)),
            )
            .run_over(answers)
            .map(drop)
        };
    };
}

builds_on!(rheon::cpu::Backend, Dense);
builds_on!(rheon::cpu::Backend, Affine);
builds_on!(rheon::cuda::Backend, Dense);
builds_on!(rheon::cuda::Backend, Affine);
#[cfg(target_os = "macos")]
builds_on!(rheon::metal::Backend, Dense);
#[cfg(target_os = "macos")]
builds_on!(rheon::metal::Backend, Affine);
