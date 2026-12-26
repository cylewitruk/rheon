//! Qwen4's models load, and the builder builds them, on each backend whose ops meet their bounds: checked by the compiler, and
//! run nowhere. On a backend that lacks an op one asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Dense, Engine,
    builder::{BuildResult, LinkedExperts, ServedExperts},
    family::Tensors,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    testing::{device_of, loads_dense, loads_routed, serves_experts, slots, worker},
    transport::inproc,
};
use rheon_arch_qwen4::family::{Qwen4, Qwen4_35B_A3B, Qwen4Moe};

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over Qwen4 without experts on a backend, taking ids, raw text and conversations. Compiled for the backend,
/// and never run.
macro_rules! dense_builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_dense::<$backend, Qwen4, $form>();
            let ids = Engine::for_model::<Qwen4>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Qwen4>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let chat = Engine::for_model::<Qwen4>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend))
                .with_text()
                .build()?;
            chat.finish(Ok(())).map_err(Into::into)
        };
    };
}

/// The builder's steps over Qwen4 with experts on a backend: alone, taking ids, raw text and conversations, and as each rank of
/// two over a link in one process. Compiled for the backend, and never run.
macro_rules! routed_builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_routed::<$backend, Qwen4Moe, $form>();
            serves_experts::<$backend, Qwen4Moe, $form>();
            let ids = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let release = Engine::for_model::<Qwen4_35B_A3B>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .with_text()
                .build()?;
            release.finish(Ok(()))?;
            let chat = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(40)))
                .with_text()
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .build()?;
            routing.finish(Ok(()))?;
            worker(
                &device_of(backend),
                ServedExperts::of_model::<Qwen4Moe>(folder.clone().stored_as::<$form>())
                    .cached_in(slots(40)),
            )
            .run_over(answers)
            .map(drop)
        };
    };
}

dense_builds_on!(rheon::cuda::Backend, Dense);
dense_builds_on!(rheon::cuda::Backend, Affine);
routed_builds_on!(rheon::cuda::Backend, Dense);
routed_builds_on!(rheon::cuda::Backend, Affine);
dense_builds_on!(rheon::cpu::Backend, Dense);
dense_builds_on!(rheon::cpu::Backend, Affine);
#[cfg(target_os = "macos")]
dense_builds_on!(rheon::metal::Backend, Dense);
#[cfg(target_os = "macos")]
dense_builds_on!(rheon::metal::Backend, Affine);

routed_builds_on!(rheon::cpu::Backend, Dense);
routed_builds_on!(rheon::cpu::Backend, Affine);
#[cfg(target_os = "macos")]
routed_builds_on!(rheon::metal::Backend, Dense);
#[cfg(target_os = "macos")]
routed_builds_on!(rheon::metal::Backend, Affine);
