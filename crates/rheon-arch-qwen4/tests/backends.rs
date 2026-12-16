//! Qwen4's models load, and the builder builds them, on each backend whose ops meet their bounds: checked by the compiler, and
//! run nowhere. On a backend that lacks an op one asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Dense, Engine, Result,
    family::Tensors,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    testing::{loads_dense, loads_routed, serves_experts},
    transport::inproc,
};
use rheon_arch_qwen4::family::{Qwen4, Qwen4_35B_A3B, Qwen4Moe};

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over Qwen4 without experts on a backend, taking ids, raw text and conversations. Compiled for the backend,
/// and never run.
macro_rules! dense_builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, Qwen4, $form>();
            let ids = Engine::for_model::<Qwen4>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Qwen4>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let chat = Engine::for_model::<Qwen4>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend)
                .with_text()
                .build()?;
            chat.finish(Ok(()))
        };
    };
}

/// The builder's steps over Qwen4 with experts on a backend: alone, taking ids, raw text and conversations, and as each rank of
/// two over a link in one process. Compiled for the backend, and never run.
macro_rules! routed_builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, Qwen4Moe, $form>();
            let ids = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let release = Engine::for_model::<Qwen4_35B_A3B>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_text()
                .build()?;
            release.finish(Ok(()))?;
            let chat = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_text()
                .routing_over(asks, |ranks| ranks)
                .build()?;
            routing.finish(Ok(()))?;
            Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend)
                .serving_over(answers)
                .serve_experts()
                .map(drop)
        };
    };
}

/// A rank that serves Qwen4's experts on a backend, which asks it for the experts' ops alone. Compiled for the backend, and never run.
macro_rules! serves_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            serves_experts::<$backend, Qwen4Moe, $form>();
            let (_, answers) = inproc::link();
            Engine::for_model::<Qwen4Moe>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend)
                .serving_over(answers)
                .serve_experts()
                .map(drop)
        };
    };
}

// Not CUDA's backend yet, but to serve experts. It lacks, of the layers of either: `PoolKeys`, `RectifiedScores` and `Residual<GatedStreams>`; and of the one with experts besides: `ShortConv`, `StreamGate`, `MoeRouted<Swiglu, Affine>` and
// `PackedRoutes<Softmax, OfScores>`.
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

serves_on!(rheon::cuda::Backend, Dense);
serves_on!(rheon::cuda::Backend, Affine);
