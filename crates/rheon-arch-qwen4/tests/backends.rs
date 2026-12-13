//! Qwen4's adapters load, and the builder builds them, on each backend whose ops meet their bounds: checked by the compiler, and
//! run nowhere. On a backend that lacks an op one asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Engine, Result,
    family::Folder,
    safetensors::Checkpoint,
    testing::{loads_dense, loads_routed},
    transport::inproc,
};
use rheon_arch_qwen4::family::{Qwen4, Qwen4Dense};

/// A folder's tensors.
type Tensors = Checkpoint<Vec<u8>>;

/// The builder's steps over Qwen4 without experts on a backend, taking ids, raw text and conversations. Compiled for the backend,
/// and never run.
macro_rules! dense_builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, Qwen4Dense>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4Dense, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4Dense, _>(Folder { ..folder })
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let chat = Engine::builder()
                .with_backend(backend)
                .with_model::<Qwen4Dense, _>(folder)
                .with_text()
                .build()?;
            chat.finish(Ok(()))
        };
    };
}

/// The builder's steps over Qwen4 with experts on a backend: alone, taking ids, raw text and conversations, and as each rank of
/// two over a link in one process. Compiled for the backend, and never run.
macro_rules! routed_builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, Qwen4>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4, _>(Folder { ..folder })
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let chat = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4, _>(Folder { ..folder })
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Qwen4, _>(Folder { ..folder })
                .with_text()
                .routing(move |_: &_, _: &_| Ok(asks))
                .build()?;
            routing.finish(Ok(()))?;
            Engine::builder()
                .with_backend(backend)
                .with_model::<Qwen4, _>(folder)
                .serving(move |_: &_, _: &_| Ok(answers))
                .serve_experts()
                .map(drop)
        };
    };
}

// Not CUDA's backend yet. It lacks, of the layers of either: `PoolKeys`, `RectifiedScores`, `ExpandBlocks` and
// `Residual<GatedStreams>`; and of the one with experts besides: `ShortConv`, `StreamGate`, `MoeRouted<Swiglu, Affine>` and
// `PackedRoutes<Softmax, OfScores>`.
dense_builds_on!(rheon::cpu::Backend);
#[cfg(target_os = "macos")]
dense_builds_on!(rheon::metal::Backend);

routed_builds_on!(rheon::cpu::Backend);
#[cfg(target_os = "macos")]
routed_builds_on!(rheon::metal::Backend);
