//! Each adapter loads, and the builder builds it, on each backend there is: checked by the compiler, and run nowhere. An adapter
//! that asks for an op a backend lacks fails to compile here, naming the op.

#![cfg(all(
    unix,
    any(
        feature = "backend-cpu",
        feature = "backend-cuda",
        all(feature = "backend-metal", target_os = "macos")
    )
))]

use rheon::{
    Engine, Result,
    family::{Folder, LoadDense, LoadRouted},
    safetensors::Checkpoint,
    testing::{MadeUp, MadeUpRouted},
    transport::inproc,
};

/// A folder's tensors.
type Tensors = Checkpoint<Vec<u8>>;

/// Compiles where the dense family `F` loads on backend `B`.
const fn loads_dense<B: rheon::Backend, F: LoadDense<B>>() {}

/// Compiles where the family with routed experts `F` loads on backend `B`.
const fn loads_routed<B: rheon::Backend, F: LoadRouted<B>>() {}

/// The builder's steps over the made-up families on a backend: the dense one taking ids and raw text; the one with experts alone,
/// taking ids and conversations, and as each rank of two over a link in one process. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, MadeUp>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<MadeUp, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::builder()
                .with_backend(backend)
                .with_model::<MadeUp, _>(folder)
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))
        };

        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, MadeUpRouted>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<MadeUpRouted, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let chat = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<MadeUpRouted, _>(Folder { ..folder })
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<MadeUpRouted, _>(Folder { ..folder })
                .with_text()
                .routing(move |_: &_, _: &_| Ok(asks))
                .build()?;
            routing.finish(Ok(()))?;
            Engine::builder()
                .with_backend(backend)
                .with_model::<MadeUpRouted, _>(folder)
                .serving(move |_: &_, _: &_| Ok(answers))
                .serve_experts()
                .map(drop)
        };
    };
}

#[cfg(feature = "backend-cpu")]
builds_on!(rheon::cpu::Backend);
#[cfg(feature = "backend-cuda")]
builds_on!(rheon::cuda::Backend);
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
builds_on!(rheon::metal::Backend);

/// The made-up family whose layers run from the route on the device, on the backends that route there: the CPU's, and Metal's
/// with `quant-mlx`, which its routed experts are behind whatever their format. CUDA's doesn't yet: it lacks `MoeRouted` and
/// `PackedRoutes`.
#[cfg(any(
    feature = "backend-cpu",
    all(feature = "backend-metal", feature = "quant-mlx", target_os = "macos")
))]
mod staying {
    use rheon::{Engine, Result, family::Folder, testing::MadeUpStaying};

    use super::{Tensors, loads_routed};

    macro_rules! stays_on {
        ($backend:ty) => {
            const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
                loads_routed::<$backend, MadeUpStaying>();
                let ids = Engine::builder()
                    .with_backend(backend)
                    .with_model::<MadeUpStaying, _>(folder)
                    .build()?;
                ids.finish(Ok(()))
            };
        };
    }

    #[cfg(feature = "backend-cpu")]
    stays_on!(rheon::cpu::Backend);
    #[cfg(all(feature = "backend-metal", feature = "quant-mlx", target_os = "macos"))]
    stays_on!(rheon::metal::Backend);
}

/// Llama's adapter on a backend, the same way.
#[cfg(feature = "llama")]
macro_rules! llama_builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, rheon::builder::llama::Llama>();
            let ids = Engine::builder()
                .with_backend(backend)
                .with_model::<rheon::builder::llama::Llama, _>(folder)
                .build()?;
            ids.finish(Ok(()))
        };
    };
}

#[cfg(all(feature = "llama", feature = "backend-cpu"))]
llama_builds_on!(rheon::cpu::Backend);
#[cfg(all(feature = "llama", feature = "backend-cuda"))]
llama_builds_on!(rheon::cuda::Backend);
#[cfg(all(feature = "llama", feature = "backend-metal", target_os = "macos"))]
llama_builds_on!(rheon::metal::Backend);

/// DeepSeek-V4.1's adapter on a backend, the same way.
#[cfg(feature = "deepseek4")]
macro_rules! deepseek4_builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, rheon::builder::deepseek4::DeepSeek4>();
            let ids = Engine::builder()
                .with_backend(backend)
                .with_model::<rheon::builder::deepseek4::DeepSeek4, _>(folder)
                .build()?;
            ids.finish(Ok(()))
        };
    };
}

#[cfg(all(feature = "deepseek4", feature = "backend-cpu"))]
deepseek4_builds_on!(rheon::cpu::Backend);
#[cfg(all(feature = "deepseek4", feature = "backend-cuda"))]
deepseek4_builds_on!(rheon::cuda::Backend);
#[cfg(all(feature = "deepseek4", feature = "backend-metal", target_os = "macos"))]
deepseek4_builds_on!(rheon::metal::Backend);
