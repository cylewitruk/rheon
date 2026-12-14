//! Each model loads, and the builder builds it, on each backend there is: checked by the compiler, and run nowhere. A model that
//! asks for an op a backend lacks fails to compile here, naming the op.

#![cfg(all(
    unix,
    any(
        feature = "backend-cpu",
        feature = "backend-cuda",
        all(feature = "backend-metal", target_os = "macos")
    )
))]

use rheon::{
    Dense, Engine, Result,
    builder::store::OnDemand,
    experts_store::Recent,
    family::Tensors,
    safetensors::Checkpoint,
    testing::{MadeUp, MadeUpRouted, loads_dense, loads_routed},
    transport::inproc,
};

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over the made-up models on a backend: the dense one taking ids and raw text; the one with experts alone,
/// taking ids and conversations, and as each rank of two over a link in one process. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, MadeUp, $form>();
            let ids = Engine::for_model::<MadeUp>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<MadeUp>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend)
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))
        };

        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, MadeUpRouted, $form>();
            let ids = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .build()?;
            ids.finish(Ok(()))?;
            let chat = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend.clone())
                .with_text()
                .routing_over(asks, |ranks| ranks)
                .build()?;
            routing.finish(Ok(()))?;
            Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.stored_as::<$form>())
                .using_backend(backend)
                .with_experts(|experts| {
                    experts
                        .cached_in(OnDemand::keeping(Recent::default()))
                        .without_guesses()
                })
                .serving_over(answers)
                .serve_experts()
                .map(drop)
        };
    };
}

#[cfg(feature = "backend-cpu")]
builds_on!(rheon::cpu::Backend, Dense);
#[cfg(feature = "backend-cuda")]
builds_on!(rheon::cuda::Backend, Dense);
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
builds_on!(rheon::metal::Backend, Dense);

/// The made-up model whose layers run from the route on the device, on the backends that route there: the CPU's, and Metal's
/// with `quant-mlx`, which its routed experts are behind whatever their format. CUDA's doesn't yet: it lacks `MoeRouted` and
/// `PackedRoutes`.
#[cfg(any(
    feature = "backend-cpu",
    all(feature = "backend-metal", feature = "quant-mlx", target_os = "macos")
))]
mod staying {
    use rheon::{
        Dense, Engine, Result,
        family::Tensors,
        testing::{MadeUpStaying, loads_routed},
    };

    use super::Source;

    macro_rules! stays_on {
        ($backend:ty, $form:ty) => {
            const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
                loads_routed::<$backend, MadeUpStaying, $form>();
                let ids = Engine::for_model::<MadeUpStaying>()
                    .with_tensors(folder.stored_as::<$form>())
                    .using_backend(backend)
                    .build()?;
                ids.finish(Ok(()))
            };
        };
    }

    #[cfg(feature = "backend-cpu")]
    stays_on!(rheon::cpu::Backend, Dense);
    #[cfg(all(feature = "backend-metal", feature = "quant-mlx", target_os = "macos"))]
    stays_on!(rheon::metal::Backend, Dense);
}

/// DeepSeek-V4.1's model on a backend, the same way.
#[cfg(feature = "deepseek4")]
macro_rules! deepseek4_builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<'_, Source>) -> Result<()> = |backend, folder| {
            loads_routed::<
                $backend,
                rheon::builder::deepseek4::DeepSeek4,
                rheon::quant_fp::BlockFloat,
            >();
            let ids = Engine::for_model::<rheon::builder::deepseek4::DeepSeek4>()
                .with_tensors(folder.stored_as::<rheon::quant_fp::BlockFloat>())
                .using_backend(backend)
                .build()?;
            ids.finish(Ok(()))
        };
    };
}

#[cfg(all(feature = "deepseek4", feature = "backend-cpu"))]
deepseek4_builds_on!(rheon::cpu::Backend, rheon::quant_fp::BlockFloat);
#[cfg(all(feature = "deepseek4", feature = "backend-cuda"))]
deepseek4_builds_on!(rheon::cuda::Backend, rheon::quant_fp::BlockFloat);
#[cfg(all(feature = "deepseek4", feature = "backend-metal", target_os = "macos"))]
deepseek4_builds_on!(rheon::metal::Backend, rheon::quant_fp::BlockFloat);
