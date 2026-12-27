//! Each model loads, and the builder builds it, on each backend there is: checked by the compiler, and run nowhere. A model that
//! asks for an op a backend lacks fails to compile here, naming the op.

#![cfg(all(
    unix,
    any(
        feature = "backend-cpu",
        feature = "backend-cuda",
        all(feature = "backend-vulkan", target_os = "linux"),
        all(feature = "backend-metal", target_os = "macos")
    )
))]

use rheon::{
    Dense, Engine,
    builder::{BuildResult, LinkedExperts, ServedExperts},
    experts_store::Recent,
    family::Tensors,
    safetensors::Checkpoint,
    testing::{MadeUp, MadeUpRouted, device_of, loads_dense, loads_routed, slots, worker},
    transport::inproc,
};

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over the made-up models on a backend: the dense one taking ids and raw text; the one with experts alone,
/// taking ids and conversations, and as each rank of two over a link in one process. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_dense::<$backend, MadeUp, $form>();
            let ids = Engine::for_model::<MadeUp>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<MadeUp>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend))
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(())).map_err(Into::into)
        };

        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_routed::<$backend, MadeUpRouted, $form>();
            let ids = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(12)))
                .build()?;
            ids.finish(Ok(()))?;
            let chat = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(12)))
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .with_experts(|experts| experts.cached_in(slots(12)))
                .with_text()
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .build()?;
            routing.finish(Ok(()))?;
            worker(
                &device_of(backend),
                ServedExperts::of_model::<MadeUpRouted>(folder.clone().stored_as::<$form>())
                    .cached_in(slots(12).evicted_by(Recent::default())),
            )
            .run_over(answers)
            .map(drop)
        };
    };
}

#[cfg(feature = "backend-cpu")]
builds_on!(rheon::cpu::Backend, Dense);
#[cfg(feature = "backend-cuda")]
builds_on!(rheon::cuda::Backend, Dense);
#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
builds_on!(rheon::vulkan::Backend, Dense);
#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
builds_on!(rheon::vulkan::Backend, rheon::quant_mlx::Affine);
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
builds_on!(rheon::metal::Backend, Dense);

/// The made-up model whose layers run from the route on the device, on the backends that route there: the CPU's and Metal's.
/// CUDA's doesn't yet: it lacks `MoeRouted` and `PackedRoutes`.
#[cfg(any(
    feature = "backend-cpu",
    all(feature = "backend-metal", target_os = "macos")
))]
mod staying {
    use rheon::{
        Dense, Engine,
        builder::BuildResult,
        family::Tensors,
        testing::{MadeUpStaying, device_of, loads_routed, slots},
    };

    use super::Source;

    macro_rules! stays_on {
        ($backend:ty, $form:ty) => {
            const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
                loads_routed::<$backend, MadeUpStaying, $form>();
                let ids = Engine::for_model::<MadeUpStaying>()
                    .with_tensors(folder.clone().stored_as::<$form>())
                    .on(&device_of(backend))
                    .with_experts(|experts| experts.cached_in(slots(12)))
                    .build()?;
                ids.finish(Ok(())).map_err(Into::into)
            };
        };
    }

    #[cfg(feature = "backend-cpu")]
    stays_on!(rheon::cpu::Backend, Dense);
    #[cfg(all(feature = "backend-metal", target_os = "macos"))]
    stays_on!(rheon::metal::Backend, Dense);
}
