//! Llama loads, and the builder builds it, on each backend whose ops meet its bounds: checked by the compiler, and run
//! nowhere. On a backend that lacks an op it asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Dense, Engine,
    builder::BuildResult,
    family::Tensors,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    testing::{device_of, loads_dense},
};
use rheon_arch_llama::family::Llama;

/// A folder's tensors.
type Source = Checkpoint<Vec<u8>>;

/// The builder's steps over Llama on a backend, taking ids and raw text. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty, $form:ty) => {
        const _: fn($backend, Tensors<Source>) -> BuildResult<()> = |backend, folder| {
            loads_dense::<$backend, Llama, $form>();
            let ids = Engine::for_model::<Llama>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend.clone()))
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::for_model::<Llama>()
                .with_tensors(folder.clone().stored_as::<$form>())
                .on(&device_of(backend))
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(())).map_err(Into::into)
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
