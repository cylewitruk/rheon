//! Llama's adapter loads, and the builder builds it, on each backend whose ops meet its bounds: checked by the compiler, and run
//! nowhere. On a backend that lacks an op it asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{Engine, Result, family::Folder, safetensors::Checkpoint, testing::loads_dense};
use rheon_arch_llama::family::Llama;

/// A folder's tensors.
type Tensors = Checkpoint<Vec<u8>>;

/// The builder's steps over Llama on a backend, taking ids and raw text. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_dense::<$backend, Llama>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Llama, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::builder()
                .with_backend(backend)
                .with_model::<Llama, _>(folder)
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))
        };
    };
}

builds_on!(rheon::cpu::Backend);
builds_on!(rheon::cuda::Backend);
#[cfg(target_os = "macos")]
builds_on!(rheon::metal::Backend);
