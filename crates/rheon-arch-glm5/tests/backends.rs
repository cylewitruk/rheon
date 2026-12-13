//! GLM-5's adapter loads, and the builder builds it, on each backend whose ops meet its bounds: checked by the compiler, and run
//! nowhere. On a backend that lacks an op it asks for, this fails to compile, naming the op.

#![cfg(unix)]

use rheon::{
    Engine, Result, family::Folder, safetensors::Checkpoint, testing::loads_routed,
    transport::inproc,
};
use rheon_arch_glm5::family::Glm5;

/// A folder's tensors.
type Tensors = Checkpoint<Vec<u8>>;

/// The builder's steps over GLM-5 on a backend: alone, taking ids, raw text and conversations, and as each rank of two over a link
/// in one process. Compiled for the backend, and never run.
macro_rules! builds_on {
    ($backend:ty) => {
        const _: fn($backend, Folder<'_, Tensors>) -> Result<()> = |backend, folder| {
            loads_routed::<$backend, Glm5>();
            let ids = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Glm5, _>(Folder { ..folder })
                .build()?;
            ids.finish(Ok(()))?;
            let raw = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Glm5, _>(Folder { ..folder })
                .with_tokenizer()
                .build()?;
            raw.finish(Ok(()))?;
            let chat = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Glm5, _>(Folder { ..folder })
                .with_text()
                .build()?;
            chat.finish(Ok(()))?;
            let (asks, answers) = inproc::link();
            let routing = Engine::builder()
                .with_backend(backend.clone())
                .with_model::<Glm5, _>(Folder { ..folder })
                .with_text()
                .routing(move |_: &_, _: &_| Ok(asks))
                .build()?;
            routing.finish(Ok(()))?;
            Engine::builder()
                .with_backend(backend)
                .with_model::<Glm5, _>(folder)
                .serving(move |_: &_, _: &_| Ok(answers))
                .serve_experts()
                .map(drop)
        };
    };
}

builds_on!(rheon::cpu::Backend);
builds_on!(rheon::cuda::Backend);
#[cfg(target_os = "macos")]
builds_on!(rheon::metal::Backend);
