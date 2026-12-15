//! The engine's suites over a tiny GLM-5 on the CPU backend: the plain engine over the model, and over one whose layer 3 guesses.

use std::sync::Arc;

use rheon_arch_glm5::testing::loaded::{self, Model, TOKENS, drafting};
use rheon_backend_cpu::Backend;
use rheon_core::{DType, Profile};
use rheon_sched_single::{
    drafting_suite, right_guess_suite, scheduler_suite,
    testing::{Drafting, Loaded, Subject},
};

/// `model` on a backend of its own, with the state its conversations begin in.
fn loaded(model: Model<Backend>) -> Loaded<Backend, Model<Backend>> {
    let (config, state) = (model.config().clone(), model.state().unwrap());
    Loaded {
        backend: Arc::new(Backend::new()),
        model,
        config,
        state,
    }
}

/// The model of `f32`.
struct Tiny;

impl Subject for Tiny {
    type Backend = Backend;
    type Model = Model<Backend>;

    fn model(&self) -> Loaded<Backend, Model<Backend>> {
        loaded(loaded::model(DType::F32))
    }

    fn prompt(&self) -> Vec<u32> {
        TOKENS.to_vec()
    }
}

/// The model whose layer 3 guesses, in the native profile; without its guessing, the same.
struct Guessing;

impl Subject for Guessing {
    type Backend = Backend;
    type Model = Model<Backend>;

    fn model(&self) -> Loaded<Backend, Model<Backend>> {
        loaded(loaded::model_of(
            drafting(DType::F32).with_profile(Profile::Native),
        ))
    }

    fn prompt(&self) -> Vec<u32> {
        TOKENS.to_vec()
    }
}

impl Drafting for Guessing {
    fn drafting(&self) -> Loaded<Backend, Model<Backend>> {
        loaded(loaded::guessing_model())
    }
}

mod tiny {
    use super::{Tiny, scheduler_suite};

    scheduler_suite!(Tiny);
}

mod guessing {
    use super::{Guessing, drafting_suite, right_guess_suite};

    drafting_suite!(Guessing);
    right_guess_suite!(Guessing);
}
