//! The engine's suites over the made-up Qwen4 with experts on the CPU backend, every expert loaded; with its layer that guesses
//! on, and off.

use std::sync::Arc;

use rheon_arch_qwen4::Config;
use rheon_backend_cpu::Backend;
use rheon_sched_single::{
    drafting_suite, scheduler_suite,
    testing::{Drafting, Loaded, Subject},
};

mod common;

use common::{Moe, config, guessing_config, moe, source, tokens};

/// The model with experts.
struct WithExperts;

/// The model of `config`, with the state its conversations begin in.
fn loaded(config: &Config) -> Loaded<Backend, Moe> {
    let model = moe(&source("moe"), config);
    let (config, state) = (model.config().clone(), model.state().unwrap());
    Loaded {
        backend: Arc::new(Backend::new()),
        model,
        config,
        state,
    }
}

impl Subject for WithExperts {
    type Backend = Backend;
    type Model = Moe;

    fn model(&self) -> Loaded<Backend, Moe> {
        loaded(&config("moe"))
    }

    fn prompt(&self) -> Vec<u32> {
        tokens(&source("moe"))
    }
}

impl Drafting for WithExperts {
    fn drafting(&self) -> Loaded<Backend, Moe> {
        loaded(&guessing_config())
    }
}

scheduler_suite!(WithExperts);
drafting_suite!(WithExperts);
