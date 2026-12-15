//! The engine's suites over the made-up Qwen4 with experts on the CPU backend, every expert loaded; with its layer that guesses
//! on, and off; its experts split over ranks in one process, their route finished on the device, and guessed ahead; and backwards
//! on ranks.

use std::{collections::BTreeMap, sync::Arc};

use rheon_arch_qwen4::{Config, Experts, FeedKind, Qwen4, load_routed, routers};
use rheon_backend_cpu::Backend;
use rheon_core::{
    Backend as _, Dense, ExpertCatalog,
    ir::{Scored, StepShape},
};
use rheon_experts::Resident;
use rheon_layers::moe::{Best, OfScores, OnHost, Packed, Softmax};
use rheon_parallel_expert::{
    backward_suite, drafting_ranks_suite, ranks_suite,
    testing::{Routed, RoutedDrafting, Sharing},
};
use rheon_predict::Gate;
use rheon_sched_single::{
    Engine, Settings, drafting_suite, scheduler_suite,
    testing::{Drafting, Loaded, Subject},
};

mod common;

use common::{Moe, config, every_expert, guessing_config, moe, source, tokens};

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

    fn vocab(&self) -> u32 {
        u32::try_from(config("moe").vocab).unwrap()
    }
}

impl Drafting for WithExperts {
    fn drafting(&self) -> Loaded<Backend, Moe> {
        loaded(&guessing_config())
    }
}

/// The model of `config` whose store, of every expert, the rank that routes shares with the pass; its route finished on the
/// device.
fn shared(config: &Config) -> Sharing<WithExperts> {
    let source = source("moe");
    let (backend, catalog, store) = every_expert(&source, config).unwrap();
    let store = Arc::new(store);
    let routed = |_: &_, _: &_, _: &_| Ok(OnHost);
    let model = load_routed::<_, _, _, _, Packed<Softmax, Best, OfScores>>(
        Arc::clone(&backend),
        config,
        &Dense,
        &source,
        (catalog, Arc::clone(&store)),
        routed,
    )
    .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let loaded = Loaded {
        backend,
        model,
        config,
        state,
    };
    (loaded, store)
}

impl Routed for WithExperts {
    type Experts = Experts<Dense>;
    type Store = Resident<Backend>;
    type Shared =
        Qwen4<Backend, Dense, Arc<Resident<Backend>>, OnHost, Packed<Softmax, Best, OfScores>>;
    type Score = Softmax;
    type Pick = Best;

    fn backend(&self) -> Backend {
        Backend::new()
    }

    fn catalog(&self) -> Arc<ExpertCatalog<Experts<Dense>>> {
        every_expert(&source("moe"), &config("moe")).unwrap().1
    }

    fn store(&self) -> Resident<Backend> {
        every_expert(&source("moe"), &config("moe")).unwrap().2
    }

    fn shared(&self) -> Sharing<Self> {
        shared(&config("moe"))
    }

    fn gates(&self) -> BTreeMap<u16, Gate<Softmax, Best>> {
        let (config, source) = (config("moe"), source("moe"));
        let FeedKind::Experts { experts, .. } = config.feed else {
            panic!("a model without experts");
        };
        let (dtype, routers) = routers(&config, &Dense, &source).unwrap();
        (routers.into_iter())
            .map(|(layer, weight)| {
                (
                    layer,
                    Gate::new(weight, experts, dtype, Vec::new()).unwrap(),
                )
            })
            .collect()
    }

    fn top(&self) -> usize {
        let FeedKind::Experts { top, .. } = config("moe").feed else {
            panic!("a model without experts");
        };
        top
    }
}

impl RoutedDrafting for WithExperts {
    fn shared_drafting(&self) -> Sharing<Self> {
        shared(&guessing_config())
    }
}

/// The model with its layer that guesses on: its trunk's backward.
struct Guessing;

impl Subject for Guessing {
    type Backend = Backend;
    type Model = Moe;

    fn model(&self) -> Loaded<Backend, Moe> {
        loaded(&guessing_config())
    }

    fn prompt(&self) -> Vec<u32> {
        WithExperts.prompt()
    }

    fn vocab(&self) -> u32 {
        WithExperts.vocab()
    }
}

scheduler_suite!(WithExperts);
drafting_suite!(WithExperts);
ranks_suite!(WithExperts);
drafting_ranks_suite!(WithExperts);
backward_suite!(WithExperts);

mod guessing {
    use super::{Guessing, backward_suite};

    backward_suite!(Guessing);
}

/// How many times the host lands a step of `shape` of `loaded`.
fn landings(loaded: Loaded<Backend, Moe>, shape: StepShape) -> usize {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = loaded;
    let queue = backend.new_queue().unwrap();
    let engine = Engine::new(
        backend,
        model,
        config,
        state,
        queue,
        (),
        Settings::default(),
        (),
    );
    engine.unwrap().landings(shape, Scored::Every).unwrap()
}

#[test]
fn each_layers_route_lands_and_guessing_adds_its_layers_and_the_hosts_decision() {
    for shape in [
        StepShape::Decode { sequences: 1 },
        StepShape::Verify { draft: 1 },
    ] {
        assert_eq!(landings(WithExperts.model(), shape), 4, "{shape:?}");
        assert_eq!(landings(WithExperts.drafting(), shape), 4 + 2, "{shape:?}");
    }
}
