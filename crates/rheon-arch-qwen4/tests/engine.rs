//! The engine's suites over the made-up Qwen4 with experts on the CPU backend, every expert loaded; with its layer that guesses
//! on, and off; its experts split over ranks in one process, their route finished on the device, and guessed ahead; and backwards
//! on ranks.

use std::{collections::BTreeMap, sync::Arc};

use rheon_arch_qwen4::{Config, Experts, FeedKind, Qwen4Choices, catalog};
use rheon_arch_qwen35::Route as Parted;
use rheon_backend_cpu::Backend;
use rheon_core::{
    Backend as _, DType, Dense, ExpertCatalog,
    ir::{Scored, StepShape},
};
use rheon_experts::{OnDemand, Resident, SourceReader};
use rheon_layers::moe::{Best, OfScores, OnHost, Packed, Softmax};
use rheon_parallel_expert::{
    backward_suite, drafting_ranks_suite, needed_suite, ranks_suite,
    testing::{Routed, RoutedDrafting, Sharing, Trained},
};
use rheon_predict::{Gate, guesser_suite, testing as guessed};
use rheon_sched_single::{
    Engine, Settings, drafting_suite, scheduler_suite,
    testing::{Drafting, Loaded, Subject},
};

mod common;

use common::{
    Moe, Source, config, every_expert, guessing_config, moe, resolved, routed, source, tokens,
};
use rheon_decoder::spec::{Built, HostRouter, InMemory};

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
    let model = routed::<Packed<Softmax, Best, OfScores>, OnHost, _, _, _, _>(
        Arc::clone(&backend),
        config,
        (&Dense, &*source),
        (catalog, Arc::clone(&store)),
        &InMemory,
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

/// The type of the trunk's rows, and the router of each of its layers, by layer, as the spec reads them.
fn routers() -> (DType, BTreeMap<u16, HostRouter>) {
    let source = source("moe");
    let resolved = resolved::<Qwen4Choices<Parted, OnHost>, _>(&config("moe"), &Dense, &*source);
    let resolved = resolved.unwrap();
    let dtype = resolved.activations().unwrap().dtype;
    (dtype, resolved.routers(&Dense, &*source).unwrap())
}

impl Routed for WithExperts {
    type Experts = Experts<Dense>;
    type Store = Resident<Backend>;
    type Shared = Built<
        Qwen4Choices<Packed<Softmax, Best, OfScores>, OnHost>,
        Backend,
        Dense,
        Arc<Resident<Backend>>,
    >;
    type Score = Softmax;
    type Pick = Best;

    fn backend(&self) -> Backend {
        Backend::new()
    }

    fn catalog(&self) -> Arc<ExpertCatalog<Experts<Dense>>> {
        Arc::new(catalog(&config("moe"), &Dense, &source("moe")).unwrap())
    }

    fn store(&self) -> Resident<Backend> {
        every_expert(&source("moe"), &config("moe")).unwrap().2
    }

    fn shared(&self) -> Sharing<Self> {
        shared(&config("moe"))
    }

    fn gates(&self) -> BTreeMap<u16, Gate<Softmax, Best>> {
        let FeedKind::Experts { experts, .. } = config("moe").feed else {
            panic!("a model without experts");
        };
        let (dtype, routers) = routers();
        (routers.into_iter())
            .map(|(layer, router)| {
                (
                    layer,
                    Gate::new(router.matrix, experts, dtype, Vec::new()).unwrap(),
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

    /// Whether a row's `top`-th best logit, reckoned in `f64`, is clear of the next by more than rounding to `bf16` can move it.
    fn clearance(&self) -> Option<impl Fn(u16, &[f32]) -> bool> {
        let (_, routers) = routers();
        let top = Routed::top(self);
        Some(move |layer, row: &[f32]| {
            let mut logits: Vec<f64> = (routers[&layer].matrix.chunks_exact(row.len()))
                .map(|w| {
                    w.iter()
                        .zip(row)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum()
                })
                .collect();
            logits.sort_by(|a, b| b.total_cmp(a));
            let (last, next) = (logits[top - 1], logits[top]);
            last - next > 4.0 * last.abs().max(next.abs()) / 128.0
        })
    }
}

impl Trained for WithExperts {
    const EXPERTS: bool = true;
    const DRAFTS: bool = false;
}

impl RoutedDrafting for WithExperts {
    fn shared_drafting(&self) -> Sharing<Self> {
        shared(&guessing_config())
    }
}

impl guessed::Subject for WithExperts {
    type Backend = Backend;
    type Store = OnDemand<Backend, SourceReader<Experts<Dense>, Source>>;
    type Score = Softmax;
    type Pick = Best;

    fn gates(&self) -> BTreeMap<u16, Gate<Softmax, Best>> {
        Routed::gates(self)
    }

    fn store(&self, slots: u32) -> Self::Store {
        let reader = SourceReader::new(Routed::catalog(self), source("moe"));
        OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
    }

    fn row(&self) -> Vec<f32> {
        let hidden = u16::try_from(config("moe").hidden).unwrap();
        (0..hidden).map(|i| (f32::from(i) * 0.37).sin()).collect()
    }

    fn top(&self) -> usize {
        Routed::top(self)
    }
}

/// The model with its layer that guesses on: its trunk's backward.
struct Guessing;

impl Trained for Guessing {
    const EXPERTS: bool = true;
    const DRAFTS: bool = true;
}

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
guesser_suite!(WithExperts);
needed_suite!(WithExperts);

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
