//! The engine's suites over a tiny GLM-5 built of its spec, on the CPU backend: the plain engine over the model, and over one whose layer 3 guesses;
//! its experts split over ranks in one process, guessed ahead beside the model's own guesses; and backwards on ranks.

use std::{collections::BTreeMap, sync::Arc};

use rheon_arch_glm5::{
    Config, HOME, spec,
    testing::{
        self as made, HIDDEN, VOCAB,
        loaded::{
            self, Model, Routed as Experts, SLOTS, Store, TOKENS, catalog, catalog_of, config,
            drafting,
        },
    },
};
use rheon_backend_cpu::Backend;
use rheon_core::{DType, Dense, ExpertCatalog, Profile};
use rheon_decoder::spec::RouteChoice;
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::moe::{Best, OnHost, Sigmoid};
use rheon_parallel_expert::{
    backward_suite, drafting_ranks_suite, needed_suite, ranks_suite,
    testing::{Routed, RoutedDrafting, Sharing, Trained},
};
use rheon_predict::{Gate, testing as guessed};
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

    fn vocab(&self) -> u32 {
        u32::try_from(VOCAB).unwrap()
    }
}

/// The model whose layer 3 guesses, in the native profile; without its guessing, the same.
struct Guessing;

impl Subject for Guessing {
    type Backend = Backend;
    type Model = Model<Backend>;

    fn model(&self) -> Loaded<Backend, Model<Backend>> {
        loaded(loaded::model_of(
            &drafting(DType::F32).with_profile(Profile::Native),
        ))
    }

    fn prompt(&self) -> Vec<u32> {
        TOKENS.to_vec()
    }

    fn vocab(&self) -> u32 {
        u32::try_from(VOCAB).unwrap()
    }
}

impl Drafting for Guessing {
    fn drafting(&self) -> Loaded<Backend, Model<Backend>> {
        loaded(loaded::guessing_model())
    }
}

/// The model built of its spec whose experts are in a store that the rank that routes shares with the pass.
type SharedModel = spec::Glm5<Backend, Dense, Arc<Store<Backend>>>;

/// The model of `config` whose store, of room for [`SLOTS`] experts, the rank that routes shares with the pass; with its layer 3
/// guessing if `drafts`.
fn shared(config: &Config, drafts: bool) -> Sharing<Tiny> {
    let backend = Arc::new(Backend::new());
    let reader = SourceReader::new(catalog_of(config), made::weights());
    let store = Arc::new(OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap());
    let weights = made::weights();
    let mut config = config.clone();
    config.guessing = drafts;
    let experts = (catalog_of(&config), Arc::clone(&store));
    let source = (&Dense, &weights);
    let model: SharedModel =
        made::built::<spec::Route, OnHost, _, _, _>(Arc::clone(&backend), &config, source, experts)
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

/// The guesser's gates of the routers of the trunk of a model of `config`, as its spec reads them: ranking as its route does.
fn gates(config: &Config) -> BTreeMap<u16, Gate<Sigmoid, Best>> {
    let resolved = spec::spec(config, HOME).unwrap().resolve().unwrap();
    let described = resolved.routes().unwrap();
    let routers = resolved.routers(&Dense, &made::weights()).unwrap();
    (routers.into_iter())
        .map(|(layer, router)| {
            let pick = <spec::Route as RouteChoice>::pick(&described.route, router.pick).unwrap();
            let gate = Gate::new(router.matrix, described.experts, DType::F32, pick).unwrap();
            (layer, gate)
        })
        .collect()
}

/// The routed experts of the model of `f32` and their routers, for any of its subjects.
macro_rules! routed {
    ($subject:ty, $config:expr) => {
        impl Routed for $subject {
            type Experts = Experts;
            type Store = Store<Backend>;
            type Shared = SharedModel;
            type Score = Sigmoid;
            type Pick = Best;

            fn backend(&self) -> Backend {
                Backend::new()
            }

            fn catalog(&self) -> Arc<ExpertCatalog<Experts>> {
                catalog()
            }

            fn store(&self) -> Store<Backend> {
                loaded::experts()
            }

            fn shared(&self) -> Sharing<Self> {
                shared(&$config, false)
            }

            fn gates(&self) -> BTreeMap<u16, Gate<Sigmoid, Best>> {
                gates(&config(DType::F32))
            }

            fn top(&self) -> usize {
                config(DType::F32).router.top
            }
        }
    };
}

routed!(Tiny, config(DType::F32));

impl Trained for Tiny {
    const EXPERTS: bool = true;
    const DRAFTS: bool = false;
}
routed!(Guessing, drafting(DType::F32).with_profile(Profile::Native));

impl RoutedDrafting for Guessing {
    fn shared_drafting(&self) -> Sharing<Self> {
        shared(&drafting(DType::F32).with_profile(Profile::Native), true)
    }
}

/// Its routers have fewer layers than the guesser's own suite needs: what is needed of its store is tested.
impl guessed::Subject for Tiny {
    type Backend = Backend;
    type Store = Store<Backend>;
    type Score = Sigmoid;
    type Pick = Best;

    fn gates(&self) -> BTreeMap<u16, Gate<Sigmoid, Best>> {
        Routed::gates(self)
    }

    fn store(&self, slots: u32) -> Store<Backend> {
        let reader = SourceReader::new(catalog(), made::weights());
        OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
    }

    fn row(&self) -> Vec<f32> {
        let hidden = u16::try_from(HIDDEN).unwrap();
        (0..hidden).map(|i| (f32::from(i) * 0.37).sin()).collect()
    }

    fn top(&self) -> usize {
        Routed::top(self)
    }
}

mod tiny {
    use super::{Tiny, backward_suite, needed_suite, ranks_suite, scheduler_suite};

    scheduler_suite!(Tiny);
    ranks_suite!(Tiny);
    backward_suite!(Tiny);
    needed_suite!(Tiny);
}

mod guessing {
    use super::{Guessing, drafting_ranks_suite, drafting_suite, right_guess_suite};

    drafting_suite!(Guessing);
    right_guess_suite!(Guessing);
    drafting_ranks_suite!(Guessing);
}
