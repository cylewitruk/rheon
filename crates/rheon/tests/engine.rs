//! The engine's suites on the CPU over the made-up family's models made by hand, dense and with routed experts, which are no
//! model's: the plain engine over each; ranks in one process, over channels and over the RDMA link, its two ends in one
//! process; backwards on ranks; and a guesser of experts four layers deep.

#![cfg(unix)]

use std::{collections::BTreeMap, sync::Arc};

use rheon::{
    Architecture, Dense, ExpertCatalog, ExpertKey, ExpertStore, TensorFile,
    cpu::Backend,
    experts_store::{OnDemand, Resident, SourceReader},
    layers::moe::{Best, Softmax},
    parallel_expert::{
        backward_suite, needed_suite, ranks_suite,
        testing::{Routed, Sharing, Trained},
    },
    predict::{Gate, guesser_suite, testing as guessed},
    sched_single::{
        scheduler_suite,
        testing::{Loaded, Subject},
    },
    testing::{self, Config, DTYPE, DenseModel, Experts, RoutedModel},
};

/// What the models read.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];

/// `model` on a backend of its own, with the state its conversations begin in.
fn loaded<A, B>(backend: Arc<Backend>, model: A, config: B, state: A::State) -> Loaded<Backend, A>
where
    A: Architecture<Backend, Config = B>,
{
    Loaded {
        backend,
        model,
        config,
        state,
    }
}

/// The dense model.
struct MadeUp;

impl Subject for MadeUp {
    type Backend = Backend;
    type Model = DenseModel<Backend>;

    fn model(&self) -> Loaded<Backend, Self::Model> {
        let config = Config::dense();
        let weights = testing::weights(&config);
        let backend = Arc::new(Backend::new());
        let model = testing::load_dense(Arc::clone(&backend), config, &Dense, &weights).unwrap();
        let (config, state) = (model.config().clone(), model.state().unwrap());
        loaded(backend, model, config, state)
    }

    fn prompt(&self) -> Vec<u32> {
        PROMPT.to_vec()
    }

    fn vocab(&self) -> u32 {
        u32::try_from(Config::dense().vocab).unwrap()
    }
}

impl Trained for MadeUp {
    const EXPERTS: bool = false;
    const DRAFTS: bool = false;
}

/// The model with routed experts, every one of them loaded.
struct MadeUpRouted;

impl MadeUpRouted {
    /// Its weights.
    fn weights() -> Arc<TensorFile> {
        Arc::new(testing::weights(&Config::routed()))
    }

    /// The model over a store of every expert, `S` its store as the model holds it.
    fn over<S>(
        store: impl FnOnce(Resident<Backend>) -> S,
    ) -> (Loaded<Backend, RoutedModel<Backend, S>>, S)
    where
        S: ExpertStore<Backend> + Clone + Send + Sync + 'static,
    {
        let config = Config::routed();
        let backend = Arc::new(Backend::new());
        let store = store(Self.store());
        let parts = (Self.catalog(), store.clone());
        let weights = Self::weights();
        let model = testing::load_routed::<testing::Lands, _, _, _>(
            Arc::clone(&backend),
            config,
            &Dense,
            &*weights,
            parts,
        )
        .unwrap();
        let (config, state) = (model.config().clone(), model.state().unwrap());
        (loaded(backend, model, config, state), store)
    }
}

impl Subject for MadeUpRouted {
    type Backend = Backend;
    type Model = RoutedModel<Backend, Arc<Resident<Backend>>>;

    fn model(&self) -> Loaded<Backend, Self::Model> {
        Self::over(Arc::new).0
    }

    fn prompt(&self) -> Vec<u32> {
        PROMPT.to_vec()
    }

    fn vocab(&self) -> u32 {
        u32::try_from(Config::routed().vocab).unwrap()
    }
}

impl Routed for MadeUpRouted {
    type Experts = Experts;
    type Store = Resident<Backend>;
    type Shared = RoutedModel<Backend, Arc<Resident<Backend>>>;
    type Score = Softmax;
    type Pick = Best;

    fn backend(&self) -> Backend {
        Backend::new()
    }

    fn catalog(&self) -> Arc<ExpertCatalog<Experts>> {
        let weights = Self::weights();
        Arc::new(testing::catalog(&Config::routed(), &Dense, &*weights).unwrap())
    }

    fn store(&self) -> Resident<Backend> {
        let config = Config::routed();
        let keys = (0..config.layers).flat_map(|layer| {
            (0..config.experts).map(move |expert| ExpertKey {
                layer: u16::try_from(layer).unwrap(),
                expert: u16::try_from(expert).unwrap(),
            })
        });
        let reader = SourceReader::new(self.catalog(), Self::weights());
        Resident::load(&Backend::new(), &reader, keys).unwrap()
    }

    fn shared(&self) -> Sharing<Self> {
        Self::over(Arc::new)
    }

    fn gates(&self) -> BTreeMap<u16, Gate<Softmax, Best>> {
        let config = Config::routed();
        let routers = testing::routers(&config, &*Self::weights()).unwrap();
        (routers.into_iter())
            .map(|(layer, weight)| {
                let gate = Gate::new(weight, config.experts, DTYPE, Vec::new()).unwrap();
                (layer, gate)
            })
            .collect()
    }

    fn top(&self) -> usize {
        Config::routed().top
    }
}

impl Trained for MadeUpRouted {
    const EXPERTS: bool = true;
    const DRAFTS: bool = false;
}

mod dense {
    use super::{MadeUp, backward_suite, scheduler_suite};

    scheduler_suite!(MadeUp);
    backward_suite!(MadeUp);
}

mod routed {
    use super::{MadeUpRouted, backward_suite, ranks_suite, scheduler_suite};

    scheduler_suite!(MadeUpRouted);
    ranks_suite!(MadeUpRouted);
    backward_suite!(MadeUpRouted);
}

/// The model with routed experts in four layers, guessed ahead.
struct Deeper;

impl Deeper {
    fn config() -> Config {
        Config {
            layers: 4,
            ..Config::routed()
        }
    }
}

impl guessed::Subject for Deeper {
    type Backend = Backend;
    type Store = OnDemand<Backend, SourceReader<Experts, Arc<TensorFile>>>;
    type Score = Softmax;
    type Pick = Best;

    fn gates(&self) -> BTreeMap<u16, Gate<Softmax, Best>> {
        let config = Self::config();
        let routers = testing::routers(&config, &testing::weights(&config)).unwrap();
        (routers.into_iter())
            .map(|(layer, weight)| {
                let gate = Gate::new(weight, config.experts, DTYPE, Vec::new()).unwrap();
                (layer, gate)
            })
            .collect()
    }

    fn store(&self, slots: u32) -> Self::Store {
        let config = Self::config();
        let weights = Arc::new(testing::weights(&config));
        let catalog = Arc::new(testing::catalog(&config, &Dense, &*weights).unwrap());
        let reader = SourceReader::new(catalog, weights);
        OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
    }

    fn row(&self) -> Vec<f32> {
        let hidden = u16::try_from(Self::config().hidden).unwrap();
        (0..hidden).map(|i| (f32::from(i) * 0.37).sin()).collect()
    }

    fn top(&self) -> usize {
        Self::config().top
    }
}

mod deeper {
    use super::{Deeper, guesser_suite, needed_suite};

    guesser_suite!(Deeper);
    needed_suite!(Deeper);
}

/// Ranks over the RDMA link, its two ends in one process.
mod jaccl {
    use std::{
        sync::{Arc, atomic::Ordering},
        thread,
    };

    use jaccl_rs::fake::{Fabric, FakeLink};
    use rheon::{
        cpu::Backend,
        parallel_expert::{
            landing_suite, links_suite,
            testing::{Links, landing::Landed},
        },
    };
    use rheon_transport_jaccl::{self as jaccl, Link, PeerLink, Routed, Slots, Zero};

    use super::MadeUpRouted;

    /// Links that copy, with one channel, or a small one besides.
    struct Copies(Option<[usize; 2]>);

    impl Links<Backend> for Copies {
        type Link = Link<FakeLink>;
        type Served = Link<FakeLink>;

        fn link(&self) -> (Link<FakeLink>, Link<FakeLink>) {
            jaccl::in_process(Slots {
                large: 2,
                small: self.0,
            })
            .unwrap()
        }
    }

    /// A link whose replies land, and whose requests are read where they landed.
    type ZeroLink = Link<FakeLink, Zero<Backend, FakeLink>>;

    /// Links without copies, with a small channel that every decoded and prompt exchange of the made-up model fits.
    struct ZeroCopy;

    impl Links<Backend> for ZeroCopy {
        type Link = ZeroLink;
        type Served = ZeroLink;

        fn link(&self) -> (ZeroLink, ZeroLink) {
            let slots = Slots {
                large: 2,
                small: Some([1, 1]),
            };
            let pins = Arc::new(Backend::new());
            jaccl::in_process_zero_copy(slots, [Arc::clone(&pins), pins]).unwrap()
        }
    }

    impl Landed<Backend> for ZeroCopy {
        fn landed(link: &ZeroLink) -> u64 {
            link.counts().unwrap().landed.load(Ordering::Relaxed)
        }

        fn in_place(served: &ZeroLink) -> u64 {
            served.counts().unwrap().in_place.load(Ordering::Relaxed)
        }
    }

    mod one_channel {
        use super::{Copies, MadeUpRouted, links_suite};

        links_suite!(MadeUpRouted, Copies(None));
    }

    mod small_channel {
        use super::{Copies, MadeUpRouted, links_suite};

        links_suite!(MadeUpRouted, Copies(Some([1, 1])));
    }

    /// Links over routed sets whose every exchange is forwarded: each a line of three ranks, the middle one only forwarding, slots of
    /// one frame so that most messages are cut into segments.
    struct Forwarded;

    impl Links<Backend> for Forwarded {
        type Link = PeerLink<FakeLink>;
        type Served = PeerLink<FakeLink>;

        fn link(&self) -> (PeerLink<FakeLink>, PeerLink<FakeLink>) {
            let fabric = Arc::new(Fabric::default());
            let sets = jaccl::in_process_routed(&fabric, 3, &[(0, 1), (1, 2)], |config| {
                let peers = match config.rank() {
                    0 => vec![2],
                    1 => vec![],
                    _ => vec![0],
                };
                Routed::new(config, 1, peers).frames(1)
            });
            let mut sets = sets.unwrap().into_iter().map(Result::unwrap);
            let (first, relay, last) = (
                sets.next().unwrap(),
                sets.next().unwrap(),
                sets.next().unwrap(),
            );
            // It ends with the others: as the suite keeps its links until it ends, by their abort.
            thread::spawn(move || relay.relay());
            let ends = (first.link(2).unwrap(), last.link(0).unwrap());
            // The links hold the sets from here.
            first.close(None).unwrap();
            last.close(None).unwrap();
            ends
        }
    }

    mod forwarded {
        use super::{Forwarded, MadeUpRouted, links_suite};

        links_suite!(MadeUpRouted, Forwarded);
    }

    mod zero_copy {
        use super::{MadeUpRouted, ZeroCopy, landing_suite};

        landing_suite!(MadeUpRouted, ZeroCopy);
    }
}
