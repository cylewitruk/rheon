//! The engine's suites on the CPU over the made-up family's models made by hand, dense and with routed experts, which are no
//! model's.

use std::sync::Arc;

use rheon::{
    Dense, ExpertKey, TensorFile,
    cpu::Backend,
    experts_store::{Resident, SourceReader},
    sched_single::{
        scheduler_suite,
        testing::{Loaded, Subject},
    },
    testing::{self, Config, DenseModel, RoutedModel},
};

/// What the models read.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];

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
        Loaded {
            backend,
            model,
            config,
            state,
        }
    }

    fn prompt(&self) -> Vec<u32> {
        PROMPT.to_vec()
    }
}

/// The model with routed experts, every one of them loaded.
struct MadeUpRouted;

impl Subject for MadeUpRouted {
    type Backend = Backend;
    type Model = RoutedModel<Backend, Resident<Backend>>;

    fn model(&self) -> Loaded<Backend, Self::Model> {
        let config = Config::routed();
        let weights: Arc<TensorFile> = Arc::new(testing::weights(&config));
        let backend = Arc::new(Backend::new());
        let catalog = Arc::new(testing::catalog(&config, &Dense, &*weights).unwrap());
        let keys = (0..config.layers).flat_map(|layer| {
            (0..config.experts).map(move |expert| ExpertKey {
                layer: u16::try_from(layer).unwrap(),
                expert: u16::try_from(expert).unwrap(),
            })
        });
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&weights));
        let store = Resident::load(&*backend, &reader, keys).unwrap();
        let parts = (catalog, store);
        let model = testing::load_routed::<testing::Lands, _, _, _>(
            Arc::clone(&backend),
            config,
            &Dense,
            &*weights,
            parts,
        )
        .unwrap();
        let (config, state) = (model.config().clone(), model.state().unwrap());
        Loaded {
            backend,
            model,
            config,
            state,
        }
    }

    fn prompt(&self) -> Vec<u32> {
        PROMPT.to_vec()
    }
}

mod dense {
    use super::{MadeUp, scheduler_suite};

    scheduler_suite!(MadeUp);
}

mod routed {
    use super::{MadeUpRouted, scheduler_suite};

    scheduler_suite!(MadeUpRouted);
}
