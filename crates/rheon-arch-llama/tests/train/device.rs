//! The same three-layer update and checkpoint replay through each backend.
use rheon_layers::base::Stacked;
use rheon_testing::device::{read, upload};

use super::*;

/// Build the model on the trainer's device. Each invocation uses the concrete backend's decoder bounds.
macro_rules! check_update {
    ($device:ty, $backend:expr) => {{
        let backend = Arc::new($backend);
        check_update!($device, backend, LowRank, false);
        check_update!($device, backend, Stacked<LowRank>, true);
    }};
    ($device:ty, $backend:ident, $term:ty, $retains:expr) => {{
        let backend = &$backend;
        let make = || {
            let (config, weights) = source();
            let resolved = llama::spec(&config).unwrap().resolve().unwrap();
            let model = spec::build(resolved, Arc::clone(backend), &Dense, &weights).unwrap();
            let config = model.config().clone();
            let terms = fixture_records::<$device>(
                |v| upload(backend.as_ref(), DType::F32, v),
                |_, a, b| (a, b),
            );
            let model = model.with_term_records::<$term>(terms).unwrap();
            let keys = products().iter().map(|p| key(p)).collect();
            Trainer::new(
                (Arc::clone(backend), backend.new_queue().unwrap()),
                (model, config),
                keys,
                (CrossEntropy, adam()),
            )
            .chunks(NonZeroUsize::new(3).unwrap())
        };

        let term = stringify!($term);
        let mut trained = make();
        let examples = update();
        let gradients = trained.gradients(&examples).unwrap().unwrap();
        let reference = trainer(fixture_model(), &products(), adam());
        let cpu = reference.gradients(&examples).unwrap().unwrap();
        near(
            &[gradients.loss],
            &[cpu.loss],
            1e-5,
            &format!("{term} loss"),
        );
        for name in products() {
            let got: Vec<_> = gradients.sums[&key(&name)]
                .iter()
                .flat_map(|v| read(backend.as_ref(), DType::F32, v))
                .collect();
            near(
                &got,
                &joined(&cpu.sums, &name),
                1e-5,
                &format!("{term} {name}"),
            );
        }

        trained.update(&examples).unwrap();
        for name in products() {
            let params = trained.model().params(&key(&name)).unwrap();
            let got: Vec<_> = params
                .into_iter()
                .flat_map(|v| read(backend.as_ref(), DType::F32, v))
                .collect();
            near(
                &got,
                &factors(&name, ["a1", "b1"]),
                1e-5,
                &format!("{term} {name}"),
            );
        }

        let (_dir, _path, mut run) = new_run();
        trained.save(&mut run, "first").unwrap();
        let mut resumed = make().keeping(false);
        assert_eq!(resumed.go_on(&run).unwrap(), "first");
        assert_eq!(
            trained.update(&examples).unwrap(),
            resumed.update(&examples).unwrap()
        );
        if $retains {
            assert!(trained.captured()[0] > 0);
        }
        assert_eq!(resumed.captured(), [0, 0]);
        assert_eq!(
            trained.files(&run, 2, "second").unwrap(),
            resumed.files(&run, 2, "second").unwrap()
        );
    }};
}

#[test]
fn reference_update_and_resume() {
    check_update!(Backend, Backend::new());
}

#[cfg(target_os = "macos")]
#[test]
fn metal_update_and_resume() {
    check_update!(
        rheon_backend_metal::Backend,
        rheon_backend_metal::Backend::new().unwrap()
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn cuda_update_and_resume() {
    check_update!(
        rheon_backend_cuda::Backend,
        rheon_backend_cuda::Backend::new().unwrap()
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn vulkan_update_and_resume() {
    check_update!(
        rheon_backend_vulkan::Backend,
        rheon_backend_vulkan::Backend::new().unwrap()
    );
}
