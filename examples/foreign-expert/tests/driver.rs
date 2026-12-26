//! A driver of this crate's own: a model runs on the device that it opens, as on one of rheon's, and it is opened when the engine is built.

#![cfg(unix)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use rheon::{
    Dense, Engine, Result,
    builder::{Opens, Purpose},
    cluster::{Driver, Host},
    cpu::Backend,
    family::Tensors,
    safetensors::Checkpoint,
    testing::{MadeUp, cores, picks},
};

/// Opens the CPU, and counts how often.
#[derive(Clone, Default)]
struct Mine(Arc<AtomicUsize>);

impl Driver for Mine {
    const NAME: &'static str = "mine";
}

impl Opens for Mine {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok((Arc::new(Backend::new()), ()))
    }
}

/// What the made-up dense model picks on `$device`.
macro_rules! picked {
    ($device:expr) => {{
        let folder = MadeUp::folder();
        let tensors = Checkpoint::read(&folder.0).unwrap();
        let builder = Engine::for_model::<MadeUp>()
            .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<Dense>())
            .on($device);
        let mut ready = builder.build().unwrap();
        let got = picks(ready.engine(), &[3, 1, 4, 1, 5], 8);
        ready.finish(Ok(got)).unwrap()
    }};
}

#[test]
fn a_model_runs_on_a_device_that_ones_own_driver_opens() {
    let driver = Mine::default();
    let desk = Host::local("desk");
    let device = desk.device("mine").driven_by(driver.clone()).host_memory();
    assert_eq!(driver.0.load(Ordering::Relaxed), 0);

    assert_eq!(picked!(&device), picked!(&cores()));
    assert_eq!(driver.0.load(Ordering::Relaxed), 1);
}
