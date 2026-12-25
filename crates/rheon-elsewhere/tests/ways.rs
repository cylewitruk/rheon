//! What leads to another device for the parts of a load: made once, and ended before the devices, also what was made for nothing.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Result, TensorFile,
    prepare::{BackendSettings, Hold as _, Prepare as _},
};
use rheon_decoder::spec::{LoadCx, LoadOn};
use rheon_devices::{Devices, Opens, Works};
use rheon_layers::base::load::Loader;
use rheon_settings::Settings;
use rheon_topology::{Driver, Host};

/// Opens the CPU.
#[derive(Clone)]
struct Cores;

impl Driver for Cores {
    const NAME: &'static str = "cores";
}

impl Opens for Cores {
    type Backend = Backend;

    fn open(&self) -> Result<Backend> {
        Ok(Backend::new())
    }
}

/// Counts those that have ended.
struct Way(Arc<AtomicUsize>);

impl Works for Way {
    fn is_idle(&self) -> bool {
        true
    }

    fn end(self) -> Result<()> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn a_way_is_made_once_for_the_parts_loaded_in_one_place() {
    let desk = Host::local("desk");
    let cores = desk.device("cores").driven_by(Cores).host_memory();
    let cores = cores.reference();
    let settings: BackendSettings = Backend::settings(&mut Settings::default(), false).unwrap();
    let mut devices = Devices::new();
    devices.open(&cores, &settings).unwrap();
    let ended = Arc::new(AtomicUsize::new(0));
    let make = || Ok(Way(Arc::clone(&ended)));

    let file = TensorFile::default();
    let on = LoadOn::from(Arc::new(Backend::new())).beside(&devices);
    let loader = Loader {
        backend: &*on.backend,
        format: &Dense,
        source: &file,
    };
    let cx = LoadCx::new(loader, DType::F32, 8).beside(&on);

    // One that asks for the same as it is made gets that, and what it made is ended all the same.
    let first = cx.way(&cores, |_, _| {
        cx.way(&cores, |_, _| make())?;
        make()
    });
    let first = first.unwrap();
    let again = cx.way(&cores, |_, _| -> Result<Way> {
        unreachable!("it is there")
    });
    assert!(Arc::ptr_eq(&first, &again.unwrap()));

    // The parts on that device have one of their own, whichever of them asks.
    let within = [(); 2].map(|()| {
        cx.on(&cores, |there| there.way(&cores, |_, _| make()))
            .unwrap()
    });
    assert!(Arc::ptr_eq(&within[0], &within[1]) && !Arc::ptr_eq(&first, &within[0]));

    drop((first, within, cx));
    drop(on);
    devices.finish().unwrap();
    assert_eq!(ended.load(Ordering::Relaxed), 3);
}
