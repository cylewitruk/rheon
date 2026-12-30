# rheon-devices

The devices that an engine runs on, each opened once, whatever runs there.

A device is described with [`rheon-cluster`](../rheon-cluster/README.md), whose drivers open nothing. Here a driver that `Opens` gives
the device's backend, tuned as the driver was told to and ready for the `Purpose` it is opened for, and `Devices` has those that are open:
asked twice for one, it gives the same. What a driver keeps while an engine runs, such as a hold that keeps a GPU awake (`Hold`), stays
there and is ended last.

## How it is used

The builder opens the device it is given (`rheon::Engine`, `on`). Each backend's crate has its driver, with the methods that tune it,
and so does one of one's own:

```rust
use rheon_backend_cpu::Backend;
use rheon_cluster::{Driver, Host};
use rheon_core::Result;
use rheon_devices::{Devices, Hold, Opens, Purpose};
use std::sync::Arc;

#[derive(Clone)]
struct Mine;

impl Driver for Mine {
    const NAME: &'static str = "mine";
}

impl Opens for Mine {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
        Ok((Arc::new(Backend::new()), ()))
    }
}

let desk = Host::local("desk");
let cores = desk.device(Mine).host_memory();

let mut devices = Devices::new();
let backend = devices.open(&cores.reference(), Purpose::Model)?;
// Work on it, and end that first.
drop(backend);
devices.finish()?;
# Ok::<_, Box<dyn std::error::Error>>(())
```

### Choosing a GPU

A driver of GPUs keeps a `GpuChoice`: a number in the driver's list, a kind, or a UUID, if the driver returns UUIDs. As it opens the
device, it lists the GPUs that are there and has the choice find one:

```rust
use rheon_devices::{GpuChoice, GpuError, GpuInfo, GpuKind};
use std::assert_matches;

let found = vec![GpuInfo {
    ordinal: 0,
    name: "Arc".to_owned(),
    kind: Some(GpuKind::Integrated),
    uuid: None,
    driver: "made up".to_owned(),
}];

let gpu = GpuChoice::Kind(GpuKind::Integrated).among(found.clone())?;
assert_eq!(gpu.ordinal, 0);

let missing = GpuChoice::Kind(GpuKind::Discrete).among(found);
assert_matches!(missing, Err(GpuError::NotFound { .. }));
# Ok::<_, GpuError>(())
```

If the driver fails with that error as the cause of an `Error::Request`, `Devices` adds the device's name (`DevicesError`).

## State

Used by the builder for the model's device, and for others of the host that run experts or a token mixer. What works on them for others, such
as a thread that carries rows between two, is given to `Devices` (`Works`), which ends it before any device.
