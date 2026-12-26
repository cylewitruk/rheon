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
let cores = desk.device("cores").driven_by(Mine).host_memory();

let mut devices = Devices::new();
let backend = devices.open(&cores.reference(), Purpose::Model)?;
// Work on it, and end that first.
drop(backend);
devices.finish()?;
# Ok::<_, Box<dyn std::error::Error>>(())
```

## State

Used by the builder for the model's device, and for others of the host that run experts or a token mixer. What works on them for others, such
as a thread that carries rows between two, is given to `Devices` (`Works`), which ends it before any device.
