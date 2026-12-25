# rheon-devices

The devices that an engine runs on, each opened once, whatever runs there.

A device is described with [`rheon-topology`](../rheon-topology/README.md), whose drivers open nothing. Here a driver that `Opens` gives
the device's backend, and `Devices` has those that are open: asked twice for one, it gives the same. What a backend keeps while it runs,
such as a hold that keeps a GPU awake, stays there and is ended last.

## How it is used

The builder opens the device it is given (`rheon::Engine`, `on`). `rheon::cluster` has the drivers of rheon's own backends. A backend of
one's own has one too:

```rust
use rheon_backend_cpu::Backend;
use rheon_core::{Result, prepare::{Hold, Prepare}};
use rheon_devices::{Devices, Opens};
use rheon_settings::Settings;
use rheon_topology::{Driver, Host};

#[derive(Clone)]
struct Mine;

impl Driver for Mine {
    const NAME: &'static str = "mine";
}

impl Opens for Mine {
    type Backend = Backend;

    fn open(&self) -> Result<Backend> {
        Ok(Backend::new())
    }
}

let desk = Host::local("desk");
let cores = desk.device("cores").driven_by(Mine).host_memory();

let mut devices = Devices::new();
let settings = Backend::settings(&mut Settings::default(), false)?;
let backend = devices.open(&cores.reference(), &settings)?;
// Work on it, and end that first.
drop(backend);
devices.finish()?;
# Ok::<_, Box<dyn std::error::Error>>(())
```

## State

Used by the builder for the model's device, and for others of the host that run experts or a token mixer. What works on them for others, such
as a thread that carries rows between two, is given to `Devices` (`Works`), which ends it before any device.
