//! The devices that an engine runs on, each opened once, whatever runs there.
//!
//! A [`Driver`] only names what drives a device, so that one can be described where nothing could drive it. One that [`Opens`] gives a
//! backend too. [`Devices`] has those that are open, and what their backends keep.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::{any::Any, fmt, sync::Arc};

use rheon_core::{
    Error, Result,
    prepare::{Hold, Prepare},
    unwind,
};
use rheon_topology::{DeviceId, DeviceRef, Driver};

/// A driver that opens the device it drives.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't open a device here",
    label = "nothing in this program drives it",
    note = "rheon's own open with the feature of their backend: `Metal` with `backend-metal` on macOS, `Cpu` with `backend-cpu`, `Cuda` with `backend-cuda`",
    note = "a backend of one's own has a driver that implements `rheon::builder::Opens`"
)]
pub trait Opens: Driver + Clone + Send + Sync + 'static {
    /// The backend that it runs on.
    type Backend: Prepare;

    /// Opens the device. Fails if it isn't there.
    fn open(&self) -> Result<Self::Backend>;
}

/// A device that can't be opened beside the others.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DevicesError {
    /// The device is of another host than those that are open.
    #[error("device {device} is of host {host}, and this is host {here}")]
    Host {
        /// The device's name.
        device: String,
        /// Its host.
        host: String,
        /// The host of the devices that are open.
        here: String,
    },
    /// It was opened by a driver with another backend.
    #[error("device {0} is open on another backend")]
    Backend(String),
    /// What its backend kept panicked as it ended.
    #[error("what device {0} kept panicked as it ended")]
    Panicked(String),
}

/// The open devices of one host. What a backend keeps while it runs is here, not with who runs on it: it ends with these, the device
/// opened last first, when they are [finished](Hold::finish), which says how that went, or else dropped. Whoever has a backend of
/// [`open`](Self::open) ends their work on it before.
#[derive(Default)]
pub struct Devices(Vec<Open>);

/// An open device.
struct Open {
    device: DeviceId,
    /// Its backend, an [`Arc`] of the type that its driver says.
    backend: Box<dyn Any + Send + Sync>,
    hold: Box<dyn Kept>,
}

/// A [`Hold`], whatever its type.
trait Kept: Send {
    fn finish(self: Box<Self>) -> Result<()>;
}

impl<H: Hold + Send> Kept for H {
    fn finish(self: Box<Self>) -> Result<()> {
        Hold::finish(*self)
    }
}

impl Devices {
    /// None open.
    pub fn new() -> Self {
        Self::default()
    }

    /// The backend of `device`, opened and prepared as `settings` say, unless it is open already: then the same. Fails for a device of
    /// another host than the others', and for one whose host was described wrong.
    pub fn open<D: Opens>(
        &mut self,
        device: &DeviceRef<D>,
        settings: &<D::Backend as Prepare>::Settings,
    ) -> Result<Arc<D::Backend>> {
        let id = device.id();
        if let Some(open) = self.0.iter().find(|open| open.device == *id) {
            let backend = open.backend.downcast_ref::<Arc<D::Backend>>();
            let other = || Error::request(DevicesError::Backend(id.name()));
            return backend.map(Arc::clone).ok_or_else(other);
        }
        if let Some(first) = self.0.first()
            && !first.device.beside(id)
        {
            return Err(Error::request(DevicesError::Host {
                device: id.name(),
                host: id.host(),
                here: first.device.host(),
            }));
        }

        id.described().map_err(Error::request)?;
        let (backend, hold) = device.driver().open()?.prepare(settings)?;
        self.0.push(Open {
            device: id.clone(),
            backend: Box::new(Arc::clone(&backend)),
            hold: Box::new(hold),
        });
        Ok(backend)
    }
}

impl Devices {
    /// Ends what each backend kept that hasn't been, all of them also if one fails or panics. The first failure is given.
    fn end(&mut self) -> Result<()> {
        let mut outcome = Ok(());
        while let Some(open) = self.0.pop() {
            let Open {
                device,
                backend,
                hold,
            } = open;
            // Only what it keeps has the device any more.
            drop(backend);

            let mut ended = Err(Error::backend(DevicesError::Panicked(device.name())));
            unwind::contain(|| ended = hold.finish());
            outcome = outcome.and(ended);
        }
        outcome
    }

    /// Has `hold` beside `device`, as if its backend kept it: for tests of when it ends.
    #[cfg(any(test, feature = "testing"))]
    pub fn keeping<D>(&mut self, device: &DeviceRef<D>, hold: impl Hold + Send + 'static) {
        self.0.push(Open {
            device: device.id().clone(),
            backend: Box::new(()),
            hold: Box::new(hold),
        });
    }
}

impl Hold for Devices {
    fn finish(mut self) -> Result<()> {
        self.end()
    }
}

/// A start that failed says why itself.
impl Drop for Devices {
    fn drop(&mut self) {
        drop(self.end());
    }
}

impl fmt::Debug for Devices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let devices = self.0.iter().map(|open| &open.device);
        f.debug_list().entries(devices).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        sync::{
            Mutex, PoisonError,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use rheon_backend_cpu::Backend;
    use rheon_core::prepare::BackendSettings;
    use rheon_settings::Settings;
    use rheon_testing::cause;
    use rheon_topology::{Device, Host, InMemory, Local};

    use super::*;

    /// Opens the CPU, unless it is to fail, and counts how often it was asked to.
    #[derive(Clone, Default)]
    struct Counting {
        opened: Arc<AtomicUsize>,
        fails: bool,
    }

    impl Driver for Counting {
        const NAME: &'static str = "counting";
    }

    impl Opens for Counting {
        type Backend = Backend;

        fn open(&self) -> Result<Backend> {
            self.opened.fetch_add(1, Ordering::Relaxed);
            if self.fails {
                return Err(Error::Abandoned);
            }
            Ok(Backend::new())
        }
    }

    fn device(host: &Host<Local>, name: &str, driver: &Counting) -> Device<Counting, InMemory> {
        host.device(name).driven_by(driver.clone()).host_memory()
    }

    fn settings() -> BackendSettings {
        Backend::settings(&mut Settings::default(), false).unwrap()
    }

    #[test]
    fn a_device_is_opened_once_and_two_of_one_kind_are_two() {
        let (desk, driver) = (Host::local("desk"), Counting::default());
        let [one, two] = ["one", "two"].map(|name| device(&desk, name, &driver).reference());
        let mut devices = Devices::new();

        let first = devices.open(&one, &settings()).unwrap();
        let again = devices.open(&one.clone(), &settings()).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(driver.opened.load(Ordering::Relaxed), 1);

        let second = devices.open(&two, &settings()).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(driver.opened.load(Ordering::Relaxed), 2);
        assert_eq!(
            format!("{devices:?}"),
            r#"[Device("desk.one"), Device("desk.two")]"#
        );
        devices.finish().unwrap();
    }

    /// Hosts are told apart, whatever they are called.
    #[test]
    fn a_device_of_another_host_is_refused() {
        let driver = Counting::default();
        let [here, there] = ["desk", "desk"].map(Host::local);
        let mut devices = Devices::new();
        let opened = devices.open(&device(&here, "gpu", &driver).reference(), &settings());
        opened.unwrap();

        let other = devices.open(&device(&there, "gpu", &driver).reference(), &settings());
        let refused = other.unwrap_err();
        assert_matches!(cause(&refused), DevicesError::Host { device, .. } if device == "gpu");
        assert_eq!(driver.opened.load(Ordering::Relaxed), 1);
    }

    /// One that fails isn't open, and leaves the others as they were.
    #[test]
    fn a_device_that_fails_to_open_may_be_opened_again() {
        let (desk, good) = (Host::local("desk"), Counting::default());
        let bad = Counting {
            fails: true,
            ..Counting::default()
        };
        let (good, failing) = (device(&desk, "good", &good), device(&desk, "bad", &bad));
        let mut devices = Devices::new();
        devices.open(&good.reference(), &settings()).unwrap();
        for tries in 1..3 {
            let opened = devices.open(&failing.reference(), &settings());
            assert_matches!(opened, Err(Error::Abandoned));
            assert_eq!(bad.opened.load(Ordering::Relaxed), tries);
        }
        assert_eq!(format!("{devices:?}"), r#"[Device("desk.good")]"#);
    }

    /// Tells when it ends, and how that goes: well, with a failure, or a panic.
    struct Told(Arc<Mutex<Vec<&'static str>>>, &'static str);

    impl Hold for Told {
        fn finish(self) -> Result<()> {
            let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            all.push(self.1);
            drop(all);
            match self.1 {
                "fails" => Err(Error::Abandoned),
                "fails too" => Err(Error::Busy),
                "panics" => panic!("as it was told to"),
                _ => Ok(()),
            }
        }
    }

    /// Devices that keep what `names` say, in order, and what these tell as they end.
    fn keeping(names: &[&'static str]) -> (Devices, Arc<Mutex<Vec<&'static str>>>) {
        let (desk, told) = (Host::local("desk"), Arc::default());
        let mut devices = Devices::new();
        for &name in names {
            let device = device(&desk, name, &Counting::default());
            devices.keeping(&device.reference(), Told(Arc::clone(&told), name));
        }
        (devices, told)
    }

    #[test]
    fn what_devices_keep_ends_once_the_last_opened_first() {
        let (devices, told) = keeping(&["one", "two"]);
        devices.finish().unwrap();
        assert_eq!(*told.lock().unwrap(), ["two", "one"]);

        // Dropped, as by a start that failed, they end as well.
        let (devices, told) = keeping(&["one", "two"]);
        drop(devices);
        assert_eq!(*told.lock().unwrap(), ["two", "one"]);
    }

    /// The first failure is told, and one that panics keeps none from ending.
    #[test]
    fn what_devices_keep_all_ends_if_some_fails() {
        let (devices, told) = keeping(&["one", "fails too", "fails", "two"]);
        assert_matches!(devices.finish(), Err(Error::Abandoned));
        assert_eq!(*told.lock().unwrap(), ["two", "fails", "fails too", "one"]);

        let (devices, told) = keeping(&["one", "panics"]);
        let error = devices.finish().unwrap_err();
        assert_matches!(cause(&error), DevicesError::Panicked(name) if name == "panics");
        assert_eq!(*told.lock().unwrap(), ["panics", "one"]);
    }

    /// What was said wrong of the host is told before anything is opened.
    #[test]
    fn a_host_described_wrong_opens_nothing() {
        let (desk, driver) = (Host::local("desk"), Counting::default());
        let gpu = device(&desk, "gpu", &driver);
        drop(device(&desk, "gpu", &driver));
        let opened = Devices::new().open(&gpu.reference(), &settings());
        assert_matches!(opened, Err(_));
        assert_eq!(driver.opened.load(Ordering::Relaxed), 0);
    }
}
