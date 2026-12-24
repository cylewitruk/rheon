//! The devices that an engine runs on, each opened once, whatever runs there.
//!
//! A [`Driver`] only names what drives a device, so that one can be described where nothing could drive it. One that [`Opens`] gives a
//! backend too. [`Devices`] has those that are open, and what their backends keep.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::{
    any::Any,
    fmt,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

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
    /// Somebody still works there.
    #[error("device {0} is still used as its host's devices end")]
    Used(String),
    /// What its backend kept panicked as it ended.
    #[error("what device {0} kept panicked as it ended")]
    Panicked(String),
}

/// The open devices of one host. What a backend keeps while it runs is here, not with who runs on it: it ends with these, the device
/// opened last first, when they are [finished](Hold::finish), which says how that went, or else dropped. Whoever has a backend of
/// [`open`](Self::open) ends their work on it before; one whose work may go on longer has the device [outlast](Self::outlast) it.
#[derive(Default)]
pub struct Devices(Vec<Open>);

/// How long finishing waits for a device that is still used, such as by a read that nobody waits for any more.
const PATIENCE: Duration = Duration::from_secs(5);

/// How often it looks.
const LOOKS: Duration = Duration::from_millis(1);

/// A backend's [`Arc`], whatever its type.
type Erased = Box<dyn Any + Send + Sync>;

/// An open device.
struct Open {
    device: DeviceId,
    /// Its backend, an [`Arc`] of the type that its driver says.
    backend: Erased,
    /// Drops that if nobody else has it, and gives it back otherwise.
    let_go: fn(Erased) -> std::result::Result<(), Erased>,
    /// Whether what it keeps waits for that.
    waits: bool,
    hold: Box<dyn Kept>,
}

/// Drops `backend`, an [`Arc`] of a `B`, if nobody else has one, nor can get one any more; given back otherwise.
fn let_go<B: Send + Sync + 'static>(backend: Erased) -> std::result::Result<(), Erased> {
    match Arc::try_unwrap(*backend.downcast::<Arc<B>>()?) {
        Ok(backend) => {
            drop(backend);
            Ok(())
        }
        Err(shared) => Err(Box::new(shared)),
    }
}

impl Open {
    fn new<B: Send + Sync + 'static>(
        device: &DeviceId,
        backend: Arc<B>,
        hold: impl Hold + Send + 'static,
    ) -> Self {
        Self {
            device: device.clone(),
            backend: Box::new(backend),
            let_go: let_go::<B>,
            waits: false,
            hold: Box::new(hold),
        }
    }

    /// Ends what its backend kept, if it needn't wait or nobody else has the backend; given back otherwise.
    fn try_end(mut self) -> std::result::Result<Result<()>, Self> {
        if self.waits {
            match (self.let_go)(self.backend) {
                Ok(()) => {}
                Err(backend) => {
                    self.backend = backend;
                    return Err(self);
                }
            }
        } else {
            drop(self.backend);
        }

        let mut ended = Err(Error::backend(DevicesError::Panicked(self.device.name())));
        unwind::contain(|| ended = self.hold.finish());
        Ok(ended)
    }

    /// The same, waiting `patience` at most. If it still can't end then, this fails, and it is ended when it can.
    fn end_within(mut self, patience: Duration) -> Result<()> {
        let until = Instant::now() + patience;
        loop {
            self = match self.try_end() {
                Ok(ended) => return ended,
                Err(used) => used,
            };
            if Instant::now() >= until {
                break;
            }
            thread::sleep(LOOKS);
        }

        let used = Err(Error::request(DevicesError::Used(self.device.name())));
        thread::spawn(move || {
            let mut open = self;
            // Nobody hears how that goes.
            while let Err(used) = open.try_end() {
                open = used;
                thread::sleep(LOOKS);
            }
        });
        used
    }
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
        self.0.push(Open::new(id, Arc::clone(&backend), hold));
        Ok(backend)
    }
}

impl Devices {
    /// Has what the backend of `device` keeps end only once nobody else has that backend: for work there that may outlast an engine, such as
    /// that of a thread. Does nothing for a device that isn't open.
    pub fn outlast(&mut self, device: &DeviceId) {
        for open in &mut self.0 {
            open.waits |= open.device == *device;
        }
    }

    /// Ends what each backend kept that hasn't been, waiting `patience` for each that is still used. All of them, also if one fails or
    /// panics; the first failure is given.
    fn end(&mut self, patience: Duration) -> Result<()> {
        let mut outcome = Ok(());
        while let Some(open) = self.0.pop() {
            outcome = outcome.and(open.end_within(patience));
        }
        outcome
    }

    /// Has `hold` beside `device`, as if its backend, which this gives, kept it: for tests of when it ends.
    #[cfg(any(test, feature = "testing"))]
    pub fn keeping<D>(
        &mut self,
        device: &DeviceRef<D>,
        hold: impl Hold + Send + 'static,
    ) -> Arc<()> {
        let backend = Arc::new(());
        self.0
            .push(Open::new(device.id(), Arc::clone(&backend), hold));
        backend
    }
}

impl Hold for Devices {
    fn finish(mut self) -> Result<()> {
        self.end(PATIENCE)
    }
}

/// A start that failed says why itself, and waits for nobody.
impl Drop for Devices {
    fn drop(&mut self) {
        drop(self.end(Duration::ZERO));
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
        assert_matches, mem,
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
            drop(devices.keeping(&device.reference(), Told(Arc::clone(&told), name)));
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

    /// What a device keeps outlasts whoever has its backend, also past the devices.
    #[test]
    fn what_a_used_device_keeps_ends_after_its_last_use() {
        let (desk, told) = (Host::local("desk"), Arc::<Mutex<Vec<_>>>::default());
        let device = device(&desk, "one", &Counting::default()).reference();
        let open = || {
            let mut devices = Devices::new();
            let used = devices.keeping(&device, Told(Arc::clone(&told), "one"));
            devices.outlast(device.id());
            (devices, used)
        };
        let ended = || mem::take(&mut *told.lock().unwrap());
        let until_ended = || {
            while told.lock().unwrap().is_empty() {
                thread::yield_now();
            }
            ended()
        };

        // Finishing waits for a use that ends meanwhile.
        let (devices, used) = open();
        let (seen, busy) = (Arc::clone(&told), used);
        let using = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            let still = seen.lock().unwrap().is_empty();
            drop(busy);
            still
        });
        devices.finish().unwrap();
        assert!(using.join().unwrap());
        assert_eq!(ended(), ["one"]);

        // One that doesn't end in time fails it, or outlasts devices that are dropped, and it ends all the same.
        let (mut devices, used) = open();
        let error = devices.end(Duration::from_millis(5)).unwrap_err();
        assert_matches!(cause(&error), DevicesError::Used(name) if name == "one");
        assert_eq!(ended(), [""; 0]);
        drop(used);
        assert_eq!(until_ended(), ["one"]);

        let (devices, used) = open();
        drop(devices);
        assert_eq!(ended(), [""; 0]);
        drop(used);
        assert_eq!(until_ended(), ["one"]);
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
