//! The devices that an engine runs on, each opened once, whatever runs there.
//!
//! A [`Driver`] only names what drives a device, so that one can be described where nothing could drive it. One that [`Opens`] gives a
//! backend too, ready for the [`Purpose`] it is asked for, and what it keeps meanwhile ([`Hold`]). [`Devices`] has those that are open.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod gpu;
mod hold;
pub use gpu::{GpuChoice, GpuChoiceError, GpuError, GpuInfo, GpuKind, GpuUuid, GpuUuidError};
pub use hold::Hold;

use std::{
    any::Any,
    fmt, mem,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use rheon_cluster::{DeviceId, DeviceRef, Driver};
use rheon_core::{Backend, Error, Result, unwind};

/// What a device is opened for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// A model, or pieces of one, without a store of experts there.
    Model,
    /// Routed experts, from a store.
    Experts,
}

impl Purpose {
    /// Bytes of freed memory that a backend with memory of its own keeps for reuse, unless its driver is told otherwise: 1 GiB beside a
    /// store of experts, whose steps take and free the same sizes again and again, and none for a model alone.
    pub const fn freed_kept(self) -> usize {
        match self {
            Self::Model => 0,
            Self::Experts => 1 << 30,
        }
    }
}

/// A driver that opens the device it drives, tuned as the driver was told to.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't open a device here",
    label = "nothing in this program drives it",
    note = "a backend's crate has its driver, which implements `rheon::builder::Opens`"
)]
pub trait Opens: Driver + Clone + Send + Sync + 'static {
    /// The backend that it runs on.
    type Backend: Backend;
    /// What it keeps while an engine runs there, finished where the engine ends. It has no handle of the backend that [`open`](Self::open)
    /// gives, as it may end only once nobody has one.
    type Hold: Hold + Send + 'static;

    /// Opens the device for `purpose`. Fails if it isn't there: a driver of GPUs with a [`GpuError`] as the cause of an [`Error::Request`].
    fn open(&self, purpose: Purpose) -> Result<(Arc<Self::Backend>, Self::Hold)>;
}

/// What is asked of each device that a model's pieces run on, whatever drives it.
pub trait VisitDevices {
    /// Asks it of `device`, which may have been asked before.
    fn device<D: Opens>(&mut self, device: &DeviceRef<D>) -> Result<()>;
}

/// The devices asked, in order, each as often as it was.
impl VisitDevices for Vec<DeviceId> {
    fn device<D: Opens>(&mut self, device: &DeviceRef<D>) -> Result<()> {
        self.push(device.id().clone());
        Ok(())
    }
}

/// Something that works on open devices for others, such as with a thread, and that [`Devices`] ends before them.
pub trait Works: Send + Sync + 'static {
    /// Whether it has nothing left to do that it was given.
    fn is_idle(&self) -> bool;

    /// Ends it. Asked once it is idle and nobody else has it.
    fn end(self) -> Result<()>;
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
    /// No GPU matches the device's choice.
    #[error(
        "device {device}: no GPU matches {choice}. Found: {}",
        gpu::Listed(found)
    )]
    NotFound {
        /// The device's name.
        device: String,
        /// Its choice.
        choice: GpuChoice,
        /// Every GPU that its driver lists.
        found: Vec<GpuInfo>,
    },
    /// Several GPUs match the device's choice.
    #[error(
        "device {device}: several GPUs match {choice}: {}",
        gpu::Listed(matching)
    )]
    Ambiguous {
        /// The device's name.
        device: String,
        /// Its choice.
        choice: GpuChoice,
        /// The GPUs that match.
        matching: Vec<GpuInfo>,
    },
    /// It was opened by a driver with another backend.
    #[error("device {0} is open on another backend")]
    Backend(String),
    /// Somebody still works there.
    #[error("device {0} is still used as its host's devices end")]
    Used(String),
    /// It isn't open.
    #[error("device {0} isn't open")]
    Closed(String),
    /// Something that works on it was still at it.
    #[error("what works on device {0} for others is still at it as its host's devices end")]
    Working(String),
    /// What its backend kept panicked as it ended.
    #[error("what device {0} kept panicked as it ended")]
    Panicked(String),
}

impl DevicesError {
    /// `error`, which `device` failed to open with. A [`GpuError`] gets the device's name.
    fn opening(device: &DeviceId, error: Error) -> Error {
        let Error::Request(cause) = error else {
            return error;
        };
        let device = device.name();
        match cause.downcast() {
            Ok(GpuError::NotFound { choice, found }) => Error::request(Self::NotFound {
                device,
                choice,
                found,
            }),
            Ok(GpuError::Ambiguous { choice, matching }) => Error::request(Self::Ambiguous {
                device,
                choice,
                matching,
            }),
            Err(cause) => Error::Request(cause),
        }
    }
}

/// The open devices of one host. What a backend keeps while it runs is here, not with who runs on it: it ends with these, the device
/// opened last first, when they are [finished](Hold::finish), which says how that went, or else dropped. Whoever has a backend of
/// [`open`](Self::open) ends their work on it before; one whose work may go on longer has the device [outlast](Self::outlast) it, or
/// gives what does it [here](Self::ends), to be ended before any device.
#[derive(Default)]
pub struct Devices {
    open: Vec<Open>,
    /// What works on them, each with its device.
    works: Mutex<Vec<(DeviceId, Box<dyn Working>)>>,
}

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
}

/// Asks `item` to end with `try_end`, which gives it back while it can't, until it has, or for `patience` at most.
fn end_within<T>(
    mut item: T,
    patience: Option<Duration>,
    try_end: impl Fn(T) -> std::result::Result<Result<()>, T>,
) -> std::result::Result<Result<()>, T> {
    let until = patience.map(|patience| Instant::now() + patience);
    loop {
        item = match try_end(item) {
            Ok(ended) => return Ok(ended),
            Err(busy) => busy,
        };
        if until.is_some_and(|until| Instant::now() >= until) {
            return Err(item);
        }
        thread::sleep(LOOKS);
    }
}

/// A [`Works`] that others may have too, whatever its type.
trait Working: Send {
    /// Ends it, if it is idle and nobody else has it; given back otherwise.
    fn try_end(self: Box<Self>) -> std::result::Result<Result<()>, Box<dyn Working>>;

    /// Where it is, which tells it from others.
    fn place(&self) -> *const ();
}

impl<W: Works> Working for Arc<W> {
    fn try_end(self: Box<Self>) -> std::result::Result<Result<()>, Box<dyn Working>> {
        let mut tried: std::result::Result<_, Box<dyn Working>> = Ok(Err(Error::WorkerLost));
        unwind::contain(|| {
            // Nobody can give it more to do once nobody else has it, so it stays idle.
            tried = match Self::try_unwrap(*self) {
                Ok(works) if works.is_idle() => Ok(works.end()),
                Ok(busy) => Err(Box::new(Self::new(busy))),
                Err(shared) => Err(Box::new(shared)),
            };
        });
        tried
    }

    fn place(&self) -> *const () {
        Self::as_ptr(self).cast()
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

    /// The backend of `device`, opened for `purpose` unless it is open already: then the same, whatever it was opened for. Fails for a device
    /// of another host than the others', and for one whose host was described wrong.
    pub fn open<D: Opens>(
        &mut self,
        device: &DeviceRef<D>,
        purpose: Purpose,
    ) -> Result<Arc<D::Backend>> {
        let id = device.id();
        if self.is_open(id) {
            return self.get(device);
        }
        if let Some(first) = self.open.first()
            && !first.device.beside(id)
        {
            return Err(Error::request(DevicesError::Host {
                device: id.name(),
                host: id.host(),
                here: first.device.host(),
            }));
        }

        id.described().map_err(Error::request)?;
        let opened = device.driver().open(purpose);
        let (backend, hold) = opened.map_err(|error| DevicesError::opening(id, error))?;
        self.open.push(Open::new(id, Arc::clone(&backend), hold));
        Ok(backend)
    }

    /// Whether `device` is open.
    pub fn is_open(&self, device: &DeviceId) -> bool {
        self.open.iter().any(|open| open.device == *device)
    }

    /// The backend of `device`. Fails unless it is open.
    pub fn get<D: Opens>(&self, device: &DeviceRef<D>) -> Result<Arc<D::Backend>> {
        let id = device.id();
        let open = self.open.iter().find(|open| open.device == *id);
        let open = open.ok_or_else(|| Error::request(DevicesError::Closed(id.name())))?;
        let backend = open.backend.downcast_ref::<Arc<D::Backend>>();
        let other = || Error::request(DevicesError::Backend(id.name()));
        backend.map(Arc::clone).ok_or_else(other)
    }

    /// Ends `works`, which works on `device`, before any device ends: once it is idle and nobody else has it. What is given last ends first,
    /// and what is given again is as it was.
    pub fn ends(&self, device: &DeviceId, works: Arc<impl Works>) {
        let mut all = self.works.lock().unwrap_or_else(PoisonError::into_inner);
        if all.iter().all(|(_, own)| own.place() != works.place()) {
            all.push((device.clone(), Box::new(works)));
        }
    }
}

impl Devices {
    /// Has what the backend of `device` keeps end only once nobody else has that backend: for work there that may outlast an engine, such as
    /// that of a thread. Does nothing for a device that isn't open.
    pub fn outlast(&mut self, device: &DeviceId) {
        for open in &mut self.open {
            open.waits |= open.device == *device;
        }
    }

    /// Ends what works on them, then what each backend kept that hasn't been, waiting `patience` for each that is still used, or as long as
    /// it takes without one. All of them, also if one fails or panics; the first failure is given.
    ///
    /// What isn't done in time fails this, and ends when it can. No device ends before what works on them has.
    fn end(&mut self, patience: Option<Duration>) -> Result<()> {
        let mut outcome = Ok(());
        while let Some((device, works)) = self.works().pop() {
            match end_within(works, patience, <dyn Working>::try_end) {
                Ok(ended) => outcome = outcome.and(ended),
                Err(busy) => {
                    let late = Err(Error::request(DevicesError::Working(device.name())));
                    self.works().push((device, busy));
                    let mut rest = mem::take(self);
                    // Nobody hears how that goes.
                    thread::spawn(move || drop(rest.end(None)));
                    return outcome.and(late);
                }
            }
        }

        while let Some(open) = self.open.pop() {
            let name = open.device.name();
            let ended = end_within(open, patience, Open::try_end).unwrap_or_else(|used| {
                thread::spawn(move || drop(end_within(used, None, Open::try_end)));
                Err(Error::request(DevicesError::Used(name)))
            });
            outcome = outcome.and(ended);
        }
        outcome
    }

    /// What works on them.
    fn works(&mut self) -> &mut Vec<(DeviceId, Box<dyn Working>)> {
        self.works.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    /// Has `hold` beside `device`, as if its backend, which this gives, kept it: for tests of when it ends.
    #[cfg(any(test, feature = "testing"))]
    pub fn keeping<D>(
        &mut self,
        device: &DeviceRef<D>,
        hold: impl Hold + Send + 'static,
    ) -> Arc<()> {
        let backend = Arc::new(());
        self.open
            .push(Open::new(device.id(), Arc::clone(&backend), hold));
        backend
    }
}

impl Hold for Devices {
    fn finish(mut self) -> Result<()> {
        self.end(Some(PATIENCE))
    }
}

/// A start that failed says why itself, and waits for nobody.
impl Drop for Devices {
    fn drop(&mut self) {
        drop(self.end(Some(Duration::ZERO)));
    }
}

impl fmt::Debug for Devices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let devices = self.open.iter().map(|open| &open.device);
        f.debug_list().entries(devices).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches, mem,
        sync::{
            Mutex, PoisonError,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    use rheon_backend_cpu::Backend;
    use rheon_cluster::{Device, Host, InMemory, Local};
    use rheon_testing::cause;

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
        type Hold = ();

        fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
            self.opened.fetch_add(1, Ordering::Relaxed);
            if self.fails {
                return Err(Error::Abandoned);
            }
            Ok((Arc::new(Backend::new()), ()))
        }
    }

    fn device(host: &Host<Local>, name: &str, driver: &Counting) -> Device<Counting, InMemory> {
        host.device(driver.clone()).named(name).host_memory()
    }

    #[test]
    fn a_device_is_opened_once_and_two_of_one_kind_are_two() {
        let (desk, driver) = (Host::local("desk"), Counting::default());
        let [one, two] = ["one", "two"].map(|name| device(&desk, name, &driver).reference());
        let mut devices = Devices::new();

        let first = devices.open(&one, Purpose::Model).unwrap();
        let again = devices.open(&one.clone(), Purpose::Model).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(driver.opened.load(Ordering::Relaxed), 1);

        let second = devices.open(&two, Purpose::Model).unwrap();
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
        let opened = devices.open(&device(&here, "gpu", &driver).reference(), Purpose::Model);
        opened.unwrap();

        let other = devices.open(&device(&there, "gpu", &driver).reference(), Purpose::Model);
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
        devices.open(&good.reference(), Purpose::Model).unwrap();
        for tries in 1..3 {
            let opened = devices.open(&failing.reference(), Purpose::Model);
            assert_matches!(opened, Err(Error::Abandoned));
            assert_eq!(bad.opened.load(Ordering::Relaxed), tries);
        }
        assert_eq!(format!("{devices:?}"), r#"[Device("desk.good")]"#);
    }

    /// Finds no GPU, or several.
    #[derive(Clone)]
    struct Choosing(GpuChoice, Vec<GpuInfo>);

    impl Driver for Choosing {
        const NAME: &'static str = "choosing";
    }

    impl Opens for Choosing {
        type Backend = Backend;
        type Hold = ();

        fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
            let gpu = self.0.among(self.1.clone());
            gpu.map_err(Error::request)?;
            Ok((Arc::new(Backend::new()), ()))
        }
    }

    #[test]
    fn a_choice_that_isnt_one_gpu_is_refused_with_the_devices_name() {
        let gpu = |ordinal| GpuInfo {
            ordinal,
            name: "Arc".to_owned(),
            kind: Some(GpuKind::Integrated),
            uuid: None,
            driver: "made up".to_owned(),
        };
        let refused = |choice, found: &[GpuInfo]| {
            let driver = Choosing(choice, found.to_vec());
            let device = Host::local("desk")
                .device(driver)
                .named("arc")
                .host_memory();
            let opened = Devices::new().open(&device.reference(), Purpose::Model);
            let error = opened.unwrap_err();
            assert_matches!(&error, Error::Request(_));
            cause::<DevicesError>(&error).clone()
        };

        let discrete = GpuChoice::Kind(GpuKind::Discrete);
        assert_eq!(
            refused(discrete, &[gpu(0)]),
            DevicesError::NotFound {
                device: "arc".to_owned(),
                choice: discrete,
                found: vec![gpu(0)],
            }
        );

        let integrated = GpuChoice::Kind(GpuKind::Integrated);
        let both = [gpu(0), gpu(1)];
        assert_eq!(
            refused(integrated, &both),
            DevicesError::Ambiguous {
                device: "arc".to_owned(),
                choice: integrated,
                matching: both.to_vec(),
            }
        );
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
        let error = devices.end(Some(Duration::from_millis(5))).unwrap_err();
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

    /// Works until it is told to rest, then ends as its [`Told`] does.
    struct Busy(Arc<AtomicBool>, Told);

    impl Works for Busy {
        fn is_idle(&self) -> bool {
            !self.0.load(Ordering::Relaxed)
        }

        fn end(self) -> Result<()> {
            self.1.finish()
        }
    }

    /// What works on devices ends before all of them, the last given first, once it is idle and nobody else has it.
    #[test]
    fn what_works_on_devices_ends_before_them() {
        let desk = Host::local("desk");
        let device = device(&desk, "one", &Counting::default()).reference();
        let works = |told: &Arc<_>, name| {
            let busy = Arc::new(AtomicBool::new(false));
            let works = Busy(Arc::clone(&busy), Told(Arc::clone(told), name));
            (busy, Arc::new(works))
        };

        let (devices, told) = keeping(&["one"]);
        for name in ["first", "panics", "fails", "last"] {
            let own = works(&told, name).1;
            devices.ends(device.id(), Arc::clone(&own));
            devices.ends(device.id(), own);
        }
        assert_matches!(devices.finish(), Err(Error::Abandoned));
        assert_eq!(
            *told.lock().unwrap(),
            ["last", "fails", "panics", "first", "one"]
        );

        // Finishing waits for work that ends meanwhile, and for who else has it.
        let (devices, told) = keeping(&["one"]);
        let (busy, own) = works(&told, "works");
        busy.store(true, Ordering::Relaxed);
        devices.ends(device.id(), Arc::clone(&own));
        let using = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            busy.store(false, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(20));
            drop(own);
        });
        devices.finish().unwrap();
        using.join().unwrap();
        assert_eq!(*told.lock().unwrap(), ["works", "one"]);

        // What isn't done in time fails it, also as they are dropped, and still ends first.
        for finishes in [true, false] {
            let (mut devices, told) = keeping(&["one"]);
            let (busy, own) = works(&told, "works");
            busy.store(true, Ordering::Relaxed);
            devices.ends(device.id(), own);
            if finishes {
                let error = devices.end(Some(Duration::from_millis(5))).unwrap_err();
                assert_matches!(cause(&error), DevicesError::Working(name) if name == "one");
            }
            drop(devices);
            thread::sleep(Duration::from_millis(5));
            assert_eq!(*told.lock().unwrap(), [""; 0]);

            busy.store(false, Ordering::Relaxed);
            let until = Instant::now() + Duration::from_secs(30);
            while told.lock().unwrap().len() < 2 {
                assert!(Instant::now() < until, "it never ended");
                thread::yield_now();
            }
            assert_eq!(*told.lock().unwrap(), ["works", "one"]);
        }
    }

    /// What was said wrong of the host is told before anything is opened.
    #[test]
    fn a_host_described_wrong_opens_nothing() {
        let (desk, driver) = (Host::local("desk"), Counting::default());
        let gpu = device(&desk, "gpu", &driver);
        drop(device(&desk, "gpu", &driver));
        let opened = Devices::new().open(&gpu.reference(), Purpose::Model);
        assert_matches!(opened, Err(_));
        assert_eq!(driver.opened.load(Ordering::Relaxed), 0);
    }
}
