//! A host and what is in it, as values: what a program holds to say what it means.

#![allow(
    clippy::return_self_not_must_use,
    reason = "a host has what is said of what is made from it"
)]

use std::{
    collections::BTreeMap,
    fmt,
    marker::PhantomData,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use serde_json::{Map, Value};

use crate::{
    DescriptionError, Error, NameError, Result,
    description::{self, Memory, Offer, To},
    driver::Driver,
    names::once,
    network::{NetworkInterface, NetworkKind},
    units::Gib,
};

/// The host that the program runs on. It is described in full.
#[derive(Clone, Copy, Debug)]
pub enum Local {}

/// Another host. It is only named; what it is it says itself.
#[derive(Clone, Copy, Debug)]
pub enum Remote {}

/// A computer. Its devices, ports, controllers and disks are made from it, and belong to it: there is no other way to have one.
///
/// ```
/// use rheon_cluster::{Host, testing::{MadeUp, Wire}};
///
/// let desk = Host::local("desk").memory_gib(40);
/// desk.device("gpu").driven_by(MadeUp(0)).host_memory();
/// desk.port("left").offers(Wire);
///
/// let described = desk.description()?;
/// assert!(described.devices.contains_key("gpu") && described.ports.contains_key("left"));
/// # Ok::<_, rheon_cluster::Error>(())
/// ```
///
/// Only the host itself says what its device is:
///
/// ```compile_fail,E0599
/// use rheon_cluster::{Host, testing::MadeUp};
///
/// let tower = Host::remote("tower");
/// tower.device("gpu").driven_by(MadeUp(0));
/// ```
///
/// ```compile_fail,E0599
/// # use rheon_cluster::Host;
/// Host::remote("tower").device("gpu").host_memory();
/// ```
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::Wire};
/// Host::remote("tower").port("left").offers(Wire);
/// ```
///
/// ```compile_fail,E0599
/// # use rheon_cluster::Host;
/// Host::remote("tower").memory_gib(24);
/// ```
pub struct Host<W> {
    said: Said,
    at: PhantomData<fn() -> W>,
}

/// The same host, not another: what is said of either is said of both.
impl<W> Clone for Host<W> {
    fn clone(&self) -> Self {
        Self {
            said: self.said.clone(),
            at: PhantomData,
        }
    }
}

/// What has been said of a host so far, which it shares with all that is made from it. Each is a host of its own.
#[derive(Clone)]
struct Said(Arc<Mutex<Of>>);

/// What has been said of a host. Things keep the order they are made in, and the places that has, also where two have one name.
struct Of {
    name: String,
    /// The kinds of network that it connects; none if that isn't said.
    networks: Vec<String>,
    memory: Option<Gib>,
    devices: Vec<(String, OfDevice)>,
    controllers: Vec<String>,
    ports: Vec<(String, description::Port)>,
    disks: Vec<(String, Option<PathBuf>)>,
    /// The lanes that its ports share with others.
    lanes: Vec<SharedLane>,
    /// What was said wrong, the first first: it is told when the host is used.
    wrong: Option<DescriptionError>,
}

/// What has been said of a device.
#[derive(Default)]
struct OfDevice {
    /// Its name, and the options that tell which device it is.
    driver: Option<(String, Map<String, Value>)>,
    memory: Option<Memory>,
}

impl Said {
    fn new(name: String) -> Self {
        let host = description::Host {
            name,
            ..description::Host::default()
        };
        Self(Arc::new(Mutex::new(host.into())))
    }

    /// Nothing from outside this module runs while it is held, nor is another host's taken: either could wait for it.
    fn lock(&self) -> MutexGuard<'_, Of> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether both are of one host, whatever hosts are called.
    fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn name(&self) -> String {
        self.lock().name.clone()
    }

    /// Writes something of it, called as `name` finds. `f` may be anyone's, so nothing is held meanwhile.
    fn write(
        &self,
        f: &mut fmt::Formatter<'_>,
        what: &str,
        name: impl FnOnce(&Of) -> &String,
    ) -> fmt::Result {
        let of = self.lock();
        let name = format!("{}.{}", of.name, name(&of));
        drop(of);
        f.debug_tuple(what).field(&name).finish()
    }

    /// The name of its port at `port`.
    fn port(&self, port: usize) -> String {
        self.lock().ports[port].0.clone()
    }

    /// The host as it describes itself. Fails if something of it was said wrong, twice, or not at all.
    fn description(&self) -> Result<description::Host> {
        let of = self.lock();
        of.description().map_err(|error| Error::OfHost {
            host: of.name.clone(),
            source: Box::new(error.into()),
        })
    }
}

impl Of {
    fn description(&self) -> Result<description::Host, DescriptionError> {
        if let Some(wrong) = &self.wrong {
            return Err(wrong.clone());
        }

        let mut devices = BTreeMap::new();
        for (name, device) in once("devices", each(&self.devices))? {
            devices.insert(name.to_owned(), device.description(name)?);
        }
        let mut disks = BTreeMap::new();
        for (name, at) in once("disks", each(&self.disks))? {
            let unsaid = || DescriptionError::Unmounted(name.to_owned());
            disks.insert(name.to_owned(), at.clone().ok_or_else(unsaid)?);
        }
        let ports = once("ports", each(&self.ports))?.into_iter();
        let ports = ports.map(|(name, port)| (name.to_owned(), port.clone()));

        Ok(description::Host {
            name: self.name.clone(),
            networks: self.networks.clone(),
            memory_gib: self.memory,
            devices,
            controllers: self.controllers.clone(),
            ports: ports.collect(),
            disks,
        })
    }

    /// Keeps `wrong` to be told when the host is used, unless something was wrong before.
    fn is_wrong(&mut self, wrong: DescriptionError) {
        self.wrong.get_or_insert(wrong);
    }
}

/// All that a description says.
impl From<description::Host> for Of {
    fn from(host: description::Host) -> Self {
        let devices = host.devices.into_iter().map(|(name, device)| {
            let said = OfDevice {
                driver: Some((device.backend, device.options)),
                memory: Some(device.memory),
            };
            (name, said)
        });
        let disks = host.disks.into_iter().map(|(name, at)| (name, Some(at)));
        Self {
            name: host.name,
            networks: host.networks,
            memory: host.memory_gib,
            devices: devices.collect(),
            controllers: host.controllers,
            ports: host.ports.into_iter().collect(),
            disks: disks.collect(),
            lanes: Vec::new(),
            wrong: None,
        }
    }
}

impl OfDevice {
    /// The device, called `name`.
    fn description(&self, name: &str) -> Result<description::Device, DescriptionError> {
        let (backend, options) =
            (self.driver.clone()).ok_or_else(|| DescriptionError::Driver(name.to_owned()))?;
        let unsaid = || DescriptionError::Memory(name.to_owned());
        let memory = self.memory.ok_or_else(unsaid)?;
        Ok(description::Device {
            backend,
            memory,
            options,
        })
    }
}

/// Each of `named` with its name.
fn each<T>(named: &[(String, T)]) -> impl Iterator<Item = (&String, &T)> {
    named.iter().map(|(name, one)| (name, one))
}

impl Host<Local> {
    /// The host that this program runs on, which others know by `name`.
    pub fn local(name: impl Into<String>) -> Self {
        Self::new(name.into())
    }

    /// The host that this program runs on, as `description` has it, such as one read from a file. Its devices are had by
    /// [`driven`](Self::driven).
    ///
    /// ```
    /// use rheon_cluster::{Host, testing::MadeUp};
    ///
    /// # let desk = Host::local("desk");
    /// # desk.device("gpu").driven_by(MadeUp(1)).host_memory();
    /// # let read = desk.description()?;
    /// let desk = Host::described(read.clone());
    /// let gpu = desk.driven("gpu", MadeUp(1))?;
    ///
    /// assert!(desk.has(&gpu.id()));
    /// assert_eq!(desk.description()?, read);
    /// // The file means another.
    /// assert!(desk.driven("gpu", MadeUp(0)).is_err());
    /// # Ok::<_, rheon_cluster::Error>(())
    /// ```
    pub fn described(description: description::Host) -> Self {
        Self {
            said: Said(Arc::new(Mutex::new(description.into()))),
            at: PhantomData,
        }
    }

    /// Its device `name`, which is [described](Self::described) already and which `driver` drives. Fails if there is none, or if its description
    /// means another driver's, or another of the driver's: what the description leaves out is as `driver` says it.
    pub fn driven<D: Driver>(&self, name: &str, driver: D) -> Result<Device<D, InMemory>> {
        let options = options_of(&driver)?;
        let mut of = self.said.lock();
        let place = of.devices.iter().position(|(other, _)| other == name);
        let place = place.ok_or_else(|| NameError::Unknown {
            of: "device",
            name: name.to_owned(),
        })?;

        let device = &mut of.devices[place].1;
        let said = device.description(name)?;
        if said.backend != D::NAME {
            return Err(DescriptionError::OtherDriver {
                device: name.to_owned(),
                backend: said.backend,
                driver: D::NAME,
            }
            .into());
        }
        let other = (said.options.into_iter()).find(|(name, said)| options.get(name) != Some(said));
        if let Some((option, said)) = other {
            return Err(DescriptionError::OtherDevice {
                device: name.to_owned(),
                driver: D::NAME,
                said: format!("{option} = {said}"),
            }
            .into());
        }

        device.driver = Some((said.backend, options));
        Ok(Device {
            said: self.said.clone(),
            place,
            driver,
            is: PhantomData,
        })
    }

    /// The memory that may be used of it, for all its devices that work in it.
    #[must_use]
    pub fn memory_gib(self, size: u32) -> Self {
        self.said.lock().memory = Some(size.into());
        self
    }

    /// One of its devices: a GPU, or its cores.
    pub fn device(&self, name: impl Into<String>) -> Device {
        let name = name.into();
        let mut of = self.said.lock();
        of.devices.push((name, OfDevice::default()));
        Device {
            said: self.said.clone(),
            place: of.devices.len() - 1,
            driver: NoDriver,
            is: PhantomData,
        }
    }

    /// What several of its ports share, such as the chip that they are on.
    pub fn controller(&self, name: impl Into<String>) -> Controller {
        let name = name.into();
        let mut of = self.said.lock();
        if of.controllers.contains(&name) {
            let shared = NameError::Shared {
                of: "controllers",
                name: name.clone(),
            };
            of.is_wrong(shared.into());
        }
        of.controllers.push(name.clone());
        Controller {
            said: self.said.clone(),
            name,
        }
    }

    /// One of its disks, which says where it is [mounted](Disk::at).
    pub fn disk(&self, name: impl Into<String>) -> Disk {
        let name = name.into();
        let mut of = self.said.lock();
        of.disks.push((name, None));
        Disk {
            said: self.said.clone(),
            place: of.disks.len() - 1,
        }
    }

    /// Whether `device` is one of its own, rather than of another host, whatever that is called.
    pub fn has(&self, device: &DeviceId) -> bool {
        self.said.is(&device.said)
    }

    /// What it says of itself, as it is now. Which [kinds of network](description::Host::connecting) its program can connect it says only if it
    /// was [described](Self::described) with some.
    /// Fails if something was said wrong, twice, or not at all.
    pub fn description(&self) -> Result<description::Host> {
        self.said.description()
    }
}

impl Host<Remote> {
    /// Another host, by the name that it calls itself.
    pub fn remote(name: impl Into<String>) -> Self {
        Self::new(name.into())
    }

    /// One of its devices, by the name that the host calls it. What it is the host says itself, once it is asked.
    pub fn device(&self, name: impl Into<String>) -> RemoteDevice {
        RemoteDevice {
            said: self.said.clone(),
            name: name.into(),
        }
    }
}

/// A device of another host, of which this one knows the name alone.
///
/// ```
/// use rheon_cluster::Host;
///
/// let (shelf, tower) = (Host::remote("shelf"), Host::remote("tower"));
/// assert_eq!(shelf.device("gpu"), shelf.device("gpu"));
/// assert_ne!(shelf.device("gpu"), tower.device("gpu"));
/// ```
#[derive(Clone)]
pub struct RemoteDevice {
    said: Said,
    name: String,
}

impl RemoteDevice {
    /// What its host calls it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What its host is called.
    pub fn host(&self) -> String {
        self.said.name()
    }
}

/// Whether both are one device of one host.
impl PartialEq for RemoteDevice {
    fn eq(&self, other: &Self) -> bool {
        self.said.is(&other.said) && self.name == other.name
    }
}

impl Eq for RemoteDevice {}

/// By its host and itself: `shelf.gpu`.
impl fmt::Display for RemoteDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.host(), self.name())
    }
}

impl fmt::Debug for RemoteDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = format!("{}.{}", self.host(), self.name);
        f.debug_tuple("RemoteDevice").field(&name).finish()
    }
}

impl<W> Host<W> {
    /// What it is called.
    pub fn name(&self) -> String {
        self.said.name()
    }

    fn new(name: String) -> Self {
        Self {
            said: Said::new(name),
            at: PhantomData,
        }
    }

    /// One of its ports, which a cable can be plugged into.
    pub fn port(&self, name: impl Into<String>) -> Port<W> {
        let name = name.into();
        let mut of = self.said.lock();
        of.ports.push((name, description::Port::default()));
        Port {
            said: self.said.clone(),
            place: of.ports.len() - 1,
            is: PhantomData,
        }
    }
}

impl<W> fmt::Debug for Host<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Host").field(&self.said.name()).finish()
    }
}

/// Of a [`Device`]: nothing says yet what drives it.
#[derive(Clone, Copy, Debug)]
pub struct NoDriver;

/// Of a [`Device`]: nothing says yet whose memory it works in.
#[derive(Clone, Copy, Debug)]
pub enum NoMemory {}

/// Of a [`Device`]: it is said whose memory it works in.
#[derive(Clone, Copy, Debug)]
pub enum InMemory {}

/// A device of a host: what computes there. It has in its type what drives it (`D`) and whether it is said whose memory it works in
/// (`M`), each of which is said once:
///
/// ```compile_fail,E0599
/// use rheon_cluster::{Host, testing::MadeUp};
///
/// let desk = Host::local("desk");
/// desk.device("gpu").driven_by(MadeUp(0)).driven_by(MadeUp(1));
/// ```
///
/// ```compile_fail,E0599
/// # use rheon_cluster::Host;
/// Host::local("desk").device("gpu").host_memory().own_memory();
/// ```
///
/// One driver's device isn't taken for another's, though their types differ by a lifetime alone:
///
/// ```compile_fail,E0308
/// # use rheon_cluster::{Device, InMemory};
/// fn widened(gpu: Device<fn(&()), InMemory>) -> Device<fn(&'static ()), InMemory> {
///     gpu
/// }
/// ```
pub struct Device<D = NoDriver, M = NoMemory> {
    said: Said,
    place: usize,
    driver: D,
    is: PhantomData<Is<D, M>>,
}

/// What a device is, by its type. It takes and gives its driver, so that no type that a compiler could widen `D` to stands for it.
type Is<D, M> = fn(D) -> (D, M);

/// What tells the device that `driver` drives. Fails if a device has another use for the name of an option.
fn options_of<D: Driver>(driver: &D) -> Result<Map<String, Value>, DescriptionError> {
    let options = driver.options();
    let taken = ["backend", "memory", "own_memory_gib"];
    match taken.into_iter().find(|name| options.contains_key(*name)) {
        Some(option) => Err(DescriptionError::DriverOption {
            driver: D::NAME,
            option,
        }),
        None => Ok(options),
    }
}

impl<M> Device<NoDriver, M> {
    /// What drives it, and which of the devices that it drives this is.
    pub fn driven_by<D: Driver>(self, driver: D) -> Device<D, M> {
        let options = options_of(&driver);
        let mut of = self.said.lock();
        let options = options.unwrap_or_else(|wrong| {
            of.is_wrong(wrong);
            Map::new()
        });
        of.devices[self.place].1.driver = Some((D::NAME.to_owned(), options));
        drop(of);
        Device {
            said: self.said,
            place: self.place,
            driver,
            is: PhantomData,
        }
    }
}

impl<D> Device<D, NoMemory> {
    fn works_in(self, memory: Memory) -> Device<D, InMemory> {
        self.said.lock().devices[self.place].1.memory = Some(memory);
        Device {
            said: self.said,
            place: self.place,
            driver: self.driver,
            is: PhantomData,
        }
    }

    /// It works in its host's memory, with whatever else does. That is the device's to say, not its driver's: one may drive both sorts.
    pub fn host_memory(self) -> Device<D, InMemory> {
        self.works_in(Memory::Host)
    }

    /// It has memory of its own.
    pub fn own_memory(self) -> Device<D, InMemory> {
        self.works_in(Memory::Own(None))
    }

    /// It has memory of its own, of which this much may be used.
    pub fn own_memory_gib(self, size: u32) -> Device<D, InMemory> {
        self.works_in(Memory::Own(Some(size.into())))
    }
}

impl<D, M> Device<D, M> {
    /// Which device it is, whatever drives it.
    pub fn id(&self) -> DeviceId {
        DeviceId {
            said: self.said.clone(),
            place: self.place,
        }
    }

    /// The host that has it.
    pub fn host(&self) -> Host<Local> {
        Host {
            said: self.said.clone(),
            at: PhantomData,
        }
    }
}

impl<M, D: Driver> Device<D, M> {
    /// What drives it.
    pub const fn driver(&self) -> &D {
        &self.driver
    }
}

impl<D: Driver + Clone> Device<D, InMemory> {
    /// What stands for it wherever it is named without being borrowed.
    pub fn reference(&self) -> DeviceRef<D> {
        DeviceRef {
            id: self.id(),
            driver: self.driver.clone(),
            is: PhantomData,
        }
    }
}

/// Stands for a [`Device`] that says what drives it and whose memory it works in, wherever that is named without being borrowed.
/// [`Device::reference`] gives one.
///
/// ```
/// use rheon_cluster::{Host, testing::MadeUp};
///
/// let (desk, tower) = (Host::local("desk"), Host::local("desk"));
/// let gpu = desk.device("gpu").driven_by(MadeUp(0)).host_memory();
/// let other = tower.device("gpu").driven_by(MadeUp(0)).host_memory();
///
/// // The same device, not one of the same name.
/// assert_eq!(gpu.reference(), gpu.reference());
/// assert_ne!(gpu.reference(), other.reference());
/// ```
///
/// A device that hasn't said both has none:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::MadeUp};
/// Host::local("desk").device("gpu").driven_by(MadeUp(0)).reference();
/// ```
///
/// ```compile_fail,E0599
/// # use rheon_cluster::Host;
/// Host::local("desk").device("gpu").host_memory().reference();
/// ```
#[derive(Clone)]
pub struct DeviceRef<D> {
    id: DeviceId,
    driver: D,
    is: PhantomData<Is<D, InMemory>>,
}

impl<D> DeviceRef<D> {
    /// Which device it is, whatever drives it.
    pub const fn id(&self) -> &DeviceId {
        &self.id
    }

    /// What drives it.
    pub const fn driver(&self) -> &D {
        &self.driver
    }
}

/// Whether both stand for one device.
impl<D> PartialEq for DeviceRef<D> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<D> Eq for DeviceRef<D> {}

impl<D> fmt::Debug for DeviceRef<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.id, f)
    }
}

/// Tells a device from every other, whatever they and their hosts are called.
#[derive(Clone)]
pub struct DeviceId {
    said: Said,
    place: usize,
}

impl DeviceId {
    /// What its host calls it.
    pub fn name(&self) -> String {
        self.said.lock().devices[self.place].0.clone()
    }

    /// What its host is called.
    pub fn host(&self) -> String {
        self.said.name()
    }

    /// Whether `other` is of the same host.
    pub fn beside(&self, other: &Self) -> bool {
        self.said.is(&other.said)
    }

    /// Its host as it describes itself. Fails if something of it was said wrong, twice, or not at all.
    pub fn described(&self) -> Result<description::Host> {
        self.said.description()
    }
}

impl PartialEq for DeviceId {
    fn eq(&self, other: &Self) -> bool {
        self.beside(other) && self.place == other.place
    }
}

impl Eq for DeviceId {}

/// By its host and itself: `desk.gpu`.
impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.host(), self.name())
    }
}

impl fmt::Debug for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.said.write(f, "Device", |of| &of.devices[self.place].0)
    }
}

impl<D, M> fmt::Debug for Device<D, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.said.write(f, "Device", |of| &of.devices[self.place].0)
    }
}

/// Of a [`Port`]: nothing says yet what it leads to.
#[derive(Clone, Copy, Debug)]
pub enum Free {}

/// Of a [`Port`]: it is said what it leads to.
#[derive(Clone, Copy, Debug)]
pub enum Led {}

/// A port of a host. A [`Remote`] host's is only named: it is where a cable's other end is. A [`Local`] one has in its type whether it is
/// said what it leads to (`T`), which is said once:
///
/// ```compile_fail,E0599
/// use rheon_cluster::Host;
///
/// let desk = Host::local("desk");
/// desk.port("left").leads_to(&Host::remote("tower")).leads_to(&Host::remote("shelf"));
/// ```
///
/// What another host's leads to is that host's to say:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::Host;
/// Host::remote("tower").port("left").leads_to(&Host::remote("shelf"));
/// ```
///
/// A device is no port:
///
/// ```compile_fail,E0277
/// # use rheon_cluster::Host;
/// # let desk = Host::local("desk");
/// desk.port("left").leads_to(desk.device("gpu"));
/// ```
pub struct Port<W, T = Free> {
    said: Said,
    place: usize,
    is: PhantomData<fn() -> (W, T)>,
}

impl Port<Local> {
    /// Its cable leads to `other`: another host, a port of one where several cables join the two, or a switch.
    pub fn leads_to(self, other: impl Beyond) -> Port<Local, Led> {
        let to = other.to();
        self.said.lock().ports[self.place].1.to = Some(to);
        Port {
            said: self.said,
            place: self.place,
            is: PhantomData,
        }
    }
}

impl<T> Port<Local, T> {
    fn say(self, say: impl FnOnce(&mut Of, usize)) -> Self {
        say(&mut self.said.lock(), self.place);
        self
    }

    /// It is on `controller`, whose rate it shares with the other ports there.
    pub fn on(self, controller: &Controller) -> Self {
        if !self.said.is(&controller.said) {
            let wrong = DescriptionError::Controller {
                port: self.said.port(self.place),
                controller: format!("{controller:?}"),
            };
            self.said.lock().is_wrong(wrong);
        }
        let name = controller.name.clone();
        self.say(|of, place| of.ports[place].1.controller = Some(name))
    }

    /// What goes through it uses `lane` too, with what goes through other ports that say so, of any host.
    pub fn through(self, lane: &SharedLane) -> Self {
        self.say(|of, place| {
            // A lane is known by its name between hosts, so two of one name would be taken for one.
            let same = |other: &&SharedLane| other.name == lane.name;
            let other = of.lanes.iter().find(same);
            if other.is_some_and(|other| !Arc::ptr_eq(&other.name, &lane.name)) {
                let shared = NameError::Shared {
                    of: "shared lanes",
                    name: lane.name.to_string(),
                };
                of.is_wrong(shared.into());
            }
            of.ports[place].1.through.push(lane.name.to_string());
            of.lanes.push(lane.clone());
        })
    }

    /// A transport finds `interface` there. A port may offer several. Which networks they are for is found.
    pub fn offers<I: NetworkInterface>(self, interface: I) -> Self {
        self.offers_for(&Network::new(), interface)
    }

    /// A transport finds `interface` there, and it is for `network`, as at the other end.
    pub fn offers_for<I: NetworkInterface>(self, network: &Network, interface: I) -> Self {
        let open = interface.open();
        if ["", "controller", "through", "to"].contains(&I::NAME) {
            self.said
                .lock()
                .is_wrong(DescriptionError::Interface(I::NAME));
        }
        let taken = ["network", "kind"];
        if let Some(option) = taken.into_iter().find(|name| open.contains_key(*name)) {
            let wrong = DescriptionError::InterfaceOption {
                interface: I::NAME,
                option,
            };
            self.said.lock().is_wrong(wrong);
        }

        let offer = Offer {
            network: network.name.as_deref().map(str::to_owned),
            kind: network.kind.map(str::to_owned),
            open,
        };
        self.say(|of, place| {
            let (name, port) = &mut of.ports[place];
            if port.offers.insert(I::NAME.to_owned(), offer).is_some() {
                let wrong = DescriptionError::Offered {
                    port: name.clone(),
                    interface: I::NAME,
                };
                of.is_wrong(wrong);
            }
        })
    }
}

/// What a port of this host can lead to: [another host](Host::remote), a [port](Host::port) of one, or a [`Switch`].
#[diagnostic::on_unimplemented(
    message = "a port doesn't lead to a `{Self}`",
    note = "it leads to another host, `&tower`; to a port of one, `tower.port(\"left\")`; or to a switch, `&lan`"
)]
pub trait Beyond {
    /// It, by its name.
    fn to(self) -> To;
}

impl Beyond for &Host<Remote> {
    fn to(self) -> To {
        To::Host(self.said.name())
    }
}

impl Beyond for Port<Remote> {
    fn to(self) -> To {
        To::Port {
            host: self.said.name(),
            port: self.said.port(self.place),
        }
    }
}

impl Beyond for &Switch {
    fn to(self) -> To {
        To::Switch {
            switch: self.name.to_string(),
        }
    }
}

/// A switch, which joins all ports that lead to it.
#[derive(Clone, Debug)]
pub struct Switch {
    name: Arc<str>,
}

impl Switch {
    /// One that is called `name`, by which hosts that describe themselves mean the same.
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self { name: name.into() }
    }
}

/// A network that a port says it is [for](Port::offers_for), where that isn't left to be found. The port at the other end says the same.
#[derive(Clone, Debug, Default)]
pub struct Network {
    name: Option<Arc<str>>,
    kind: Option<&'static str>,
}

impl Network {
    /// One of which nothing is said yet: the same as none.
    pub fn new() -> Self {
        Self::default()
    }

    /// It is called `name`, and is of all links whose ports say so.
    pub fn named(self, name: impl Into<Arc<str>>) -> Self {
        Self {
            name: Some(name.into()),
            ..self
        }
    }

    /// It is of the kind `K`, though it isn't the first that both hosts can connect.
    pub fn of<K: NetworkKind>(self) -> Self {
        Self {
            kind: Some(K::NAME),
            ..self
        }
    }
}

impl<W, T> fmt::Debug for Port<W, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.said.write(f, "Port", |of| &of.ports[self.place].0)
    }
}

/// What several ports of a host share ([`Host::controller`]).
pub struct Controller {
    said: Said,
    name: String,
}

impl fmt::Debug for Controller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.said.name(), self.name)
    }
}

/// A disk of a host.
pub struct Disk {
    said: Said,
    place: usize,
}

impl Disk {
    /// Where it is mounted. What is read from a folder is read from the disk mounted at the longest place that the folder is under
    /// ([`description::Host::disk_of`]).
    pub fn at(self, place: impl Into<PathBuf>) -> Self {
        let at = Some(place.into());
        self.said.lock().disks[self.place].1 = at;
        self
    }
}

impl fmt::Debug for Disk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.said.write(f, "Disk", |of| &of.disks[self.place].0)
    }
}

/// What ports share beyond a controller, of one host or several: a dock, an uplink.
#[derive(Clone, Debug)]
pub struct SharedLane {
    name: Arc<str>,
}

impl SharedLane {
    /// One that is called `name`, by which hosts that describe themselves mean the same.
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self { name: name.into() }
    }
}
