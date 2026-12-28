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
/// desk.device(MadeUp(0)).host_memory();
/// desk.port(Wire).named("left");
///
/// let described = desk.description()?;
/// assert!(described.devices.contains_key("made-up0") && described.ports.contains_key("left"));
/// # Ok::<_, rheon_cluster::Error>(())
/// ```
///
/// Devices and ports have default names, which their [driver](Driver::label) or [interface](NetworkInterface::label) provides. Hosts and
/// networks are ordered by the names of ports, and a [`Profile`](crate::Profile) refers to hardware by name.
///
/// Only a host's own program describes its devices. Another host's are referred to by name:
///
/// ```compile_fail,E0277
/// use rheon_cluster::{Host, testing::MadeUp};
///
/// Host::remote("tower").device(MadeUp(0));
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
    disks: Vec<(String, PathBuf)>,
    /// The lanes that its ports share with others.
    lanes: Vec<SharedLane>,
    /// What was said wrong first: it is told when the host is used.
    wrong: Option<Wrong>,
}

/// Something that was said wrong of a host. Ports are kept by their places, as they may still be given other names.
enum Wrong {
    /// The port at `port` is on a controller of another host.
    Controller { port: usize, controller: String },
    /// The port at `port` offers an interface twice.
    Offered {
        port: usize,
        interface: &'static str,
    },
    /// Anything else.
    Other(DescriptionError),
}

impl From<DescriptionError> for Wrong {
    fn from(wrong: DescriptionError) -> Self {
        Self::Other(wrong)
    }
}

/// What has been said of a device.
struct OfDevice {
    /// Its driver's name.
    backend: String,
    /// What tells the driver which device it is.
    options: Map<String, Value>,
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
            return Err(self.told(wrong));
        }

        let mut devices = BTreeMap::new();
        for (name, device) in once("devices", each(&self.devices))? {
            devices.insert(name.to_owned(), device.description(name)?);
        }
        let mut disks = BTreeMap::new();
        for (name, at) in once("disks", each(&self.disks))? {
            disks.insert(name.to_owned(), at.clone());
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
    fn is_wrong(&mut self, wrong: impl Into<Wrong>) {
        self.wrong.get_or_insert(wrong.into());
    }

    /// `wrong` as an error, with the names that ports have by now.
    fn told(&self, wrong: &Wrong) -> DescriptionError {
        let name = |port: usize| self.ports[port].0.clone();
        match wrong {
            Wrong::Controller { port, controller } => DescriptionError::Controller {
                port: name(*port),
                controller: controller.clone(),
            },
            Wrong::Offered { port, interface } => DescriptionError::Offered {
                port: name(*port),
                interface,
            },
            Wrong::Other(wrong) => wrong.clone(),
        }
    }
}

/// All that a description says.
impl From<description::Host> for Of {
    fn from(host: description::Host) -> Self {
        let devices = host.devices.into_iter().map(|(name, device)| {
            let said = OfDevice {
                backend: device.backend,
                options: device.options,
                memory: Some(device.memory),
            };
            (name, said)
        });
        Self {
            name: host.name,
            networks: host.networks,
            memory: host.memory_gib,
            devices: devices.collect(),
            controllers: host.controllers,
            ports: host.ports.into_iter().collect(),
            disks: host.disks.into_iter().collect(),
            lanes: Vec::new(),
            wrong: None,
        }
    }
}

impl OfDevice {
    /// The device, called `name`.
    fn description(&self, name: &str) -> Result<description::Device, DescriptionError> {
        let unsaid = || DescriptionError::Memory(name.to_owned());
        let memory = self.memory.ok_or_else(unsaid)?;
        Ok(description::Device {
            backend: self.backend.clone(),
            memory,
            options: self.options.clone(),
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
    /// # desk.device(MadeUp(1)).named("gpu").host_memory();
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

        device.options = options;
        Ok(Device {
            said: self.said.clone(),
            place,
            driver,
            is: PhantomData,
        })
    }

    /// Returns the port `name` that the host already has, such as one from a file. Fails if there is none. Where its cable leads may be known only to the
    /// host at the other end.
    pub fn described_port(&self, name: &str) -> Result<Port<Local, Led>> {
        let of = self.said.lock();
        let place = of.ports.iter().position(|(other, _)| other == name);
        let place = place.ok_or_else(|| NameError::Unknown {
            of: "port",
            name: name.to_owned(),
        })?;
        Ok(Port {
            said: self.said.clone(),
            place,
            is: PhantomData,
        })
    }

    /// The memory that may be used of it, for all its devices that work in it.
    #[must_use]
    pub fn memory_gib(self, size: u32) -> Self {
        self.said.lock().memory = Some(size.into());
        self
    }

    /// Adds a device, a GPU or the host's cores, which `driver` drives. It is called by the [driver's label](Driver::label) unless it is given
    /// [another name](Device::named).
    pub fn device<D: Driver>(&self, driver: D) -> Device<D> {
        // A driver may read this host.
        let (name, options) = (driver.label(), options_of(&driver));
        let mut of = self.said.lock();
        let options = options.unwrap_or_else(|wrong| {
            of.is_wrong(wrong);
            Map::new()
        });
        let device = OfDevice {
            backend: D::NAME.to_owned(),
            options,
            memory: None,
        };
        of.devices.push((name, device));
        Device {
            said: self.said.clone(),
            place: of.devices.len() - 1,
            driver,
            is: PhantomData,
        }
    }

    /// Adds a port, at which a transport finds `interface`. Which network it is for is found. It is called by the
    /// [interface's label](NetworkInterface::label) unless it is given [another name](Port::named). It may offer [more](Port::offers).
    pub fn port<I: NetworkInterface>(&self, interface: I) -> Port<Local> {
        self.port_for(&Network::new(), interface)
    }

    /// Adds a port as [`port`](Self::port) does, whose `interface` is for `network`, as at the other end of its cable.
    pub fn port_for<I: NetworkInterface>(&self, network: &Network, interface: I) -> Port<Local> {
        // An interface may read this host.
        let name = interface.label();
        let offered = Offered::of(network, interface);
        let mut of = self.said.lock();
        of.ports.push((name, description::Port::default()));
        let place = of.ports.len() - 1;
        offered.add_to(&mut of, place);
        Port {
            said: self.said.clone(),
            place,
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
            of.is_wrong(DescriptionError::from(shared));
        }
        of.controllers.push(name.clone());
        Controller {
            said: self.said.clone(),
            name,
        }
    }

    /// Adds the disk that is mounted `at` a place. What is read from a folder is read from the disk mounted at the longest place that the folder
    /// is under ([`description::Host::disk_of`]). It is called by that place unless it is given [another name](Disk::named).
    pub fn disk(&self, at: impl Into<PathBuf>) -> Disk {
        let at = at.into();
        let mut of = self.said.lock();
        of.disks.push((at.display().to_string(), at));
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

    /// One of its devices, by the name that it has in the host's own program or file. By default that is its [driver's label](Driver::label),
    /// such as `cuda0`.
    pub fn device(&self, name: impl Into<String>) -> RemoteDevice {
        RemoteDevice {
            said: self.said.clone(),
            name: name.into(),
            port: None,
        }
    }

    /// One of its ports, by the name that it has in the host's own program or file. It says where a cable ends if several join two hosts.
    pub fn port(&self, name: impl Into<String>) -> Port<Remote> {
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
    port: Option<PortId>,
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

    /// Has requests to it leave this host through `port`. Devices whose requests leave through different ports have a link each. It is the same device,
    /// and equal to it, whichever port was chosen.
    ///
    /// ```
    /// use rheon_cluster::{Host, testing::Wire};
    ///
    /// let (desk, tower) = (Host::local("desk"), Host::remote("tower"));
    /// let left = desk.port(Wire).named("left").leads_to(tower.port("left"));
    ///
    /// let card = tower.device("cuda0").through(&left);
    /// assert_eq!(card, tower.device("cuda0"));
    /// ```
    ///
    /// The port has to lead somewhere:
    ///
    /// ```compile_fail,E0308
    /// # use rheon_cluster::{Host, testing::Wire};
    /// let left = Host::local("desk").port(Wire);
    /// Host::remote("tower").device("cuda0").through(&left);
    /// ```
    ///
    /// It is a port of the host that sends the requests:
    ///
    /// ```compile_fail,E0308
    /// # use rheon_cluster::Host;
    /// # let tower = Host::remote("tower");
    /// tower.device("cuda0").through(&tower.port("left"));
    /// ```
    pub fn through(self, port: &Port<Local, Led>) -> Self {
        Self {
            port: Some(PortId {
                said: port.said.clone(),
                place: port.place,
            }),
            ..self
        }
    }

    /// The port that was chosen for requests to it, if one was.
    pub const fn port(&self) -> Option<&PortId> {
        self.port.as_ref()
    }
}

/// Identifies a port of this host.
#[derive(Clone)]
pub struct PortId {
    said: Said,
    place: usize,
}

impl PortId {
    /// What its host calls it.
    pub fn name(&self) -> String {
        self.said.port(self.place)
    }

    /// Whether it is a port of the host that has `device`, whatever hosts are called.
    pub fn is_beside(&self, device: &DeviceId) -> bool {
        self.said.is(&device.said)
    }
}

/// By its host and itself: `desk.rdma_en5`.
impl fmt::Display for PortId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.said.name(), self.name())
    }
}

impl fmt::Debug for PortId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.said.write(f, "Port", |of| &of.ports[self.place].0)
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
}

impl<W> fmt::Debug for Host<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Host").field(&self.said.name()).finish()
    }
}

/// Of a [`Device`]: nothing says yet whose memory it works in.
#[derive(Clone, Copy, Debug)]
pub enum NoMemory {}

/// Of a [`Device`]: it is said whose memory it works in.
#[derive(Clone, Copy, Debug)]
pub enum InMemory {}

/// A device of a host: what computes there. It has in its type what drives it (`D`), and whether it is said whose memory it works in (`M`), which
/// is said once:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::MadeUp};
/// Host::local("desk").device(MadeUp(0)).host_memory().own_memory();
/// ```
///
/// It is named before that, so that its name doesn't change once it is used:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::MadeUp};
/// Host::local("desk").device(MadeUp(0)).host_memory().named("gpu");
/// ```
///
/// There is none without a driver:
///
/// ```compile_fail,E0277
/// # use rheon_cluster::Host;
/// Host::local("desk").device("gpu");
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
pub struct Device<D, M = NoMemory> {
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

impl<D> Device<D, NoMemory> {
    /// Calls it `name`, by which reports, files and other hosts refer to it.
    pub fn named(self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.said.lock().devices[self.place].0 = name;
        self
    }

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
/// let gpu = desk.device(MadeUp(0)).host_memory();
/// let other = tower.device(MadeUp(0)).host_memory();
///
/// // The same device, not one of the same name.
/// assert_eq!(gpu.reference(), gpu.reference());
/// assert_ne!(gpu.reference(), other.reference());
/// ```
///
/// A device that hasn't said whose memory it works in has none:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::MadeUp};
/// Host::local("desk").device(MadeUp(0)).reference();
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
/// use rheon_cluster::{Host, testing::Wire};
///
/// let desk = Host::local("desk");
/// desk.port(Wire).leads_to(&Host::remote("tower")).leads_to(&Host::remote("shelf"));
/// ```
///
/// It is named before that:
///
/// ```compile_fail,E0599
/// # use rheon_cluster::{Host, testing::Wire};
/// Host::local("desk").port(Wire).leads_to(&Host::remote("tower")).named("left");
/// ```
///
/// There is none without an interface:
///
/// ```compile_fail,E0277
/// # use rheon_cluster::Host;
/// Host::local("desk").port("left");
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
/// # use rheon_cluster::{Host, testing::{MadeUp, Wire}};
/// # let desk = Host::local("desk");
/// desk.port(Wire).leads_to(desk.device(MadeUp(0)));
/// ```
pub struct Port<W, T = Free> {
    said: Said,
    place: usize,
    is: PhantomData<fn() -> (W, T)>,
}

impl Port<Local> {
    /// Calls it `name`, by which reports, files and other hosts refer to it. A host's ports come in the order of their names, and a network that isn't
    /// named is called by its first port.
    pub fn named(self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.said.lock().ports[self.place].0 = name;
        self
    }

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
            let wrong = Wrong::Controller {
                port: self.place,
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
                of.is_wrong(DescriptionError::from(shared));
            }
            of.ports[place].1.through.push(lane.name.to_string());
            of.lanes.push(lane.clone());
        })
    }

    /// A transport finds `interface` there too. Which network it is for is found.
    pub fn offers<I: NetworkInterface>(self, interface: I) -> Self {
        self.offers_for(&Network::new(), interface)
    }

    /// A transport finds `interface` there too, and it is for `network`, as at the other end.
    pub fn offers_for<I: NetworkInterface>(self, network: &Network, interface: I) -> Self {
        let offered = Offered::of(network, interface);
        self.say(|of, place| offered.add_to(of, place))
    }
}

/// An interface as a port is to offer it, read before the port's host is locked.
struct Offered {
    interface: &'static str,
    offer: Offer,
    /// What is wrong with it.
    wrong: Option<DescriptionError>,
}

impl Offered {
    /// `interface`, for `network`.
    fn of<I: NetworkInterface>(network: &Network, interface: I) -> Self {
        let open = interface.open();
        let is_key = ["", "controller", "through", "to"].contains(&I::NAME);
        let taken = ["network", "kind"];
        let taken = taken.into_iter().find(|name| open.contains_key(*name));
        let option = taken.map(|option| DescriptionError::InterfaceOption {
            interface: I::NAME,
            option,
        });
        Self {
            interface: I::NAME,
            wrong: is_key
                .then_some(DescriptionError::Interface(I::NAME))
                .or(option),
            offer: Offer {
                network: network.name.as_deref().map(str::to_owned),
                kind: network.kind.map(str::to_owned),
                open,
            },
        }
    }

    /// Adds it to the port of `of` at `place`. A port offers an interface once.
    fn add_to(self, of: &mut Of, place: usize) {
        let Self {
            interface,
            offer,
            wrong,
        } = self;
        if let Some(wrong) = wrong {
            of.is_wrong(wrong);
        }
        let (_, port) = &mut of.ports[place];
        if port.offers.insert(interface.to_owned(), offer).is_some() {
            of.is_wrong(Wrong::Offered {
                port: place,
                interface,
            });
        }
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
    /// Calls it `name`, by which a [`Profile`](crate::Profile) refers to it.
    pub fn named(self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.said.lock().disks[self.place].0 = name;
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
