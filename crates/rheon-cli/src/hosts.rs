//! Hosts that files describe: which of their devices run a model's experts ([`Pool`]), each with settings of its own, and what is told of that.

use std::{
    io::{self, Write as _},
    iter,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::Duration,
};

use rheon::{
    Error, ExpertCatalog, Experts, Result,
    builder::{
        LocalExperts, Purpose, Ready,
        guesser::Lookahead,
        joined::Waits,
        placement::{self as assigned, AssignExperts, Owners, Who},
    },
    cluster::{Driver, Host, Local, NetworkInterface as _, RemoteDevice, join::Listen},
    cpu,
};
use rheon_settings::unread_by_all;
use rheon_transport_jaccl::Rdma;
use serde_json::{Map, Value, json};

use crate::{
    CommandError, ConfigError, Failure, Files, Linking, Loads, Offered, Role, Target,
    config::{Does, File, Leads, Named, Shared, Works},
    platform::Platform,
    settings::{
        Layers, Settings, cluster, guesses, placement,
        said::Said,
        store::{self, AnyCache},
    },
    told, with_preset,
};

/// The physical adapter that a device's driver opened, once it has.
pub type Adapter = Arc<OnceLock<Value>>;

/// The name that a device's `backend` has for `B`.
pub const fn backend<B: Platform>() -> &'static str {
    <B::Driver as Driver>::NAME
}

/// What a command does beyond what its line says.
pub enum Part {
    /// Nothing: its role and the environment say how its ranks are linked.
    Alone,
    /// Shares its model's experts over devices.
    Leads(Box<Pool>),
    /// Works for another host.
    Works(Box<Joins>),
}

/// Where a host joins the one that leads.
pub struct Joins {
    /// Its address there.
    pub leader: String,
    /// Within which its networks have to be connected.
    pub connect: Duration,
    /// The devices that serve beside the command's.
    pub others: Others,
}

/// Where a host's file says that others join it.
pub struct Joined {
    /// Where.
    pub listen: Listen,
    /// How long they are waited for.
    pub waits: Waits,
}

/// The devices that share a model's experts.
pub struct Pool {
    /// Whether the model's own is among them.
    pub own: bool,
    /// Others of this host.
    pub others: Others,
    /// Other hosts'.
    pub remote: Vec<RemoteDevice>,
    /// Where those hosts join, if there are any.
    pub joined: Option<Joined>,
    /// All of them.
    who: Vec<Who>,
}

impl Pool {
    /// What places the experts as `tuning` says, and tells `plan`. Fails if that says something of a device that isn't in the pool.
    pub fn placed(&self, tuning: placement::Tuning, plan: Plan) -> Result<Placed> {
        tuning.check(&self.who)?;
        Ok(Placed { tuning, plan })
    }
}

/// A device that runs a model's experts beside the command's, and how its user chose that.
pub struct Beside<B: Platform> {
    /// The device.
    pub device: Target<B>,
    /// What keeps them.
    pub cache: AnyCache,
    /// What guesses them.
    pub guesser: Lookahead,
}

/// What provides experts from each of `devices` to the model of their host.
pub fn provided<B: Platform>(
    devices: Vec<Beside<B>>,
) -> Vec<LocalExperts<B::Driver, AnyCache, Lookahead>> {
    let provides = |on: Beside<B>| {
        LocalExperts::on(&on.device)
            .cached_in(on.cache)
            .guessed_by(on.guesser)
    };
    devices.into_iter().map(provides).collect()
}

/// Devices beside the command's, by their backends: every one that this program has.
#[derive(Default)]
pub struct Others {
    /// The host's cores.
    pub cpu: Vec<Beside<cpu::Backend>>,
    /// Apple's GPU.
    #[cfg(target_os = "macos")]
    pub metal: Vec<Beside<rheon::metal::Backend>>,
    /// NVIDIA's.
    #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
    pub cuda: Vec<Beside<rheon::cuda::Backend>>,
    /// Anybody's.
    #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
    pub vulkan: Vec<Beside<rheon::vulkan::Backend>>,
    /// The first whose backend runs affine experts alone.
    pub affine_only: Option<(String, &'static str)>,
}

/// How many experts are assigned to each device, once that is known.
#[derive(Clone, Debug, Default)]
pub struct Plan(Arc<OnceLock<Value>>);

impl Plan {
    /// By the devices' names; none if experts aren't shared.
    pub fn experts(&self) -> Option<&Value> {
        self.0.get()
    }

    /// Tells of `ready`, on standard error, how many experts are assigned to each device, and over which networks, if they are shared. Whichever
    /// thread the engine was built on.
    pub fn told<R: Ready>(&self, ready: R) -> R {
        if let Some(experts) = self.experts() {
            let exchanges = ready.exchanges();
            let networks = exchanges.as_object().into_iter().flatten();
            let networks: Map<_, _> = networks
                .filter_map(|(name, did)| Some((name.clone(), did.get("network")?.clone())))
                .collect();
            // The engine is there all the same if nobody reads this.
            let told = json!({"experts": experts, "networks": networks});
            let _ = writeln!(io::stderr(), "{told}");
        }
        ready
    }
}

/// Assigns experts as settings say, and tells how many each device got.
pub struct Placed {
    tuning: placement::Tuning,
    plan: Plan,
}

impl AssignExperts for Placed {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[assigned::Target<'_>],
    ) -> Result<Owners> {
        let owners = self.tuning.assign(catalog, targets)?;
        let mut runs = vec![0_usize; targets.len()];
        for &target in owners.values().flatten() {
            // One that isn't there is refused by whoever asked for this.
            if let Some(runs) = runs.get_mut(usize::from(target)) {
                *runs += 1;
            }
        }
        let named = targets.iter().zip(runs);
        let named = named.filter_map(|(target, runs)| Some((target.who?.to_string(), runs.into())));
        let _ = self.plan.0.set(Value::Object(named.collect()));
        Ok(owners)
    }
}

/// What a command runs on, with its settings, which its model's sections are still to be read from.
pub struct Setup<B: Platform> {
    /// The device.
    pub device: Target<B>,
    /// Its settings, and its host's.
    pub settings: Settings,
    /// The adapter that it is.
    pub adapter: Adapter,
    /// What it takes part in.
    pub part: Part,
    /// What the command's role is.
    pub role: Role,
    /// What was said of its host, and the host's other devices, if a file describes it.
    pub described: Option<Described>,
}

/// What a file says of a host, beside the device that a command runs on.
pub struct Described {
    said: Said,
    /// That device, by its name.
    device: String,
    /// The others that are used, by their names, with their settings as read.
    others: Vec<(String, Settings)>,
    /// Their settings, for a report.
    told: Map<String, Value>,
    /// The adapters that they are.
    pub adapters: Vec<(String, Adapter)>,
    /// The files that their settings and the host's file name.
    pub files: Files,
}

impl Described {
    /// What `said` says of the settings of a host whose file is `file`, for its device `device` so far.
    fn of(said: Said, device: String, file: PathBuf) -> Self {
        Self {
            said,
            device,
            others: Vec::new(),
            told: Map::new(),
            adapters: Vec::new(),
            files: Files {
                reads: vec![file],
                ..Files::default()
            },
        }
    }

    /// Every device's settings by its name, `settings` being the command's device's.
    fn read<'a>(&'a self, settings: &'a Settings) -> Vec<(Option<&'a str>, &'a Settings)> {
        let others = self.others.iter();
        let others = others.map(|(name, settings)| (Some(name.as_str()), settings));
        iter::once((Some(self.device.as_str()), settings))
            .chain(others)
            .collect()
    }

    /// Fails if something was said that nobody read, `settings` being the command's device's.
    pub fn check(&self, settings: &Settings, path: &Path) -> Result<(), Failure> {
        unread(&self.said, &self.read(settings), path)
    }

    /// The paths of what no device read, also of what a preset says.
    pub fn unread(&self, settings: &Settings) -> Vec<String> {
        let read = self.read(settings);
        let unread = unread_by_all(read.into_iter().map(|(_, settings)| settings));
        unread.iter().map(|steps| steps.join(".")).collect()
    }

    /// `settings`, the command's device's as a report has them, with the other devices' by their names.
    pub fn beside(&self, mut settings: Value) -> Value {
        if !self.told.is_empty() {
            settings["devices"] = self.told.clone().into();
        }
        settings
    }
}

/// Fails if something of `said` is in none of the settings that `read` it, which `path` said.
pub fn unread(said: &Said, read: &[(Option<&str>, &Settings)], path: &Path) -> Result<(), Failure> {
    let unread = said.unread(read)?;
    if unread.is_empty() {
        return Ok(());
    }
    let unread = unread.into_iter().map(|path| format!("settings.{path}"));
    Err(Failure::at(path, ConfigError::Unread(unread.collect())))
}

/// Fails if a port of the host that `file` describes offers what none of this program's kinds of network opens.
pub fn check_ports<D: Does>(file: &File<D>) -> Result<(), Failure> {
    for (port, says) in &file.host.ports {
        for (interface, offer) in &says.offers {
            if interface != Rdma::NAME {
                let path = format!("ports.{port}.{interface}");
                return Err(file.wrong(ConfigError::Unread(vec![path])));
            }
            Rdma::read(&offer.open).map_err(|source| {
                file.wrong(ConfigError::Port {
                    port: port.clone(),
                    source,
                })
            })?;
        }
    }
    Ok(())
}

/// The device `name` of `host`, which `file` describes, driven by its backend `B` as `settings` say.
fn driven<B: Platform, D: Does>(
    file: &File<D>,
    host: &Host<Local>,
    name: &str,
    settings: &mut Settings,
) -> Result<(Target<B>, Adapter), Failure> {
    let adapter = Adapter::default();
    let driver = B::driver(&file.device(name)?.options, settings, &adapter)?;
    let device = host.driven(name, driver);
    let device = device.map_err(|error| file.wrong(Error::request(error)))?;
    Ok((device, adapter))
}

/// The host that `file` describes, which works for another, with its service on `B`, whose settings are what `said` says over the preset of
/// `offered`.
pub fn working<B: Platform>(
    file: &File<Works>,
    said: Said,
    offered: &Offered,
) -> Result<Setup<B>, Failure> {
    let [serves] = &*file.does.serves else {
        return Err(file.wrong(ConfigError::Services(file.does.serves.len())));
    };
    check_ports(file)?;
    let (name, beside) = serves.devices().map_err(|error| file.wrong(error))?;
    let mut settings =
        (said.over(with_preset::<B>(Layers::new(), offered), Some(name))?).settings()?;

    let host = Host::described(file.host.clone());
    let (device, adapter) = driven::<B, _>(file, &host, name, &mut settings)?;
    let connect = settings.section::<cluster::Joining>()?.connect();

    let mut described = Described::of(said, name.clone(), file.path.clone());
    let mut others = Others::default();
    for name in beside {
        others.add(file, &host, name.clone(), &mut described, offered)?;
    }
    Ok(Setup {
        device,
        settings,
        adapter,
        part: Part::Works(Box::new(Joins {
            leader: file.does.leader.clone(),
            connect,
            others,
        })),
        role: Role::Helper,
        described: Some(described),
    })
}

/// Who shares a model's experts, as a host's file says.
struct Sharers {
    /// Whether the model's device is among them.
    own: bool,
    /// Other devices of the host, by their names.
    beside: Vec<String>,
    /// Other hosts'.
    remote: Vec<RemoteDevice>,
}

impl Sharers {
    /// Those of `file`, which describes `host`.
    fn of(file: &File<Leads>, host: &Host<Local>) -> Result<Self, Failure> {
        let mut sharers = Self {
            own: false,
            beside: Vec::new(),
            remote: Vec::new(),
        };
        let names = match &file.does.experts.over {
            Some(names) if names.is_empty() => return Err(file.wrong(ConfigError::Nobody)),
            Some(names) => names,
            None => {
                sharers.own = true;
                return Ok(sharers);
            }
        };
        for Shared { device, through } in names {
            let which = file.named(device)?;
            if let (Named::Own(_), Some(_)) = (&which, through) {
                return Err(file.wrong(ConfigError::Through(device.clone())));
            }
            match which {
                Named::Own(name) if name == file.does.model.on => {
                    // One that is there twice is refused with the pool, as any other is.
                    if sharers.own {
                        sharers.beside.push(name);
                    }
                    sharers.own = true;
                }
                Named::Own(name) => sharers.beside.push(name),
                Named::There(device) => sharers.remote.push(match through {
                    Some(port) => {
                        let port = host.described_port(port);
                        let port = port.map_err(|error| file.wrong(Error::request(error)))?;
                        device.through(&port)
                    }
                    None => device,
                }),
            }
        }
        Ok(sharers)
    }
}

/// Where other hosts join that of `file`, if there are any, `asked` being a device of one. Fails if the file doesn't say, or if it does and
/// nobody would.
fn listens<'a>(
    file: &'a File<Leads>,
    asked: Option<&RemoteDevice>,
) -> Result<Option<&'a str>, Failure> {
    let Leads {
        listen,
        also_wait_for,
        ..
    } = &file.does;
    match (listen, asked) {
        (Some(at), Some(_)) => Ok(Some(at)),
        (None, Some(device)) => Err(file.wrong(ConfigError::Listen(device.to_string()))),
        (Some(_), None) => Err(file.wrong(ConfigError::Listens("listen"))),
        (None, None) if !also_wait_for.is_empty() => {
            Err(file.wrong(ConfigError::Listens("also_wait_for")))
        }
        (None, None) => Ok(None),
    }
}

/// The host that `file` describes, which runs a model on `B`, whose settings are what `said` says over the preset of `offered`, and whose experts
/// the devices share that the file says. Other hosts join as `K` listens.
pub fn leading<B: Platform, K: Linking>(
    file: &File<Leads>,
    said: Said,
    offered: &Offered,
) -> Result<Setup<B>, Failure> {
    check_ports(file)?;
    let on = &file.does.model.on;
    let host = Host::described(file.host.clone());
    // A kind of network that this program hasn't, also where nobody joins.
    let kinds = file.host.clone().connecting::<B::Kinds<K::Opens>>();
    kinds.map_err(|error| file.wrong(Error::request(error)))?;

    let Sharers {
        own,
        beside,
        remote,
    } = Sharers::of(file, &host)?;
    let all = usize::from(own) + beside.len() + remote.len();
    let elsewhere = beside.len() + remote.len();
    if elsewhere > 0 && offered.loads == Loads::Dense {
        return Err(CommandError::Dense(offered.family, Role::Helper).into());
    }
    let listen = listens(file, remote.first())?;

    let mut layers = Layers::new();
    if !own {
        // It keeps none, unless its settings say otherwise.
        layers = layers.change("store.gib=0")?;
    }
    layers = with_preset::<B>(layers, offered);
    if elsewhere > 0 {
        // About evenly, whatever a preset says for its own setup.
        #[expect(clippy::cast_precision_loss, reason = "a few devices")]
        let share = elsewhere as f64 / all as f64;
        layers = layers.set("placement.helper_share", share.into())?;
    }
    let mut settings = said.over(layers, Some(on))?.settings()?;
    let (device, adapter) = driven::<B, _>(file, &host, on, &mut settings)?;

    let mut described = Described::of(said, on.clone(), file.path.clone());
    if elsewhere == 0 {
        return Ok(Setup {
            device,
            settings,
            adapter,
            part: Part::Alone,
            role: Role::Alone,
            described: Some(described),
        });
    }

    let mut pool = Pool {
        own,
        others: Others::default(),
        remote,
        joined: None,
        who: own.then(|| Who::from(&device)).into_iter().collect(),
    };
    for name in beside {
        let who = pool
            .others
            .add(file, &host, name, &mut described, offered)?;
        pool.who.push(who);
    }
    pool.who.extend(pool.remote.iter().map(Who::from));

    if let Some(at) = listen {
        let also: Vec<_> = (file.does.also_wait_for.iter()).map(Host::remote).collect();
        pool.joined = Some(Joined {
            listen: K::listen(at).and_by(&also),
            waits: settings.section::<cluster::Leading>()?.waits(),
        });
    }
    Ok(Setup {
        device,
        settings,
        adapter,
        part: Part::Leads(Box::new(pool)),
        role: Role::Lead,
        described: Some(described),
    })
}

impl Others {
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        let empty = self.cpu.is_empty();
        #[cfg(target_os = "macos")]
        let empty = empty && self.metal.is_empty();
        #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
        let empty = empty && self.cuda.is_empty();
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        let empty = empty && self.vulkan.is_empty();
        empty
    }

    /// Adds the device `name` of `host`, as its settings say, and gives who that is.
    fn add<D: Does>(
        &mut self,
        file: &File<D>,
        host: &Host<Local>,
        name: String,
        described: &mut Described,
        offered: &Offered,
    ) -> Result<Who, Failure> {
        match file.device(&name)?.backend.as_str() {
            of if of == backend::<cpu::Backend>() => {
                self.add_on::<cpu::Backend, _>(file, host, name, described, offered)
            }
            #[cfg(target_os = "macos")]
            of if of == backend::<rheon::metal::Backend>() => {
                self.add_on::<rheon::metal::Backend, _>(file, host, name, described, offered)
            }
            #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
            of if of == backend::<rheon::cuda::Backend>() => {
                self.add_on::<rheon::cuda::Backend, _>(file, host, name, described, offered)
            }
            #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
            of if of == backend::<rheon::vulkan::Backend>() => {
                let vulkan = backend::<rheon::vulkan::Backend>();
                self.affine_only
                    .get_or_insert_with(|| (name.clone(), vulkan));
                self.add_on::<rheon::vulkan::Backend, _>(file, host, name, described, offered)
            }
            of => Err(file.without(&name, of)),
        }
    }

    fn add_on<B: Platform, D: Does>(
        &mut self,
        file: &File<D>,
        host: &Host<Local>,
        name: String,
        described: &mut Described,
        offered: &Offered,
    ) -> Result<Who, Failure> {
        let beside = beside::<B, D>(file, host, name, described, offered)?;
        let who = Who::from(&beside.device);
        B::among(self).push(beside);
        Ok(who)
    }
}

/// The device `name` of `host`, driven by its backend `B`, and how it runs experts, as its settings say.
fn beside<B: Platform, D: Does>(
    file: &File<D>,
    host: &Host<Local>,
    name: String,
    described: &mut Described,
    offered: &Offered,
) -> Result<Beside<B>, Failure> {
    let layers = described
        .said
        .over(with_preset::<B>(Layers::new(), offered), Some(&name))?;
    let mut settings = layers.settings()?;
    let (device, adapter) = driven::<B, _>(file, host, &name, &mut settings)?;
    let store = store::Tuning::read(&mut settings)?;
    let guesses = settings.section::<guesses::Tuning>()?;

    let files = &mut described.files;
    files.reads.extend(store.store.sources.iter().cloned());
    let of_device = |setting: &str| format!("devices.{name}.{setting}");
    let writes = B::writes(device.driver()).into_iter();
    let writes = writes.chain(
        store
            .store
            .record
            .clone()
            .map(|path| ("store.record", path)),
    );
    let writes = writes.map(|(setting, path): (_, PathBuf)| (of_device(setting), path));
    files.writes.extend(writes);

    let as_read = told::<B>(&settings, device.driver(), Purpose::Experts);
    described.told.insert(name.clone(), as_read);
    described.adapters.push((name.clone(), adapter));
    described.others.push((name, settings));

    Ok(Beside {
        device,
        cache: store.cache(),
        guesser: guesses.guesser(),
    })
}
