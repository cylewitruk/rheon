//! rheon, the program: a model's folder, text in and out (`run`); serving it (`serve`); migrating its experts (`migrate`, `verify`).
//!
//! Its models are named once, in a list that says what each has and the preset it begins with; a folder's is detected from its
//! `config.json`, or its family named with `--family`; and the format it is stored in, of those the list gives its model, from its
//! tensors, or as `--stored-as` names it; each command is the whole of it for that model, on any backend the builder
//! builds it on. On Unix, as the builder is.

#![cfg(unix)]

use std::{
    env,
    io::{Read, Write},
    marker::PhantomData,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::mpsc,
};

use rheon::{
    Architecture, Blocks, Dense, Engine, Experts, FromFiles, ReadBack, SequenceState,
    builder::{
        DenseEngine, ExpertBackend, ExpertPool, HasExperts, LinkedExperts, MakeRequesting, Purpose,
        RoutedBackend, RoutedEngine, RoutedModel, ServedExperts, Slot, Worker,
        detect::{self, Visit},
        guesser::{Lookahead, Routers},
        placement::Who,
        provider::{LinkedTo, OwnDevice},
        tensors::{Forms, VisitForm, find_form},
        text::HasText,
        worker::{Idle, ServiceDid, SessionEnded, WorkerHandle},
    },
    chat::{Defaults, Format as _},
    cluster::{
        Device, InMemory, RemoteDevice,
        join::{Join, Listen},
    },
    cpu,
    family::{
        self, ExpertSource, Family, LoadDense, LoadRouted, Migrate as MigrateExperts, Model as _,
        OptionsOf, Tensors,
    },
    layers::{
        base::{BestTokens, ChoosingOn},
        moe::RunsExperts,
    },
    quant_mlx::Affine,
    safetensors::{Checkpoint, Mmap},
    sample::Fallback,
    timed::Timing,
};
use rheon_arch_glm5::family::Glm5;
use rheon_arch_llama::family::Llama;
use rheon_arch_qwen4::family::{Qwen4, Qwen4Moe};
use rheon_transport_jaccl::{
    PeerLink, Routed,
    builder::{OpensRdma, Rdma, RoutedRdma},
};
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;

pub mod args;
pub mod config;
mod conversation;
mod error;
pub use error::{CommandError, ConfigError, Failure, InputError, OutputError, ServeError};
pub mod hosts;
pub mod platform;
pub mod presets;
pub mod run;
mod serve;
pub mod settings;
pub mod tok;
mod worker;

use args::{Command, Migrate, Model, Overrides, Role, Run, Serve};
use config::{File, Leads, Works, or};
use hosts::{Adapter, Others, Part, Plan, Pool, Setup, backend, provided};
use platform::{Copied, Platform};
use run::TextPath;
use settings::{
    Layers, Settings, agreement, engine, glm5, guesses, link, migrate, placement, qwen4,
    said::Said,
    store::{self, AnyCache},
    tables,
};
use worker::{Kept, ServesEach, served};

/// Which operation to apply to the experts in a migration.
#[derive(Debug, Clone, Copy)]
pub enum Migration {
    /// Create a migration.
    Write,
    /// Check an existing migration.
    Verify,
}

/// Where the program reads and writes, and, for `serve`, when it stops and whom it tells where it listens.
pub struct Io<'a> {
    /// Standard input.
    pub stdin: &'a mut dyn Read,
    /// Standard output.
    pub stdout: &'a mut dyn Write,
    /// Standard error.
    pub stderr: &'a mut dyn Write,
    /// `serve` stops once this is sent, or dropped; without it, on Ctrl-C.
    pub stop: Option<oneshot::Receiver<()>>,
    /// `serve` sends where it listens here, once it does.
    pub listening: Option<mpsc::Sender<SocketAddr>>,
}

/// How the program finds a rank's routed set, if it has one, and connects it, and how hosts that files describe are connected: [`FromEnv`] for a
/// run. A type, as the program's commands are chosen by type.
pub trait Linking: 'static {
    /// What opens its devices.
    type Opens: OpensRdma;

    /// This rank's routed set and what opens its devices; none for a rank that links as its backend does by default. The same each time it
    /// is asked.
    fn routed() -> Result<Option<(Routed, Self::Opens)>, Failure>;

    /// What opens the devices of a host that a file describes.
    fn opens() -> Self::Opens;

    /// Where other hosts join this one, whose file says `address`.
    fn listen(address: &str) -> Listen {
        Listen::tcp(address)
    }
}

/// A routed set as the environment says: when `JACCL_RS_ROUTED` is set, `jaccl-rs`'s rank, devices and coordinator, with
/// `RHEON_ROUTED_PEERS` and `RHEON_ROUTED_GENERATION`, over Thunderbolt RDMA.
pub struct FromEnv;

impl Linking for FromEnv {
    type Opens = Rdma;

    fn routed() -> Result<Option<(Routed, Rdma)>, Failure> {
        if env::var_os("JACCL_RS_ROUTED").is_none() {
            return Ok(None);
        }
        Ok(Some((Routed::from_env()?, Rdma)))
    }

    fn opens() -> Rdma {
        Rdma
    }
}

/// This rank's routed set and what opens its devices, as `K` finds them, tuned as `link` says; none for a rank of none.
fn routed_by<K: Linking>(link: &link::Tuning) -> Result<Option<(Routed, K::Opens)>, Failure> {
    let routed = K::routed()?;
    Ok(routed.map(|(routed, opens)| (routed.tuned_as(&link.routed()), opens)))
}

/// The link a rank of the routed set `routed` serves over: its one logical peer, the rank that routes.
fn serving_peer<O: OpensRdma>(routed: Routed, opens: O) -> Result<RoutedRdma<O>, Failure> {
    let mut peers = RoutedRdma::peers_by(routed, opens);
    if peers.len() != 1 {
        return Err(CommandError::Peers(peers.len()).into());
    }
    Ok(peers.remove(0))
}

/// The link over a routed set of a rank whose link `K` finds, of `C`'s links.
type RoutedOf<K> = PeerLink<<<K as Linking>::Opens as OpensRdma>::Link>;

/// Keeps the routed set's router on its own CPU if `link` says so (Linux): takes it out of this thread's CPUs before any other thread
/// starts. What it did, for the report.
fn kept_for_router(link: &link::Tuning) -> Result<Value, Failure> {
    let Some(cpu) = link.router_cpu else {
        return Ok(Value::Null);
    };
    #[cfg(target_os = "linux")]
    {
        let rest = rheon_transport_jaccl::affinity::keep_for_router(cpu)?;
        Ok(json!({"router_cpu": cpu, "rank_cpus": rest}))
    }
    #[cfg(not(target_os = "linux"))]
    Err(CommandError::Cpu(cpu).into())
}

/// What every report begins with: the program, the family and role, the folder, and the settings as read.
pub struct Head {
    /// The family.
    pub family: &'static str,
    /// The rank's role.
    pub role: Role,
    /// The model's folder.
    pub folder: PathBuf,
    /// The settings as read.
    pub settings: Value,
    /// Paths of the settings that nothing reads.
    pub unread: Value,
    /// The files the settings name, beside the model's.
    pub files: Files,
    /// How its links are tuned.
    pub link: link::Tuning,
    /// The CPUs kept for a routed set's router and those left to the rank, if any were.
    pub affinity: Value,
    /// Physical adapter reported by the driver when the builder opens it.
    pub adapter: Adapter,
    /// The same of the host's other devices that run experts, by their names.
    pub adapters: Vec<(String, Adapter)>,
    /// How many experts each device runs, where several share them.
    pub plan: Plan,
}

/// The files a model's settings name: those the engine reads, and those it writes itself.
#[derive(Debug, Default)]
pub struct Files {
    /// Folders it reads, such as the store's sources.
    pub reads: Vec<PathBuf>,
    /// Files that only the rank that routes reads, such as a placement's counts.
    pub routing_reads: Vec<PathBuf>,
    /// Files it writes, by their settings, such as the store's recording.
    pub writes: Vec<(String, PathBuf)>,
}

impl Files {
    /// What a rank of `role` reads of them. A file that only the rank that routes reads may not be there for another, which still mustn't
    /// write over it.
    fn read_by(&self, role: Role) -> impl Iterator<Item = &PathBuf> {
        let routing =
            (self.routing_reads.iter()).filter(move |path| role == Role::Lead || path.exists());
        self.reads.iter().chain(routing)
    }

    /// The files it writes, by name and path.
    fn kept(&self) -> Vec<(&str, &Path)> {
        (self.writes.iter())
            .map(|(name, path)| (name.as_str(), path.as_path()))
            .collect()
    }

    /// And those of `more`.
    fn extend(&mut self, more: Self) {
        self.reads.extend(more.reads);
        self.routing_reads.extend(more.routing_reads);
        self.writes.extend(more.writes);
    }
}

impl Head {
    /// A report: these, then `rest`'s fields.
    fn report(&self, rest: Value) -> Value {
        let mut report = json!({
            "version": 1,
            "program": {"name": "rheon", "version": env!("CARGO_PKG_VERSION"), "revision": env!("RHEON_REVISION")},
            "family": self.family, "role": self.role.name(), "folder": self.folder,
            "settings": self.settings, "unread": self.unread,
        });
        if !self.affinity.is_null() {
            report["affinity"] = self.affinity.clone();
        }
        if let Some(experts) = self.plan.experts() {
            report["experts"] = experts.clone();
        }
        let adapters = self.adapters.iter();
        let adapters: Map<_, _> = adapters
            .filter_map(|(name, adapter)| Some((name.clone(), adapter.get()?.clone())))
            .collect();
        if !adapters.is_empty() {
            report["devices"] = adapters.into();
        }
        if let (Value::Object(report), Value::Object(rest)) = (&mut report, rest) {
            report.extend(rest);
        }
        report
    }
}

/// A model whose settings the program reads.
pub trait Configured: Listed<Family: Family<Config: Send, Options: Send>> + Sized {
    /// What they say of how it runs, beside its family's options.
    type Tuning;

    /// Reads every setting the model has here, whatever the command, so that what is left is nobody's; the files they name, and the
    /// link's settings (their defaults for a model that has no link).
    fn read(settings: &mut Settings) -> Result<(Told<Self>, Files, link::Tuning), Failure>;
}

/// What the settings say of the model `M`.
pub struct Told<M: Configured> {
    /// Its family's options.
    pub options: OptionsOf<M>,
    /// How it runs.
    pub tuning: M::Tuning,
}

/// What the settings say of how a model with routed experts runs.
pub struct RoutedTuning {
    engine: engine::Tuning,
    agreement: agreement::Tuning,
    /// Of a model whose type may have them.
    tables: Option<tables::Tuning>,
    experts: ExpertTuning,
    migrate: migrate::Tuning,
}

/// `run` and `serve`, for a model on backend `B` whose experts a [`Pool`] of devices shares, its tensors, which are given opened, stored in format
/// `Q`, the pool's hosts connected as `K` opens their devices.
pub trait Shared<B: Platform, Q, K>: Configured {
    /// `run`.
    fn run_shared(
        run: &Run,
        tensors: Mapped,
        told: Told<Self>,
        device: Target<B>,
        pool: Pool,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `serve`.
    fn serve_shared(
        serve: &Serve,
        tensors: Mapped,
        told: Told<Self>,
        device: Target<B>,
        pool: Pool,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;
}

/// The commands, for a model on backend `B`, its tensors, which are given opened, stored in format `Q`, its ranks linked as `K` finds.
pub trait Commands<B: Platform, Q, K>: Configured {
    /// `run`.
    fn run(
        run: &Run,
        tensors: Mapped,
        told: Told<Self>,
        device: Target<B>,
        part: Part,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `serve`.
    fn serve(
        serve: &Serve,
        tensors: Mapped,
        told: Told<Self>,
        device: Target<B>,
        part: Part,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `migrate` or `verify`.
    fn migrate(
        migrate: &Migrate,
        operation: Migration,
        tensors: Mapped,
        told: Told<Self>,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;
}

impl Command {
    /// The model named by a command that loads one.
    pub fn model(&self) -> Result<&Model, Failure> {
        Ok(match self {
            Self::Run(run) => &run.model,
            Self::Serve(serve) => &serve.model,
            Self::Worker(worker) => &worker.model,
            Self::Migrate(migrate) | Self::Verify(migrate) => &migrate.model,
            Self::Relay(_) => return Err(CommandError::Relay.into()),
        })
    }
}

/// How a model loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loads {
    /// With routed experts.
    Routed,
    /// Dense.
    Dense,
}

impl Loads {
    /// What the device of a model that loads so is opened for.
    const fn purpose(self) -> Purpose {
        match self {
            Self::Routed => Purpose::Experts,
            Self::Dense => Purpose::Model,
        }
    }
}

/// The text a model's files give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Text {
    /// A chat format.
    Chat,
    /// A tokenizer only.
    Tokenizer,
}

/// What the program's list says of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offered {
    /// Its family's name, as `--family` takes it.
    pub family: &'static str,
    /// How it loads.
    pub loads: Loads,
    /// Its text.
    pub text: Text,
    /// Whether it migrates its experts.
    pub migrates: bool,
    /// Its preset, in TOML, the first of its settings' layers; without one it begins with each part's defaults.
    pub preset: Option<&'static str>,
    /// What its preset adds on Metal.
    pub on_metal: Option<&'static str>,
}

/// A model of the program's list.
pub trait Listed: family::Model {
    /// The formats the program reads its tensors in, a tuple of them: a folder is read in the first that holds every matrix.
    type Forms;
    /// What the list says of it.
    const OFFERED: Offered;
}

/// What the list says of the model it visits.
struct Which;

impl<M: Listed> Visit<M> for Which {
    type Output = Offered;

    fn visit(self) -> Offered {
        M::OFFERED
    }
}

/// What the list says of `command`'s model, detected or of the family named.
pub fn family_of(command: &Command) -> Result<Offered, Failure> {
    let model = command.model()?;
    let family = model.family.as_deref();
    Ok(detect::detect::<Models, _>(&model.dir, family, Which)?)
}

/// A command for one model on one backend, on a host that a file describes if there is one.
pub type Runs = fn(&Command, Option<Hosted<'_>>, &mut Io<'_>) -> Result<(), Failure>;

/// A host that a file describes, and what was said of its settings there and on the command line.
pub enum Hosted<'a> {
    /// It runs a model.
    Leads(&'a File<Leads>, Said),
    /// It works for another.
    Works(&'a File<Works>, Said),
}

/// The command of the model it visits, on backend `B`, its ranks linked as `K` finds.
pub struct On<B, K>(PhantomData<fn() -> (B, K)>);

impl<B: Platform, K: Linking, M> Visit<M> for On<B, K>
where
    M: Configured,
    M::Forms: Forms<In<B, M, K>, Checkpoint<Mmap>, Output = RunsIn<B, M>>,
{
    type Output = Runs;

    fn visit(self) -> Runs {
        |command, hosted, io| {
            command_on::<B, M, K, _>(command, hosted, io, In::<B, M, K>(PhantomData))
        }
    }
}

/// The device selected once for one invocation.
pub type Target<B> = Device<<B as Platform>::Driver, InMemory>;

/// A command for the model `M` on one backend, its tensors, which are given opened, in one format.
pub type RunsIn<B, M> =
    fn(&Command, Mapped, Told<M>, Target<B>, Part, &Head, &mut Io<'_>) -> Result<(), Failure>;

/// The command of the model `M` on backend `B`, its tensors in the format it visits, its ranks linked as `K` finds.
pub struct In<B, M, K>(Of<(B, M, K)>);

/// Of types `T` alone, holding no value of them.
type Of<T> = PhantomData<fn() -> T>;

impl<B: Platform, M: Commands<B, Q, K>, Q: FromFiles, K> VisitForm<Q> for In<B, M, K> {
    type Output = RunsIn<B, M>;

    fn visit(self) -> RunsIn<B, M> {
        command_in::<B, M, Q, K>
    }
}

/// Runs `command` on backend `B`, for the model of the program's list that its folder is, its ranks linked as `K` finds. `B` has every
/// listed model's commands.
pub fn main_on<B, K: Linking>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    Models: detect::Models<On<B, K>, Output = Runs>,
{
    command.check_backend()?;

    let model = command.model()?;
    let family = model.family.as_deref();
    let runs = detect::detect::<Models, _>(&model.dir, family, On::<B, K>(PhantomData))?;
    runs(command, None, io)
}

/// Runs `command`, whose host a file describes (`--config`): on the devices that this says, other hosts connected as `K` opens their devices.
pub fn configured<K: Linking>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure> {
    let path = command.config().ok_or(CommandError::Config)?;
    if let Command::Worker(worker) = command {
        return work::<K>(worker, &File::read(path)?, io);
    }

    // What the file says of the model stands where the command line doesn't.
    let file = File::<Leads>::read(path)?;
    let runs = &file.does.model;
    let command = match command {
        Command::Run(run) => {
            let mut run = run.clone();
            runs.under(&mut run.model);
            or(&mut run.text, &runs.text);
            Command::Run(run)
        }
        Command::Serve(serve) => {
            let mut serve = serve.clone();
            runs.under(&mut serve.model);
            or(&mut serve.text, &runs.text);
            Command::Serve(serve)
        }
        _ => return Err(CommandError::Config.into()),
    };
    let model = command.model()?;
    if model.dir.as_os_str().is_empty() {
        return Err(file.wrong(ConfigError::Folder));
    }
    let said = said(&file, &model.overrides)?;

    macro_rules! on {
        ($backend:ty) => {{
            let on = On::<$backend, K>(PhantomData);
            let runs = detect::detect::<Models, _>(&model.dir, model.family.as_deref(), on)?;
            runs(&command, Some(Hosted::Leads(&file, said)), io)
        }};
    }
    match file.device(&runs.on)?.backend.as_str() {
        of if of == backend::<cpu::Backend>() => on!(cpu::Backend),
        #[cfg(target_os = "macos")]
        of if of == backend::<rheon::metal::Backend>() => on!(rheon::metal::Backend),
        #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
        of if of == backend::<rheon::cuda::Backend>() => on!(rheon::cuda::Backend),
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        of if of == backend::<rheon::vulkan::Backend>() => {
            Err(file.wrong(ConfigError::ExpertsOnly {
                device: runs.on.clone(),
                backend: backend::<rheon::vulkan::Backend>(),
            }))
        }
        of => Err(file.without(&runs.on, of)),
    }
}

/// `worker`, on the host that `file` describes.
fn work<K: Linking>(
    worker: &args::Worker,
    file: &File<Works>,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    let said = said(file, &worker.overrides)?;
    let serves = match &*file.does.serves {
        [] => return worker::passes_on::<K>(file, &said, io),
        [serves] => serves,
        many => return Err(file.wrong(ConfigError::Services(many.len()))),
    };
    let command = Command::Worker(args::Worker {
        model: serves.model(),
        ..worker.clone()
    });
    let model = command.model()?;

    macro_rules! on {
        ($backend:ty) => {{
            let on = Working::<$backend, K>(PhantomData);
            let runs = detect::detect::<Models, _>(&model.dir, model.family.as_deref(), on)?;
            runs(&command, Some(Hosted::Works(file, said)), io)
        }};
    }
    let (first, _) = serves.devices().map_err(|error| file.wrong(error))?;
    match file.device(first)?.backend.as_str() {
        of if of == backend::<cpu::Backend>() => on!(cpu::Backend),
        #[cfg(target_os = "macos")]
        of if of == backend::<rheon::metal::Backend>() => on!(rheon::metal::Backend),
        #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
        of if of == backend::<rheon::cuda::Backend>() => on!(rheon::cuda::Backend),
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        of if of == backend::<rheon::vulkan::Backend>() => on!(rheon::vulkan::Backend),
        of => Err(file.without(first, of)),
    }
}

/// What `file` says of its host's settings, and `overrides` over that.
fn said<D: config::Does>(file: &File<D>, overrides: &Overrides) -> Result<Said, Failure> {
    let said = Said::default().table(file.settings.clone());
    overrides.over(said, &file.host.devices.keys())
}

/// The worker that serves the experts of the model it visits, or of `M` in the format it visits, from backend `B`, other hosts connected as `K`
/// opens their devices.
pub struct Working<B, K, M = ()>(Of<(B, K, M)>);

/// `$backend` serves experts that are stored in the formats `$form`.
macro_rules! working {
    ($backend:ty: $($form:ident),+) => {$(
        impl<K: Linking, M> VisitForm<$form> for Working<$backend, K, M>
        where
            M: Configured<Tuning = RoutedTuning> + ServesEach<$form> + Routers<$form>,
            M::Kind: HasExperts,
            $backend: ExpertBackend<M::Experts>,
            <M::Experts as Experts>::By: RunsExperts<$backend, M::Experts>,
        {
            type Output = RunsIn<$backend, M>;

            fn visit(self) -> RunsIn<$backend, M> {
                worker::serves::<$backend, M, $form, K>
            }
        }
    )+};
}

working!(cpu::Backend: Dense, Affine);
#[cfg(target_os = "macos")]
working!(rheon::metal::Backend: Dense, Affine);
#[cfg(all(target_os = "linux", feature = "backend-cuda"))]
working!(rheon::cuda::Backend: Dense, Affine);
#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
working!(rheon::vulkan::Backend: Affine);

#[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
impl<K, M: Configured> VisitForm<Dense> for Working<rheon::vulkan::Backend, K, M> {
    type Output = RunsIn<rheon::vulkan::Backend, M>;

    fn visit(self) -> RunsIn<rheon::vulkan::Backend, M> {
        |_, _, _, device, _, _, _| {
            let device = device.id().name();
            let backend = backend::<rheon::vulkan::Backend>();
            Err(ConfigError::ExpertFormat { device, backend }.into())
        }
    }
}

/// Selects a routed model and its format for a backend that only serves experts.
pub struct Helper<B, K, M = ()>(Of<(B, K, M)>);

/// Serve affine experts over a routed set without requiring a decoder on this backend.
pub fn serve_experts_on<B, K: Linking>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    Models: detect::Models<Helper<B, K>, Output = Runs>,
{
    command.check_backend()?;
    if !matches!(command, Command::Run(run) if run.role == Role::Helper) {
        return Err(CommandError::ExpertRole.into());
    }

    let model = command.model()?;
    let runs = detect::detect::<Models, _>(
        &model.dir,
        model.family.as_deref(),
        Helper::<B, K>(PhantomData),
    )?;
    runs(command, None, io)
}

impl<B: Platform, K, M: Configured> VisitForm<Dense> for Helper<B, K, M> {
    type Output = RunsIn<B, M>;

    fn visit(self) -> RunsIn<B, M> {
        |_, _, _, _, _, _, _| Err(CommandError::ExpertFormat.into())
    }
}

impl<B, K: Linking, M> VisitForm<Affine> for Helper<B, K, M>
where
    M: Configured<Tuning = RoutedTuning> + family::Told<Affine> + Routers<Affine>,
    M::Kind: HasExperts,
    B: Platform + Blocks + ExpertBackend<M::Experts>,
    <M::Experts as Experts>::By: RunsExperts<B, M::Experts>,
{
    type Output = RunsIn<B, M>;

    fn visit(self) -> RunsIn<B, M> {
        |command, tensors, told, device, _, head, io| {
            let Command::Run(run) = command else {
                return Err(CommandError::ExpertRole.into());
            };

            let (routed, opens) = routed_by::<K>(&head.link)?.ok_or(CommandError::ExpertLink)?;
            let link = serving_peer(routed, opens)?;
            let report = run::helper_report(run, &head.files)?;

            let Told { options, tuning } = told;
            let (cache, guesser, _) = tuning.experts.chosen();
            let experts = ServedExperts::of_model::<M>(tensors.stored_as::<Affine>())
                .with_options(|_| options)
                .cached_in(cache)
                .guessed_by(guesser);
            let served = Worker::on(&device.host())
                .serving(&device, tuning.agreement.tune_served(experts))
                .run_over(link)?;

            run::helped(&served, report, head, head.adapter.get().cloned(), io)
        }
    }
}

/// What a model's settings say of its experts.
struct ExpertTuning {
    /// What keeps them.
    store: store::Tuning,
    /// What guesses them.
    guesses: guesses::Tuning,
    /// Who runs which.
    placement: placement::Tuning,
}

impl ExpertTuning {
    /// The files that it names.
    fn files(&self) -> Files {
        let record = self.store.store.record.clone();
        Files {
            reads: self.store.store.sources.clone(),
            routing_reads: self.placement.uses.iter().cloned().collect(),
            writes: record
                .map(|path| ("store.record".to_owned(), path))
                .into_iter()
                .collect(),
        }
    }

    fn read(settings: &mut Settings) -> Result<Self, Failure> {
        Ok(Self {
            store: store::Tuning::read(settings)?,
            guesses: settings.section()?,
            placement: settings.section()?,
        })
    }

    /// What keeps the experts, what guesses them, and what places them.
    fn chosen(self) -> (AnyCache, Lookahead, placement::Tuning) {
        (self.store.cache(), self.guesses.guesser(), self.placement)
    }
}

/// The settings of the model `offered` on backend `B`: its preset, what that says for `B`, then `overrides`.
fn settings_on<B: Platform>(offered: &Offered, overrides: &Overrides) -> Result<Settings, Failure> {
    overrides.apply(with_preset::<B>(Layers::new(), offered))
}

/// `layers`, and the preset of the model `offered`, with what that says for `B`.
fn with_preset<B: Platform>(layers: Layers, offered: &Offered) -> Layers {
    let presets = [offered.preset, B::preset(offered)];
    presets.into_iter().flatten().fold(layers, Layers::toml)
}

/// What `command` runs on, as its own line says.
fn as_told<B: Platform>(command: &Command, offered: &Offered) -> Result<Setup<B>, Failure> {
    let mut settings = settings_on::<B>(offered, &command.model()?.overrides)?;
    // A stand-in can exercise the helper, but must never silently ignore an explicit GPU.
    if command.vulkan_device().is_some() && !B::ACCEPTS_VULKAN_DEVICE {
        return Err(CommandError::VulkanDevice.into());
    }
    let adapter = Adapter::default();
    let device = B::device(command, &mut settings, &adapter)?;
    let role = match command {
        Command::Run(run) => run.role,
        Command::Serve(serve) => serve.role,
        Command::Worker(_) | Command::Migrate(_) | Command::Verify(_) | Command::Relay(_) => {
            Role::Alone
        }
    };
    Ok(Setup {
        device,
        settings,
        adapter,
        part: Part::Alone,
        role,
        described: None,
    })
}

/// `settings` as read, for the report, with the freed memory that `driver` keeps for `purpose` where its section leaves that to it.
fn told<B: Platform>(settings: &Settings, driver: &B::Driver, purpose: Purpose) -> Value {
    let mut told = settings.as_read();
    if let Some((section, kept)) = B::freed_kept(driver, purpose) {
        told[section]["freed_kept_mib"] = (kept >> 20).into();
    }
    told
}

/// Detect the tensor format after reading settings and binding the router's CPU, before starting a backend.
fn command_on<B: Platform, M, K: Linking, V>(
    command: &Command,
    hosted: Option<Hosted<'_>>,
    io: &mut Io<'_>,
    visit: V,
) -> Result<(), Failure>
where
    M: Configured,
    M::Forms: Forms<V, Checkpoint<Mmap>, Output = RunsIn<B, M>>,
{
    let model = command.model()?;
    let config = command.config();
    let overrides = match command {
        Command::Worker(worker) => &worker.overrides,
        _ => &model.overrides,
    };
    let Setup {
        device,
        mut settings,
        adapter,
        part,
        role,
        described,
    } = match hosted {
        None => as_told::<B>(command, &M::OFFERED)?,
        Some(Hosted::Leads(file, said)) => hosts::leading::<B, K>(file, said, &M::OFFERED)?,
        Some(Hosted::Works(file, said)) => hosts::working::<B>(file, said, &M::OFFERED)?,
    };
    let (said, mut files, link) = M::read(&mut settings)?;
    let writes = B::writes(device.driver()).into_iter();
    let writes = writes.map(|(name, path)| (name.to_owned(), path));
    files.writes.extend(writes);

    let mut unread = settings.unread();
    let mut as_read = told::<B>(&settings, device.driver(), M::OFFERED.loads.purpose());
    let mut adapters = Vec::new();
    if let (Some(described), Some(config)) = (described, config) {
        described.check(&settings, config)?;
        unread = described.unread(&settings);
        as_read = described.beside(as_read);
        files.extend(described.files);
        // Whatever the command line has for a role, which the file stands for.
        if role == Role::Lead {
            files.reads.append(&mut files.routing_reads);
        }
        files.reads.extend(overrides.file().map(Path::to_owned));
        adapters = described.adapters;
    }

    // Before the rank starts any thread, so that each it starts keeps off the router's CPU; only for a rank of a routed set.
    let routed = match &part {
        Part::Alone => role != Role::Alone && K::routed()?.is_some(),
        Part::Leads(pool) => pool.joined.is_some(),
        Part::Works(_) => true,
    };
    let affinity = if routed {
        kept_for_router(&link)?
    } else {
        Value::Null
    };
    let head = Head {
        family: M::OFFERED.family,
        role,
        folder: model.dir.clone(),
        settings: as_read,
        unread: unread.into(),
        files,
        link,
        affinity,
        adapter,
        adapters,
        plan: Plan::default(),
    };
    let tensors = mapped_of(model)?;
    let form = model.stored_as.as_deref();
    let (config, _) = tensors.config::<M>()?;
    let migrating;
    let options = if matches!(command, Command::Migrate(_) | Command::Verify(_)) {
        migrating = M::migrating(&config, &said.options);
        &migrating
    } else {
        &said.options
    };
    let runs = find_form::<M, M::Forms, _, _>(&tensors, (&config, options), form, visit)?;
    runs(command, tensors, said, device, part, &head, io)
}

/// `command`, for the model `M` on backend `B`, whose `tensors` are stored in format `Q`.
fn command_in<B: Platform, M: Commands<B, Q, K>, Q, K>(
    command: &Command,
    tensors: Mapped,
    told: Told<M>,
    device: Target<B>,
    part: Part,
    head: &Head,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    match command {
        Command::Run(run) => M::run(run, tensors, told, device, part, head, io),
        Command::Serve(serve) => M::serve(serve, tensors, told, device, part, head, io),
        Command::Worker(_) => Err(CommandError::Worker.into()),
        Command::Migrate(args) => M::migrate(args, Migration::Write, tensors, told, io),
        Command::Verify(args) => M::migrate(args, Migration::Verify, tensors, told, io),
        Command::Relay(_) => Err(CommandError::Relay.into()),
    }
}

/// `relay`: connects this rank's routed set, as `K` finds it, with the link settings `relay` gives, and forwards for the others until
/// every rank has closed or the set fails. Reads no model.
pub fn relay<K: Linking>(relay: &Overrides, io: &mut Io<'_>) -> Result<(), Failure> {
    let mut settings = relay.apply(Layers::new())?;
    let link = settings.section::<link::Tuning>()?;
    let (routed, opens) = routed_by::<K>(&link)?.ok_or(CommandError::Routed)?;
    routed.forwards_only()?;
    let affinity = kept_for_router(&link)?;
    let set = routed.connect_over(&opens)?;
    let router_cpus = set.router_cpus().map(<[usize]>::to_vec);
    set.relay()?;
    let relayed = json!({"relayed": true, "affinity": affinity, "router_cpus": router_cpus});
    writeln!(io.stdout, "{relayed}")?;
    Ok(())
}

/// A model's tensors, mapped: its folder's, and its folder of experts' if it names one.
pub type Mapped = Tensors<Checkpoint<Mmap>>;

/// The tensors of `dir`, mapped.
fn mapped(dir: &Path) -> Result<Checkpoint<Mmap>, Failure> {
    // SAFETY: nothing changes the model's files while the program runs; a run's outputs are checked not to be any of them.
    let mapped = unsafe { Checkpoint::map(dir) };
    mapped.map_err(|error| Failure::at(dir, error))
}

/// The tensors of `model`'s folder, and of its folder of experts if it names one.
fn mapped_of(model: &Model) -> Result<Mapped, Failure> {
    let tensors = Tensors::new(&model.dir, mapped(&model.dir)?);
    Ok(match &model.experts {
        Some(dir) => tensors.experts_from(dir, mapped(dir)?),
        None => tensors,
    })
}

/// The folder of a run's text files.
fn text_of<'a>(text: Option<&'a PathBuf>, model: &'a Model) -> &'a Path {
    text.map_or(&model.dir, PathBuf::as_path)
}

/// Runs `$run` from `$builder`, on the path its input takes; `chat` if the model has a chat format, else `tokenizer`.
macro_rules! paths {
    ($builder:expr, $run:expr, $head:expr, $io:expr, $text:ident) => {{
        let text = text_of($run.text.as_ref(), &$run.model);
        match $run.path() {
            TextPath::Chat => paths!(@chat $text, $builder, text, $run, $head, $io),
            TextPath::Raw => run::raw(|| Ok($head.plan.told($builder.with_tokenizer_from(text).build()?)), $run, $head, $io),
            TextPath::Ids { decoded } => {
                let defaults = Defaults::from_folder(text, Fallback::ConfigJson)?;
                if decoded {
                    run::ids(|| Ok($head.plan.told($builder.with_tokenizer_from(text).build()?)), $run, $head, $io, &defaults)
                } else {
                    run::ids(|| Ok($head.plan.told($builder.build()?)), $run, $head, $io, &defaults)
                }
            }
        }
    }};
    (@chat chat, $builder:expr, $text:expr, $run:expr, $head:expr, $io:expr) => {
        run::chat(|| Ok($head.plan.told($builder.with_text_from($text).build()?)), $run, $head, $io)
    };
    (@chat tokenizer, $builder:expr, $text:expr, $run:expr, $head:expr, $io:expr) => {
        Err(CommandError::Chat(Self::NAME).into())
    };
}

/// What makes backend `B`'s link for a rank of `role`; refused on a backend whose ranks run alone but over a routed set.
fn linked<B: Platform>(link: &link::Tuning, role: Role) -> Result<B::Link, Failure> {
    B::link(link).ok_or_else(|| CommandError::Link(role).into())
}

/// `run` and `serve` of the model `$model` on `$backend`, stored in the formats `$form`, its experts shared by a pool of devices. It has `$tables`
/// as [`routed`] says.
macro_rules! shared {
    ($model:ty, $backend:ty: $($form:ident),+; $tables:tt) => {
        $(shared!(@in $model, $backend, $form, $tables);)+
    };
    (@in $model:ty, $backend:ty, $form:ident, [$($tables:ident)?]) => {
        impl<K: Linking> Shared<$backend, $form, K> for $model {
            fn run_shared(
                run: &Run,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<$backend>,
                pool: Pool,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                shared!(@check $form, pool.others);
                let Told { options, tuning } = told;
                let (cache, guesser, placement) = tuning.experts.chosen();
                let placed = pool.placed(placement, head.plan.clone())?;
                let builder = routed!(@engine tensors.stored_as::<$form>(), device, options, tuning $(, $tables)?)
                    .with_experts(|experts| experts.cached_in(cache).guessed_by(guesser));
                let Pool { own, others, remote, joined, .. } = pool;
                let own = vec![OwnDevice; usize::from(own)];
                let shared = shared!(@pool $form, own, others);

                let Some(joined) = joined else {
                    let provider = shared.placed_by(placed);
                    let builder = builder.with_experts(|experts| experts.provided_by(provider));
                    return paths!(builder, run, head, io, chat);
                };
                let there: Vec<&RemoteDevice> = remote.iter().collect();
                let provider = shared.and(there).placed_by(placed);
                let builder = builder
                    .with_experts(|experts| experts.provided_by(provider))
                    .connecting(<$backend as Platform>::kinds(&head.link, K::opens()))
                    .joined_at(joined.listen)
                    .with_join_limit(joined.waits.join)
                    .with_connect_limit(joined.waits.connect);
                paths!(builder, run, head, io, chat)
            }

            fn serve_shared(
                serve: &Serve,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<$backend>,
                pool: Pool,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                shared!(@check $form, pool.others);
                let Told { options, tuning } = told;
                let (cache, guesser, placement) = tuning.experts.chosen();
                let placed = pool.placed(placement, head.plan.clone())?;
                let text = text_of(serve.text.as_ref(), &serve.model).to_path_buf();
                let format = <Self as HasText>::format(&text, Fallback::ConfigJson)?;
                let ends = format.defaults().end_ids().to_vec();
                let kinds = <$backend as Platform>::kinds(&head.link, K::opens());
                let plan = head.plan.clone();

                let builder = move || {
                    routed!(@engine tensors.stored_as::<$form>(), device, options, tuning $(, $tables)?)
                        .with_experts(|experts| experts.cached_in(cache).guessed_by(guesser))
                };
                let Pool { own, others, remote, joined, .. } = pool;
                let own = vec![OwnDevice; usize::from(own)];
                let shared = shared!(@pool $form, own, others);
                let Some(joined) = joined else {
                    let provider = shared.placed_by(placed);
                    return serve::serve(serve, head, io, format, move || {
                        serve::made(&ends, &text, || {
                            let builder = builder().with_experts(|experts| experts.provided_by(provider));
                            Ok(plan.told(builder.build()?))
                        })
                    });
                };
                serve::serve(serve, head, io, format, move || {
                    serve::made(&ends, &text, || {
                        let there: Vec<&RemoteDevice> = remote.iter().collect();
                        let provider = shared.and(there).placed_by(placed);
                        let builder = builder()
                            .with_experts(|experts| experts.provided_by(provider))
                            .connecting(kinds)
                            .joined_at(joined.listen)
                            .with_join_limit(joined.waits.join)
                            .with_connect_limit(joined.waits.connect);
                        Ok(plan.told(builder.build()?))
                    })
                })
            }
        }
    };
    // Those of the host, by their backends, which have to run experts of the format.
    (@pool $form:ident, $own:ident, $others:ident) => {{
        let pool = ExpertPool::over($own).and(provided($others.cpu));
        #[cfg(target_os = "macos")]
        let pool = pool.and(provided($others.metal));
        #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
        let pool = pool.and(provided($others.cuda));
        shared!(@affine $form, pool, $others)
    }};
    (@affine Affine, $pool:ident, $others:ident) => {{
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        let $pool = $pool.and(provided($others.vulkan));
        $pool
    }};
    (@affine Dense, $pool:ident, $others:ident) => { $pool };
    (@check Affine, $others:expr) => {};
    (@check Dense, $others:expr) => {
        if let Some((device, backend)) = $others.affine_only {
            return Err(ConfigError::ExpertFormat { device, backend }.into());
        }
    };
}

/// Workers that serve the experts of the model `$model`, stored in the formats `$form`, from several devices.
macro_rules! serves_each {
    ($model:ty: $($form:ident),+) => {
        $(serves_each!(@in $model, $form);)+
    };
    (@in $model:ty, $form:ident) => {
        impl ServesEach<$form> for $model {
            fn start_each<O: OpensRdma>(
                worker: Worker<Idle, Copied<O>>,
                on: Others,
                experts: impl Fn(AnyCache, Lookahead) -> Kept<Self, $form>,
                ended: impl FnMut(SessionEnded<Vec<ServiceDid>>) + Send + 'static,
                join: Join,
            ) -> Result<WorkerHandle, Failure> {
                shared!(@check $form, on);
                let worker = worker.serving_each(served(on.cpu, &experts));
                #[cfg(target_os = "macos")]
                let worker = worker.serving_each(served(on.metal, &experts));
                #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
                let worker = worker.serving_each(served(on.cuda, &experts));
                let worker = serves_each!(@affine $form, worker, on, experts);
                Ok(worker.on_session_ended(ended).start(join)?)
            }
        }
    };
    (@affine Affine, $worker:ident, $on:ident, $experts:ident) => {{
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        let $worker = $worker.serving_each(served($on.vulkan, &$experts));
        $worker
    }};
    (@affine Dense, $worker:ident, $on:ident, $experts:ident) => { $worker };
}

/// A model with routed experts, a chat format and a migration, on any backend the builder builds it on: alone, and, where the
/// backend's ranks connect by a link, leading or helping over it. Its family's options are as the section `$options` says, and it has `$tables`
/// if any part of it reads them.
macro_rules! routed {
    ($model:ty, [$($options:ty)?], [$($tables:ident)?]) => {
        impl<B: Platform, K: Linking> Visit<$model> for Helper<B, K>
        where
            Helper<B, K, $model>: VisitForm<Affine, Output = RunsIn<B, $model>>,
        {
            type Output = Runs;

            fn visit(self) -> Runs {
                |command, hosted, io| command_on::<B, $model, K, _>(command, hosted, io, Helper::<B, K, $model>(PhantomData))
            }
        }

        impl<B: Platform, K: Linking> Visit<$model> for Working<B, K>
        where
            Working<B, K, $model>: VisitForm<Dense, Output = RunsIn<B, $model>>
                + VisitForm<Affine, Output = RunsIn<B, $model>>,
        {
            type Output = Runs;

            fn visit(self) -> Runs {
                |command, hosted, io| command_on::<B, $model, K, _>(command, hosted, io, Working::<B, K, $model>(PhantomData))
            }
        }

        serves_each!($model: Dense, Affine);
        shared!($model, cpu::Backend: Dense, Affine; [$($tables)?]);
        #[cfg(target_os = "macos")]
        shared!($model, rheon::metal::Backend: Dense, Affine; [$($tables)?]);
        #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
        shared!($model, rheon::cuda::Backend: Dense, Affine; [$($tables)?]);
        #[cfg(all(target_os = "linux", feature = "backend-vulkan"))]
        shared!($model, rheon::vulkan::Backend: Dense, Affine; [$($tables)?]);

        impl Configured for $model {
            type Tuning = RoutedTuning;

            fn read(settings: &mut Settings) -> Result<(Told<Self>, Files, link::Tuning), Failure> {
                let options = options!(settings $(, $options)?);
                let tuning = RoutedTuning {
                    engine: settings.section()?,
                    agreement: settings.section()?,
                    tables: tables!(settings $(, $tables)?),
                    // Whatever the command, so that one file serves every one.
                    migrate: settings.section()?,
                    experts: ExpertTuning::read(settings)?,
                };
                let files = tuning.experts.files();
                Ok((Told { options, tuning }, files, settings.section()?))
            }
        }

        impl<B, Q, K: Linking> Commands<B, Q, K> for $model
        where
            B: Platform + Blocks + RoutedBackend<<Self as ExpertSource<Q>>::Experts>,
            Q: FromFiles,
            Self: LoadRouted<B, Q> + MigrateExperts<Q> + Shared<B, Q, K>,
            <RoutedModel<B, Self, Q, Checkpoint<Mmap>, AnyCache> as Architecture<B>>::State: SequenceState,
            <<RoutedModel<B, Self, Q, Checkpoint<Mmap>, AnyCache> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
            <<Self as ExpertSource<Q>>::Experts as Experts>::By:
                RunsExperts<B, <Self as ExpertSource<Q>>::Experts>,
            Slot: ChoosingOn<B>,
            RoutedEngine<B, Self, Q, Checkpoint<Mmap>, (), AnyCache, Lookahead>: Timing,
            RoutedEngine<B, Self, Q, Checkpoint<Mmap>, LinkedTo<B, <B::Link as MakeRequesting<B>>::Link>, AnyCache, Lookahead>: Timing,
            RoutedEngine<B, Self, Q, Checkpoint<Mmap>, LinkedTo<B, RoutedOf<K>>, AnyCache, Lookahead>: Timing,
        {
            fn run(
                run: &Run,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<B>,
                part: Part,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if let Part::Leads(pool) = part {
                    return Self::run_shared(run, tensors, told, device, *pool, head, io);
                }
                let tensors = tensors.stored_as::<Q>();
                let Told { options, tuning } = told;
                let (cache, guesser, placed) = tuning.experts.chosen();
                let worker = |tensors, options, cache, guesser| {
                    let experts = ServedExperts::of_model::<Self>(tensors)
                        .with_options(|_| options)
                        .cached_in(cache)
                        .guessed_by(guesser);
                    Worker::on(&device.host()).serving(&device, tuning.agreement.tune_served(experts))
                };
                let builder = |tensors, options, cache, guesser| {
                    routed!(@engine tensors, device, options, tuning $(, $tables)?)
                        .with_experts(|experts| experts.cached_in(cache).guessed_by(guesser))
                };
                if run.role == Role::Alone {
                    placed.check(&[Who::from(&device)])?;
                }
                let routed = if run.role == Role::Alone { None } else { routed_by::<K>(&head.link)? };
                match (run.role, routed) {
                    (Role::Alone, _) => paths!(builder(tensors, options, cache, guesser), run, head, io, chat),
                    (Role::Lead, Some((routed, opens))) => {
                        let links = RoutedRdma::peers_by(routed, opens);
                        let provider = LinkedExperts::over(links).placed_by(placed);
                        let builder = builder(tensors, options, cache, guesser).with_experts(|experts| experts.provided_by(provider));
                        paths!(builder, run, head, io, chat)
                    }
                    (Role::Lead, None) => {
                        let provider = LinkedExperts::over(linked::<B>(&head.link, run.role)?).placed_by(placed);
                        let builder = builder(tensors, options, cache, guesser).with_experts(|experts| experts.provided_by(provider));
                        paths!(builder, run, head, io, chat)
                    }
                    (Role::Helper, Some((routed, opens))) => {
                        let link = serving_peer(routed, opens)?;
                        let report = run::helper_report(run, &head.files)?;
                        let served = worker(tensors, options, cache, guesser).run_over(link)?;
                        run::helped(&served, report, head, head.adapter.get().cloned(), io)
                    }
                    (Role::Helper, None) => {
                        let link = linked::<B>(&head.link, run.role)?;
                        let report = run::helper_report(run, &head.files)?;
                        let served = worker(tensors, options, cache, guesser).run_over(link)?;
                        run::helped(&served, report, head, head.adapter.get().cloned(), io)
                    }
                }
            }

            fn serve(
                serve: &Serve,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<B>,
                part: Part,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if let Part::Leads(pool) = part {
                    return Self::serve_shared(serve, tensors, told, device, *pool, head, io);
                }
                let Told { options, tuning } = told;
                let (cache, guesser, placed) = tuning.experts.chosen();
                if serve.role == Role::Alone {
                    placed.check(&[Who::from(&device)])?;
                }
                let text = text_of(serve.text.as_ref(), &serve.model).to_path_buf();
                let format = <Self as HasText>::format(&text, Fallback::ConfigJson)?;
                let ends = format.defaults().end_ids().to_vec();
                let routed = if serve.role == Role::Lead { routed_by::<K>(&head.link)? } else { None };
                if let Some((routed, opens)) = routed {
                    let links = RoutedRdma::peers_by(routed, opens);
                    return serve::serve(serve, head, io, format, move || {
                        serve::made(&ends, &text, || {
                            Ok(routed!(@engine tensors.stored_as::<Q>(), device, options, tuning $(, $tables)?)
                                .with_experts(|experts| {
                                    let provider = LinkedExperts::over(links).placed_by(placed);
                                    experts.cached_in(cache).guessed_by(guesser).provided_by(provider)
                                })
                                .build()?)
                        })
                    });
                }
                let link = (serve.role == Role::Lead).then(|| B::link(&head.link)).flatten();
                match (serve.role, link) {
                    (Role::Lead, Some(link)) => serve::serve(serve, head, io, format, move || {
                        serve::made(&ends, &text, || {
                            Ok(routed!(@engine tensors.stored_as::<Q>(), device, options, tuning $(, $tables)?)
                                .with_experts(|experts| {
                                    let provider = LinkedExperts::over(link).placed_by(placed);
                                    experts.cached_in(cache).guessed_by(guesser).provided_by(provider)
                                })
                                .build()?)
                        })
                    }),
                    (Role::Alone, _) => serve::serve(serve, head, io, format, move || {
                        serve::made(&ends, &text, || {
                            Ok(routed!(@engine tensors.stored_as::<Q>(), device, options, tuning $(, $tables)?)
                                .with_experts(|experts| experts.cached_in(cache).guessed_by(guesser))
                                .build()?)
                        })
                    }),
                    (Role::Lead | Role::Helper, _) => Err(CommandError::Serve(serve.role).into()),
                }
            }

            fn migrate(
                migrate: &Migrate,
                operation: Migration,
                tensors: Mapped,
                told: Told<Self>,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                let options = &told.options;
                let settings = &told.tuning.migrate.into();
                let opened = tensors.stored_as::<Q>();
                let done = if matches!(operation, Migration::Verify) {
                    let manifest = <Self as MigrateExperts<Q>>::verify(&opened, options, settings, &migrate.to)?;
                    json!({"verified": manifest.experts.len()})
                } else {
                    let manifest = <Self as MigrateExperts<Q>>::migrate(&opened, options, settings, &migrate.to, None)?;
                    json!({"migrated": manifest.experts.len(), "shards": manifest.shards.len(),
                        "weights": manifest.model.as_ref().map(|model| model.weights.len())})
                };
                writeln!(io.stdout, "{done}")?;
                Ok(())
            }
        }
    };
    (@engine $tensors:expr, $device:expr, $options:expr, $tuning:expr $(, $tables:ident)?) => {{
        let builder = Engine::for_model::<Self>()
            .with_tensors($tensors)
            .on(&$device)
            .with_options(|_| $options);
        let builder = $tuning.agreement.tune($tuning.engine.tune(builder));
        $(let builder = builder.with_tables($tuning.$tables.unwrap_or_default().tables());)?
        builder
    }};
}

/// The options that `$settings` say of a model, by the section `$section`, if its family has any.
macro_rules! options {
    ($settings:expr, $section:ty) => {
        $settings.section::<$section>()?.options()
    };
    ($settings:expr) => {
        ()
    };
}

/// What `$settings` say of the tables of a model that may have them.
macro_rules! tables {
    ($settings:expr, tables) => {
        Some($settings.section()?)
    };
    ($settings:expr) => {
        None
    };
}

/// A dense model, with a chat format (`chat`) or a tokenizer alone (`tokenizer`), on any backend the builder builds it on: alone
/// only, with no experts to migrate. Its family's options are as the section `$options` says.
macro_rules! dense {
    ($model:ty, $text:ident, [$($options:ty)?]) => {
        impl<B, K> Visit<$model> for Helper<B, K> {
            type Output = Runs;

            fn visit(self) -> Runs {
                |_, _, _| Err(dense_alone(<$model>::NAME, Role::Helper))
            }
        }

        impl<B, K> Visit<$model> for Working<B, K> {
            type Output = Runs;

            fn visit(self) -> Runs {
                |_, _, _| Err(dense_alone(<$model>::NAME, Role::Helper))
            }
        }

        impl Configured for $model {
            type Tuning = engine::Tuning;

            fn read(settings: &mut Settings) -> Result<(Told<Self>, Files, link::Tuning), Failure> {
                let told = Told {
                    options: options!(settings $(, $options)?),
                    tuning: settings.section()?,
                };
                Ok((told, Files::default(), link::Tuning::default()))
            }
        }

        impl<B, Q, K> Commands<B, Q, K> for $model
        where
            B: Platform + BestTokens + ReadBack,
            Q: FromFiles,
            Self: LoadDense<B, Q>,
            <<Self as LoadDense<B, Q>>::Model as Architecture<B>>::State: SequenceState,
            <<<Self as LoadDense<B, Q>>::Model as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
            Slot: ChoosingOn<B>,
            DenseEngine<B, Self, Q>: Timing,
        {
            fn run(
                run: &Run,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<B>,
                _: Part,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if run.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, run.role));
                }
                let builder = dense!(@engine tensors.stored_as::<Q>(), device, told);
                paths!(builder, run, head, io, $text)
            }

            fn serve(
                serve: &Serve,
                tensors: Mapped,
                told: Told<Self>,
                device: Target<B>,
                _: Part,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if serve.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, serve.role));
                }
                dense!(@serve $text, Q, serve, tensors, told, device, head, io)
            }

            fn migrate(
                _: &Migrate,
                _: Migration,
                _: Mapped,
                _: Told<Self>,
                _: &mut Io<'_>,
            ) -> Result<(), Failure> {
                Err(CommandError::Migrate(Self::NAME).into())
            }
        }
    };
    (@engine $tensors:expr, $device:expr, $told:expr) => {{
        let Told { options, tuning } = $told;
        let builder = Engine::for_model::<Self>()
            .with_tensors($tensors)
            .on(&$device)
            .with_options(|_| options);
        tuning.tune(builder)
    }};
    (@serve chat, $q:ty, $serve:expr, $tensors:expr, $told:expr, $device:expr, $head:expr, $io:expr) => {{
        let text = text_of($serve.text.as_ref(), &$serve.model).to_path_buf();
        let format = <Self as HasText>::format(&text, Fallback::ConfigJson)?;
        let ends = format.defaults().end_ids().to_vec();
        let (tensors, told) = ($tensors, $told);
        serve::serve($serve, $head, $io, format, move || {
            serve::made(&ends, &text, || {
                Ok(dense!(@engine tensors.stored_as::<$q>(), $device, told).build()?)
            })
        })
    }};
    (@serve tokenizer, $q:ty, $serve:expr, $tensors:expr, $told:expr, $device:expr, $head:expr, $io:expr) => {{
        let _ = ($serve, $tensors, $told, $device, $head, $io);
        Err(CommandError::Format(Self::NAME).into())
    }};
}

/// Why a dense model refuses `role`.
fn dense_alone(model: &'static str, role: Role) -> Failure {
    CommandError::Dense(model, role).into()
}

/// The program's models, named once: for each, the section of its family's options, if it has any, and `tables` if it reads any; how it loads (`routed` or `dense`), its text (`chat`, or `tokenizer` alone),
/// `migrates` if it migrates its experts, the formats its tensors are read in, in order, and its preset, if it has one, with what that
/// adds on Metal. Makes the list detection reads ([`Models`]), what it says of each ([`Listed`]), and each
/// one's commands on any backend the builder builds it on.
macro_rules! models {
    ($($model:ident $(($options:ty $(, $tables:ident)?))?: $loads:ident, $text:ident $(, $migrates:ident)?, [$($form:ty),+] $(=> $preset:path $(, metal $metal:path)?)?;)+) => {
        /// The models the program offers, as detection reads them.
        pub type Models = ($($model,)+);

        $(
            impl Listed for $model {
                type Forms = ($($form,)+);
                const OFFERED: Offered = Offered {
                    family: <<Self as family::Model>::Family as Family>::NAME,
                    loads: models!(@loads $loads),
                    text: models!(@text $text),
                    migrates: models!(@migrates $($migrates)?),
                    preset: models!(@preset $($preset)?),
                    on_metal: models!(@preset $($($metal)?)?),
                };
            }

            models!(@commands $model [$($options)?] [$($($tables)?)?]: $loads, $text $(, $migrates)?);
        )+
    };
    (@loads routed) => { Loads::Routed };
    (@loads dense) => { Loads::Dense };
    (@text chat) => { Text::Chat };
    (@text tokenizer) => { Text::Tokenizer };
    (@migrates migrates) => { true };
    (@migrates) => { false };
    (@preset $preset:path) => { Some($preset) };
    (@preset) => { None };
    (@commands $model:ident $options:tt $tables:tt: routed, chat, migrates) => { routed!($model, $options, $tables); };
    (@commands $model:ident $options:tt []: dense, $text:ident) => { dense!($model, $text, $options); };
}

models! {
    Glm5(glm5::Tuning): routed, chat, migrates, [Dense, Affine] => presets::GLM5_FLASH, metal presets::GLM5_FLASH_ON_METAL;
    Qwen4Moe(qwen4::Tuning, tables): routed, chat, migrates, [Dense, Affine] => presets::QWEN4, metal presets::QWEN4_ON_METAL;
    Qwen4(qwen4::Tuning): dense, chat, [Dense, Affine] => presets::QWEN4_DENSE, metal presets::QWEN4_DENSE_ON_METAL;
    Llama: dense, tokenizer, [Dense, Affine];
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use rheon::{cpu, metal};

    use super::*;

    /// The report has the freed memory that is kept, also where nobody said how much.
    #[test]
    fn a_report_says_what_the_driver_keeps() {
        for (purpose, change, kept) in [
            (Purpose::Model, None, 0),
            (Purpose::Experts, None, 1024),
            (Purpose::Experts, Some("metal.freed_kept_mib=0"), 0),
        ] {
            let layers = change.map_or(Ok(Layers::new()), |change| Layers::new().change(change));
            let mut settings = layers.unwrap().settings().unwrap();
            let device = on::<metal::Backend>(&mut settings);

            let told = told::<metal::Backend>(&settings, device.driver(), purpose);
            assert_eq!(
                told["metal"]["freed_kept_mib"], kept,
                "{purpose:?} {change:?}"
            );
        }
    }

    /// The device that `B` runs on, as `settings` tune it.
    fn on<B: Platform>(settings: &mut Settings) -> Target<B> {
        let command = Command::Relay(Overrides::default());
        B::device(&command, settings, &Adapter::default()).unwrap()
    }

    /// What `offered` runs with on `B`, and what is left once `B` has read its own.
    fn driver<B: Platform>(offered: &Offered) -> (B::Driver, Vec<String>) {
        let mut settings = settings_on::<B>(offered, &Overrides::default()).unwrap();
        let device = on::<B>(&mut settings);
        (device.driver().clone(), settings.unread())
    }

    /// Whoever runs a model on another backend isn't told of values that they didn't write.
    #[test]
    fn a_preset_says_what_is_metals_only_on_metal() {
        for (offered, decoded_from) in [
            (Glm5::OFFERED, None),
            (Qwen4Moe::OFFERED, Some(32)),
            (Qwen4::OFFERED, None),
        ] {
            let (gpu, on_metal) = driver::<metal::Backend>(&offered);
            assert_eq!(gpu.keepalive(), Some(metal::Awake::LAUNCH), "{offered:?}");
            assert_eq!(gpu.escaped_decoded_from(), decoded_from, "{offered:?}");
            assert!(!on_metal.contains(&"metal".to_owned()), "{offered:?}");

            let (_, on_cpu) = driver::<cpu::Backend>(&offered);
            assert!(!on_cpu.contains(&"metal".to_owned()), "{offered:?}");
        }
    }
}
