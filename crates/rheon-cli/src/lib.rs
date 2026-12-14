//! rheon, the program: a model's folder, text in and out (`run`); serving it (`serve`); migrating its experts (`migrate`, `verify`).
//!
//! Its adapters are named once, in a list that says what each has; a folder's is detected from its `config.json`, or named with
//! `--family`; each command is the whole of it for that adapter, on any backend the builder builds it on.

use std::{
    io::{Read, Write},
    marker::PhantomData,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
};

use rheon::{
    Architecture, Engine, Experts, ReadBack, SequenceState,
    builder::{
        DenseEngine, Prepare, Requesting, RoutedBackend, RoutedEngine, RoutedModel, ServingLink,
        Slot, Unlinked,
        detect::{self, Visit},
        sections::{HostSettings, LinkSettings},
        text::HasText,
    },
    chat::{Defaults, Format as _},
    cpu,
    family::{Family, Folder, LoadDense, LoadRouted, Migrate as MigrateExperts},
    layers::{
        base::{BestTokens, ChoosingOn},
        moe::RunsExperts,
    },
    safetensors::{Checkpoint, Mmap},
    timed::Timing,
};
use rheon_arch_glm5::family::Glm5;
use rheon_arch_llama::family::Llama;
use rheon_arch_qwen4::family::{Qwen4, Qwen4Dense};
use serde_json::{Value, json};
use tokio::sync::oneshot;

pub mod args;
mod conversation;
pub mod run;
mod serve;
pub mod tok;

use args::{Command, Migrate, Model, Role, Run, Serve};
use run::TextPath;

/// A failure, as the program reports it.
pub type Failure = Box<dyn std::error::Error + Send + Sync>;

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
    /// Paths of the settings that nothing read.
    pub unread: Value,
    /// The files the settings name, beside the model's.
    pub files: Files,
}

/// The files a family's settings name: folders the engine reads, and files it writes itself.
#[derive(Debug, Default)]
pub struct Files {
    /// Folders it reads, such as the store's sources.
    pub reads: Vec<PathBuf>,
    /// Files it writes, by their settings, such as the store's recording.
    pub writes: Vec<(&'static str, PathBuf)>,
}

impl Files {
    /// The files it writes, by name and path.
    fn kept(&self) -> Vec<(&'static str, &Path)> {
        (self.writes.iter())
            .map(|(name, path)| (*name, path.as_path()))
            .collect()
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
        if let (Value::Object(report), Value::Object(rest)) = (&mut report, rest) {
            report.extend(rest);
        }
        report
    }
}

/// A backend the program runs on.
pub trait Platform: Prepare + Sized + 'static {
    /// The link its ranks connect by; none for a backend whose ranks run alone.
    type Link: Requesting<Self> + ServingLink<Self>;

    /// The backend.
    fn make() -> rheon::Result<Self>;

    /// What makes the link, for the builder's `routing` and `serving`; `asks` says whether this end sends requests. None for a
    /// backend whose ranks run alone.
    fn connect(
        asks: bool,
    ) -> Option<impl FnOnce(&Arc<Self>, &LinkSettings) -> rheon::Result<Self::Link> + Send>;

    /// The files it writes itself, as `host` says, by their settings.
    fn writes(host: &HostSettings) -> Vec<(&'static str, PathBuf)> {
        let _ = host;
        Vec::new()
    }
}

impl Platform for cpu::Backend {
    type Link = Unlinked;

    fn make() -> rheon::Result<Self> {
        Ok(Self::new())
    }

    fn connect(
        _: bool,
    ) -> Option<impl FnOnce(&Arc<Self>, &LinkSettings) -> rheon::Result<Self::Link> + Send> {
        None::<fn(&Arc<Self>, &LinkSettings) -> rheon::Result<Unlinked>>
    }
}

#[cfg(target_os = "macos")]
impl Platform for rheon::metal::Backend {
    type Link = rheon::builder::metal::Link;

    fn make() -> rheon::Result<Self> {
        Self::new()
    }

    fn connect(
        asks: bool,
    ) -> Option<impl FnOnce(&Arc<Self>, &LinkSettings) -> rheon::Result<Self::Link> + Send> {
        Some(rheon::builder::metal::connect(asks))
    }

    fn writes(host: &HostSettings) -> Vec<(&'static str, PathBuf)> {
        (host.gpu_times.clone())
            .map(|path| ("host.gpu_times", path))
            .into_iter()
            .collect()
    }
}

/// The commands, for an adapter on backend `B`.
pub trait Commands<B>: Family {
    /// The files its settings name.
    fn files(settings: &Self::Settings) -> Files;

    /// `run`.
    fn run(
        run: &Run,
        settings: Self::Settings,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `serve`.
    fn serve(
        serve: &Serve,
        settings: Self::Settings,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `migrate` or `verify`.
    fn migrate(
        migrate: &Migrate,
        settings: &Self::Settings,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;
}

impl Command {
    /// The model it names.
    pub const fn model(&self) -> &Model {
        match self {
            Self::Run(run) => &run.model,
            Self::Serve(serve) => &serve.model,
            Self::Migrate(migrate) => &migrate.model,
        }
    }
}

/// How an adapter loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loads {
    /// With routed experts.
    Routed,
    /// Dense.
    Dense,
}

/// The text an adapter's files give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Text {
    /// A chat format.
    Chat,
    /// A tokenizer only.
    Tokenizer,
}

/// What the program's list says of an adapter.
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
}

/// An adapter of the program's list.
pub trait Listed: Family {
    /// What the list says of it.
    const OFFERED: Offered;
}

/// What the list says of the adapter it visits.
struct Which;

impl<F: Listed> Visit<F> for Which {
    type Output = Offered;

    fn visit(self) -> Offered {
        F::OFFERED
    }
}

/// The adapter of `command`'s model, detected or as named.
pub fn family_of(command: &Command) -> Result<Offered, Failure> {
    let model = command.model();
    let family = model.family.as_deref();
    Ok(detect::detect::<Adapters, _>(&model.dir, family, Which)?)
}

/// A command for one adapter on one backend.
pub type Runs = fn(&Command, &mut Io<'_>) -> Result<(), Failure>;

/// The command of the adapter it visits, on backend `B`.
pub struct On<B>(PhantomData<fn() -> B>);

impl<B, F: Commands<B>> Visit<F> for On<B> {
    type Output = Runs;

    fn visit(self) -> Runs {
        command_on::<B, F>
    }
}

/// Runs `command` on backend `B`, for the adapter of the program's list that its model is. `B` has every listed adapter's commands.
pub fn main_on<B>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    Adapters: detect::Adapters<On<B>, Output = Runs>,
{
    let model = command.model();
    let family = model.family.as_deref();
    let runs = detect::detect::<Adapters, _>(&model.dir, family, On::<B>(PhantomData))?;
    runs(command, io)
}

/// `command`, for adapter `F` on backend `B`.
fn command_on<B, F: Commands<B>>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure> {
    let model = command.model();
    let mut layers = F::layers();
    if let Some(file) = &model.settings {
        layers = layers.file(file);
    }
    for change in &model.changes {
        layers = layers.change(change)?;
    }
    let read = F::settings(layers)?;
    let role = match command {
        Command::Run(run) => run.role,
        Command::Serve(serve) => serve.role,
        Command::Migrate(_) => Role::Alone,
    };
    let head = Head {
        family: F::NAME,
        role,
        folder: model.dir.clone(),
        settings: serde_json::to_value(&read.settings)?,
        unread: serde_json::to_value(&read.unread)?,
        files: F::files(&read.settings),
    };
    match command {
        Command::Run(run) => F::run(run, read.settings, &head, io),
        Command::Serve(serve) => F::serve(serve, read.settings, &head, io),
        Command::Migrate(migrate) => F::migrate(migrate, &read.settings, io),
    }
}

/// A model's tensors, mapped: its folder's, and its folder of experts' if it names one.
pub type Tensors = (Checkpoint<Mmap>, Option<Checkpoint<Mmap>>);

/// The tensors of `dir`, mapped.
fn mapped(dir: &Path) -> Result<Checkpoint<Mmap>, Failure> {
    // SAFETY: nothing changes the model's files while the program runs; a run's outputs are checked not to be any of them.
    let mapped = unsafe { Checkpoint::map(dir) };
    mapped.map_err(|error| format!("{}: {error}", dir.display()).into())
}

/// The tensors of `model`'s folder, and of its folder of experts if it names one.
fn tensors(model: &Model) -> Result<Tensors, Failure> {
    Ok((
        mapped(&model.dir)?,
        model.experts.as_deref().map(mapped).transpose()?,
    ))
}

/// `model`'s folder, of `tensors`.
fn folder<'a>(model: &'a Model, (tensors, experts): &'a Tensors) -> Folder<'a, Checkpoint<Mmap>> {
    Folder {
        experts: model.experts.as_deref().zip(experts.as_ref()),
        ..Folder::new(&model.dir, tensors)
    }
}

/// The folder of a run's text files.
fn text_of<'a>(text: Option<&'a PathBuf>, model: &'a Model) -> &'a Path {
    text.map_or(&model.dir, PathBuf::as_path)
}

/// `model`'s folders, for an engine made on a thread of its own.
fn owned(model: &Model) -> Model {
    Model {
        dir: model.dir.clone(),
        experts: model.experts.clone(),
        ..Model::default()
    }
}

/// Runs `$run` from `$builder`, on the path its input takes; `chat` if the adapter has a chat format, else `tokenizer`.
macro_rules! paths {
    ($builder:expr, $run:expr, $head:expr, $io:expr, $text:ident) => {{
        let text = text_of($run.text.as_ref(), &$run.model);
        match $run.path() {
            TextPath::Chat => paths!(@chat $text, $builder, text, $run, $head, $io),
            TextPath::Raw => run::raw(|| Ok($builder.with_tokenizer_from(text).build()?), $run, $head, $io),
            TextPath::Ids { decoded } => {
                let defaults = Defaults::from_folder(text)?;
                if decoded {
                    run::ids(|| Ok($builder.with_tokenizer_from(text).build()?), $run, $head, $io, &defaults)
                } else {
                    run::ids(|| Ok($builder.build()?), $run, $head, $io, &defaults)
                }
            }
        }
    }};
    (@chat chat, $builder:expr, $text:expr, $run:expr, $head:expr, $io:expr) => {
        run::chat(|| Ok($builder.with_text_from($text).build()?), $run, $head, $io)
    };
    (@chat tokenizer, $builder:expr, $text:expr, $run:expr, $head:expr, $io:expr) => {
        Err(format!("{} has no chat format: --raw reads a prompt through its tokenizer, and --input-tokens reads ids", Self::NAME).into())
    };
}

/// What makes backend `B`'s link for a rank of `role`, which asks if `asks`; refused on a backend whose ranks run alone.
fn linked<B: Platform>(
    role: Role,
    asks: bool,
) -> Result<impl FnOnce(&Arc<B>, &LinkSettings) -> rheon::Result<B::Link>, Failure> {
    B::connect(asks).ok_or_else(|| {
        format!(
            "a {} rank runs alone on this backend: lead and helper link hosts on Metal",
            role.name()
        )
        .into()
    })
}

/// An adapter with routed experts, a chat format and a migration, on any backend the builder builds it on: alone, and, where the
/// backend's ranks connect by a link, leading or helping over it.
macro_rules! routed {
    ($family:ty) => {
        impl<B> Commands<B> for $family
        where
            B: Platform + RoutedBackend<<Self as LoadRouted<B>>::Experts>,
            Self: LoadRouted<B>,
            <RoutedModel<B, Self> as Architecture<B>>::State: SequenceState,
            <<RoutedModel<B, Self> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
            <<Self as LoadRouted<B>>::Experts as Experts>::By: RunsExperts<B, <Self as LoadRouted<B>>::Experts>,
            Slot: ChoosingOn<B>,
            RoutedEngine<B, Self, Unlinked>: Timing,
            RoutedEngine<B, Self, B::Link>: Timing,
        {
            fn files(settings: &Self::Settings) -> Files {
                let store = <Self as LoadRouted<B>>::store(settings);
                let record = store.record.clone().map(|path| ("store.record", path));
                let written = B::writes(Self::host(settings));
                Files {
                    reads: store.sources.clone(),
                    writes: record.into_iter().chain(written).collect(),
                }
            }

            fn run(run: &Run, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                let tensors = tensors(&run.model)?;
                let builder = Engine::builder()
                    .with_backend(B::make()?)
                    .with_model::<Self, _>(folder(&run.model, &tensors))
                    .with_settings(settings);
                match run.role {
                    Role::Alone => paths!(builder, run, head, io, chat),
                    Role::Lead => {
                        let builder = builder.routing(linked::<B>(run.role, true)?);
                        paths!(builder, run, head, io, chat)
                    }
                    Role::Helper => {
                        let connect = linked::<B>(run.role, false)?;
                        let report = run::helper_report(run, &head.files)?;
                        let served = builder.serving(connect).serve_experts()?;
                        run::helped(&served, report, head, io)
                    }
                }
            }

            fn serve(serve: &Serve, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                let text = text_of(serve.text.as_ref(), &serve.model).to_path_buf();
                let format = <Self as HasText>::format(&text)?;
                let (model, ends) = (owned(&serve.model), format.defaults().ends.clone());
                let connect = (serve.role == Role::Lead).then(|| B::connect(true)).flatten();
                match (serve.role, connect) {
                    (Role::Lead, Some(connect)) => serve::serve(serve, head, io, format, move || {
                        serve::made(tensors(&model)?, &ends, &text, |tensors| {
                            Ok(Engine::builder()
                                .with_backend(B::make()?)
                                .with_model::<Self, _>(folder(&model, tensors))
                                .with_settings(settings)
                                .routing(connect)
                                .build()?)
                        })
                    }),
                    (Role::Alone, _) => serve::serve(serve, head, io, format, move || {
                        serve::made(tensors(&model)?, &ends, &text, |tensors| {
                            Ok(Engine::builder()
                                .with_backend(B::make()?)
                                .with_model::<Self, _>(folder(&model, tensors))
                                .with_settings(settings)
                                .build()?)
                        })
                    }),
                    (Role::Lead | Role::Helper, _) => Err(format!(
                        "a {} rank doesn't serve on this backend",
                        serve.role.name()
                    )
                    .into()),
                }
            }

            fn migrate(migrate: &Migrate, settings: &Self::Settings, io: &mut Io<'_>) -> Result<(), Failure> {
                let tensors = tensors(&migrate.model)?;
                let folder = folder(&migrate.model, &tensors);
                let done = if migrate.verify {
                    let manifest = <Self as MigrateExperts>::verify(&folder, settings, &migrate.to)?;
                    json!({"verified": manifest.experts.len()})
                } else {
                    let manifest = <Self as MigrateExperts>::migrate(&folder, settings, &migrate.to, None)?;
                    json!({"migrated": manifest.experts.len(), "shards": manifest.shards.len(),
                        "weights": manifest.model.as_ref().map(|model| model.weights.len())})
                };
                writeln!(io.stdout, "{done}")?;
                Ok(())
            }
        }
    };
}

/// A dense adapter, with a chat format (`chat`) or a tokenizer alone (`tokenizer`), on any backend the builder builds it on: alone
/// only, with no experts to migrate.
macro_rules! dense {
    ($family:ty, $text:ident) => {
        impl<B> Commands<B> for $family
        where
            B: Platform + BestTokens + ReadBack,
            Self: LoadDense<B>,
            <<Self as LoadDense<B>>::Model as Architecture<B>>::State: SequenceState,
            <<<Self as LoadDense<B>>::Model as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
            Slot: ChoosingOn<B>,
            DenseEngine<B, Self>: Timing,
        {
            fn files(settings: &Self::Settings) -> Files {
                Files {
                    reads: Vec::new(),
                    writes: B::writes(Self::host(settings)),
                }
            }

            fn run(run: &Run, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                if run.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, run.role));
                }
                let tensors = tensors(&run.model)?;
                let builder = Engine::builder()
                    .with_backend(B::make()?)
                    .with_model::<Self, _>(folder(&run.model, &tensors))
                    .with_settings(settings);
                paths!(builder, run, head, io, $text)
            }

            fn serve(serve: &Serve, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                if serve.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, serve.role));
                }
                dense!(@serve $text, serve, settings, head, io)
            }

            fn migrate(_: &Migrate, _: &Self::Settings, _: &mut Io<'_>) -> Result<(), Failure> {
                Err(format!("{} is dense: it has no routed experts to migrate", Self::NAME).into())
            }
        }
    };
    (@serve chat, $serve:expr, $settings:expr, $head:expr, $io:expr) => {{
        let text = text_of($serve.text.as_ref(), &$serve.model).to_path_buf();
        let format = <Self as HasText>::format(&text)?;
        let (model, ends) = (owned(&$serve.model), format.defaults().ends.clone());
        let settings = $settings;
        serve::serve($serve, $head, $io, format, move || {
            serve::made(tensors(&model)?, &ends, &text, |tensors| {
                Ok(Engine::builder()
                    .with_backend(B::make()?)
                    .with_model::<Self, _>(folder(&model, tensors))
                    .with_settings(settings)
                    .build()?)
            })
        })
    }};
    (@serve tokenizer, $serve:expr, $settings:expr, $head:expr, $io:expr) => {{
        let _ = ($serve, $settings, $head, $io);
        Err(format!("{} has no chat format to serve", Self::NAME).into())
    }};
}

/// Why a dense family refuses `role`.
fn dense_alone(family: &str, role: Role) -> Failure {
    format!(
        "{family} is dense: it runs alone, as it has no experts for a {} rank",
        role.name()
    )
    .into()
}

/// The program's adapters, named once: for each, how it loads (`routed` or `dense`), its text (`chat`, or `tokenizer` alone), and
/// `migrates` if it migrates its experts. Makes the list detection reads ([`Adapters`]), what it says of each ([`Listed`]), and
/// each one's commands on any backend the builder builds it on.
macro_rules! adapters {
    ($($family:ident: $loads:ident, $text:ident $(, $migrates:ident)?;)+) => {
        /// The adapters the program offers, as detection reads them.
        pub type Adapters = ($($family,)+);

        $(
            impl Listed for $family {
                const OFFERED: Offered = Offered {
                    family: <Self as Family>::NAME,
                    loads: adapters!(@loads $loads),
                    text: adapters!(@text $text),
                    migrates: adapters!(@migrates $($migrates)?),
                };
            }

            adapters!(@commands $family: $loads, $text $(, $migrates)?);
        )+
    };
    (@loads routed) => { Loads::Routed };
    (@loads dense) => { Loads::Dense };
    (@text chat) => { Text::Chat };
    (@text tokenizer) => { Text::Tokenizer };
    (@migrates migrates) => { true };
    (@migrates) => { false };
    (@commands $family:ident: routed, chat, migrates) => { routed!($family); };
    (@commands $family:ident: dense, $text:ident) => { dense!($family, $text); };
}

adapters! {
    Glm5: routed, chat, migrates;
    Qwen4: routed, chat, migrates;
    Qwen4Dense: dense, chat;
    Llama: dense, tokenizer;
}
