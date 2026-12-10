//! rheon, the program: a model's folder, text in and out (`run`); serving it (`serve`); migrating its experts (`migrate`, `verify`).
//!
//! Its family is detected from the folder's `config.json`, or named with `--family`; each command is the whole of it for that
//! family, on the platform's backend.

use std::{
    io::{Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::mpsc,
};

use rheon::{
    Engine,
    chat::{Defaults, Format as _},
    cpu,
    family::{Family, Folder, LoadRouted, Migrate as MigrateExperts},
    ready::{
        builder::Prepare,
        detect::{Detected, detect},
        glm5::Glm5,
        llama::Llama,
        qwen4::{Qwen4, Qwen4Dense},
        sections::HostSettings,
        text::HasText,
    },
    safetensors::{Checkpoint, Mmap},
};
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
    /// The backend.
    fn make() -> rheon::Result<Self>;

    /// The files it writes itself, as `host` says, by their settings.
    fn writes(host: &HostSettings) -> Vec<(&'static str, PathBuf)> {
        let _ = host;
        Vec::new()
    }
}

impl Platform for cpu::Backend {
    fn make() -> rheon::Result<Self> {
        Ok(Self::new())
    }
}

#[cfg(target_os = "macos")]
impl Platform for rheon::metal::Backend {
    fn make() -> rheon::Result<Self> {
        Self::new()
    }

    fn writes(host: &HostSettings) -> Vec<(&'static str, PathBuf)> {
        (host.gpu_times.clone())
            .map(|path| ("host.gpu_times", path))
            .into_iter()
            .collect()
    }
}

/// The commands, for a family on backend `B`.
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

/// The family of `command`'s model, detected or as named.
pub fn family_of(command: &Command) -> Result<Detected, Failure> {
    let model = command.model();
    Ok(detect(&model.dir, model.family.as_deref())?)
}

/// `$body` with `$f` the type of `$detected`'s family.
macro_rules! dispatch {
    ($detected:expr, $f:ident => $body:expr) => {
        match $detected {
            Detected::Glm5 => {
                type $f = Glm5;
                $body
            }
            Detected::Qwen4 => {
                type $f = Qwen4;
                $body
            }
            Detected::Qwen4Dense => {
                type $f = Qwen4Dense;
                $body
            }
            Detected::Llama => {
                type $f = Llama;
                $body
            }
        }
    };
}

/// Runs `command` on backend `B`.
pub fn main_on<B>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    B: Platform,
    Glm5: Commands<B>,
    Qwen4: Commands<B>,
    Qwen4Dense: Commands<B>,
    Llama: Commands<B>,
{
    let detected = family_of(command)?;
    dispatch!(detected, F => command_on::<B, F>(command, io))
}

/// `command`, for family `F` on backend `B`.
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

/// Runs `$run` alone from `$builder`, on the path its input takes; `chat` if the family has a chat format, else `raw`.
macro_rules! paths {
    ($builder:expr, $run:expr, $head:expr, $io:expr, $chat:ident) => {{
        let text = text_of($run.text.as_ref(), &$run.model);
        match $run.path() {
            TextPath::Chat => paths!(@chat $chat, $builder, text, $run, $head, $io),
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
    (@chat raw, $builder:expr, $text:expr, $run:expr, $head:expr, $io:expr) => {
        Err(format!("{} has no chat format: --raw reads a prompt through its tokenizer, and --input-tokens reads ids", Self::NAME).into())
    };
}

/// A family with routed experts and a chat format on a backend: alone, and, with a connector, leading or helping over a link.
macro_rules! routed {
    ($family:ty, $backend:ty $(, $connect:path)?) => {
        impl Commands<$backend> for $family {
            fn files(settings: &Self::Settings) -> Files {
                let store = <Self as LoadRouted<$backend>>::store(settings);
                let record = store.record.clone().map(|path| ("store.record", path));
                let written = <$backend as Platform>::writes(Self::host(settings));
                Files {
                    reads: store.sources.clone(),
                    writes: record.into_iter().chain(written).collect(),
                }
            }

            fn run(run: &Run, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                let tensors = tensors(&run.model)?;
                let builder = Engine::builder()
                    .with_backend(<$backend as Platform>::make()?)
                    .with_model::<Self, _>(folder(&run.model, &tensors))
                    .with_settings(settings);
                match run.role {
                    Role::Alone => paths!(builder, run, head, io, chat),
                    $(
                        Role::Lead => {
                            let builder = builder.routing($connect(true));
                            paths!(builder, run, head, io, chat)
                        }
                        Role::Helper => {
                            let report = run::helper_report(run, &head.files)?;
                            let served = builder.serving($connect(false)).serve_experts()?;
                            run::helped(&served, report, head, io)
                        }
                    )?
                    #[allow(unreachable_patterns, reason = "a backend with a connector has none")]
                    Role::Lead | Role::Helper => Err(format!(
                        "a {} rank runs alone on this backend: lead and helper link hosts on Metal",
                        run.role.name()
                    )
                    .into()),
                }
            }

            fn serve(serve: &Serve, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                let text = text_of(serve.text.as_ref(), &serve.model).to_path_buf();
                let format = <Self as HasText>::format(&text)?;
                let (model, ends) = (owned(&serve.model), format.defaults().ends.clone());
                match serve.role {
                    $(
                        Role::Lead => serve::serve(serve, head, io, format, move || {
                            serve::made(tensors(&model)?, &ends, &text, |tensors| {
                                Ok(Engine::builder()
                                    .with_backend(<$backend as Platform>::make()?)
                                    .with_model::<Self, _>(folder(&model, tensors))
                                    .with_settings(settings)
                                    .routing($connect(true))
                                    .build()?)
                            })
                        }),
                    )?
                    Role::Alone => serve::serve(serve, head, io, format, move || {
                        serve::made(tensors(&model)?, &ends, &text, |tensors| {
                            Ok(Engine::builder()
                                .with_backend(<$backend as Platform>::make()?)
                                .with_model::<Self, _>(folder(&model, tensors))
                                .with_settings(settings)
                                .build()?)
                        })
                    }),
                    #[allow(unreachable_patterns, reason = "a backend with a connector has none")]
                    Role::Lead | Role::Helper => Err(format!(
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

/// A dense family on a backend, `chat` if it has a chat format, else `raw`: alone only, with no experts to migrate.
macro_rules! dense {
    ($family:ty, $backend:ty, $chat:ident) => {
        impl Commands<$backend> for $family {
            fn files(settings: &Self::Settings) -> Files {
                Files {
                    reads: Vec::new(),
                    writes: <$backend as Platform>::writes(Self::host(settings)),
                }
            }

            fn run(run: &Run, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                if run.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, run.role));
                }
                let tensors = tensors(&run.model)?;
                let builder = Engine::builder()
                    .with_backend(<$backend as Platform>::make()?)
                    .with_model::<Self, _>(folder(&run.model, &tensors))
                    .with_settings(settings);
                paths!(builder, run, head, io, $chat)
            }

            fn serve(serve: &Serve, settings: Self::Settings, head: &Head, io: &mut Io<'_>) -> Result<(), Failure> {
                if serve.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, serve.role));
                }
                dense!(@serve $chat, $backend, serve, settings, head, io)
            }

            fn migrate(_: &Migrate, _: &Self::Settings, _: &mut Io<'_>) -> Result<(), Failure> {
                Err(format!("{} is dense: it has no routed experts to migrate", Self::NAME).into())
            }
        }
    };
    (@serve chat, $backend:ty, $serve:expr, $settings:expr, $head:expr, $io:expr) => {{
        let text = text_of($serve.text.as_ref(), &$serve.model).to_path_buf();
        let format = <Self as HasText>::format(&text)?;
        let (model, ends) = (owned(&$serve.model), format.defaults().ends.clone());
        let settings = $settings;
        serve::serve($serve, $head, $io, format, move || {
            serve::made(tensors(&model)?, &ends, &text, |tensors| {
                Ok(Engine::builder()
                    .with_backend(<$backend as Platform>::make()?)
                    .with_model::<Self, _>(folder(&model, tensors))
                    .with_settings(settings)
                    .build()?)
            })
        })
    }};
    (@serve raw, $backend:ty, $serve:expr, $settings:expr, $head:expr, $io:expr) => {{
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

routed!(Glm5, cpu::Backend);
routed!(Qwen4, cpu::Backend);
dense!(Qwen4Dense, cpu::Backend, chat);
dense!(Llama, cpu::Backend, raw);

#[cfg(target_os = "macos")]
routed!(Glm5, rheon::metal::Backend, rheon::ready::metal::connect);
#[cfg(target_os = "macos")]
routed!(Qwen4, rheon::metal::Backend, rheon::ready::metal::connect);
#[cfg(target_os = "macos")]
dense!(Qwen4Dense, rheon::metal::Backend, chat);
#[cfg(target_os = "macos")]
dense!(Llama, rheon::metal::Backend, raw);
