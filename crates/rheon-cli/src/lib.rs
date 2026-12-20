//! rheon, the program: a model's folder, text in and out (`run`); serving it (`serve`); migrating its experts (`migrate`, `verify`).
//!
//! Its models are named once, in a list that says what each has and the preset it begins with; a folder's is detected from its
//! `config.json`, or its family named with `--family`; and the format it is stored in, of those the list gives its model, from its
//! tensors, or as `--stored-as` names it; each command is the whole of it for that model, on any backend the builder
//! builds it on. On Unix, as the builder is.

#![cfg(unix)]

use std::{
    io::{Read, Write},
    marker::PhantomData,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::mpsc,
};

use rheon::{
    Architecture, Dense, Engine, Experts, FromFiles, ReadBack, SequenceState,
    builder::{
        DenseEngine, MakeRequesting, MakeServing, RoutedBackend, RoutedEngine, RoutedModel, Slot,
        Unlinked,
        detect::{self, Visit},
        sections::{DenseSettings, RoutedSettings},
        tensors::{Forms, VisitForm, find_form},
        text::HasText,
    },
    chat::{Defaults, Format as _},
    cpu,
    family::{
        self, ExpertSource, Family, LoadDense, LoadRouted, Migrate as MigrateExperts, Model as _,
        Tensors,
    },
    layers::{
        base::{BestTokens, ChoosingOn},
        moe::RunsExperts,
    },
    migrate::MigrateSettings,
    prepare::Prepare,
    quant_mlx::Affine,
    safetensors::{Checkpoint, Mmap},
    sample::Fallback,
    settings::{Layers, Settings},
    timed::Timing,
};
use rheon_arch_glm5::family::{self as glm5, Glm5};
use rheon_arch_llama::family::Llama;
use rheon_arch_qwen4::family::{self as qwen4, Qwen4, Qwen4Moe};
#[cfg(target_os = "macos")]
use rheon_transport_jaccl::builder::ThunderboltRdma;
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
    /// Paths of the settings that nothing reads.
    pub unread: Value,
    /// The files the settings name, beside the model's.
    pub files: Files,
}

/// The files a model's settings name: folders the engine reads, and files it writes itself.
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
    /// What makes the link its ranks connect by, at either end.
    type Link: MakeRequesting<Self> + MakeServing<Self> + Send;

    /// The backend.
    fn make() -> rheon::Result<Self>;

    /// What makes the link; none for a backend whose ranks run alone.
    fn link() -> Option<Self::Link>;

    /// The files it writes itself, as its `settings` say, by their names.
    fn writes(settings: &Self::Settings) -> Vec<(&'static str, PathBuf)> {
        let _ = settings;
        Vec::new()
    }
}

impl Platform for cpu::Backend {
    type Link = Unlinked;

    fn make() -> rheon::Result<Self> {
        Ok(Self::new())
    }

    fn link() -> Option<Unlinked> {
        None
    }
}

#[cfg(target_os = "macos")]
impl Platform for rheon::metal::Backend {
    type Link = ThunderboltRdma;

    fn make() -> rheon::Result<Self> {
        Self::new()
    }

    fn link() -> Option<ThunderboltRdma> {
        Some(ThunderboltRdma::from_env())
    }

    fn writes(settings: &Self::Settings) -> Vec<(&'static str, PathBuf)> {
        (settings.host.gpu_times.clone())
            .map(|path| ("host.gpu_times", path))
            .into_iter()
            .collect()
    }
}

/// A model whose settings the program reads, on backend `B`.
pub trait Configured<B>: Listed {
    /// Reads every setting the model has here, whatever the command, so that what is left is nobody's; the files they name.
    fn read(settings: &mut Settings) -> Result<Files, Failure>;
}

/// The commands, for a model on backend `B`, its tensors, which are given opened, stored in format `Q`.
pub trait Commands<B, Q>: Listed {
    /// `run`.
    fn run(
        run: &Run,
        tensors: &Mapped,
        settings: Settings,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `serve`.
    fn serve(
        serve: &Serve,
        tensors: Mapped,
        settings: Settings,
        head: &Head,
        io: &mut Io<'_>,
    ) -> Result<(), Failure>;

    /// `migrate` or `verify`.
    fn migrate(
        migrate: &Migrate,
        tensors: &Mapped,
        settings: Settings,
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

/// How a model loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loads {
    /// With routed experts.
    Routed,
    /// Dense.
    Dense,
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
    let model = command.model();
    let family = model.family.as_deref();
    Ok(detect::detect::<Models, _>(&model.dir, family, Which)?)
}

/// A command for one model on one backend.
pub type Runs = fn(&Command, &mut Io<'_>) -> Result<(), Failure>;

/// The command of the model it visits, on backend `B`.
pub struct On<B>(PhantomData<fn() -> B>);

impl<B, M> Visit<M> for On<B>
where
    M: Configured<B>,
    M::Forms: Forms<In<B, M>, Checkpoint<Mmap>, Output = RunsIn>,
{
    type Output = Runs;

    fn visit(self) -> Runs {
        command_on::<B, M>
    }
}

/// A command for one model on one backend, its tensors, which are given opened, in one format.
pub type RunsIn = fn(&Command, Mapped, Settings, &Head, &mut Io<'_>) -> Result<(), Failure>;

/// The command of the model `M` on backend `B`, its tensors in the format it visits.
pub struct In<B, M>(PhantomData<fn() -> (B, M)>);

impl<B, M: Commands<B, Q>, Q: FromFiles> VisitForm<Q> for In<B, M> {
    type Output = RunsIn;

    fn visit(self) -> RunsIn {
        command_in::<B, M, Q>
    }
}

/// Runs `command` on backend `B`, for the model of the program's list that its folder is. `B` has every listed model's commands.
pub fn main_on<B>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    Models: detect::Models<On<B>, Output = Runs>,
{
    let model = command.model();
    let family = model.family.as_deref();
    let runs = detect::detect::<Models, _>(&model.dir, family, On::<B>(PhantomData))?;
    runs(command, io)
}

/// `command`, for the model `M` on backend `B`.
fn command_on<B, M>(command: &Command, io: &mut Io<'_>) -> Result<(), Failure>
where
    M: Configured<B>,
    M::Forms: Forms<In<B, M>, Checkpoint<Mmap>, Output = RunsIn>,
{
    let model = command.model();
    let mut layers = Layers::new();
    if let Some(preset) = M::OFFERED.preset {
        layers = layers.toml(preset);
    }
    if let Some(file) = &model.settings {
        layers = layers.file(file);
    }
    for change in &model.changes {
        layers = layers.change(change)?;
    }
    let mut settings = layers.settings()?;
    let files = M::read(&mut settings)?;
    let options = M::options(&mut settings)?;
    let role = match command {
        Command::Run(run) => run.role,
        Command::Serve(serve) => serve.role,
        Command::Migrate(_) => Role::Alone,
    };
    let head = Head {
        family: M::OFFERED.family,
        role,
        folder: model.dir.clone(),
        settings: settings.as_read(),
        unread: settings.unread().into(),
        files,
    };
    let tensors = mapped_of(model)?;
    let form = model.stored_as.as_deref();
    let visit = In::<B, M>(PhantomData);
    let opened = opened(model, &tensors);
    let (config, _) = opened.config::<M>()?;
    let options = match command {
        Command::Migrate(_) => M::migrating(&config, &options),
        Command::Run(_) | Command::Serve(_) => options,
    };
    let runs = find_form::<M, M::Forms, _, _>(&opened, (&config, &options), form, visit)?;
    runs(command, tensors, settings, &head, io)
}

/// `command`, for the model `M` on backend `B`, whose `tensors` are stored in format `Q`.
fn command_in<B, M: Commands<B, Q>, Q>(
    command: &Command,
    tensors: Mapped,
    settings: Settings,
    head: &Head,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    match command {
        Command::Run(run) => M::run(run, &tensors, settings, head, io),
        Command::Serve(serve) => M::serve(serve, tensors, settings, head, io),
        Command::Migrate(migrate) => M::migrate(migrate, &tensors, settings, io),
    }
}

/// A model's tensors, mapped: its folder's, and its folder of experts' if it names one.
pub type Mapped = (Checkpoint<Mmap>, Option<Checkpoint<Mmap>>);

/// The tensors of `dir`, mapped.
fn mapped(dir: &Path) -> Result<Checkpoint<Mmap>, Failure> {
    // SAFETY: nothing changes the model's files while the program runs; a run's outputs are checked not to be any of them.
    let mapped = unsafe { Checkpoint::map(dir) };
    mapped.map_err(|error| format!("{}: {error}", dir.display()).into())
}

/// The tensors of `model`'s folder, and of its folder of experts if it names one.
fn mapped_of(model: &Model) -> Result<Mapped, Failure> {
    Ok((
        mapped(&model.dir)?,
        model.experts.as_deref().map(mapped).transpose()?,
    ))
}

/// `model`'s tensors, those `mapped`, as the builder takes them.
fn opened<'a>(model: &'a Model, mapped: &'a Mapped) -> Tensors<'a, Checkpoint<Mmap>> {
    let (tensors, experts) = mapped;
    Tensors {
        experts: model.experts.as_deref().zip(experts.as_ref()),
        ..Tensors::new(&model.dir, tensors)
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

/// Runs `$run` from `$builder`, on the path its input takes; `chat` if the model has a chat format, else `tokenizer`.
macro_rules! paths {
    ($builder:expr, $run:expr, $head:expr, $io:expr, $text:ident) => {{
        let text = text_of($run.text.as_ref(), &$run.model);
        match $run.path() {
            TextPath::Chat => paths!(@chat $text, $builder, text, $run, $head, $io),
            TextPath::Raw => run::raw(|| Ok($builder.with_tokenizer_from(text).build()?), $run, $head, $io),
            TextPath::Ids { decoded } => {
                let defaults = Defaults::from_folder(text, Fallback::ConfigJson)?;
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

/// What makes backend `B`'s link for a rank of `role`; refused on a backend whose ranks run alone.
fn linked<B: Platform>(role: Role) -> Result<B::Link, Failure> {
    B::link().ok_or_else(|| {
        format!(
            "a {} rank runs alone on this backend: lead and helper link hosts on Metal",
            role.name()
        )
        .into()
    })
}

/// A model with routed experts, a chat format and a migration, on any backend the builder builds it on: alone, and, where the
/// backend's ranks connect by a link, leading or helping over it.
macro_rules! routed {
    ($model:ty) => {
        impl<B: Platform> Configured<B> for $model {
            fn read(settings: &mut Settings) -> Result<Files, Failure> {
                let build = RoutedSettings::<B, Self>::read(settings)?;
                // Its migration's too, so that one file serves every command.
                settings.section::<MigrateSettings>()?;
                let store = build.parts.store;
                let record = store.store.record.map(|path| ("store.record", path));
                let written = B::writes(&build.backend);
                Ok(Files {
                    reads: store.reader.sources,
                    writes: record.into_iter().chain(written).collect(),
                })
            }
        }

        impl<B, Q> Commands<B, Q> for $model
        where
            B: Platform + RoutedBackend<<Self as ExpertSource<Q>>::Experts>,
            Q: FromFiles,
            Self: LoadRouted<B, Q> + MigrateExperts<Q>,
            <RoutedModel<B, Self, Q, Checkpoint<Mmap>> as Architecture<B>>::State: SequenceState,
            <<RoutedModel<B, Self, Q, Checkpoint<Mmap>> as Architecture<B>>::State as SequenceState>::Checkpoint: Clone,
            <<Self as ExpertSource<Q>>::Experts as Experts>::By:
                RunsExperts<B, <Self as ExpertSource<Q>>::Experts>,
            Slot: ChoosingOn<B>,
            RoutedEngine<B, Self, Q, Checkpoint<Mmap>, Unlinked>: Timing,
            RoutedEngine<B, Self, Q, Checkpoint<Mmap>, <B::Link as MakeRequesting<B>>::Link>: Timing,
        {
            fn run(
                run: &Run,
                tensors: &Mapped,
                settings: Settings,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                let builder = Engine::for_model::<Self>()
                    .with_tensors(opened(&run.model, tensors).stored_as::<Q>())
                    .using_backend(B::make()?)
                    .with_settings(settings);
                match run.role {
                    Role::Alone => paths!(builder, run, head, io, chat),
                    Role::Lead => {
                        let builder = builder.routing_over(linked::<B>(run.role)?, |ranks| ranks);
                        paths!(builder, run, head, io, chat)
                    }
                    Role::Helper => {
                        let link = linked::<B>(run.role)?;
                        let report = run::helper_report(run, &head.files)?;
                        let served = builder.serving_over(link).serve_experts()?;
                        run::helped(&served, report, head, io)
                    }
                }
            }

            fn serve(
                serve: &Serve,
                tensors: Mapped,
                settings: Settings,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                let text = text_of(serve.text.as_ref(), &serve.model).to_path_buf();
                let format = <Self as HasText>::format(&text, Fallback::ConfigJson)?;
                let (model, ends) = (owned(&serve.model), format.defaults().end_ids().to_vec());
                let link = (serve.role == Role::Lead).then(B::link).flatten();
                match (serve.role, link) {
                    (Role::Lead, Some(link)) => serve::serve(serve, head, io, format, move || {
                        serve::made(tensors, &ends, &text, |tensors| {
                            Ok(Engine::for_model::<Self>()
                                .with_tensors(opened(&model, tensors).stored_as::<Q>())
                                .using_backend(B::make()?)
                                .with_settings(settings)
                                .routing_over(link, |ranks| ranks)
                                .build()?)
                        })
                    }),
                    (Role::Alone, _) => serve::serve(serve, head, io, format, move || {
                        serve::made(tensors, &ends, &text, |tensors| {
                            Ok(Engine::for_model::<Self>()
                                .with_tensors(opened(&model, tensors).stored_as::<Q>())
                                .using_backend(B::make()?)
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

            fn migrate(
                migrate: &Migrate,
                tensors: &Mapped,
                mut settings: Settings,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                let options = &<Self as family::Model>::options(&mut settings)?;
                let settings = &settings.section::<MigrateSettings>()?;
                let opened = opened(&migrate.model, tensors).stored_as::<Q>();
                let done = if migrate.verify {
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
}

/// A dense model, with a chat format (`chat`) or a tokenizer alone (`tokenizer`), on any backend the builder builds it on: alone
/// only, with no experts to migrate.
macro_rules! dense {
    ($model:ty, $text:ident) => {
        impl<B: Platform> Configured<B> for $model {
            fn read(settings: &mut Settings) -> Result<Files, Failure> {
                let build = DenseSettings::<B, Self>::read(settings)?;
                Ok(Files {
                    reads: Vec::new(),
                    writes: B::writes(&build.backend),
                })
            }
        }

        impl<B, Q> Commands<B, Q> for $model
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
                tensors: &Mapped,
                settings: Settings,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if run.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, run.role));
                }
                let builder = Engine::for_model::<Self>()
                    .with_tensors(opened(&run.model, tensors).stored_as::<Q>())
                    .using_backend(B::make()?)
                    .with_settings(settings);
                paths!(builder, run, head, io, $text)
            }

            fn serve(
                serve: &Serve,
                tensors: Mapped,
                settings: Settings,
                head: &Head,
                io: &mut Io<'_>,
            ) -> Result<(), Failure> {
                if serve.role != Role::Alone {
                    return Err(dense_alone(Self::NAME, serve.role));
                }
                dense!(@serve $text, Q, serve, tensors, settings, head, io)
            }

            fn migrate(
                _: &Migrate,
                _: &Mapped,
                _: Settings,
                _: &mut Io<'_>,
            ) -> Result<(), Failure> {
                Err(format!("{} is dense: it has no routed experts to migrate", Self::NAME).into())
            }
        }
    };
    (@serve chat, $q:ty, $serve:expr, $tensors:expr, $settings:expr, $head:expr, $io:expr) => {{
        let text = text_of($serve.text.as_ref(), &$serve.model).to_path_buf();
        let format = <Self as HasText>::format(&text, Fallback::ConfigJson)?;
        let (model, ends) = (owned(&$serve.model), format.defaults().end_ids().to_vec());
        let (tensors, settings) = ($tensors, $settings);
        serve::serve($serve, $head, $io, format, move || {
            serve::made(tensors, &ends, &text, |tensors| {
                Ok(Engine::for_model::<Self>()
                    .with_tensors(opened(&model, tensors).stored_as::<$q>())
                    .using_backend(B::make()?)
                    .with_settings(settings)
                    .build()?)
            })
        })
    }};
    (@serve tokenizer, $q:ty, $serve:expr, $tensors:expr, $settings:expr, $head:expr, $io:expr) => {{
        let _ = ($serve, $tensors, $settings, $head, $io);
        Err(format!("{} has no chat format to serve", Self::NAME).into())
    }};
}

/// Why a dense model refuses `role`.
fn dense_alone(model: &str, role: Role) -> Failure {
    format!(
        "{model} is dense: it runs alone, as it has no experts for a {} rank",
        role.name()
    )
    .into()
}

/// The program's models, named once: for each, how it loads (`routed` or `dense`), its text (`chat`, or `tokenizer` alone),
/// `migrates` if it migrates its experts, the formats its tensors are read in, in order, and its preset, if it has one. Makes the list detection reads ([`Models`]), what it says of
/// each ([`Listed`]), and each one's commands on any backend the builder builds it on.
macro_rules! models {
    ($($model:ident: $loads:ident, $text:ident $(, $migrates:ident)?, [$($form:ty),+] $(=> $preset:path)?;)+) => {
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
                };
            }

            models!(@commands $model: $loads, $text $(, $migrates)?);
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
    (@commands $model:ident: routed, chat, migrates) => { routed!($model); };
    (@commands $model:ident: dense, $text:ident) => { dense!($model, $text); };
}

models! {
    Glm5: routed, chat, migrates, [Dense, Affine] => glm5::REFERENCE;
    Qwen4Moe: routed, chat, migrates, [Dense, Affine] => qwen4::TUNING;
    Qwen4: dense, chat, [Dense, Affine] => qwen4::DENSE;
    Llama: dense, tokenizer, [Dense, Affine];
}
