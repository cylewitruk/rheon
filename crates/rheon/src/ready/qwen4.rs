//! Qwen4 as families of the builder: [`Qwen4`], with experts as the authors store them read from the checkpoint's files past the
//! system's cache as routes pick them, its n-gram tables read from disk, alone or split over two ranks; and [`Qwen4Dense`], without
//! experts. The tuning is built in ([`TUNING`]); each host adds its own paths and room.
//!
//! The rank that serves runs a share of every layer's experts, spread evenly; the rank that routes runs the rest and everything else.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use rheon_arch_qwen4::{Config, FeedKind, load_with_rows, mlx_stacks, names, stacks};
use rheon_core::{
    DType, Described, Error, ExpertCatalog, ExpertKey, LayerNames, Layered, Result, TensorSource,
    TensorView,
};
use rheon_experts::{Stacked, Stacks};
use rheon_experts_ssd::{
    DiskRows, Reading,
    contiguous::{self, Manifest, Progress},
};
use rheon_layers_moe::{Best, Lists, OfScores, Packed, Softmax};
use rheon_predict::Gate;
use rheon_quant_mlx::{Affine, AffineParams};
use rheon_transport::Requests;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    family::{
        Dense, ExpertParts, Family, Folder, LoadDense, LoadRouted, Loaded, Migrate, Routed, Tables,
        tagged_as,
    },
    parts::{self, bytes, failed},
    sections::{
        EngineSettings, GuessSettings, HostSettings, LinkSettings, LoadSettings, PlacementSettings,
        StoreSettings,
    },
};
pub use crate::migrate::MigrateSettings;

/// The tuning, in TOML.
pub const TUNING: &str = include_str!("../../ready/qwen4.toml");

/// Where the layer that guesses keeps its experts, as the authors name them.
const GUESSES: &str = "mtp.layers.0.mlp";

/// The model's experts: in `bf16` as the checkpoint stores them, or quantized.
pub type Experts = rheon_arch_qwen4::Experts<Affine>;
/// Its route: finished on the device, which every layer that lands reads, so that every arm reads the same picks.
pub type Route = Packed<Softmax, Best, OfScores>;
/// The model on backend `B` over store `S`: layers whose experts all stay run from the route on the device; its n-gram tables' rows
/// read from disk, if asked for.
pub type Model<B, S> = rheon_arch_qwen4::Qwen4<B, Affine, S, Lists<B, Experts>, Route, DiskRows>;

/// Qwen4 with experts.
pub struct Qwen4;

/// Qwen4 without experts.
pub struct Qwen4Dense;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The model.
    pub model: ModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// What is loaded before a host starts.
    pub load: LoadSettings,
    /// Guessed experts. None where its experts stay.
    pub guesses: GuessSettings,
    /// The n-gram tables.
    pub tables: TableSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
    /// A migration of the model's folder.
    pub migrate: MigrateSettings,
}

/// How the model runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: Guessing,
    /// Bits of the routed experts, if they're read quantized from a folder of their own ([`Folder::experts`]).
    pub bits: u8,
    /// Their group size, then.
    pub group_size: usize,
}

/// Whether the layer that guesses runs.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum Guessing {
    /// Always (`true`), refused where the checkpoint has no layer that guesses that rheon runs; or never (`false`).
    Set(bool),
    /// Where the checkpoint has a layer that guesses that rheon runs (`"auto"`).
    Auto(Auto),
}

/// The word `"auto"`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Auto {
    /// `"auto"`.
    Auto,
}

/// The n-gram tables.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TableSettings {
    /// Whether their rows are read from disk, rather than the tables joined in memory.
    pub on_disk: bool,
    /// KiB read around each row, aligned to its file.
    pub window_kb: usize,
    /// Threads that read.
    pub threads: usize,
    /// MiB of rows kept in memory.
    pub cache_mib: usize,
}

impl Family for Qwen4 {
    const NAME: &'static str = "qwen4";
    type Settings = Settings;
    const PRESET: &'static str = TUNING;
    type Config = Config;
    const OWN_EXPERTS: bool = true;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(
            document,
            &["qwen4_moe", "qwen4_exp"],
            &["qwen4_moe_text", "qwen4_exp_text"],
        )
    }

    fn fits(config: &Config) -> bool {
        matches!(config.feed, FeedKind::Experts { .. })
    }

    fn engine(settings: &Settings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &Settings) -> &HostSettings {
        &settings.host
    }
}

/// The settings of Qwen4 without experts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DenseSettings {
    /// The model.
    pub model: DenseModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The host.
    pub host: HostSettings,
}

/// How Qwen4 without experts runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DenseModelSettings {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: Guessing,
}

/// The preset of Qwen4 without experts, in TOML: [`TUNING`]'s sections that it reads.
pub const DENSE: &str = "
[model]
guessing = \"auto\"

[engine]
chunk = 512
picks_on_device = false
choose_on_device = true

[host]
awake = true
";

impl Family for Qwen4Dense {
    const NAME: &'static str = "qwen4";
    type Settings = DenseSettings;
    const PRESET: &'static str = DENSE;
    type Config = Config;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["qwen4"], &["qwen4_text"])
    }

    fn fits(config: &Config) -> bool {
        matches!(config.feed, FeedKind::Dense { .. })
    }

    fn engine(settings: &DenseSettings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &DenseSettings) -> &HostSettings {
        &settings.host
    }
}

/// A folder of Qwen4 with experts, read once.
pub struct Prepared<'a, T> {
    folder: Folder<'a, T>,
    /// Its config as `config.json` has it, for comparing with the other rank's.
    read: Config,
    /// As the settings change it.
    config: Config,
    /// What both ranks must share, but `read`.
    shared: Value,
    /// Whether its routed experts are quantized, if its folder tells.
    quantized: Option<bool>,
    /// `config.json` as it is.
    whole: Value,
    /// How its matrices are stored, once known: from its own folder, or from the other rank's descriptions once its experts are
    /// cataloged.
    format: Option<Affine>,
    /// Its tensors as the engine reads them.
    tensors: Tensors<'a, T>,
    model: ModelSettings,
    tables: TableSettings,
}

/// A folder's tensors: its quantized experts, if any, then the checkpoint's.
type Tensors<'a, T> = Layered<Stacked<Option<&'a T>>, Stacked<&'a T>>;

/// [`Qwen4`] on a backend.
macro_rules! qwen4_on {
    ($b:ty) => {
        impl LoadRouted<$b> for Qwen4 {
            type Experts = Experts;
            type Model = Model<$b, Arc<parts::Store<$b, Experts>>>;
            type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T>;
            type Score = Softmax;
            type Pick = Best;
            const WAIVED: &'static [&'static str] = &[QUANTIZED];

            fn store(settings: &Settings) -> &StoreSettings {
                &settings.store
            }

            fn load_settings(settings: &Settings) -> LoadSettings {
                settings.load.clone()
            }

            fn guesses(settings: &Settings) -> &GuessSettings {
                &settings.guesses
            }

            fn link(settings: &Settings) -> &LinkSettings {
                &settings.link
            }

            fn placement(settings: &Settings) -> &PlacementSettings {
                &settings.placement
            }

            fn prepare<'a, T: TensorSource + 'a>(
                folder: &Folder<'a, T>,
                settings: &Settings,
            ) -> Result<Prepared<'a, T>> {
                let (read, config, whole) = config(folder.dir, settings.model.guessing)?;
                let activations =
                    (read.dtype).map_or_else(|| rheon_arch_qwen4::stored(folder.tensors), Ok)?;
                let quantized = quantized(folder, &config)?;
                let shared = shared(settings, quantized, activations)?;
                let tensors = tensors_of(folder);
                let format = (quantized)
                    .map(|quantized| format(&config, &tensors, &settings.model, quantized))
                    .transpose()?;
                Ok(Prepared {
                    folder: Folder { ..*folder },
                    read,
                    config,
                    shared,
                    quantized,
                    whole,
                    format,
                    tensors,
                    model: settings.model.clone(),
                    tables: settings.tables.clone(),
                })
            }

            fn whole<'p, 'a, T: TensorSource + 'a>(prepared: &'p Prepared<'a, T>) -> &'p Value {
                &prepared.whole
            }

            fn agrees<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
                theirs: &Value,
            ) -> Result<()> {
                parts::agrees(theirs, &prepared.read)
            }

            fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> Value {
                prepared.shared.clone()
            }

            fn expert_names<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<Vec<LayerNames>> {
                rheon_arch_qwen4::expert_names(&prepared.config, &prepared.tensors)
            }

            fn described<'a, T: TensorSource + 'a, L: Requests>(
                prepared: &Prepared<'a, T>,
                link: &L,
                names: &[LayerNames],
            ) -> Result<Described> {
                // A folder holding no expert reads none, either way; the serving rank's descriptions then tell.
                let held = format(
                    &prepared.config,
                    &prepared.tensors,
                    &prepared.model,
                    prepared.quantized.unwrap_or(false),
                )?;
                let (_, experts) = experts_of(&prepared.folder);
                rheon_parallel_expert::described(link, &held, &experts, names)
            }

            fn catalog<'a, T: TensorSource + 'a>(
                prepared: &mut Prepared<'a, T>,
                described: Described,
            ) -> Result<Arc<ExpertCatalog<Experts>>> {
                if prepared.format.is_none() {
                    let names =
                        rheon_arch_qwen4::expert_names(&prepared.config, &prepared.tensors)?;
                    let quantized = packed(&described, &names).unwrap_or(true);
                    let format = format(
                        &prepared.config,
                        &prepared.tensors,
                        &prepared.model,
                        quantized,
                    )?;
                    prepared.format = Some(format);
                }
                // Experts are described as the store reads them: from where `experts_of` says, never the checkpoint's in place of the
                // quantized folder's.
                let (_, experts) = experts_of(&prepared.folder);
                let source = cataloged(&experts, described, &prepared.tensors);
                Ok(Arc::new(rheon_arch_qwen4::catalog(
                    &prepared.config,
                    format_of(prepared)?,
                    &source,
                )?))
            }

            fn experts<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> (&'a Path, Stacks) {
                let (dir, experts) = experts_of(&prepared.folder);
                (dir, experts.stacks)
            }

            fn tensors<'p, 'a, T: TensorSource + 'a>(
                prepared: &'p Prepared<'a, T>,
            ) -> &'p (impl TensorSource + 'a) {
                &prepared.tensors
            }

            fn runs<'a, T: TensorSource + 'a>(_: &Prepared<'a, T>, _: ExpertKey) -> bool {
                true
            }

            fn arithmetic<'p, 'a, T: TensorSource + 'a>(
                prepared: &'p Prepared<'a, T>,
            ) -> &'p impl rheon_core::ExpertArithmetic<Experts> {
                &prepared.config
            }

            fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> usize {
                match prepared.config.feed {
                    FeedKind::Experts { top, .. } => top,
                    FeedKind::Dense { .. } => 0,
                }
            }

            /// Its routers rank as the model's route does: a softmax of logits of the activations' type, then the best, with no bias.
            fn routers<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<BTreeMap<u16, Gate<Softmax, Best>>> {
                let FeedKind::Experts { experts, .. } = prepared.config.feed else {
                    return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
                };
                let (dtype, routers) = rheon_arch_qwen4::routers(
                    &prepared.config,
                    format_of(prepared)?,
                    &prepared.tensors,
                )?;
                (routers.into_iter())
                    .map(|(layer, weight)| {
                        let gate = Gate::<Softmax, Best>::new(weight, experts, dtype, Vec::new())?;
                        Ok((layer, gate))
                    })
                    .collect()
            }

            /// Its n-gram tables' rows read from the checkpoint's files if the settings say so.
            fn load<'a, T: TensorSource + 'a>(
                backend: Arc<$b>,
                prepared: &Prepared<'a, T>,
                parts: ExpertParts<$b, Experts>,
            ) -> Result<Loaded<$b, Model<$b, Arc<parts::Store<$b, Experts>>>>> {
                let settings = &prepared.tables;
                let reading = Reading {
                    window: bytes(settings.window_kb, 1024)?,
                    threads: settings.threads,
                    budget: bytes(settings.cache_mib, 1 << 20)?,
                };
                let tables = Tables::default();
                let dir = prepared.folder.dir;
                let open = |names: &[String]| {
                    let rows = DiskRows::open(dir, names, reading)?;
                    tables.keep(rows.clone());
                    Ok(rows)
                };
                let model = load_with_rows(
                    backend,
                    &prepared.config,
                    format_of(prepared)?,
                    &prepared.tensors,
                    parts,
                    Lists::new,
                    settings.on_disk.then_some(&open),
                )?;
                let (config, state) = (model.config().clone(), model.state()?);
                Ok(Loaded {
                    tables,
                    ..Loaded::new(model, config, state)
                })
            }
        }
    };
}

#[cfg(feature = "cpu")]
qwen4_on!(rheon_backend_cpu::Backend);
#[cfg(all(feature = "metal", target_os = "macos"))]
qwen4_on!(rheon_backend_metal::Backend);

/// [`Qwen4Dense`] on a backend.
macro_rules! qwen4_dense_on {
    ($b:ty) => {
        impl LoadDense<$b> for Qwen4Dense {
            type Model = rheon_arch_qwen4::Qwen4Plain<$b, Affine>;

            fn load<T: TensorSource>(
                backend: Arc<$b>,
                folder: &Folder<'_, T>,
                settings: &DenseSettings,
            ) -> Result<Loaded<$b, Self::Model>> {
                let (_, config, _) = config(folder.dir, settings.model.guessing)?;
                let tensors = Stacked {
                    source: folder.tensors,
                    stacks: stacks(),
                };
                let format = Affine {
                    default: None,
                    overrides: BTreeMap::new(),
                };
                let model = rheon_arch_qwen4::load_dense(backend, &config, &format, &tensors)?;
                let (config, state) = (model.config().clone(), model.state()?);
                Ok(Loaded::new(model, config, state))
            }
        }
    };
}

#[cfg(feature = "cpu")]
qwen4_dense_on!(rheon_backend_cpu::Backend);
#[cfg(all(feature = "metal", target_os = "macos"))]
qwen4_dense_on!(rheon_backend_metal::Backend);

/// How `prepared`'s matrices are stored, once its experts are cataloged.
fn format_of<'p, T>(prepared: &'p Prepared<'_, T>) -> Result<&'p Affine> {
    (prepared.format.as_ref())
        .ok_or_else(|| Error::InvalidConfig("experts read before they are cataloged".into()))
}

/// Whether a model of `read` guesses, as `wanted`: `"auto"` where it has a layer that guesses that rheon runs.
fn guesses(read: &Config, wanted: Guessing) -> bool {
    match wanted {
        Guessing::Set(guessing) => guessing,
        Guessing::Auto(_) => {
            let mut guessing = read.clone();
            guessing.guessing = true;
            guessing.validate().is_ok()
        }
    }
}

/// The model's settings as `config.json` in `dir` has them, as read and guessing as `guessing` says, and that file as it is.
fn config(dir: &Path, guessing: Guessing) -> Result<(Config, Config, Value)> {
    let document = fs::read_to_string(dir.join("config.json")).map_err(failed)?;
    let whole: Value = serde_json::from_str(&document).map_err(failed)?;
    let read: Config = serde_json::from_str(&document).map_err(failed)?;
    let mut config = read.clone();
    config.guessing = guesses(&read, guessing);
    Ok((read, config, whole))
}

/// Whether `folder`'s routed experts are quantized: those of a folder of their own whose first matrix it holds has scales or a palette.
/// An encoding of the checkpoint's `bf16` experts in a folder of their own, such as an escaped copy, is not. `None` for a folder of
/// their own holding none of them, which can't tell.
fn quantized<T: TensorSource>(folder: &Folder<'_, T>, config: &Config) -> Result<Option<bool>> {
    if folder.experts.is_none() {
        return Ok(Some(false));
    }
    let names = rheon_arch_qwen4::expert_names(config, &tensors_of(folder))?;
    Ok(packed(&experts_of(folder).1, &names))
}

/// Whether the first expert matrix of `names` that `tensors` holds has scales or a palette; `None` if it holds none.
fn packed(tensors: &impl TensorSource, names: &[LayerNames]) -> Option<bool> {
    let held = |name: &str, parts: &[&str]| {
        (parts.iter()).any(|part| tensors.tensor(&format!("{name}.{part}")).is_some())
    };
    let firsts = (names.iter()).flat_map(|layer| layer.experts.iter().filter_map(|e| e.first()));
    firsts
        .map(|name| {
            (
                held(name, &["scales", "palette"]),
                held(name, &["weight", "fractions"]),
            )
        })
        .find(|&(packed, dense)| packed || dense)
        .map(|(packed, _)| packed)
}

/// The setting of [`shared`] that a rank whose folder can't tell sends as `null`, agreeing with either.
const QUANTIZED: &str = "quantized experts";

/// What both ranks must share, but the model's settings: the `model` section, whether the experts are read quantized (`null` where a
/// rank can't tell, which agrees with either), and the type of the activations they exchange, which a rank may take from its
/// checkpoint.
fn shared(settings: &Settings, quantized: Option<bool>, activations: DType) -> Result<Value> {
    let model = serde_json::to_value(&settings.model).map_err(failed)?;
    let activations = format!("{activations:?}");
    Ok(serde_json::json!({"model": model, QUANTIZED: quantized, "activations": activations}))
}

/// How `tensors`' matrices are stored: the routed experts of `config` quantized as `settings` say if `quantized`, everything else
/// as the checkpoint stores it.
fn format<T: TensorSource>(
    config: &Config,
    tensors: &T,
    settings: &ModelSettings,
    quantized: bool,
) -> Result<Affine> {
    let mut overrides = BTreeMap::new();
    if quantized {
        let params = AffineParams::new(settings.bits, settings.group_size)?;
        let (prefix, _) = names(tensors)?;
        let layers = (0..config.layers.len()).map(|l| format!("{prefix}layers.{l}.mlp"));
        for feed in layers.chain([GUESSES.to_owned()]) {
            for matrix in ["gate_proj", "up_proj", "down_proj"] {
                overrides.insert(format!("{feed}.switch_mlp.{matrix}"), Some(params));
            }
        }
    }
    Ok(Affine {
        default: None,
        overrides,
    })
}

/// Where a folder's routed experts are read from, and their tensors: the quantized folder if there is one, else the checkpoint.
fn experts_of<'a, T>(folder: &Folder<'a, T>) -> (&'a Path, Stacked<&'a T>) {
    match folder.experts {
        Some((dir, tensors)) => (
            dir,
            Stacked {
                source: tensors,
                stacks: mlx_stacks(),
            },
        ),
        None => (
            folder.dir,
            Stacked {
                source: folder.tensors,
                stacks: stacks(),
            },
        ),
    }
}

/// Of a checkpoint's tensors, its embedding alone: what a catalog needs of them besides the experts, for the names' prefix and the
/// activations' type.
struct Embedding<S>(S);

impl<S: TensorSource> TensorSource for Embedding<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        name.ends_with("embed_tokens.weight")
            .then(|| self.0.tensor(name))
            .flatten()
    }
}

/// The model's tensors as the engines read them: the quantized folder's experts, if given, then the checkpoint's.
fn tensors_of<'a, T>(folder: &Folder<'a, T>) -> Tensors<'a, T> {
    Layered(
        Stacked {
            source: folder.experts.map(|(_, tensors)| tensors),
            stacks: mlx_stacks(),
        },
        Stacked {
            source: folder.tensors,
            stacks: stacks(),
        },
    )
}

/// What a catalog reads: the experts as the store reads them, then those the other rank describes, then of the checkpoint only its
/// embedding, so that no expert is cataloged as the checkpoint stores it in place of the quantized folder's.
fn cataloged<'s>(
    experts: &'s impl TensorSource,
    described: Described,
    tensors: &'s impl TensorSource,
) -> impl TensorSource + 's {
    Layered(experts, Layered(described, Embedding(tensors)))
}

/// Migrates the experts that `folder`'s model reads from disk, as this host's store reads them, to `dest` as `settings.migrate`
/// says. `progress` hears where it is. With `weights`, refused for experts in a folder of their own, or stacked: the destination can't
/// yet say how its experts are quantized.
///
/// The catalog is built from this folder alone, so the folder must describe every expert, as a whole checkpoint does; a folder
/// holding only some, as a routing rank's may, would need the other rank's descriptions, which only come over the link.
pub fn migrate<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
    progress: Option<fn(Progress)>,
) -> Result<Manifest> {
    if settings.migrate.weights && folder.experts.is_some() {
        return Err(Error::InvalidConfig(
            "experts in a folder of their own can't yet be migrated with the model's other weights"
                .into(),
        ));
    }
    let (catalog, dir, stacks) = local_catalog(folder, &every_expert(folder, settings)?)?;
    let catalog = Arc::new(catalog);
    let writing = settings.migrate.writing(&catalog, &stacks, progress)?;
    contiguous::write(&catalog, dir, &stacks, dest, &writing)
}

/// `settings`, cataloging every expert `folder`'s checkpoint holds: the layer that guesses' too, where it has one, whether or not
/// the engine guesses.
fn every_expert<T>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Settings> {
    let (read, _, _) = config(folder.dir, settings.model.guessing)?;
    let mut every = settings.clone();
    every.model.guessing = Guessing::Set(!read.guesses.is_empty());
    Ok(every)
}

/// Reads everything of the contiguous copy at `dest` of `folder`'s experts, and the files they were copied from, against its
/// manifest.
pub fn verify_experts<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
) -> Result<Manifest> {
    let (catalog, dir, stacks) = local_catalog(folder, &every_expert(folder, settings)?)?;
    (settings.migrate).verify(dest, &Arc::new(catalog), dir, &stacks)
}

impl Migrate for Qwen4 {
    fn migrate<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Settings,
        dest: &Path,
        progress: Option<fn(Progress)>,
    ) -> Result<Manifest> {
        folder.read_by::<Self>()?;
        migrate(folder, settings, dest, progress)
    }

    fn verify<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Settings,
        dest: &Path,
    ) -> Result<Manifest> {
        folder.read_by::<Self>()?;
        verify_experts(folder, settings, dest)
    }
}

/// The catalog of the experts `folder` holds, as a rank's store reads them, with no other rank's descriptions: the folder they are
/// read from, and the stacks their names resolve through.
fn local_catalog<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
) -> Result<(ExpertCatalog<Experts>, &'a Path, Stacks)> {
    let (_, config, _) = config(folder.dir, settings.model.guessing)?;
    let tensors = tensors_of(folder);
    let format = format(
        &config,
        &tensors,
        &settings.model,
        quantized(folder, &config)?.unwrap_or(true),
    )?;
    let (dir, experts) = experts_of(folder);
    let source = cataloged(&experts, Described::default(), &tensors);
    let catalog = rheon_arch_qwen4::catalog(&config, &format, &source)?;
    drop(source);
    Ok((catalog, dir, experts.stacks))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::TensorDesc;

    use super::*;

    fn settings(changes: &[&str]) -> Result<rheon_settings::Read<Settings>> {
        let failed = |e: rheon_settings::Error| Error::InvalidConfig(e.to_string());
        let mut layers = Qwen4::layers()
            .set("store.gib", 24.into())
            .map_err(failed)?;
        for change in changes {
            layers = layers.change(change).map_err(failed)?;
        }
        Qwen4::settings(layers)
    }

    #[test]
    fn the_tuning_reads_with_a_hosts_room_and_nothing_left_over() {
        let read = settings(&[]).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert!(read.settings.tables.on_disk);
        assert_eq!(read.settings.tables.window_kb, 4);
        // A host's room is its own: without it, nothing is read.
        assert!(Qwen4::settings(Qwen4::layers()).is_err());
        // The setting that `migrate.encoding` replaced is refused, naming it.
        let got = settings(&["migrate.palette=true"]);
        assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
    }

    #[test]
    fn guessing_is_auto_and_runs_where_the_checkpoint_has_a_layer_that_guesses() {
        let read = settings(&[]).unwrap();
        assert_eq!(read.settings.model.guessing, Guessing::Auto(Auto::Auto));
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rheon-arch-qwen4/tests/fixtures/moe.json"
        );
        let with: Config = serde_json::from_str(&fs::read_to_string(fixture).unwrap()).unwrap();
        let mut without = with.clone();
        without.guesses = Vec::new();
        assert!(guesses(&with, Guessing::Auto(Auto::Auto)));
        assert!(!guesses(&without, Guessing::Auto(Auto::Auto)));
        // `true` insists: a model without one is refused, as before.
        assert!(guesses(&without, Guessing::Set(true)));
        let mut insisting = without;
        insisting.guessing = true;
        assert!(insisting.validate().is_err());
        assert!(!guesses(&with, Guessing::Set(false)));
        // Each spelling reads.
        for (given, wanted) in [
            ("true", Guessing::Set(true)),
            ("false", Guessing::Set(false)),
        ] {
            let read = settings(&[&format!("model.guessing={given}")]).unwrap();
            assert_eq!(read.settings.model.guessing, wanted);
        }
    }

    #[test]
    fn hosts_whose_activations_differ_disagree() {
        let read = settings(&[]).unwrap();
        let shared = |dtype| shared(&read.settings, Some(true), dtype).unwrap();
        let config = serde_json::json!({"hidden": 8});
        let theirs = parts::agreement(&config, &shared(DType::F16));
        let same = |c: &Value| parts::agrees(c, &config);
        let error = parts::check(&theirs, same, &shared(DType::BF16), &[QUANTIZED]).unwrap_err();
        assert!(error.to_string().contains("activations differ"), "{error}");
        parts::check(&theirs, same, &shared(DType::F16), &[QUANTIZED]).unwrap();
    }

    #[test]
    fn experts_are_read_from_the_quantized_folder_alone_if_there_is_one() {
        let of = |names: &[&str]| {
            let desc = |name: &&str| ((*name).to_owned(), TensorDesc::new(DType::BF16, [2]));
            Described::new(names.iter().map(desc), [])
        };
        let checkpoint = of(&["dense", "model.embed_tokens.weight"]);
        let quantized = of(&["quantized"]);
        let (dir, other) = (Path::new("checkpoint"), Path::new("quantized"));
        let mut folder = Folder {
            dir,
            tensors: &checkpoint,
            experts: Some((other, &quantized)),
        };
        let (at, experts) = experts_of(&folder);
        assert_eq!(at, other);
        assert!(experts.source.tensor("dense").is_none());
        assert!(experts.source.tensor("quantized").is_some());
        // A catalog sees no expert of the checkpoint's in place of the quantized folder's, only its embedding.
        let source = cataloged(&experts, Described::default(), &checkpoint);
        assert!(source.tensor("dense").is_none());
        assert_eq!(rheon_arch_qwen4::stored(&source).unwrap(), DType::BF16);
        folder.experts = None;
        let (at, experts) = experts_of(&folder);
        assert_eq!(at, dir);
        assert!(experts.source.tensor("dense").is_some());
    }

    /// Experts in a folder of their own are quantized only if they are read so: an encoding of the `bf16` experts isn't, so a rank
    /// reading one agrees with a rank reading the checkpoint's.
    #[test]
    fn a_folder_of_bf16_experts_is_not_quantized() {
        let config: Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        let of = |names: &[(&str, DType, &[usize])]| {
            let desc = |(name, dtype, shape): &(&str, DType, &[usize])| {
                ((*name).to_owned(), TensorDesc::new(*dtype, shape.to_vec()))
            };
            Described::new(names.iter().map(desc), [])
        };
        let checkpoint = of(&[("model.embed_tokens.weight", DType::BF16, &[64, 32])]);
        let expert = "model.layers.0.mlp.experts.0.gate_proj";
        let plain = of(&[(&format!("{expert}.weight"), DType::BF16, &[16, 32])]);
        let stacked = "model.layers.0.mlp.switch_mlp.gate_proj";
        let packed = of(&[
            (&format!("{stacked}.weight"), DType::U32, &[8, 16, 4]),
            (&format!("{stacked}.scales"), DType::BF16, &[8, 16, 1]),
            (&format!("{stacked}.biases"), DType::BF16, &[8, 16, 1]),
        ]);
        let quantized = |experts: Option<&Described>| {
            let folder = Folder {
                dir: Path::new("checkpoint"),
                tensors: &checkpoint,
                experts: experts.map(|tensors| (Path::new("experts"), tensors)),
            };
            quantized(&folder, &config).unwrap()
        };
        assert_eq!(quantized(None), Some(false));
        assert_eq!(quantized(Some(&plain)), Some(false));
        assert_eq!(quantized(Some(&packed)), Some(true));
        // A folder without layer 0's first expert: the first it holds decides.
        let later = "model.layers.1.mlp.experts.3.gate_proj";
        let plain_later = of(&[(&format!("{later}.fractions"), DType::U8, &[16, 32])]);
        let packed_later = of(&[(&format!("{later}.palette"), DType::BF16, &[2, 2])]);
        assert_eq!(quantized(Some(&plain_later)), Some(false));
        assert_eq!(quantized(Some(&packed_later)), Some(true));
        // A folder holding none can't tell, and agrees with another rank's either way; another rank's of each kind disagree.
        assert_eq!(quantized(Some(&of(&[]))), None);
        let read = settings(&[]).unwrap();
        let shared = |quantized| shared(&read.settings, quantized, DType::BF16).unwrap();
        let model = serde_json::json!({"hidden": 8});
        let same = |c: &Value| parts::agrees(c, &model);
        for theirs in [Some(true), Some(false)] {
            let agreed = parts::agreement(&model, &shared(theirs));
            parts::check(&agreed, same, &shared(None), &[QUANTIZED]).unwrap();
            parts::check(&agreed, same, &shared(theirs), &[QUANTIZED]).unwrap();
            let other = theirs.map(|q| !q);
            assert!(parts::check(&agreed, same, &shared(other), &[QUANTIZED]).is_err());
        }
    }

    /// A routing rank holding no expert takes how they are stored from the serving rank's descriptions: plain `bf16` ones that a
    /// stacked folder stores, escaped ones, or packed ones; and catalogs plain ones as dense matrices.
    #[test]
    fn a_rank_holding_no_expert_reads_them_as_its_peer_describes() {
        let mut config: Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        config.guessing = false;
        let checkpoint = Described::new(
            [(
                "model.embed_tokens.weight".to_owned(),
                TensorDesc::new(DType::BF16, [64, 32]),
            )],
            [],
        );
        let names = rheon_arch_qwen4::expert_names(&config, &checkpoint).unwrap();
        let described = |parts: &[&str]| {
            let mut descs = Vec::new();
            let mut stored = Vec::new();
            for name in names.iter().flat_map(|l| l.experts.iter().flatten()) {
                let shape = if name.ends_with("down_proj") {
                    [32, 16]
                } else {
                    [16, 32]
                };
                for part in parts {
                    descs.push((
                        format!("{name}.{part}"),
                        TensorDesc::new(DType::BF16, shape),
                    ));
                }
                // As a stacked folder stores each matrix: under its stack's name.
                let (layer, rest) = name.split_once(".experts.").unwrap();
                let (_, matrix) = rest.split_once('.').unwrap();
                stored.push((name.clone(), format!("{layer}.switch_mlp.{matrix}")));
            }
            Described::new(descs, stored)
        };
        let plain = described(&["weight"]);
        assert_eq!(packed(&plain, &names), Some(false));
        assert_eq!(packed(&described(&["fractions"]), &names), Some(false));
        assert_eq!(
            packed(&described(&["weight", "scales"]), &names),
            Some(true)
        );
        assert_eq!(packed(&described(&[]), &names), None);
        // Cataloged as dense, not as the affine matrices a folder of its own once assumed.
        let read = settings(&[]).unwrap();
        let empty = Described::default();
        let catalog = |quantized| {
            let format = format(&config, &checkpoint, &read.settings.model, quantized).unwrap();
            let source = Layered(&empty, Layered(&plain, &checkpoint));
            rheon_arch_qwen4::catalog(&config, &format, &source)
        };
        catalog(false).unwrap();
        assert!(catalog(true).is_err());
    }
}

/// Qwen4's text files, with experts or without: its authors' encoder over their tokenizer.
#[cfg(feature = "chat")]
mod text_files {
    use std::path::Path;

    use rheon_arch_qwen4::chat;
    use rheon_tokens::Tokens;

    use super::{
        super::text::{HasText, HasTokenizer},
        Qwen4, Qwen4Dense,
    };

    /// Qwen4's text files for each of its families.
    macro_rules! qwen4_text {
        ($($family:ty),*) => {$(
            impl HasTokenizer for $family {
                fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
                    chat::tokens(dir)
                }
            }

            impl HasText for $family {
                type Format = chat::Qwen4;

                fn format(dir: &Path) -> rheon_chat::Result<chat::Qwen4> {
                    chat::Qwen4::from_folder(dir)
                }
            }
        )*};
    }

    qwen4_text!(Qwen4, Qwen4Dense);
}
