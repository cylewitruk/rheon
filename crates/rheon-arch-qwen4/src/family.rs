//! Qwen4 for the builder: its family, and its models, [`Qwen4Moe`], with experts as the authors store them read from the checkpoint's
//! files past the system's cache as routes pick them, its n-gram tables read from disk, alone or split over ranks; and [`Qwen4`],
//! without experts. [`TUNING`] and [`DENSE`] are their tuning, to which each host adds its own paths and room. [`Qwen4_35B_A3B`] is a
//! release. Their matrices are in any format, the experts' too, which may be read from a folder of their own.
//!
//! The rank that serves runs a share of every layer's experts, spread evenly; the rank that routes runs the rest and everything else.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use rheon::{
    Error, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertStore, FromFiles, LayerNames,
    ReadBack, Result, TensorSource,
    builder::{
        guesser::Routers,
        parts::failed,
        text::{HasText, HasTokenizer},
    },
    chat::Result as ChatResult,
    experts_ssd::DiskRows,
    experts_store::Home,
    family::{
        self, Dense, ExpertParts, ExpertSource, Family, LoadDense, LoadRouted, Loaded, Migrate,
        Names, Opened, Reads, Release, Routed, Size, Sizes, Tables, tagged_as,
    },
    layers::{
        base::Add,
        embed::{NGramIds, StreamGate},
        moe::{Best, Lists, MoeBlock, MoeRouted, OfScores, Packed, PackedRoutes, Softmax, Swiglu},
        ssm::ShortConv,
    },
    predict::Gate,
    settings::{self, Section, Sections, Settings},
    tokens::Tokens,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use rheon::{builder::sections::TableSettings, migrate::MigrateSettings};

use crate::{Config, FeedKind, Qwen4Ops, chat, load_with_rows, mlx_stacks, of_guess, stacks};

/// The tuning of Qwen4 with experts on Apple hosts, in TOML: the first of the settings' layers.
pub const TUNING: &str = include_str!("../presets/qwen4.toml");

/// The same of Qwen4 without experts.
pub const DENSE: &str = include_str!("../presets/qwen4-dense.toml");

/// The model's experts, in format `Q`.
pub type Experts<Q> = crate::Experts<Q>;
/// Its route: finished on the device, which every layer that lands reads, so that every arm reads the same picks.
pub type Route = Packed<Softmax, Best, OfScores>;
/// The model on backend `B`, its matrices in format `Q`, over store `S`: layers whose experts all stay run from the route on the device; its n-gram tables' rows
/// read from disk, if asked for.
pub type Model<B, Q, S> = crate::Qwen4<B, Q, S, Lists<B, Experts<Q>>, Route, DiskRows>;

/// Qwen4's family.
pub struct Qwen4Family;

impl Family for Qwen4Family {
    const NAME: &'static str = "qwen4";
    type Config = Config;
    type Options = Options;

    /// Wherever a checkpoint keeps its text model; its experts stacked as its authors stack them, or as MLX does, or each on its own.
    fn names() -> Names {
        Names {
            own: None,
            homes: Home::USUAL.to_vec(),
            embedding: "embed_tokens",
            stacks: vec![stacks(), mlx_stacks()],
        }
    }

    fn experts(config: &Config, options: &Options, home: Home) -> Result<Vec<LayerNames>> {
        if !matches!(config.feed, FeedKind::Experts { .. }) {
            return Ok(Vec::new());
        }
        crate::expert_names(
            &running(config.clone(), options.model.guessing),
            home.prefix,
        )
    }

    /// Its text model's and those of the layer that guesses, where that is loaded: not the vision tower's, nor other layers' that
    /// guess, nor a head's where that is the embedding.
    fn reads(config: &Config, options: &Options) -> impl Fn(&str) -> Reads {
        let (names, layers, tied) = (Self::names(), config.layers.len(), config.tied);
        let guesses = guesses(config, options.model.guessing);
        move |name| {
            let text = names.of_text(name, 0..layers, &["embed_tokens", "hyper_connection_mixer"]);
            let guess = guesses && of_guess(name);
            if !text && !guess && (tied || !names.of_head(name)) {
                Reads::Nothing
            } else if name.contains(".ple_embedding.") {
                Reads::Table
            } else if name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.") {
                Reads::Expert
            } else {
                Reads::Matrix
            }
        }
    }
}

/// Qwen4's options: how a model of it runs.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The model.
    pub model: ModelSettings,
    /// The n-gram tables.
    pub tables: TableSettings,
}

impl Sections for Options {
    fn read(settings: &mut Settings) -> settings::Result<Self> {
        check_replaced(settings)?;
        Ok(Self {
            model: settings.section()?,
            tables: settings.section()?,
        })
    }
}

/// Fails if `settings` hold one that the files took the place of.
fn check_replaced(settings: &Settings) -> settings::Result<()> {
    let gone = ["model.bits", "model.group_size"];
    match gone.into_iter().find(|name| settings.has(name)) {
        Some(name) => Err(settings::Error::new(format!(
            "{name} is gone: the files say how their experts are quantized, by config.json, their metadata or their tensors' shapes"
        ))),
        None => Ok(()),
    }
}

/// How the model runs.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelSettings {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: Guessing,
}

impl Section for ModelSettings {
    const NAME: &'static str = "model";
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

impl Default for Guessing {
    /// Never.
    fn default() -> Self {
        Self::Set(false)
    }
}

/// The word `"auto"`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Auto {
    /// `"auto"`.
    Auto,
}

/// Qwen4 with experts, of any size.
pub struct Qwen4Moe;

impl family::Model for Qwen4Moe {
    type Family = Qwen4Family;
    type Kind = Routed;
    const OWN_EXPERTS: bool = true;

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

    /// Guessing, where the checkpoint has a layer that does.
    fn migrating(read: &Config, options: &Options) -> Options {
        let guessing = Guessing::Set(!read.guesses.is_empty());
        Options {
            model: ModelSettings { guessing },
            ..options.clone()
        }
    }
}

/// Qwen4 without experts, of any size.
pub struct Qwen4;

impl family::Model for Qwen4 {
    type Family = Qwen4Family;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["qwen4"], &["qwen4_text"])
    }

    fn fits(config: &Config) -> bool {
        matches!(config.feed, FeedKind::Dense { .. })
    }

    /// Whether it guesses, alone: it has no experts and no tables.
    fn options(settings: &mut Settings) -> settings::Result<Options> {
        check_replaced(settings)?;
        Ok(Options {
            model: settings.section()?,
            ..Options::default()
        })
    }
}

/// Qwen4-35B-A3B.
#[expect(non_camel_case_types, reason = "the release's name")]
pub type Qwen4_35B_A3B = Release<Qwen4_35BSizes>;

/// The sizes of [`Qwen4_35B_A3B`].
pub struct Qwen4_35BSizes;

impl Sizes for Qwen4_35BSizes {
    type Model = Qwen4Moe;
    const NAME: &'static str = "Qwen4-35B-A3B";

    fn sizes(config: &Config) -> Vec<Size> {
        let FeedKind::Experts {
            experts,
            top,
            inner,
            shared,
            ..
        } = config.feed
        else {
            return vec![Size::new("num_experts", 0, 256)];
        };
        vec![
            Size::new("num_hidden_layers", config.layers.len(), 40),
            Size::new("hidden_size", config.hidden, 2048),
            Size::new("vocab_size", config.vocab, 248_320),
            Size::new("num_experts", experts, 256),
            Size::new("num_experts_per_tok", top, 8),
            Size::new("moe_intermediate_size", inner, 512),
            Size::new("shared_expert_intermediate_size", shared, 512),
        ]
    }
}

/// A folder of Qwen4 with experts, read once.
pub struct Prepared<'a, T, Q> {
    folder: Opened<'a, T, Q>,
    /// Its config, as the options change it, its activations' type known.
    config: Config,
    /// What both ranks must share, but the config.
    shared: Value,
    tables: TableSettings,
}

/// Its matrices in any format.
impl<Q: FromFiles> ExpertSource<Q> for Qwen4Moe {
    type Experts = Experts<Q>;
    type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T, Q>;

    fn prepare<'a, T: TensorSource + 'a>(
        folder: Opened<'a, T, Q>,
        (read, _): (Config, &Value),
        options: &Options,
    ) -> Result<Prepared<'a, T, Q>> {
        let config = crate::typed(&read, &folder.format, &folder.tensors)?;
        let shared = shared(&options.model, &config)?;
        Ok(Prepared {
            folder,
            config: running(config, options.model.guessing),
            shared,
            tables: options.tables.clone(),
        })
    }

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p Opened<'a, T, Q> {
        &prepared.folder
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> Value {
        prepared.shared.clone()
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        let folder = &prepared.folder;
        crate::catalog_in(
            &prepared.config,
            &folder.experts.format,
            source,
            folder.home.prefix,
        )
    }

    fn runs<'a, T: TensorSource + 'a>(_: &Prepared<'a, T, Q>, _: ExpertKey) -> bool {
        true
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p impl ExpertArithmetic<Experts<Q>> {
        &prepared.config
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> usize {
        match prepared.config.feed {
            FeedKind::Experts { top, .. } => top,
            FeedKind::Dense { .. } => 0,
        }
    }
}

/// Its routers, for a guesser.
impl<Q: FromFiles> Routers<Q> for Qwen4Moe {
    type Score = Softmax;
    type Pick = Best;

    /// Its routers rank as the model's route does: a softmax of logits of the activations' type, then the best, with no bias.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
    ) -> Result<BTreeMap<u16, Gate<Softmax, Best>>> {
        let FeedKind::Experts { experts, .. } = prepared.config.feed else {
            return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
        };
        let folder = &prepared.folder;
        let (dtype, routers) = crate::routers(&prepared.config, &folder.format, &folder.tensors)?;
        (routers.into_iter())
            .map(|(layer, weight)| {
                let gate = Gate::<Softmax, Best>::new(weight, experts, dtype, Vec::new())?;
                Ok((layer, gate))
            })
            .collect()
    }
}

/// On any backend that has its layers, routes on the device and runs a layer's experts from the route there, its matrices in any
/// format that they read.
impl<B, Q> LoadRouted<B, Q> for Qwen4Moe
where
    B: Qwen4Ops<Q>
        + Add
        + MoeBlock<Swiglu, Q>
        + MoeRouted<Swiglu, Q>
        + NGramIds
        + PackedRoutes<Softmax, OfScores>
        + ReadBack
        + ShortConv
        + StreamGate,
    Q: FromFiles,
{
    type Model<S: ExpertStore<B> + 'static> = Model<B, Q, Arc<S>>;

    /// Its n-gram tables' rows read from the checkpoint's files if the options say so.
    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Prepared<'a, T, Q>,
        parts: ExpertParts<Experts<Q>, S>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        let (settings, folder) = (&prepared.tables, &prepared.folder);
        let tables = Tables::default();
        let open = |names: &[String]| settings.open(folder.dir, names, &tables);
        let model = load_with_rows(
            backend,
            &prepared.config,
            &folder.format,
            &folder.tensors,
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

/// On any backend that has its layers, its matrices in any format that they read.
impl<B: Qwen4Ops<Q> + ReadBack, Q: FromFiles> LoadDense<B, Q> for Qwen4 {
    type Model = crate::Qwen4Plain<B, Q>;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        folder: &Opened<'_, T, Q>,
        config: Config,
        options: &Options,
    ) -> Result<Loaded<B, Self::Model>> {
        let config = running(config, options.model.guessing);
        let model = crate::load_dense(backend, &config, &folder.format, &folder.tensors)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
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

/// `read`, a model's config, guessing as `guessing` says.
fn running(mut read: Config, guessing: Guessing) -> Config {
    read.guessing = guesses(&read, guessing);
    read
}

/// What both ranks must share, but the config: the `model` section, and the type of the activations they exchange, which a rank may
/// take from its checkpoint.
fn shared(settings: &ModelSettings, config: &Config) -> Result<Value> {
    let model = serde_json::to_value(settings).map_err(failed)?;
    let activations = format!("{:?}", config.streams.dtype);
    Ok(serde_json::json!({"model": model, "activations": activations}))
}

impl<Q: FromFiles> Migrate<Q> for Qwen4Moe {
    type Experts = Experts<Q>;

    /// The layer that guesses' too, where the checkpoint has one, whether or not the engine guesses.
    fn every_expert<T: TensorSource>(
        tensors: &Opened<'_, T, Q>,
        read: Config,
        options: &Options,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        let every = <Self as family::Model>::migrating(&read, options)
            .model
            .guessing;
        let config = crate::typed(&read, &tensors.format, &tensors.tensors)?;
        let experts = &tensors.experts;
        let prefix = tensors.home.prefix;
        crate::catalog_in(
            &running(config, every),
            &experts.format,
            &experts.tensors,
            prefix,
        )
    }
}

/// Qwen4's text files, for each of its models: its authors' encoder over their tokenizer.
macro_rules! qwen4_text {
    ($($model:ty),*) => {$(
        impl HasTokenizer for $model {
            fn tokenizer(dir: &Path) -> ChatResult<Tokens> {
                chat::tokens(dir)
            }
        }

        impl HasText for $model {
            type Format = chat::Qwen4;

            fn format(dir: &Path) -> ChatResult<chat::Qwen4> {
                chat::Qwen4::from_folder(dir)
            }
        }
    )*};
}

qwen4_text!(Qwen4Moe, Qwen4);

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon::{
        DType, Described, Layered, Numbers, TensorDesc, TensorFile,
        builder::{
            parts,
            sections::{DenseSettings, RoutedSettings},
        },
        cpu,
        family::{Model as _, Tensors},
        parallel_expert::{self as parallel, Quantized},
        quant_mlx::Affine,
        settings::Layers,
    };

    use super::*;

    /// The tuning with a host's room and each of `changes`.
    fn layers(changes: &[&str]) -> Layers {
        let mut layers = Layers::new().toml(TUNING);
        for change in ["store.gib=24"].iter().chain(changes) {
            layers = layers.change(change).unwrap();
        }
        layers
    }

    /// What a build reads of `layers`, and what it and a migration leave unread.
    fn read(layers: Layers) -> Result<(RoutedSettings<cpu::Backend, Qwen4Moe>, Vec<String>)> {
        let mut settings = layers.settings().map_err(failed)?;
        let build = RoutedSettings::read(&mut settings)?;
        let _: MigrateSettings = settings.section().map_err(failed)?;
        Ok((build, settings.unread()))
    }

    /// The model's settings as the tuning has them.
    fn tuned() -> ModelSettings {
        read(layers(&[])).unwrap().0.options.model
    }

    #[test]
    fn the_tuning_reads_with_a_hosts_room_and_nothing_left_over() {
        let (build, unread) = read(layers(&[])).unwrap();
        assert_eq!(unread, [""; 0]);
        assert!(build.options.tables.on_disk);
        assert_eq!(build.options.tables.window_kb, 4);
        // A host's room is its own: without it, nothing is read.
        assert!(read(Layers::new().toml(TUNING)).is_err());
        // The setting that `migrate.encoding` replaced is refused, naming it.
        let got = read(layers(&["migrate.palette=true"])).map(drop);
        assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
        // So are those the files took the place of, with experts or without.
        for gone in ["model.bits=4", "model.group_size=64"] {
            let name = gone.split('=').next().unwrap();
            let refused = |got: Result<()>| {
                assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains(name) && m.contains("the files say"));
            };
            refused(read(layers(&[gone])).map(drop));
            let mut given = Layers::new().change(gone).unwrap().settings().unwrap();
            refused(DenseSettings::<cpu::Backend, Qwen4>::read(&mut given).map(drop));
        }
    }

    #[test]
    fn without_a_preset_it_doesnt_guess_and_reads_its_tables_from_disk() {
        let room = Layers::new().set("store.gib", 1.into()).unwrap();
        let (build, _) = read(room).unwrap();
        assert_eq!(build.options.model.guessing, Guessing::Set(false));
        // The tables' defaults are the tuning's.
        let (tuned, _) = read(layers(&[])).unwrap();
        let table = |settings: &TableSettings| serde_json::to_value(settings).unwrap();
        assert_eq!(table(&build.options.tables), table(&tuned.options.tables));
    }

    #[test]
    fn without_experts_it_reads_neither_their_settings_nor_tables() {
        let mut given = layers(&[]).settings().unwrap();
        let build = DenseSettings::<cpu::Backend, Qwen4>::read(&mut given).unwrap();
        assert_eq!(build.options.model.guessing, Guessing::Auto(Auto::Auto));
        let unread = given.unread();
        let want = [
            "guesses",
            "link",
            "load",
            "migrate",
            "placement",
            "store",
            "tables",
        ];
        assert_eq!(unread, want);
        // Its own preset leaves nothing unread.
        let mut given = Layers::new().toml(DENSE).settings().unwrap();
        DenseSettings::<cpu::Backend, Qwen4>::read(&mut given).unwrap();
        assert_eq!(given.unread(), [""; 0]);
    }

    /// The made-up model's `config.json` in Qwen4-35B-A3B's sizes.
    fn released() -> Value {
        let document = include_str!("../tests/fixtures/moe.json");
        let mut document: Value = serde_json::from_str(document).unwrap();
        let text = &mut document["text_config"];
        for (name, size) in [
            ("num_hidden_layers", 40),
            ("hidden_size", 2048),
            ("vocab_size", 248_320),
            ("num_experts", 256),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", 512),
            ("shared_expert_intermediate_size", 512),
        ] {
            text[name] = size.into();
        }
        text["layer_types"] = vec!["linear_attention"; 40].into();
        document
    }

    #[test]
    fn qwen4_35b_a3b_is_of_its_sizes_alone() {
        let config = |document: &Value| Qwen4Family::config(document).unwrap();
        let document = released();
        assert!(Qwen4_35B_A3B::fits(&config(&document)));
        Qwen4_35B_A3B::check(&config(&document)).unwrap();
        // Another size is refused, naming the release and the first that differs; the model itself is of any.
        let mut other = document;
        other["text_config"]["num_experts"] = 512.into();
        other["text_config"]["num_experts_per_tok"] = 10.into();
        let other = config(&other);
        assert!(Qwen4Moe::fits(&other) && !Qwen4_35B_A3B::fits(&other));
        let error = Qwen4_35B_A3B::check(&other).unwrap_err().to_string();
        let named = "not Qwen4-35B-A3B: its num_experts is 256, and this config's 512";
        assert!(error.contains(named), "{error}");
        // So is one without experts.
        let dense = include_str!("../tests/fixtures/dense.json");
        let dense = config(&serde_json::from_str(dense).unwrap());
        let error = Qwen4_35B_A3B::check(&dense).unwrap_err().to_string();
        assert!(error.contains("num_experts"), "{error}");
    }

    #[test]
    fn it_reads_what_its_models_load_and_nothing_else() {
        let document = include_str!("../tests/fixtures/moe.json");
        let config: Config = serde_json::from_str(document).unwrap();
        let last = config.layers.len() - 1;
        let of = |guessing: Guessing| Options {
            model: ModelSettings { guessing },
            ..Options::default()
        };
        let auto = of(Guessing::Auto(Auto::Auto));
        let read = |config: &Config, name: &str| Qwen4Family::reads(config, &auto)(name);
        for prefix in ["model.", "model.language_model.", "language_model.model."] {
            for (name, want) in [
                ("embed_tokens.weight".into(), Reads::Matrix),
                (
                    "hyper_connection_mixer.hc_norm.weight".into(),
                    Reads::Matrix,
                ),
                (format!("layers.{last}.mlp.gate.weight"), Reads::Matrix),
                (
                    format!("layers.{last}.mlp.experts.gate_up_proj"),
                    Reads::Expert,
                ),
                (
                    "layers.0.mlp.switch_mlp.up_proj.weight".into(),
                    Reads::Expert,
                ),
                (
                    "layers.1.ple.ple_embedding.ngram_embedding.weight".into(),
                    Reads::Table,
                ),
                (
                    format!("layers.{}.mlp.gate.weight", last + 1),
                    Reads::Nothing,
                ),
                ("visual.blocks.0.attn.proj.weight".into(), Reads::Nothing),
            ] {
                let name = format!("{prefix}{name}");
                assert_eq!(read(&config, &name), want, "{name}");
            }
        }
        for (name, want) in [
            ("lm_head.weight", Reads::Matrix),
            ("language_model.lm_head.weight", Reads::Matrix),
            ("mtp.fc_hidden.weight", Reads::Matrix),
            ("mtp.layers.0.mlp.experts.down_proj", Reads::Expert),
            ("mtp.layers.1.mlp.experts.down_proj", Reads::Nothing),
            ("visual.merger.norm.weight", Reads::Nothing),
        ] {
            assert_eq!(read(&config, name), want, "{name}");
        }
        // The layer that guesses is loaded only where the model guesses.
        let silent = of(Guessing::Set(false));
        for name in ["mtp.fc_hidden.weight", "mtp.layers.0.mlp.experts.down_proj"] {
            assert_eq!(Qwen4Family::reads(&config, &silent)(name), Reads::Nothing);
        }
        // A head that is the embedding, and a layer that guesses in a way that rheon doesn't run, are never loaded.
        let mut other = config;
        (other.tied, other.guesses) = (true, vec![None]);
        for name in ["lm_head.weight", "mtp.fc_hidden.weight"] {
            assert_eq!(read(&other, name), Reads::Nothing, "{name}");
        }
    }

    #[test]
    fn guessing_is_auto_and_runs_where_the_checkpoint_has_a_layer_that_guesses() {
        assert_eq!(tuned().guessing, Guessing::Auto(Auto::Auto));
        let with: Config =
            serde_json::from_str(include_str!("../tests/fixtures/moe.json")).unwrap();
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
            let (read, _) = read(layers(&[&format!("model.guessing={given}")])).unwrap();
            assert_eq!(read.options.model.guessing, wanted);
        }
    }

    /// The made-up model's `config.json`, and its config with the type of its activations.
    fn made(dtype: DType) -> (Value, Config) {
        let document: Value =
            serde_json::from_str(include_str!("../tests/fixtures/moe.json")).unwrap();
        let mut config = Qwen4Family::config(&document).unwrap().typed(dtype);
        config.guessing = false;
        (document, config)
    }

    #[test]
    fn hosts_whose_activations_differ_disagree() {
        let shared = |dtype| {
            let mut read = made(dtype).1;
            read.dtype = None;
            shared(&tuned(), &read.typed(dtype)).unwrap()
        };
        let (config, none) = (serde_json::json!({"hidden": 8}), BTreeMap::new());
        let theirs = parts::agreement(&config, &shared(DType::F16), &Numbers::new(), &none);
        let same = |c: &Value| parts::agrees(c, &config);
        let error =
            parts::check(&theirs, same, &shared(DType::BF16), &Numbers::new(), &none).unwrap_err();
        assert!(error.to_string().contains("activations differ"), "{error}");
        parts::check(&theirs, same, &shared(DType::F16), &Numbers::new(), &none).unwrap();
    }

    /// Tensors of these names, types and shapes, of zeros.
    fn zeros(tensors: &[(&str, DType, &[usize])]) -> TensorFile {
        let mut file = TensorFile::default();
        for (name, dtype, shape) in tensors {
            let desc = TensorDesc::new(*dtype, shape.to_vec());
            let bytes = vec![0; desc.byte_len()];
            file.insert((*name).to_owned(), desc, bytes).unwrap();
        }
        file
    }

    /// The model's folder, its embedding and one expert's matrix, and a folder of experts, if any, opened in affine.
    fn opened<'a>(
        checkpoint: &'a TensorFile,
        experts: Option<&'a TensorFile>,
    ) -> Result<Opened<'a, TensorFile, Affine>> {
        let tensors = Tensors::new(Path::new("checkpoint"), checkpoint).stored_as::<Affine>();
        let tensors = match experts {
            Some(experts) => tensors.experts_from(Path::new("experts"), experts),
            None => tensors,
        };
        let (document, config) = made(DType::BF16);
        Opened::of::<Qwen4Moe>(&tensors, (&config, &document), &Options::default(), true)
    }

    const EMBEDDING: (&str, DType, &[usize]) =
        ("model.embed_tokens.weight", DType::BF16, &[64, 32]);

    #[test]
    fn experts_are_read_from_their_own_folder_alone_if_there_is_one() {
        let expert = "model.layers.0.mlp.experts.0.gate_proj.weight";
        let checkpoint = zeros(&[EMBEDDING, (expert, DType::BF16, &[16, 32])]);
        let stack =
            |part: &str| format!("model.language_model.layers.0.mlp.switch_mlp.{part}_proj.weight");
        let apart = zeros(&[
            (&stack("gate"), DType::F32, &[8, 16, 32]),
            (&stack("up"), DType::F32, &[8, 16, 32]),
            (&stack("down"), DType::F32, &[8, 32, 16]),
        ]);
        let read = opened(&checkpoint, Some(&apart)).unwrap();
        assert_eq!(read.experts.dir, Path::new("experts"));
        // By the model folder's names, whatever the experts' own folder calls them.
        let found = read.experts.tensors.tensor(expert).unwrap();
        assert_eq!(found.desc().dtype, DType::F32);
        assert!(
            read.experts
                .tensors
                .tensor("model.embed_tokens.weight")
                .is_none()
        );
        let alone = opened(&checkpoint, None).unwrap();
        assert_eq!(alone.experts.dir, Path::new("checkpoint"));
        let found = alone.experts.tensors.tensor(expert).unwrap();
        assert_eq!(found.desc().dtype, DType::BF16);
    }

    /// Experts in a folder of their own are quantized only if they are read so: an encoding of the `bf16` experts isn't, so a rank
    /// reading one agrees with a rank reading the checkpoint's. A folder holding none tells nothing, and agrees with either.
    #[test]
    fn ranks_agree_on_whether_their_experts_are_quantized() {
        let (_, config) = made(DType::BF16);
        let checkpoint = zeros(&[EMBEDDING]);
        let quantized = |tensors: &[(&str, DType, &[usize])]| {
            let experts = zeros(tensors);
            let read = opened(&checkpoint, Some(&experts)).unwrap().experts;
            let experts = crate::catalog_in(&config, &read.format, &read.tensors, "model.");
            parallel::quantized(&experts.unwrap()).unwrap()
        };
        let expert = |layer: usize| {
            ["gate", "up", "down"]
                .map(|m| format!("model.layers.{layer}.mlp.experts.3.{m}_proj.weight"))
        };
        let plain = |layer| {
            let [gate, up, down] = &expert(layer);
            quantized(&[
                (gate, DType::BF16, &[16, 32]),
                (up, DType::BF16, &[16, 32]),
                (down, DType::BF16, &[32, 16]),
            ])
        };
        // Stacked, but for a down matrix whose columns no group fits: left plain.
        let parts = ["gate", "up"].map(|m| {
            ["weight", "scales", "biases"]
                .map(|p| format!("model.layers.0.mlp.switch_mlp.{m}_proj.{p}"))
        });
        let down = "model.layers.0.mlp.switch_mlp.down_proj.weight";
        let packed = |bits: usize| {
            let mut tensors: Vec<(&str, DType, Vec<usize>)> =
                vec![(down, DType::BF16, vec![8, 32, 16])];
            for [weight, scales, biases] in &parts {
                tensors.push((weight, DType::U32, vec![8, 16, bits]));
                tensors.push((scales, DType::BF16, vec![8, 16, 1]));
                tensors.push((biases, DType::BF16, vec![8, 16, 1]));
            }
            let tensors: Vec<_> = tensors
                .iter()
                .map(|(n, t, s)| (*n, *t, s.as_slice()))
                .collect();
            quantized(&tensors)
        };
        let (none, four) = (quantized(&[]), packed(4));
        assert!(none.is_empty());
        assert_eq!(
            plain(0)[&0],
            [(vec!["not quantized".into(); 3], vec![[3, 3]])]
        );
        let [(said, all)] = &four[&0][..] else {
            panic!("{four:?}")
        };
        assert_eq!(said[0], "affine of bits 4, group_size 32");
        assert_eq!(*all, [[0, 7]]);
        let model = serde_json::json!({"hidden": 8});
        let agree = |theirs: &Quantized, ours: &Quantized| {
            let shared = shared(&tuned(), &config).unwrap();
            let agreed = parts::agreement(&model, &shared, &Numbers::new(), theirs);
            parts::check(
                &agreed,
                |c| parts::agrees(c, &model),
                &shared,
                &Numbers::new(),
                ours,
            )
        };
        for theirs in [&plain(0), &four] {
            agree(theirs, &none).unwrap();
            agree(theirs, theirs).unwrap();
        }
        agree(&plain(1), &four).unwrap();
        for (theirs, ours) in [(plain(0), &four), (packed(8), &four)] {
            let error = agree(&theirs, ours).unwrap_err().to_string();
            assert!(error.contains("layer 0"), "{error}");
        }
    }

    /// A routing rank holding no expert takes how they are stored from the serving rank's descriptions: plain `bf16` ones that a
    /// stacked folder stores, or packed ones, whose numbers it needn't know.
    #[test]
    fn a_rank_holding_no_expert_reads_them_as_its_peer_describes() {
        let (_, config) = made(DType::BF16);
        let checkpoint = zeros(&[EMBEDDING]);
        let experts = zeros(&[]);
        let held = opened(&checkpoint, Some(&experts)).unwrap();
        let names = crate::expert_names(&config, held.home.prefix).unwrap();
        // Gates and ups of 4 bits in groups of 32, if `packed`, whose downs no group fits.
        let described = |packed: bool| {
            let mut descs = Vec::new();
            for name in names.iter().flat_map(|l| l.experts.iter().flatten()) {
                let mut put = |part: &str, dtype, shape: [usize; 2]| {
                    descs.push((format!("{name}.{part}"), TensorDesc::new(dtype, shape)));
                };
                if name.ends_with("down_proj") {
                    put("weight", DType::BF16, [32, 16]);
                } else if packed {
                    put("weight", DType::U32, [16, 4]);
                    put("scales", DType::BF16, [16, 1]);
                    put("biases", DType::BF16, [16, 1]);
                } else {
                    put("weight", DType::BF16, [16, 32]);
                }
            }
            Described::new(descs)
        };
        for packed in [false, true] {
            let source = Layered(&held.experts.tensors, described(packed));
            let format = &held.experts.format;
            let catalog = crate::catalog_in(&config, format, &source, held.home.prefix).unwrap();
            let key = ExpertKey {
                layer: 0,
                expert: 0,
            };
            let layouts = catalog.layout(key).unwrap().matrices();
            let params = layouts[0]
                .layout
                .params()
                .map(|p| (p.bits(), p.group_size()));
            assert_eq!(params, packed.then_some((4, 32)));
            assert_eq!(layouts[2].layout.params(), None);
        }
    }
}
