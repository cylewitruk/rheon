//! Qwen4 for the builder: its family, and its models, [`Qwen4Moe`], with experts as the authors store them read from the checkpoint's
//! files past the system's cache as routes pick them, its n-gram tables read as the builder's `tables` settings say, alone or split over
//! ranks; and [`Qwen4`], without experts. Each is its spec ([`Specced`]): its loading contract is its spec's. [`TUNING`] and [`DENSE`]
//! are their tuning, to which each host adds its own paths and room. [`Qwen4_35B_A3B`] is a release. Their matrices are in any format,
//! the experts' too, which may be read from a folder of their own.
//!
//! The rank that serves runs a share of every layer's experts, spread evenly; the rank that routes runs the rest and everything else.

use std::{marker::PhantomData, path::Path};

use rheon::{
    Error, ExpertCatalog, FromFiles, LayerNames, Result, TensorSource,
    builder::text::{HasText, HasTokenizer},
    chat::{Fallback, Result as ChatResult},
    decoder::spec::{Alike, Spec},
    experts_store::Home,
    family::{
        self, Dense, Family, Migrate, Names, Opened, Reads, Release, Routed, Size, Sizes, Specced,
        has_tables, tagged_as,
    },
    settings::{self, Section, Sections, Settings},
    tokens::Tokens,
};
use rheon_core::error::Cause;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use rheon::migrate::MigrateSettings;

use crate::{
    Config, ConfigError, DenseChoices, Experts, FeedKind, Qwen4Choices, chat, mlx_stacks, of_guess,
    records,
    spec::{self, held},
    stacks,
};

/// The tuning of Qwen4 with experts on Apple hosts, in TOML: the first of the settings' layers.
pub const TUNING: &str = include_str!("../presets/qwen4.toml");

/// The same of Qwen4 without experts.
pub const DENSE: &str = include_str!("../presets/qwen4-dense.toml");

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

    /// Guessing as its options say.
    fn running(config: Config, options: &Options) -> Config {
        running(config, options.model.guessing)
    }

    fn config(document: &Value) -> Result<Config, Cause> {
        Config::try_from(document).map_err(Cause::new)
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate().map_err(ConfigError::into_execution)
    }

    /// Its routed model's records, the layer that guesses' too where it guesses, whether or not rheon runs a layer of its kind; none
    /// for its dense model.
    fn experts(config: &Config, _: &Options, home: Home) -> Result<Vec<LayerNames>> {
        if !matches!(config.feed, FeedKind::Experts { .. }) {
            return Ok(Vec::new());
        }
        records::<Qwen4Choices>(config, home)?
            .resolve()?
            .layer_names()
    }

    /// Its text model's and those of the layer that guesses, where that is loaded: not the vision tower's, nor other layers' that
    /// guess, nor a head's where that is the embedding.
    fn reads(config: &Config, _: &Options) -> impl Fn(&str) -> Reads {
        let (names, layers, tied) = (Self::names(), config.layers.len(), config.tied);
        let guesses = config.guessing;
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
}

impl Sections for Options {
    fn read(settings: &mut Settings) -> settings::Result<Self> {
        check_replaced(settings)?;
        Ok(Self {
            model: settings.section()?,
        })
    }
}

/// Fails if `settings` hold one that the files took the place of.
fn check_replaced(settings: &Settings) -> settings::Result<()> {
    let gone = ["model.bits", "model.group_size"];
    match gone.into_iter().find(|name| settings.has(name)) {
        Some(path) => Err(settings::Error::Removed {
            path,
            reason: "the files say how their experts are quantized, by config.json, their metadata or their tensors' shapes",
        }),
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

/// Qwen4 with experts, of any size, of choices `C` alike its own ([`Qwen4Choices`]).
pub struct Qwen4Moe<C = Qwen4Choices>(PhantomData<fn() -> C>);

/// Its n-gram tables are read as the builder's `tables` settings say.
impl<C: Alike<Qwen4Choices>> family::Model for Qwen4Moe<C> {
    type Family = Qwen4Family;
    type Kind = Routed;
    const OWN_EXPERTS: bool = true;
    const TABLES: bool = has_tables::<C>();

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
    fn migrating(read: &Config, _: &Options) -> Options {
        let guessing = Guessing::Set(!read.guesses.is_empty());
        Options {
            model: ModelSettings { guessing },
        }
    }
}

/// Qwen4 without experts, of any size, of choices `C` alike its own ([`DenseChoices`]).
pub struct Qwen4<C = DenseChoices>(PhantomData<fn() -> C>);

impl<C: Alike<DenseChoices>> family::Model for Qwen4<C> {
    type Family = Qwen4Family;
    type Kind = Dense;
    const TABLES: bool = has_tables::<C>();

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["qwen4"], &["qwen4_text"])
    }

    fn fits(config: &Config) -> bool {
        matches!(config.feed, FeedKind::Dense { .. })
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

/// Its spec of its config, which it loads by and runs with, of its choices; by default on any backend that has its layers, routing on
/// the device and running a layer's experts from the route there, its matrices in any format that they read.
impl<C: Alike<Qwen4Choices>> Specced for Qwen4Moe<C> {
    type Choices = C;

    fn spec(config: &Config, _: &Options, home: Home, _: Option<&Tokens>) -> Result<Spec<C>> {
        Ok(spec::spec::<Qwen4Choices>(config, home)?.chosen())
    }

    /// The `model` section, which says whether it guesses.
    fn shared(options: &Options, _: &Value) -> Result<Map<String, Value>> {
        let model = serde_json::to_value(&options.model).map_err(Error::request)?;
        Ok(Map::from_iter([("model".into(), model)]))
    }
}

/// Its spec of its config, of its choices; by default on any backend that has its layers, its matrices in any format that they read.
impl<C: Alike<DenseChoices>> Specced for Qwen4<C> {
    type Choices = C;

    fn spec(config: &Config, _: &Options, home: Home, _: Option<&Tokens>) -> Result<Spec<C>> {
        Ok(spec::spec::<DenseChoices>(config, home)?.chosen())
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

/// Of the checkpoint's records, as its authors store them, whatever its choices.
impl<Q: FromFiles, C: Alike<Qwen4Choices>> Migrate<Q> for Qwen4Moe<C> {
    type Experts = Experts<Q>;

    /// Its spec's records: the layer that guesses' too, where the checkpoint has one, whether or not the engine guesses or runs a layer of
    /// its kind.
    fn every_expert<T: TensorSource>(
        tensors: &Opened<T, Q>,
        read: Config,
        options: &Options,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        let every = <Self as family::Model>::migrating(&read, options)
            .model
            .guessing;
        let records = records::<Qwen4Choices>(&running(read, every), tensors.home)?;
        let resolved = records
            .resolve()?
            .typed(&tensors.format, &tensors.tensors)?;
        held(&resolved, &tensors.experts.format, &tensors.experts.tensors)
    }
}

/// Qwen4's text files, for each of its models: its authors' encoder over their tokenizer.
macro_rules! qwen4_text {
    ($($model:ident: $preset:ty),*) => {$(
        impl<C: Alike<$preset>> HasTokenizer for $model<C> {
            fn tokenizer(dir: &Path) -> ChatResult<Tokens> {
                chat::tokens(dir)
            }

            fn ends(config: &Config) -> &[u32] {
                &config.ends
            }
        }

        impl<C: Alike<$preset>> HasText for $model<C> {
            type Format = chat::Qwen4;

            fn format(dir: &Path, ends: Fallback<'_>) -> ChatResult<chat::Qwen4> {
                chat::Qwen4::from_folder(dir, ends)
            }
        }
    )*};
}

qwen4_text!(Qwen4Moe: Qwen4Choices, Qwen4: DenseChoices);

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::BTreeMap};

    use rheon::{
        DType, Described, ExpertKey, Layered, Numbers, QuantFormat, TensorDesc, TensorFile,
        builder::{
            BuildError, BuildResult, ModelError, parts,
            sections::{DenseSettings, RoutedSettings, TableSettings},
        },
        family::{FromFolder, Model as _, Tensors},
        parallel_expert::{self as parallel, Quantized},
        quant_mlx::Affine,
        settings::{Error as SettingsError, Layers},
    };

    use super::*;
    use rheon_testing::cause;
    use rheon_tuning::{guesses, placement, store};

    /// The tuning with each of `changes`.
    fn layers(changes: &[&str]) -> Layers {
        let layers = Layers::new().toml(TUNING);
        (changes.iter()).fold(layers, |layers, change| layers.change(change).unwrap())
    }

    /// What a build reads of `layers`, and what it and a migration leave unread.
    fn read(layers: Layers) -> BuildResult<(RoutedSettings<Qwen4Moe>, Vec<String>)> {
        let mut settings = layers.settings()?;
        let build = RoutedSettings::read(&mut settings)?;
        let _: MigrateSettings = settings.section()?;
        Ok((build, settings.unread()))
    }

    /// The model's settings as the tuning has them.
    fn tuned() -> ModelSettings {
        read(layers(&[])).unwrap().0.options.model
    }

    #[test]
    fn the_tuning_is_read_but_for_what_a_program_tunes() {
        let (build, unread) = read(layers(&[])).unwrap();
        assert_eq!(unread, ["guesses", "link", "load", "placement", "store"]);
        // What a program tunes, with a host's room, which is its own.
        let mut settings = layers(&["store.gib=24"]).settings().unwrap();
        let store = store::Tuning::read(&mut settings).unwrap();
        assert!(store.load.preload && store.load.stay);
        settings.section::<placement::Tuning>().unwrap();
        settings.section::<guesses::Tuning>().unwrap();
        assert_eq!(
            settings.unread(),
            ["engine", "link", "migrate", "model", "tables"]
        );

        let tables = build.tables.unwrap();
        assert_eq!((tables.on_disk, tables.window_kb), (Some(true), 4));
        // The setting that `migrate.encoding` replaced is refused, naming it.
        let got = read(layers(&["migrate.palette=true"])).map(drop);
        assert_matches!(
            &got,
            Err(BuildError::Settings(SettingsError::Removed {
                path: "migrate.palette",
                ..
            }))
        );
        // So are those the files took the place of, with experts or without.
        for gone in ["model.bits=4", "model.group_size=64"] {
            let name = gone.split('=').next().unwrap();
            let refused = |got: BuildResult<()>| {
                assert_matches!(
                    &got,
                    Err(BuildError::Settings(SettingsError::Removed { path, .. }))
                        if *path == name
                );
            };
            refused(read(layers(&[gone])).map(drop));
            let mut given = Layers::new().change(gone).unwrap().settings().unwrap();
            refused(DenseSettings::<Qwen4>::read(&mut given).map(drop));
        }
    }

    #[test]
    fn without_a_preset_it_doesnt_guess_and_reads_its_tables_from_its_folder() {
        let (build, _) = read(Layers::new()).unwrap();
        assert_eq!(build.options.model.guessing, Guessing::Set(false));

        // Unsaid, its tables' rows are read from its folder's files, which a family's model has.
        let tables = build.tables.unwrap();
        assert_eq!(tables.on_disk, None);
        assert!(
            tables
                .opener(Some(Path::new("checkpoint")))
                .unwrap()
                .on_disk()
        );

        // How they are read is the tuning's.
        let (tuned, _) = read(layers(&[])).unwrap();
        let reading = |settings: TableSettings| {
            let unsaid = TableSettings {
                on_disk: None,
                ..settings
            };
            serde_json::to_value(unsaid).unwrap()
        };
        assert_eq!(reading(tables), reading(tuned.tables.unwrap()));
    }

    #[test]
    fn without_experts_it_reads_neither_their_settings_nor_tables() {
        let mut given = layers(&[]).settings().unwrap();
        let build = DenseSettings::<Qwen4>::read(&mut given).unwrap();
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
        DenseSettings::<Qwen4>::read(&mut given).unwrap();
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
        assert!(<Qwen4Moe>::fits(&other) && !Qwen4_35B_A3B::fits(&other));
        let error = Qwen4_35B_A3B::check(&other).unwrap_err();
        assert_matches!(
            cause(&error),
            ModelError::Size {
                model: "Qwen4-35B-A3B",
                name: "num_experts",
                release: 256,
                config: 512
            }
        );
        // So is one without experts.
        let dense = include_str!("../tests/fixtures/dense.json");
        let dense = config(&serde_json::from_str(dense).unwrap());
        let error = Qwen4_35B_A3B::check(&dense).unwrap_err();
        assert_matches!(
            cause(&error),
            ModelError::Size {
                name: "num_experts",
                ..
            }
        );
    }

    #[test]
    fn it_reads_what_its_models_load_and_nothing_else() {
        let document = include_str!("../tests/fixtures/moe.json");
        let config: Config = serde_json::from_str(document).unwrap();
        let last = config.layers.len() - 1;
        let of = |guessing: Guessing| Options {
            model: ModelSettings { guessing },
        };
        // Of the config that runs, as its options say.
        let reads = |config: &Config, options: &Options, name: &str| {
            let running = Qwen4Family::running(config.clone(), options);
            Qwen4Family::reads(&running, options)(name)
        };
        let auto = of(Guessing::Auto(Auto::Auto));
        let read = |config: &Config, name: &str| reads(config, &auto, name);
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
            assert_eq!(reads(&config, &silent, name), Reads::Nothing);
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

    /// What a rank of the made-up model, its activations of `dtype`, shares with the others, as the options say.
    fn shared_of(dtype: DType, options: &Options) -> Value {
        let checkpoint = zeros(&[EMBEDDING]);
        let (document, mut config) = made(dtype);
        config.dtype = None;
        let config = config.typed(dtype);
        let tensors = Tensors::new(Path::new("checkpoint"), &checkpoint).stored_as::<Affine>();
        let opened = Opened::of::<Qwen4Moe>(&tensors, (&config, &document), options, true);
        let prepared = Qwen4Moe::prepare(opened.unwrap(), (config, &document), options).unwrap();
        <Qwen4Moe as FromFolder<Affine>>::shared(&prepared)
    }

    #[test]
    fn hosts_whose_activations_differ_disagree() {
        let shared = |dtype| shared_of(dtype, &Options::default());
        let (config, none) = (serde_json::json!({"hidden": 8}), BTreeMap::new());
        let theirs = parts::agreement(&config, &shared(DType::F16), &Numbers::new(), &none);
        let same = |c: &Value| parts::agrees(c, &config);
        let error =
            parts::check(&theirs, same, &shared(DType::BF16), &Numbers::new(), &none).unwrap_err();
        assert_matches!(cause(&error), parts::AgreementError::Setting { key, .. } if key == "activations");
        parts::check(&theirs, same, &shared(DType::F16), &Numbers::new(), &none).unwrap();

        // Nor do hosts that guess and don't.
        let guessing = Options {
            model: ModelSettings {
                guessing: Guessing::Set(true),
            },
        };
        let error = parts::check(
            &theirs,
            same,
            &shared_of(DType::F16, &guessing),
            &Numbers::new(),
            &none,
        );
        assert!(error.is_err());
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
    ) -> Result<Opened<&'a TensorFile, Affine>> {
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

    /// Where the made-up model keeps its tensors.
    const MODEL: Home = Home::new("model.", "lm_head");

    /// The catalog of the experts of `config` that `source` holds in `format`, named where `home` says, its rows' type said.
    fn catalog_in<Q: QuantFormat>(
        config: &Config,
        format: &Q,
        source: &impl TensorSource,
        home: Home,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        let resolved = records::<Qwen4Choices>(config, home)?.resolve()?;
        held(&resolved.typed(format, source)?, format, source)
    }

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
        assert_eq!(read.experts.dir.as_deref(), Some(Path::new("experts")));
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
        assert_eq!(alone.experts.dir.as_deref(), Some(Path::new("checkpoint")));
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
            let experts = catalog_in(&config, &read.format, &read.tensors, MODEL);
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
            let shared = shared_of(DType::BF16, &Options::default());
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
            let error = agree(&theirs, ours).unwrap_err();
            assert_matches!(
                cause(&error),
                parts::AgreementError::Expert {
                    key: ExpertKey { layer: 0, .. },
                    ..
                }
            );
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
        let records = records::<Qwen4Choices>(&config, held.home).unwrap();
        let names = records.resolve().unwrap().layer_names().unwrap();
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
            let catalog = catalog_in(&config, format, &source, held.home).unwrap();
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
