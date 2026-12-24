//! GLM-5 for the builder: its family and its model ([`Glm5`]), whose experts are read from the model's files past the system's cache,
//! alone or split over ranks, guessing tokens and experts ahead; and GLM-5.3-Flash ([`Glm53Flash`]), with the reference's tuning
//! for it ([`REFERENCE`]), to which each host adds its own paths and room.
//!
//! The routing rank's experts are those its disks hold; every other, the extra layer's included, runs on the rank that serves.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use rheon::{
    Backend, DType, Dense, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertStore,
    FromFiles, LayerNames, Listed, Profile, ReadBack, Result, TensorSource,
    builder::{
        guesser::Routers,
        store::{ExpertFiles, MakeStore, Saved},
        text::{HasText, HasTokenizer, tokenizer_json},
    },
    chat::{Fallback, Result as ChatResult},
    experts_store::{Home, Stacks},
    family::{
        self, DiskTables, ExpertParts, ExpertSource, Family, Form, FromFolder, LoadRouted, Loaded,
        Migrate, Names, Opened, OpenedExperts, Reads, Release, Routed, Size, Sizes, Tensors, Told,
        cataloged, tagged_as,
    },
    layers::moe::{Best, MoeBlock, MoeRouter, Sigmoid, Swiglu},
    predict::Gate,
    settings::Section,
    tokens::Tokens,
};
use rheon_core::error::Cause;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use rheon::migrate::MigrateSettings;

use crate::{Checkpoint, Config, ConfigError, FeedForwardKind, Glm5Ops, Parts, Preset, chat};

/// The reference's tuning of GLM-5.3-Flash on two Apple hosts, in TOML: the first of the settings' layers.
pub const REFERENCE: &str = include_str!("../presets/glm5-flash.toml");

/// The model's experts, in format `Q`.
pub type Experts<Q> = <Preset<Q> as Parts>::Experts;
/// The model on backend `B`, its matrices in format `Q`, over store `S`.
pub type Model<B, Q, S> = crate::Glm5<B, Preset<Q>, S>;

/// How a model's arithmetic rounds.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Rounding {
    /// rheon's own: as seldom as the model's code, or less.
    #[default]
    Native,
    /// As the engine that runs are replayed from.
    Replay,
}

/// GLM-5's options: how a model of it runs.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelSettings {
    /// How its arithmetic rounds.
    pub profile: Rounding,
    /// Whether its extra layer guesses the token after each step's last.
    pub drafts: bool,
}

impl Section for ModelSettings {
    const NAME: &'static str = "model";
}

/// GLM-5's family.
pub struct Glm5Family;

impl Family for Glm5Family {
    const NAME: &'static str = "glm5";
    type Config = Config;
    type Options = ModelSettings;

    /// Rounding as its options say, and guessing if they draft.
    fn running(config: Config, options: &ModelSettings) -> Config {
        Config {
            guessing: options.drafts,
            ..rounding(config, options)
        }
    }

    fn config(document: &Value) -> Result<Config, Cause> {
        Config::try_from(document).map_err(Cause::new)
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate().map_err(ConfigError::into_execution)
    }

    /// Wherever a checkpoint keeps its text model, its experts each on their own or stacked as MLX stacks them.
    fn names() -> Names {
        Names {
            own: Some(crate::HOME),
            homes: Home::USUAL.to_vec(),
            embedding: "embed_tokens",
            stacks: vec![Stacks::new("experts", "switch_mlp")],
        }
    }

    /// Those of the layers that guess too, whether or not they run.
    fn experts(config: &Config, _: &ModelSettings, _: Home) -> Result<Vec<LayerNames>> {
        crate::expert_names::<Experts<Dense>>(config)
    }

    /// Its text model's alone, the layers that guess included, not the vision tower's.
    fn reads(config: &Config, _: &ModelSettings) -> impl Fn(&str) -> Reads {
        let (names, layers) = (Self::names(), config.layers.len() + config.drafts.len());
        move |name| {
            let text = names.of_text(name, 0..layers, &["embed_tokens", "norm"]);
            if !text && !names.of_head(name) {
                Reads::Nothing
            } else if name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.") {
                Reads::Expert
            } else {
                Reads::Matrix
            }
        }
    }
}

/// GLM-5, of any size.
pub struct Glm5;

impl family::Model for Glm5 {
    type Family = Glm5Family;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["glm5_next"], &["glm5_next_text"])
    }

    /// Not guessing, which a folder without a layer that guesses can't: its family names every such layer's experts anyway.
    fn migrating(_: &Config, options: &ModelSettings) -> ModelSettings {
        ModelSettings {
            drafts: false,
            ..options.clone()
        }
    }
}

/// GLM-5.3-Flash.
pub type Glm53Flash = Release<Glm53FlashSizes>;

/// The sizes of [`Glm53Flash`].
pub struct Glm53FlashSizes;

impl Sizes for Glm53FlashSizes {
    type Model = Glm5;
    const NAME: &'static str = "GLM-5.3-Flash";

    fn sizes(config: &Config) -> Vec<Size> {
        let dense = |(_, feed): &&_| *feed == FeedForwardKind::Dense;
        let layers = &config.layers;
        vec![
            Size::new("num_hidden_layers", layers.len(), 45),
            Size::new("hidden_size", config.hidden, 4096),
            Size::new("vocab_size", config.vocab, 154_880),
            Size::new("n_routed_experts", config.router.experts, 288),
            Size::new("num_experts_per_tok", config.router.top, 8),
            Size::new("moe_intermediate_size", config.expert_intermediate, 2048),
            Size::new("n_shared_experts", config.shared_experts, 1),
            Size::new(
                "number of dense layers",
                layers.iter().filter(dense).count(),
                3,
            ),
            Size::new(
                "number of dense layers before the others",
                layers.iter().take_while(dense).count(),
                3,
            ),
            Size::new("intermediate_size", config.intermediate, 12_288),
        ]
    }
}

/// A folder of GLM-5, read once.
pub struct Prepared<'a, T, Q> {
    folder: Opened<'a, T, Q>,
    /// Its config, as it runs: its extra layer's guesses too, if it guesses.
    config: Config,
    /// What both ranks must share, but the config.
    shared: Value,
}

/// `read`, a model's config, rounding as `options` say.
fn rounding(read: Config, options: &ModelSettings) -> Config {
    read.with_profile(match options.profile {
        Rounding::Native => Profile::Native,
        Rounding::Replay => Profile::Replay,
    })
}

/// Its matrices in any format.
impl<Q: FromFiles> ExpertSource<Q> for Glm5 {
    type Experts = Experts<Q>;
    type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T, Q>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p Opened<'a, T, Q> {
        &prepared.folder
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        crate::catalog(&prepared.config, &prepared.folder.experts.format, source)
    }

    /// The extra layer's only if it guesses.
    fn runs<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>, key: ExpertKey) -> bool {
        usize::from(key.layer) < prepared.config.layers.len() || prepared.config.guessing
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p impl ExpertArithmetic<Experts<Q>> {
        &prepared.config
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> usize {
        prepared.config.router.top
    }
}

impl<Q: FromFiles> FromFolder<Q> for Glm5 {
    fn prepare<'a, T: TensorSource + 'a>(
        folder: Opened<'a, T, Q>,
        (config, _): (Config, &Value),
        options: &ModelSettings,
    ) -> Result<Prepared<'a, T, Q>> {
        let model = serde_json::to_value(options).map_err(Error::request)?;
        Ok(Prepared {
            folder,
            config,
            shared: serde_json::json!({"model": model}),
        })
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> Value {
        prepared.shared.clone()
    }
}

/// Its `config.json`, which the rank that routes must have.
impl<Q: FromFiles> Told<Q> for Glm5 {}

/// Its routers, for a guesser.
impl<Q: FromFiles> Routers<Q> for Glm5 {
    type Score = Sigmoid;
    type Pick = Best;

    /// Its routers rank as the model's route does: a sigmoid of `f32` logits, then the best with the correction bias.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
    ) -> Result<BTreeMap<u16, Gate<Sigmoid, Best>>> {
        let routers = crate::routers(&prepared.config, &prepared.folder.tensors)?;
        (routers.into_iter())
            .map(|(layer, router)| {
                let experts = router.bias.len();
                let gate =
                    Gate::<Sigmoid, Best>::new(router.weight, experts, DType::F32, router.bias)?;
                Ok((layer, gate))
            })
            .collect()
    }
}

/// On any backend that has its layers, its matrices in any format that they read.
impl<B, Q> LoadRouted<B, Q> for Glm5
where
    B: Glm5Ops<Q> + MoeBlock<Swiglu, Q> + MoeRouter + ReadBack,
    Q: FromFiles,
{
    type Model<S: ExpertStore<B> + 'static> = Model<B, Q, Arc<S>>;

    /// With its extra layer if it guesses.
    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Prepared<'a, T, Q>,
        (catalog, store): ExpertParts<Experts<Q>, S>,
        _: &DiskTables,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        let source = Checkpoint {
            format: &prepared.folder.format,
            tensors: &prepared.folder.tensors,
        };
        let model = crate::load(backend, prepared.config.clone(), source, (catalog, store))?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

/// Its experts laid out contiguously, and with `weights`, its other weights and files too.
impl<Q: FromFiles> Migrate<Q> for Glm5 {
    type Experts = Experts<Q>;

    /// The extra layer's too, where the folder has it.
    fn every_expert<T: TensorSource>(
        tensors: &Opened<'_, T, Q>,
        config: Config,
        options: &ModelSettings,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        let OpenedExperts {
            format, tensors, ..
        } = &tensors.experts;
        crate::catalog(&rounding(config, options), format, tensors)
    }
}

/// The experts of a model's folder, as an engine holds them: the backend, their catalog and their store `S`, whose recording, if it
/// records, is saved when this is dropped. For a program that drives the store alone, such as a replay of a recording.
pub struct Stored<B: Backend, Q: FromFiles, S> {
    /// The backend.
    pub backend: Arc<B>,
    /// The experts' catalog.
    pub catalog: Arc<ExpertCatalog<Experts<Q>>>,
    /// Their store.
    pub store: Arc<S>,
    /// Experts each token uses.
    pub per_token: usize,
    /// Last, so that it saves what the rest let go of.
    _saved: Option<Saved>,
}

/// Builds the experts of the model of `tensors` on `backend` as the engines do, run as `options` say, in the store that `store` makes as
/// `settings` say, for a rank that runs every one of them.
pub fn stored<B: Backend, Q: FromFiles, T: Listed, S: MakeStore<B, Experts<Q>, T>>(
    backend: Arc<B>,
    tensors: &Tensors<'_, T, impl Form<Quant = Q>>,
    options: &ModelSettings,
    (store, settings): (S, &S::Settings),
) -> Result<Stored<B, Q, S::Store>> {
    let (config, _) = tensors.config::<Glm5>().map_err(Error::request)?;
    let (opened, catalog) = cataloged::<Glm5, Q, T>(tensors, options)?;
    let files = ExpertFiles {
        catalog: Arc::clone(&catalog),
        dir: opened.experts.dir,
        ways: &opened.experts.ways,
        view: &opened.experts.tensors,
    };
    let every: Vec<ExpertKey> = catalog.keys().collect();
    let made = S::make(store.open(files, settings)?, &backend, &every, settings)?;
    Ok(Stored {
        backend,
        catalog,
        store: made.store,
        per_token: config.router.top,
        _saved: made.saved,
    })
}

/// Its text files: a `tokenizer.json`.
impl HasTokenizer for Glm5 {
    fn tokenizer(dir: &Path) -> ChatResult<Tokens> {
        tokenizer_json(dir)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// Its text files: its checkpoint's template.
impl HasText for Glm5 {
    type Format = chat::Glm5;

    fn format(dir: &Path, ends: Fallback<'_>) -> ChatResult<chat::Glm5> {
        chat::format(dir, ends)
    }
}
#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon::{
        builder::{BuildError, BuildResult, ModelError, sections::RoutedSettings},
        cpu,
        family::Model as _,
        settings::{Error as SettingsError, Layers},
        testing::cores,
    };

    use super::*;
    use rheon_testing::cause;

    /// What a build and a migration read of `layers`, and what they leave unread.
    type Read = (
        RoutedSettings<cpu::Backend, Glm5>,
        MigrateSettings,
        Vec<String>,
    );

    fn read(layers: Layers) -> BuildResult<Read> {
        let mut settings = layers.settings()?;
        let build = RoutedSettings::read(&mut settings, cores().reference().id())?;
        let migrate = settings.section()?;
        Ok((build, migrate, settings.unread()))
    }

    #[test]
    fn the_reference_reads_with_a_hosts_room_and_nothing_left_over() {
        let reference = || Layers::new().toml(REFERENCE);
        let with_room = || reference().set("store.gib", 40.into()).unwrap();
        let (build, migrate, unread) = read(with_room()).unwrap();
        assert_eq!(unread, [""; 0]);
        assert_eq!(build.parts.guesses.ahead, [8, 6, 4, 2]);
        assert_eq!(build.parts.link.small_frames, Some([5, 9]));
        assert_eq!(build.options.profile, Rounding::Native);
        assert!(build.options.drafts);
        // A host's room is its own: without it, nothing is read. A rounding that doesn't exist isn't either.
        assert!(read(reference()).is_err());
        assert!(read(with_room().change("model.profile=fast").unwrap()).is_err());
        // Copies are paletted unless the source's matrices are kept.
        assert_eq!(migrate.encoding.as_deref(), Some("paletted"));
        let (_, kept, _) = read(with_room().change("migrate.encoding=plain").unwrap()).unwrap();
        assert_eq!(kept.encoding.as_deref(), Some("plain"));
        // The setting that `encoding` replaced is refused, naming it.
        let got = read(with_room().change("migrate.palette=false").unwrap()).map(drop);
        assert_matches!(
            &got,
            Err(BuildError::Settings(SettingsError::Removed {
                path: "migrate.palette",
                ..
            }))
        );
        // GPU times are written only where a host says.
        assert_eq!(build.backend.host.gpu_times, None);
        let timed = with_room().set("host.gpu_times", "/a/file".into()).unwrap();
        let (timed, ..) = read(timed).unwrap();
        assert_eq!(timed.backend.host.gpu_times, Some("/a/file".into()));
    }

    #[test]
    fn without_a_preset_it_rounds_natively_and_its_extra_layer_doesnt_guess() {
        let (build, ..) = read(Layers::new().set("store.gib", 1.into()).unwrap()).unwrap();
        assert_eq!(build.options.profile, Rounding::Native);
        assert!(!build.options.drafts);
        assert_eq!(build.parts.guesses.ahead, [0; 0]);
    }

    #[test]
    fn it_reads_what_its_models_load_and_nothing_else() {
        let mut document: Value = serde_json::from_str(&crate::testing::document()).unwrap();
        document["text_config"]["num_nextn_predict_layers"] = 1.into();
        let config = Glm5Family::config(&document).unwrap();
        let options = ModelSettings::default();
        let reads = Glm5Family::reads(&config, &options);
        for (name, want) in [
            ("model.language_model.norm.weight", Reads::Matrix),
            ("model.layers.2.mlp.gate.weight", Reads::Matrix),
            // The layer that guesses, after its three.
            ("model.layers.3.mlp.experts.0.up_proj.weight", Reads::Expert),
            (
                "language_model.model.layers.1.mlp.switch_mlp.up_proj.weight",
                Reads::Expert,
            ),
            ("language_model.lm_head.weight", Reads::Matrix),
            (
                "model.layers.4.mlp.experts.0.up_proj.weight",
                Reads::Nothing,
            ),
            ("visual.blocks.0.attn.proj.weight", Reads::Nothing),
            ("model.visual.merger.proj.weight", Reads::Nothing),
        ] {
            assert_eq!(reads(name), want, "{name}");
        }
    }

    /// The made-up model's `config.json` in GLM-5.3-Flash's sizes.
    fn flash() -> Value {
        let mut document: Value = serde_json::from_str(&crate::testing::document()).unwrap();
        let text = &mut document["text_config"];
        for (name, size) in [
            ("num_hidden_layers", 45),
            ("hidden_size", 4096),
            ("vocab_size", 154_880),
            ("n_routed_experts", 288),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", 2048),
            ("n_shared_experts", 1),
            ("intermediate_size", 12_288),
        ] {
            text[name] = size.into();
        }
        text["layer_types"] = vec!["linear_attention"; 45].into();
        text["mlp_layer_types"] = (0..45)
            .map(|layer| if layer < 3 { "dense" } else { "sparse" })
            .collect();
        document
    }

    #[test]
    fn glm_5_3_flash_is_of_its_sizes_alone() {
        let config = |document: &Value| Glm5Family::config(document).unwrap();
        let flash = flash();
        assert!(Glm53Flash::fits(&config(&flash)));
        Glm53Flash::check(&config(&flash)).unwrap();
        // Another size is refused, naming the release and the first that differs; the model itself is of any.
        let refused = |change: &dyn Fn(&mut Value)| {
            let mut other = flash.clone();
            change(&mut other["text_config"]);
            let other = config(&other);
            assert!(Glm5::fits(&other) && !Glm53Flash::fits(&other));
            Glm5::check(&other).unwrap();
            Glm53Flash::check(&other).unwrap_err()
        };
        let error = refused(&|text| {
            text["n_routed_experts"] = 256.into();
            text["intermediate_size"] = 8192.into();
        });
        assert_matches!(
            cause(&error),
            ModelError::Size {
                model: "GLM-5.3-Flash",
                name: "n_routed_experts",
                release: 288,
                config: 256
            }
        );
        // So are as many dense layers elsewhere.
        let error = refused(&|text| {
            text["mlp_layer_types"][2] = "sparse".into();
            text["mlp_layer_types"][9] = "dense".into();
        });
        assert_matches!(
            cause(&error),
            ModelError::Size {
                name: "number of dense layers before the others",
                ..
            }
        );
    }
}
