//! DeepSeek-V4.1 as a family of the builder: its text model, its experts read from the checkpoint's files past the system's cache as
//! routes pick them, its n-gram tables' rows read from disk, under the arithmetic its reference is replayed from. The tuning is built in
//! ([`TUNING`]); each host adds its own paths and room.

use std::{collections::BTreeMap, fs, path::Path, slice, sync::Arc};

use rheon_arch_deepseek4::{Config, DeepSeekOps, token_map};
use rheon_core::{
    DType, Described, Error, ExpertCatalog, ExpertKey, LayerNames, Layered, Profile, ReadBack,
    Result, TensorSource,
};
use rheon_experts::Stacks;
use rheon_experts_ssd::DiskRows;
use rheon_layers::moe::{Best, MoeBlock, OnHost, RouteSteps, SqrtSoftplus, Swiglu};
use rheon_predict::Gate;
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_tokens::Tokens;
use rheon_transport::Requests;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    family::{ExpertParts, Family, Folder, LoadRouted, Loaded, Routed, Tables, tagged_as},
    parts::{self, failed},
    sections::{
        EngineSettings, GuessSettings, HostSettings, LinkSettings, LoadSettings, PlacementSettings,
        StoreSettings, TableSettings,
    },
};

/// The tuning, in TOML.
pub const TUNING: &str = include_str!("../../ready/deepseek4.toml");

/// The model's routed experts, in the checkpoint's format.
pub type Experts = rheon_arch_deepseek4::Experts<BlockFloat>;
/// An n-gram table: its values and its scales, each read from disk.
pub type Rows = ScaledRows<DiskRows, DiskRows>;
/// The model on backend `B` over store `S`, routed on the host.
pub type Model<B, S> = rheon_arch_deepseek4::DeepSeek<B, BlockFloat, S, OnHost, Rows>;

/// DeepSeek-V4.1's text model.
pub struct DeepSeek4;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// What is loaded before a host starts.
    pub load: LoadSettings,
    /// Guessed experts.
    pub guesses: GuessSettings,
    /// The n-gram tables.
    pub tables: TableSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
}

impl Family for DeepSeek4 {
    const NAME: &'static str = "deepseek4";
    type Settings = Settings;
    const PRESET: &'static str = TUNING;
    type Config = Config;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["deepseek_v41"], &["deepseek_v41_text"])
    }

    fn engine(settings: &Settings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &Settings) -> &HostSettings {
        &settings.host
    }
}

/// A folder of DeepSeek-V4.1, read once.
pub struct Prepared<'a, T> {
    folder: Folder<'a, T>,
    /// Its config, as `config.json` has it, under [`Profile::Replay`].
    config: Config,
    /// How its matrices are stored, as `quantization_config` says.
    format: BlockFloat,
    /// Each token id's compressed id, and how many there are, of the folder's `tokenizer.json`.
    map: (Vec<u32>, u32),
    /// What both ranks must share, but the config.
    shared: Value,
    /// `config.json` as it is.
    whole: Value,
    tables: TableSettings,
}

/// The model in `folder`, as `settings` say: its config, pinned to the arithmetic its reference is replayed from; its format; its
/// token map, which its n-grams hash, read whether or not the engine takes text.
fn prepared<'a, T>(folder: &Folder<'a, T>, settings: &Settings) -> Result<Prepared<'a, T>> {
    if !settings.tables.on_disk {
        return Err(Error::InvalidConfig(
            "DeepSeek-V4.1's n-gram tables are read from disk: tables.on_disk can't be false"
                .into(),
        ));
    }
    let document = fs::read_to_string(folder.dir.join("config.json")).map_err(failed)?;
    let whole: Value = serde_json::from_str(&document).map_err(failed)?;
    let config = Config {
        profile: Profile::Replay,
        ..DeepSeek4::config(&whole)?
    };
    let quantization = &whole["quantization_config"];
    let format = BlockFloat::deserialize(quantization).map_err(failed)?;
    let tokens = Tokens::from_tokenizer_json(folder.dir.join("tokenizer.json")).map_err(failed)?;
    let map = token_map(&tokens)?;
    let shared = json!({"quantization_config": quantization});
    Ok(Prepared {
        folder: Folder { ..*folder },
        config,
        format,
        map,
        shared,
        whole,
        tables: settings.tables.clone(),
    })
}

/// [`DeepSeek4`] on backend `$b`, any that has its layers.
macro_rules! deepseek4_on {
    ($b:ident) => {
        impl<$b> LoadRouted<$b> for DeepSeek4
        where
            $b: DeepSeekOps<BlockFloat> + RouteSteps + MoeBlock<Swiglu, BlockFloat> + ReadBack,
        {
            type Experts = Experts;
            type Model = Model<$b, Arc<parts::Store<$b, Experts>>>;
            type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T>;
            type Score = SqrtSoftplus;
            type Pick = Best;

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
                prepared(folder, settings)
            }

            fn whole<'p, 'a, T: TensorSource + 'a>(prepared: &'p Prepared<'a, T>) -> &'p Value {
                &prepared.whole
            }

            fn agrees<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
                theirs: &Value,
            ) -> Result<()> {
                parts::agrees(theirs, &prepared.config)
            }

            fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> Value {
                prepared.shared.clone()
            }

            fn expert_names<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<Vec<LayerNames>> {
                rheon_arch_deepseek4::expert_names(&prepared.config)
            }

            fn described<'a, T: TensorSource + 'a, L: Requests>(
                prepared: &Prepared<'a, T>,
                link: &L,
                names: &[LayerNames],
            ) -> Result<Described> {
                rheon_parallel_expert::described(
                    link,
                    &prepared.format,
                    prepared.folder.tensors,
                    names,
                )
            }

            fn catalog<'a, T: TensorSource + 'a>(
                prepared: &mut Prepared<'a, T>,
                described: Described,
            ) -> Result<Arc<ExpertCatalog<Experts>>> {
                let source = Layered(prepared.folder.tensors, described);
                let catalog =
                    rheon_arch_deepseek4::catalog(&prepared.config, &prepared.format, &source);
                Ok(Arc::new(catalog?))
            }

            /// Each matrix as the checkpoint stores it, its values and scales of types without a `DType` read as their bytes.
            fn experts<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> (&'a Path, Stacks) {
                (prepared.folder.dir, Stacks::default())
            }

            fn tensors<'p, 'a, T: TensorSource + 'a>(
                prepared: &'p Prepared<'a, T>,
            ) -> &'p (impl TensorSource + 'a) {
                prepared.folder.tensors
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
                prepared.config.experts.picked
            }

            /// Its routers rank as the model's route does: the root of the softplus of `f32` logits, then the best with the bias.
            fn routers<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<BTreeMap<u16, Gate<SqrtSoftplus, Best>>> {
                let experts = prepared.config.experts.routed;
                let routers =
                    rheon_arch_deepseek4::routers(&prepared.config, prepared.folder.tensors)?;
                (routers.into_iter())
                    .map(|(layer, (weight, bias))| {
                        let gate = Gate::new(weight, experts, DType::F32, bias)?;
                        Ok((layer, gate))
                    })
                    .collect()
            }

            /// Each n-gram table's values and scales read from the checkpoint's files, kept for the run's report.
            fn load<'a, T: TensorSource + 'a>(
                backend: Arc<$b>,
                prepared: &Prepared<'a, T>,
                parts: ExpertParts<$b, Experts>,
            ) -> Result<Loaded<$b, Model<$b, Arc<parts::Store<$b, Experts>>>>> {
                let (settings, dir) = (&prepared.tables, prepared.folder.dir);
                let tables = Tables::default();
                let plane = |name: &String| settings.open(dir, slice::from_ref(name), &tables);
                let open = |names: &[String]| match names {
                    [values, scales] => ScaledRows::new(plane(values)?, plane(scales)?),
                    _ => Err(Error::InvalidConfig(format!(
                        "an n-gram table of {names:?}"
                    ))),
                };
                let (map, count) = &prepared.map;
                let model = rheon_arch_deepseek4::load(
                    backend,
                    &prepared.config,
                    (&prepared.format, prepared.folder.tensors),
                    parts,
                    |_, _, _| Ok(OnHost),
                    ((map, *count), &open),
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

deepseek4_on!(B);

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn the_tuning_reads_with_nothing_left_over() {
        let read = DeepSeek4::settings(DeepSeek4::layers()).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert!(read.settings.tables.on_disk);
        assert_eq!(read.settings.guesses.ahead, Vec::<usize>::new());
    }

    #[test]
    fn it_is_tagged_as_the_checkpoint_and_its_text_model() {
        let tagged = |outer: &str, inner: &str| {
            DeepSeek4::tagged(&json!({"model_type": outer, "text_config": {"model_type": inner}}))
        };
        assert!(tagged("deepseek_v41", "deepseek_v41_text"));
        assert!(!tagged("deepseek_v41", "qwen4_moe_text"));
        assert!(!tagged("glm5_next", "deepseek_v41_text"));
    }

    #[test]
    fn tables_joined_in_memory_are_refused() {
        let layers = DeepSeek4::layers().change("tables.on_disk=false").unwrap();
        let settings = DeepSeek4::settings(layers).unwrap().settings;
        let none = Described::default();
        let folder = Folder::new(Path::new("nowhere"), &none);
        let got = prepared(&folder, &settings).map(|_| ());
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("on_disk"));
    }
}
