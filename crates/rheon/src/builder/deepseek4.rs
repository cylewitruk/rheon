//! DeepSeek-V4.1 for the builder: its text model, its matrices in any format, its experts read from the checkpoint's files past the system's cache as
//! routes pick them, its n-gram tables' rows read from disk, under the arithmetic its reference is replayed from. The tuning for one
//! host is [`TUNING`]; each host adds its own paths and room.

use std::{collections::BTreeMap, slice, sync::Arc};

use rheon_arch_deepseek4::{Config, DeepSeekOps, token_map};
use rheon_core::{
    DType, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertStore, FromFiles, LayerNames,
    Profile, ReadBack, Result, TensorSource,
};
use rheon_decoder::spec::OpenTables as _;
use rheon_experts::Home;
use rheon_experts_ssd::DiskRows;
use rheon_layers::moe::{Best, MoeBlock, OnHost, RouteSteps, SqrtSoftplus, Swiglu};
use rheon_predict::Gate;
use rheon_quant_fp::ScaledRows;
use rheon_tokens::Tokens;
use serde_json::{Value, json};

use super::{
    family::{
        self, DiskTables, ExpertParts, ExpertSource, Family, FromFolder, LoadRouted, Loaded,
        Opened, OptionsOf, Reads, Routed, tagged_as,
    },
    guesser::Routers,
    parts::failed,
};

/// The tuning, in TOML: the first of the settings' layers.
pub const TUNING: &str = include_str!("../../ready/deepseek4.toml");

/// The model's routed experts, in format `Q`.
pub type Experts<Q> = rheon_arch_deepseek4::Experts<Q>;
/// An n-gram table: its values and its scales, each read from disk.
pub type Rows = ScaledRows<DiskRows, DiskRows>;
/// The model on backend `B`, its matrices in format `Q`, over store `S`, routed on the host.
pub type Model<B, Q, S> = rheon_arch_deepseek4::DeepSeek<B, Q, S, OnHost, Rows>;

/// DeepSeek-V4.1's family: it has no options.
pub struct DeepSeek4Family;

impl Family for DeepSeek4Family {
    const NAME: &'static str = "deepseek4";
    type Config = Config;
    type Options = ();

    /// Pinned to the arithmetic its reference is replayed from.
    fn running(config: Config, (): &()) -> Config {
        Config {
            profile: Profile::Replay,
            ..config
        }
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate()
    }

    fn experts(config: &Config, (): &(), _: Home) -> Result<Vec<LayerNames>> {
        rheon_arch_deepseek4::expert_names(config)
    }

    /// Its text model's alone: not the vision tower's, nor the layers' that guess a block of tokens. Its n-gram tables are small floats
    /// with scales, whatever its matrices are stored in.
    fn reads(config: &Config, (): &()) -> impl Fn(&str) -> Reads {
        let (names, layers) = (Self::names(), config.layers.len());
        move |name| {
            if !names.of_text(name, 0..layers, &["embed", "norm", "head"]) {
                Reads::Nothing
            } else if name.contains(".engram.embed.") {
                Reads::Table
            } else if name.contains(".ffn.experts.") {
                Reads::Expert
            } else {
                Reads::Matrix
            }
        }
    }
}

/// DeepSeek-V4.1's text model.
pub struct DeepSeek4;

/// Its n-gram tables are read as the builder's `tables` settings say: from disk, which they must be.
impl family::Model for DeepSeek4 {
    type Family = DeepSeek4Family;
    type Kind = Routed;
    const TABLES: bool = true;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["deepseek_v41"], &["deepseek_v41_text"])
    }
}

/// A folder of DeepSeek-V4.1, read once.
pub struct Prepared<'a, T, Q> {
    folder: Opened<'a, T, Q>,
    /// Its config, as it runs.
    config: Config,
    /// What both ranks must share, but the config.
    shared: Value,
}

/// The model in `folder`, of `config`, the config that runs, and the folder's `config.json`, `whole`. Ranks share its
/// `quantization_config`, which says how products round their inputs.
fn prepared<'a, T, Q>(
    folder: Opened<'a, T, Q>,
    (config, whole): (Config, &Value),
) -> Prepared<'a, T, Q> {
    let shared = json!({"quantization_config": whole["quantization_config"]});
    Prepared {
        folder,
        config,
        shared,
    }
}

/// Each token id's compressed id, and how many there are, of the `tokenizer.json` in `folder`, which the model's n-grams hash, read
/// whether or not the engine takes text; once its tables, which `tables` opens, are known to be read from disk.
fn token_map_in<T, Q>(folder: &Opened<'_, T, Q>, tables: &DiskTables) -> Result<(Vec<u32>, u32)> {
    if !tables.on_disk() {
        return Err(in_memory());
    }
    let tokenizer = folder.folder()?.join("tokenizer.json");
    let tokens = Tokens::from_tokenizer_json(tokenizer).map_err(failed)?;
    token_map(&tokens)
}

/// That its n-gram tables would be read into memory.
fn in_memory() -> Error {
    Error::InvalidConfig(
        "DeepSeek-V4.1's n-gram tables are read from disk: tables.on_disk can't be false".into(),
    )
}

/// Its matrices in any format.
impl<Q: FromFiles> ExpertSource<Q> for DeepSeek4 {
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
        let format = &prepared.folder.experts.format;
        rheon_arch_deepseek4::catalog(&prepared.config, format, source)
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
        prepared.config.experts.picked
    }
}

impl<Q: FromFiles> FromFolder<Q> for DeepSeek4 {
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (Config, &Value),
        (): &OptionsOf<Self>,
    ) -> Result<Prepared<'a, T, Q>> {
        Ok(prepared(tensors, config))
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> Value {
        prepared.shared.clone()
    }
}

/// Its routers, for a guesser.
impl<Q: FromFiles> Routers<Q> for DeepSeek4 {
    type Score = SqrtSoftplus;
    type Pick = Best;

    /// Its routers rank as the model's route does: the root of the softplus of `f32` logits, then the best with the bias.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
    ) -> Result<BTreeMap<u16, Gate<SqrtSoftplus, Best>>> {
        let experts = prepared.config.experts.routed;
        let routers = rheon_arch_deepseek4::routers(&prepared.config, &prepared.folder.tensors)?;
        (routers.into_iter())
            .map(|(layer, (weight, bias))| {
                let gate = Gate::new(weight, experts, DType::F32, bias)?;
                Ok((layer, gate))
            })
            .collect()
    }
}

/// On any backend that has its layers, its matrices in any format that they read.
impl<B, Q> LoadRouted<B, Q> for DeepSeek4
where
    B: DeepSeekOps<Q> + RouteSteps + MoeBlock<Swiglu, Q> + ReadBack,
    Q: FromFiles,
{
    type Model<S: ExpertStore<B> + 'static> = Model<B, Q, Arc<S>>;

    /// Each n-gram table's values and scales read from the checkpoint's files by `tables`; the tokens' map they hash read of the folder's
    /// `tokenizer.json`.
    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Prepared<'a, T, Q>,
        parts: ExpertParts<Experts<Q>, S>,
        tables: &DiskTables,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        let folder = &prepared.folder;
        let (map, count) = token_map_in(folder, tables)?;
        let plane = |name: &String| (tables.open(slice::from_ref(name))?).ok_or_else(in_memory);
        let open = |names: &[String]| match names {
            [values, scales] => ScaledRows::new(plane(values)?, plane(scales)?),
            _ => Err(Error::InvalidConfig(format!(
                "an n-gram table of {names:?}"
            ))),
        };
        let model = rheon_arch_deepseek4::load(
            backend,
            &prepared.config,
            (&folder.format, &folder.tensors),
            parts,
            |_, _, _| Ok(OnHost),
            ((&map, count), &open),
        )?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, fs, path::Path};

    use rheon_arch_deepseek4::testing;
    use rheon_core::TensorFile;
    use rheon_quant_fp::BlockFloat;

    use crate::builder::sections::TableSettings;

    use super::{
        family::{Model as _, Tensors},
        *,
    };

    #[cfg(feature = "backend-cpu")]
    #[test]
    fn the_tuning_reads_with_nothing_left_over() {
        use rheon_settings::Layers;

        use crate::builder::sections::RoutedSettings;

        let mut settings = Layers::new().toml(TUNING).settings().unwrap();
        let read = RoutedSettings::<rheon_backend_cpu::Backend, DeepSeek4>::read(&mut settings);
        let read = read.unwrap();
        assert_eq!(settings.unread(), [""; 0]);
        assert_eq!(read.tables.unwrap().on_disk, Some(true));
        assert_eq!(read.parts.guesses.ahead, Vec::<usize>::new());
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
    fn tables_read_into_memory_are_refused() {
        let dir = Path::new("nowhere");
        let tables = TableSettings {
            on_disk: Some(false),
            ..TableSettings::default()
        };
        let document = fs::read_to_string(testing::fixtures().path("model.json")).unwrap();
        let whole: Value = serde_json::from_str(&document).unwrap();
        let config = DeepSeek4Family::config(&whole).unwrap();
        let none = TensorFile::default();
        let folder = Tensors::new(dir, &none).stored_as::<BlockFloat>();
        let opened = Opened::of::<DeepSeek4>(&folder, (&config, &whole), &(), true).unwrap();
        let got = token_map_in(&opened, &tables.opener(Some(dir)).unwrap()).map(|_| ());
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("on_disk"));
    }
}
