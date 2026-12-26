//! DeepSeek-V4.1 for the builder: its text model, which is its spec ([`Specced`]), its matrices in any format, its experts read from the
//! checkpoint's files past the system's cache as routes pick them, its n-gram tables' rows read from disk. A rank that serves its experts
//! prepares its records' spec, which reads no tokenizer and opens no table. The tuning for one host is [`TUNING`]; each host adds its
//! own paths and room.

use crate::TokenMapError;
use std::marker::PhantomData;

use rheon::{
    Error, LayerNames, Profile, Result,
    decoder::spec::{Alike, Spec},
    experts_ssd::DiskRows,
    experts_store::Home,
    family::{self, Family, Reads, Routed, Specced, has_tables, tagged_as},
    tokens::Tokens,
};
use rheon_core::error::Cause;
use serde_json::{Map, Value};

use crate::{Config, DeepSeek, DeepSeekChoices, records, spec, token_map};

/// The tuning, in TOML: the first of the settings' layers.
pub const TUNING: &str = include_str!("../presets/deepseek4.toml");

/// The model's routed experts, in format `Q`.
pub type Experts<Q> = crate::Experts<Q>;
/// The model on backend `B`, its matrices in format `Q`, over store `S`, its n-gram tables' rows read from disk.
pub type Model<B, Q, S> = DeepSeek<B, Q, S, DiskRows>;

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

    fn config(document: &Value) -> Result<Config, Cause> {
        Config::try_from(document).map_err(Cause::new)
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate().map_err(Error::request)
    }

    /// Those of its records' spec.
    fn experts(config: &Config, (): &(), home: Home) -> Result<Vec<LayerNames>> {
        records(config, home)?.resolve()?.layer_names()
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

/// DeepSeek-V4.1's text model, of choices `C` alike its own ([`DeepSeekChoices`]).
pub struct DeepSeek4<C = DeepSeekChoices>(PhantomData<fn() -> C>);

/// Its n-gram tables are read as the builder is told: from disk, which they must be.
impl<C: Alike<DeepSeekChoices>> family::Model for DeepSeek4<C> {
    type Family = DeepSeek4Family;
    type Kind = Routed;
    const TABLES: bool = has_tables::<C>();

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["deepseek_v41"], &["deepseek_v41_text"])
    }
}

/// Its spec of its config, its n-grams hashing the ids of its folder's tokenizer, read whether or not the engine takes text; on any
/// backend that has its layers, its matrices in any format that they read. Ranks share its `config.json`'s `quantization_config`,
/// which says how products round their inputs.
impl<C: Alike<DeepSeekChoices>> Specced for DeepSeek4<C> {
    type Choices = C;
    const TOKENIZER: bool = true;

    fn spec(config: &Config, (): &(), home: Home, tokenizer: Option<&Tokens>) -> Result<Spec<C>> {
        let tokenizer = tokenizer.ok_or_else(|| Error::request(TokenMapError::Unmapped))?;
        let (map, count) = token_map(tokenizer)?;
        Ok(spec(config, (&map.into(), count), home)?.chosen())
    }

    /// Its records' spec: the same layers without n-grams.
    fn served(config: &Config, (): &(), home: Home) -> Result<Spec<C>> {
        Ok(records(config, home)?.chosen())
    }

    fn shared((): &(), document: &Value) -> Result<Map<String, Value>> {
        let quantization = document["quantization_config"].clone();
        Ok([("quantization_config".to_owned(), quantization)]
            .into_iter()
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{family::Model as _, *};

    #[test]
    fn its_tuning_is_read_whole_but_for_the_links() {
        use rheon::builder::Tables;
        use rheon_tuning::{
            engine, guesses, placement, settings::Layers, store, tables::Tuning as TablesTuning,
        };

        let mut settings = Layers::new().toml(TUNING).settings().unwrap();
        let engine: engine::Tuning = settings.section().unwrap();
        assert!(engine.choose_on_device && !engine.picks_on_device);
        let tables: TablesTuning = settings.section().unwrap();
        assert_eq!(tables.on_disk, Some(true));
        assert_eq!(tables.tables(), Tables::on_disk().into());
        let guesses: guesses::Tuning = settings.section().unwrap();
        assert_eq!(guesses.ahead, [0; 0]);
        store::Tuning::read(&mut settings).unwrap();
        settings.section::<placement::Tuning>().unwrap();
        assert_eq!(settings.unread(), ["link"]);
    }

    #[test]
    fn it_is_tagged_as_the_checkpoint_and_its_text_model() {
        let tagged = |outer: &str, inner: &str| {
            <DeepSeek4>::tagged(&json!({"model_type": outer, "text_config": {"model_type": inner}}))
        };
        assert!(tagged("deepseek_v41", "deepseek_v41_text"));
        assert!(!tagged("deepseek_v41", "qwen4_moe_text"));
        assert!(!tagged("glm5_next", "deepseek_v41_text"));
    }
}
