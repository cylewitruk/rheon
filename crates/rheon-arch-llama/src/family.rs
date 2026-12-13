//! Llama as a family of the builder: dense, its weights as the checkpoint stores them. Its chat format isn't ported, so it takes
//! raw text only.

use std::{fs, path::Path, sync::Arc};

use rheon::{
    Dense as Stored, ReadBack, Result, TensorSource,
    builder::{
        parts::failed,
        sections::{EngineSettings, HostSettings},
        text::{HasTokenizer, tokenizer_json},
    },
    chat,
    family::{Dense, Family, Folder, LoadDense, Loaded, tagged_as},
    layers::{
        attn::{Attend, Rotate, sources::All},
        base::{BiasedLinear, CopyRows, Embedding},
        ffn::FeedForward,
        residual::{Plain, Residual},
    },
    tokens::Tokens,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Config, load};

/// The preset, in TOML.
pub const PRESET: &str = "
[engine]
chunk = 512
picks_on_device = false
choose_on_device = false

[host]
awake = false
";

/// Llama.
pub struct Llama;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The engine.
    pub engine: EngineSettings,
    /// The host.
    pub host: HostSettings,
}

impl Family for Llama {
    const NAME: &'static str = "llama";
    type Settings = Settings;
    const PRESET: &'static str = PRESET;
    type Config = Config;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["llama"], &[])
    }

    fn engine(settings: &Settings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &Settings) -> &HostSettings {
        &settings.host
    }
}

/// On any backend that has its layers.
impl<B> LoadDense<B> for Llama
where
    B: Attend<All>
        + Rotate
        + BiasedLinear<Stored>
        + CopyRows
        + Embedding<Stored>
        + FeedForward<Stored>
        + Residual<Plain>
        + ReadBack,
{
    type Model = crate::Llama<B, Stored>;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        folder: &Folder<'_, T>,
        _: &Settings,
    ) -> Result<Loaded<B, Self::Model>> {
        let document = fs::read_to_string(folder.dir.join("config.json")).map_err(failed)?;
        let config: Config = serde_json::from_str(&document).map_err(failed)?;
        let model = load(backend, config, &Stored, folder.tensors)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

/// Its text files: a `tokenizer.json`.
impl HasTokenizer for Llama {
    fn tokenizer(dir: &Path) -> chat::Result<Tokens> {
        tokenizer_json(dir)
    }
}
