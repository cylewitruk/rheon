//! Llama as a family of the builder: dense, its weights as the checkpoint stores them.

use std::{fs, sync::Arc};

use rheon_arch_llama::{Config, load};
use rheon_core::{Dense as Stored, ReadBack, Result, TensorSource};
use rheon_layers::{
    attn::{Attend, Rotate, sources::All},
    base::{BiasedLinear, CopyRows, Embedding},
    ffn::FeedForward,
    residual::{Plain, Residual},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    family::{Dense, Family, Folder, LoadDense, Loaded, tagged_as},
    parts::failed,
    sections::{EngineSettings, HostSettings},
};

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
    type Model = rheon_arch_llama::Llama<B, Stored>;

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

/// Llama's text files: its `tokenizer.json`. Its chat format isn't ported, so it takes raw text only.
mod text_files {
    use std::path::Path;

    use rheon_tokens::Tokens;

    use super::{
        super::text::{HasTokenizer, tokenizer_json},
        Llama,
    };

    impl HasTokenizer for Llama {
        fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
            tokenizer_json(dir)
        }
    }
}
