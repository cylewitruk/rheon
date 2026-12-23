//! Llama for the builder: its family and its model ([`Llama`]), dense, its weights in any format, which is its spec ([`Specced`]): its
//! loading contract is its spec's. Its chat format isn't ported, so it takes raw text only. It has no preset: each part's defaults are
//! its settings.

use std::{marker::PhantomData, path::Path};

use rheon::{
    LayerNames, Result,
    builder::text::{HasTokenizer, tokenizer_json},
    chat,
    decoder::spec::{Alike, Spec},
    experts_store::Home,
    family::{self, Dense, Family, Names, Reads, Specced, has_tables, tagged_as},
    tokens::Tokens,
};
use rheon_core::{Error, error::Cause};
use serde_json::Value;

use crate::{Config, LlamaChoices};

/// Llama's family, without options.
pub struct LlamaFamily;

impl Family for LlamaFamily {
    const NAME: &'static str = "llama";
    type Config = Config;
    type Options = ();

    fn config(document: &Value) -> Result<Config, Cause> {
        Config::try_from(document).map_err(Cause::new)
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate().map_err(Error::request)
    }

    fn names() -> Names {
        Names::only(Home::new("model.", "lm_head"), "embed_tokens")
    }

    fn experts(_: &Config, (): &(), _: Home) -> Result<Vec<LayerNames>> {
        Ok(Vec::new())
    }

    /// Every tensor of its layers, and its embedding, last norm and head, as a matrix. This is wider than the names its spec loads
    /// (`Resolved::names`), which `Engine::composed` holds a folder to: a tensor it doesn't load under a layer's name, quantized,
    /// still says how the folder is stored.
    fn reads(config: &Config, (): &()) -> impl Fn(&str) -> Reads {
        let (names, layers) = (Self::names(), config.layers);
        move |name| {
            let text = names.of_text(name, 0..layers, &["embed_tokens", "norm"]);
            if text || names.of_head(name) {
                Reads::Matrix
            } else {
                Reads::Nothing
            }
        }
    }
}

/// Llama, of any size, of choices `C` alike its own ([`LlamaChoices`]).
pub struct Llama<C = LlamaChoices>(PhantomData<fn() -> C>);

impl<C: Alike<LlamaChoices>> family::Model for Llama<C> {
    type Family = LlamaFamily;
    type Kind = Dense;
    const TABLES: bool = has_tables::<C>();

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["llama"], &[])
    }
}

/// Its spec of its config, which it loads by and runs with, of its choices; by default on any backend that has its layers, its weights
/// in any format that they read.
impl<C: Alike<LlamaChoices>> Specced for Llama<C> {
    type Choices = C;

    /// Its spec, its tensors under `model.` and `lm_head`, its family's one home.
    fn spec(config: &Config, (): &(), _: Home, _: Option<&Tokens>) -> Result<Spec<C>> {
        Ok(crate::spec(config)?.chosen())
    }
}

/// Its text files: a `tokenizer.json`.
impl<C: Alike<LlamaChoices>> HasTokenizer for Llama<C> {
    fn tokenizer(dir: &Path) -> chat::Result<Tokens> {
        tokenizer_json(dir)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_what_its_models_load_and_nothing_else() {
        let config = serde_json::json!({
            "model_type": "llama", "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
            "num_hidden_layers": 2, "rms_norm_eps": 1e-5, "vocab_size": 16,
        });
        let config = LlamaFamily::config(&config).unwrap();
        let reads = LlamaFamily::reads(&config, &());
        for (name, want) in [
            ("model.embed_tokens.weight", Reads::Matrix),
            ("model.norm.weight", Reads::Matrix),
            ("model.layers.1.mlp.up_proj.weight", Reads::Matrix),
            ("lm_head.weight", Reads::Matrix),
            ("model.layers.2.mlp.up_proj.weight", Reads::Nothing),
            ("vision_model.layers.0.mlp.up_proj.weight", Reads::Nothing),
        ] {
            assert_eq!(reads(name), want, "{name}");
        }
    }
}
