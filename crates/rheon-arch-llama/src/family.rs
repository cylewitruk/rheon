//! Llama for the builder: its family and its model ([`Llama`]), dense, its weights in any format. Its chat format isn't ported, so it takes raw text only. It has no preset: each part's defaults are its settings.

use std::{path::Path, sync::Arc};

use rheon::{
    FromFiles, LayerNames, ReadBack, Result, TensorSource,
    builder::text::{HasTokenizer, tokenizer_json},
    chat,
    decoder::spec,
    experts_store::Home,
    family::{self, Dense, DiskTables, Family, LoadDense, Loaded, Names, Opened, Reads, tagged_as},
    layers::{
        attn::{Attend, Rotate, sources::All},
        base::{BiasedLinear, CopyRows, Embedding},
        ffn::FeedForward,
        residual::{Plain, Residual},
    },
    tokens::Tokens,
};
use serde_json::Value;

use crate::Config;

/// Llama's family, without options.
pub struct LlamaFamily;

impl Family for LlamaFamily {
    const NAME: &'static str = "llama";
    type Config = Config;
    type Options = ();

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

/// Llama, of any size.
pub struct Llama;

impl family::Model for Llama {
    type Family = LlamaFamily;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["llama"], &[])
    }
}

/// On any backend that has its layers, its weights in any format that they read.
impl<B, Q> LoadDense<B, Q> for Llama
where
    B: Attend<All>
        + Rotate
        + BiasedLinear<Q>
        + CopyRows
        + Embedding<Q>
        + FeedForward<Q>
        + Residual<Plain>
        + ReadBack,
    Q: FromFiles,
{
    type Model = crate::Llama<B, Q>;

    /// Its spec of `config`, which it runs with.
    fn load<T: TensorSource>(
        backend: Arc<B>,
        tensors: &Opened<'_, T, Q>,
        config: Config,
        (): &(),
        _: &DiskTables,
    ) -> Result<Loaded<B, Self::Model>> {
        let resolved = crate::spec(&config)?.resolve()?;
        let model = spec::build(resolved, backend, &tensors.format, &tensors.tensors)?;
        Loaded::of_decoder(model)
    }
}

/// Its text files: a `tokenizer.json`.
impl HasTokenizer for Llama {
    fn tokenizer(dir: &Path) -> chat::Result<Tokens> {
        tokenizer_json(dir)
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
