//! Qwen3.5 for the builder: its family, and its model with experts, [`Qwen35`], which is its spec ([`Specced`]): its loading contract
//! is its spec's, its experts read past the system's cache as routes pick them, alone. Its matrices are in any format, the experts' too.

use rheon::{
    LayerNames, Result,
    decoder::spec::Spec,
    experts_store::Home,
    family::{self, Family, Names, Reads, Routed, Specced, tagged_as},
    tokens::Tokens,
};
use serde_json::Value;

use crate::{Config, Qwen35Choices, spec, stacks};

/// Qwen3.5's family.
pub struct Qwen35Family;

impl Family for Qwen35Family {
    const NAME: &'static str = "qwen35";
    type Config = Config;
    type Options = ();

    fn validate(config: &Config) -> Result<()> {
        config.validate()
    }

    /// Wherever a checkpoint keeps its text model; its experts stacked as MLX stacks them, or each on its own.
    fn names() -> Names {
        Names {
            own: None,
            homes: Home::USUAL.to_vec(),
            embedding: "embed_tokens",
            stacks: vec![stacks()],
        }
    }

    /// Its spec's, known before its rows' type is.
    fn experts(config: &Config, (): &(), home: Home) -> Result<Vec<LayerNames>> {
        spec(config, home)?.resolve()?.layer_names()
    }

    /// Its text model's: not a vision tower's, nor a layer's that guesses, nor a head's where that is the embedding.
    fn reads(config: &Config, (): &()) -> impl Fn(&str) -> Reads {
        let (names, layers, tied) = (Self::names(), config.layers.len(), config.tied);
        move |name| {
            let text = names.of_text(name, 0..layers, &["embed_tokens", "norm"]);
            if !text && (tied || !names.of_head(name)) {
                Reads::Nothing
            } else if name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.") {
                Reads::Expert
            } else {
                Reads::Matrix
            }
        }
    }
}

/// Qwen3.5 with experts, of any size.
pub struct Qwen35;

impl family::Model for Qwen35 {
    type Family = Qwen35Family;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["qwen3_5_moe"], &["qwen3_5_moe_text"])
    }
}

impl Specced for Qwen35 {
    type Choices = Qwen35Choices;

    fn spec(
        config: &Config,
        (): &(),
        home: Home,
        _: Option<&Tokens>,
    ) -> Result<Spec<Qwen35Choices>> {
        spec(config, home)
    }
}
