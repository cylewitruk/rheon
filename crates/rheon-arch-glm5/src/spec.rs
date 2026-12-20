//! GLM-5's hyper-connections and feeds described, as its checkpoints name them.

use std::collections::BTreeMap;

use rheon_decoder::spec::{GateUp, GatedSpec, HyperSpec};
use rheon_layers::ffn::SwigluArithmetic;

use crate::{Choices, Config, FeedForwardKind};

/// Its hyper-connections. A sublayer `attn` or `ffn` enters by `hc_{}_{fn,base,scale}` beside it, and by its own norm:
/// `input_layernorm` and `post_attention_layernorm`.
pub fn hyper(c: &Config) -> HyperSpec {
    let norms = [
        ("attn", "input_layernorm"),
        ("ffn", "post_attention_layernorm"),
    ];
    HyperSpec {
        norms: BTreeMap::from(norms.map(|(entry, norm)| (entry.into(), norm.into()))),
        ..HyperSpec::new(c.streams, c.rounds, c.norm_eps, c.mix_eps)
    }
}

/// The feed of a layer of kind `kind`: a dense layer, or the shared experts, as wide as all of them, if it has any. Its gate and up are
/// stacked where the checkpoint stores them in one layout, as the authors' code stacks them; its products use the profile's weights.
pub fn feed(c: &Config, kind: FeedForwardKind) -> Option<GatedSpec> {
    let intermediate = match kind {
        FeedForwardKind::Dense => c.intermediate,
        FeedForwardKind::Experts if c.shared_experts == 0 => return None,
        FeedForwardKind::Experts => c.expert_intermediate * c.shared_experts,
    };

    // The profile chooses one kind of weights for every product of a feed.
    let weights = Choices::new(c).swiglu().gate;
    Some(GatedSpec {
        clamp: c.clamp,
        gate_up: GateUp::AsLaidOut,
        weights,
        ..GatedSpec::new(intermediate, SwigluArithmetic::DEFAULT)
    })
}
