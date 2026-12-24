//! The models' pieces, and the names of their tensors.

use rheon_experts::{Part as StackedPart, Stacks};
use rheon_layers::attn::Softmax;
use rheon_mixers::{Attention, Either, GatedDelta, GatedGrouped, Indexed, PartialRotary, RmsHeads};

/// Attention over the rows an index picks: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type IndexedAttention = Attention<GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or indexed attention.
pub type TokenMixer = Either<GatedDelta, IndexedAttention>;

/// Where the checkpoint keeps its layers that guess.
const GUESSES: &str = "mtp.";

/// Whether the tensor `name` is of the layer that guesses and runs, the first, or of what is beside it, as a checkpoint names them.
pub fn of_guess(name: &str) -> bool {
    let rest = name.strip_prefix(GUESSES);
    rest.is_some_and(|rest| rest.starts_with("layers.0.") || !rest.starts_with("layers."))
}

/// Experts as the authors store them: each layer's `mlp.experts.gate_up_proj` holds every expert's gate and up, the gate's rows
/// first, and `mlp.experts.down_proj` their down. Wrap a checkpoint's tensors in [`Stacked`](rheon_experts::Stacked) with these
/// before reading its experts.
pub fn stacks() -> Stacks {
    let part = |tail: &str, stored: &str, at, of| StackedPart {
        tail: tail.into(),
        stored: stored.into(),
        at,
        of,
    };
    Stacks::with_parts(
        "experts",
        "experts",
        vec![
            part("gate_proj.weight", "gate_up_proj", 0, 2),
            part("up_proj.weight", "gate_up_proj", 1, 2),
            part("down_proj.weight", "down_proj", 0, 1),
        ],
    )
}
