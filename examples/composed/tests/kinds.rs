//! A model of two kinds of mixers, composed in code: rheon's gated delta attention and the crate's shift, each followed by a feed
//! scaled by a gate. It builds over its tensors as a checkpoint stores them, and its engine generates the tokens its scores say, the
//! same each time.

use composed::{Shift, ShiftSpec};
use rheon::{
    Profile, best_token,
    cpu::Backend,
    decoder::{
        Gated, Scaled,
        spec::{Composed, GatedDeltaNames, GatedDeltaSpec, GatedSpec, ScaledSpec, Spec},
    },
    layers::{
        ffn::SwigluArithmetic,
        ssm::{GatedDeltaArithmetic, OutputGate},
    },
    mixers::{Either, GatedDelta, Or},
    sample::{Chooser, Limit, TokenEngine},
};
use rheon_testing::steps::read;

#[macro_use]
mod made;

use made::{HIDDEN, INNER, LAYERS, VOCAB};

/// Gated delta attention or a shift, each with a scaled feed.
type Kinds = Composed<Either<GatedDelta, Shift>, Scaled<Gated>>;

/// A prompt.
const PROMPT: [u32; 6] = [1, 7, 3, 20, 8, 34];
/// Tokens decoded after it.
const NEW: usize = 8;

/// Gated delta attention of two key heads and four value heads, four wide, over a window of four rows.
fn delta() -> GatedDeltaSpec {
    GatedDeltaSpec {
        key_heads: 2,
        value_heads: 4,
        key_dim: 4,
        value_dim: 4,
        taps: 4,
        norm_eps: 1e-5,
        gate: OutputGate::Silu,
        arithmetic: GatedDeltaArithmetic {
            profile: Profile::Native,
            ..GatedDeltaArithmetic::default()
        },
        names: GatedDeltaNames::default(),
    }
}

/// Layers of gated delta attention and of a shift, in turn, each with a feed scaled by a gate.
fn spec() -> Spec<Kinds> {
    let feed = ScaledSpec {
        feed: GatedSpec::new(INNER, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    };
    let mut layers = 0..;
    made::bare().layers(LAYERS, |layer| {
        if layers.next().unwrap() % 2 == 0 {
            layer.token_mixer(Or::First(delta()), "linear_attn")
        } else {
            layer.token_mixer(Or::Second(ShiftSpec::default()), "shift")
        }
        .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up weights of [`spec`]'s model, its convolution stored `[channels, taps, 1]`.
fn weights() -> rheon::TensorFile {
    let mut file = made::weights(&[
        ("mlp.shared_expert.gate_proj", [INNER, HIDDEN]),
        ("mlp.shared_expert.up_proj", [INNER, HIDDEN]),
        ("mlp.shared_expert.down_proj", [HIDDEN, INNER]),
        ("mlp.shared_expert_gate", [1, HIDDEN]),
    ]);
    let (channels, values) = (2 * 2 * 4 + 4 * 4, 4 * 4);
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.{part}");
        if layer % 2 == 1 {
            made::put(&mut file, &name("shift.mix"), &[HIDDEN, 2 * HIDDEN]);
            continue;
        }
        for (part, shape) in [
            ("in_proj_qkv", &[channels, HIDDEN][..]),
            ("in_proj_z", &[values, HIDDEN]),
            ("in_proj_b", &[4, HIDDEN]),
            ("in_proj_a", &[4, HIDDEN]),
            ("out_proj", &[HIDDEN, values]),
            ("conv1d", &[channels, 4, 1]),
            ("norm", &[4]),
        ] {
            made::put(&mut file, &name(&format!("linear_attn.{part}")), shape);
        }
        for tensor in ["A_log", "dt_bias"] {
            made::put_tensor(&mut file, &name(&format!("linear_attn.{tensor}")), &[4]);
        }
    }
    file
}

/// The tokens `engine` decodes greedily after [`PROMPT`].
fn generate(engine: &mut impl TokenEngine) -> Vec<u32> {
    let chooser = Chooser::greedy();
    engine.read(&PROMPT, &chooser, &Limit::None).unwrap();
    (0..NEW)
        .map(|_| engine.decode(&chooser, &Limit::None).unwrap().token)
        .collect()
}

#[test]
fn a_model_of_two_kinds_of_mixers_composed_in_code_generates_what_its_scores_say() {
    let file = weights();
    let mut ready = built!(spec(), &file);
    let tokens = generate(ready.engine());

    // Each token is the best of the scores of the row before it, the prompt and the tokens before it read a token a step.
    let model = ready.engine().model();
    let read_too: Vec<u32> = PROMPT.iter().chain(&tokens[..NEW - 1]).copied().collect();
    let cuts = vec![1; read_too.len()];
    let scores = read(
        |model| model.state().unwrap(),
        &Backend::new(),
        (model, model.config()),
        (&read_too, &cuts),
    );
    let best: Vec<u32> = (scores.chunks(VOCAB).skip(PROMPT.len() - 1))
        .map(|row| best_token(row.iter().copied()))
        .collect();
    assert_eq!(tokens, best);
    assert!(tokens.iter().any(|&token| token != tokens[0]), "{tokens:?}");

    // Built again, the same.
    let mut again = built!(spec(), &file);
    assert_eq!(generate(again.engine()), tokens);
}
