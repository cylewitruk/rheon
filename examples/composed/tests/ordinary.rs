//! A model of rheon's own pieces, composed in code over made-up weights in memory: it builds, and its engine generates the tokens its
//! scores say, the same each time.

use rheon::{
    best_token,
    cpu::Backend,
    decoder::spec::{AttentionSpec, Composed, GatedSpec, GroupedSpec, HeadSizes, Spec},
    layers::{
        attn::{Frequencies, Scaling},
        ffn::SwigluArithmetic,
    },
    mixers::Attention,
    sample::{Chooser, Limit, TokenEngine},
};
use rheon_testing::steps::read;

#[macro_use]
mod made;

use made::{FEED, HIDDEN, LAYERS, VOCAB};

/// Attention and a gated feed, as Llama is.
type Ordinary = Composed<Attention>;

/// A prompt.
const PROMPT: [u32; 6] = [1, 7, 3, 20, 8, 34];
/// Tokens decoded after it.
const NEW: usize = 8;

/// Two layers of attention of four heads, two of keys, and a gated feed.
fn spec() -> Spec<Ordinary> {
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: 4,
            key_heads: 2,
            key: 4,
            value: 4,
            scale: 0.5,
        },
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: Frequencies {
            dim: 4,
            theta: 10_000.0,
            scaling: Scaling::None,
        },
    };
    let feed = GatedSpec::new(made::INNER, SwigluArithmetic::DEFAULT);
    made::bare().layers(LAYERS, |layer| {
        layer
            .token_mixer(attention.clone(), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up weights of [`spec`]'s model.
fn weights() -> rheon::TensorFile {
    let mut parts = vec![
        ("self_attn.q_proj", [16, HIDDEN]),
        ("self_attn.k_proj", [8, HIDDEN]),
        ("self_attn.v_proj", [8, HIDDEN]),
        ("self_attn.o_proj", [HIDDEN, 16]),
    ];
    parts.extend(FEED);
    made::weights(&parts)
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
fn a_model_of_rheons_pieces_composed_in_code_generates_what_its_scores_say() {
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
