//! A model whose attention turns its heads by a rotation of this crate's own, [`Interleaved`]: it gives the scores of rheon's
//! attention, whose [`Rotary`] pairs halves, over the same weights with each head's query and key rows reordered to match, as
//! checkpoints converted from one pairing to the other are.

use composed::{Interleaved, InterleavedSpec};
use rheon::{
    DType, TensorFile,
    cpu::Backend,
    decoder::spec::{
        AttentionSpec, Composed, Desc, Describe, GatedSpec, GroupedSpec, HeadSizes, Spec,
    },
    layers::{
        attn::{Frequencies, Scaling, Softmax, sources::All},
        ffn::SwigluArithmetic,
    },
    mixers::{Attention, Grouped, NoNorms, Rotary},
};
use rheon_testing::{steps::read, values};

#[macro_use]
mod made;

use made::{FEED, HIDDEN, LAYERS};

/// Attention turned by `R`, and a gated feed.
type Turned<R> = Composed<Attention<Grouped, All, Softmax, NoNorms, R>>;

/// Heads of queries and of keys, and their width, that of values too.
const HEADS: usize = 4;
const KEY_HEADS: usize = 2;
const KEY: usize = 8;

/// A prompt, read in steps of these many tokens.
const PROMPT: [u32; 7] = [1, 7, 3, 20, 8, 34, 5];
const CUTS: [usize; 3] = [4, 1, 2];

/// The rotation's frequencies.
const FREQUENCIES: Frequencies = Frequencies {
    dim: KEY,
    theta: 10_000.0,
    scaling: Scaling::None,
};

/// Two layers of attention turned by `R`, as `rotation` describes, and a gated feed.
fn spec<R: Describe>(rotation: Desc<R>) -> Spec<Turned<R>> {
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: HEADS,
            key_heads: KEY_HEADS,
            key: KEY,
            value: KEY,
            scale: 0.25,
        },
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation,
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
fn weights() -> TensorFile {
    let mut parts = vec![
        ("self_attn.q_proj", [HEADS * KEY, HIDDEN]),
        ("self_attn.k_proj", [KEY_HEADS * KEY, HIDDEN]),
        ("self_attn.v_proj", [KEY_HEADS * KEY, HIDDEN]),
        ("self_attn.o_proj", [HIDDEN, HEADS * KEY]),
    ];
    parts.extend(FEED);
    made::weights(&parts)
}

/// `file` with each head's query and key rows reordered from pairs of neighbours to pairs of halves: a head's row `i` and row
/// `KEY / 2 + i` are its rows `2i` and `2i + 1` of before.
fn halved(mut file: TensorFile) -> TensorFile {
    let row = HIDDEN * DType::F32.size_bytes();
    let from = |at: usize| {
        let (head, channel) = (at / KEY, at % KEY);
        let (pair, second) = (channel % (KEY / 2), channel / (KEY / 2));
        head * KEY + 2 * pair + second
    };
    for layer in 0..LAYERS {
        for product in ["q_proj", "k_proj"] {
            let name = format!("model.layers.{layer}.self_attn.{product}.weight");
            let (_, bytes) = file.tensors.get_mut(&name).unwrap();
            let neighbours = bytes.clone();
            for (at, halves) in bytes.chunks_mut(row).enumerate() {
                halves.copy_from_slice(&neighbours[from(at) * row..][..row]);
            }
        }
    }
    file
}

/// The scores of each row of [`PROMPT`], read in steps of [`CUTS`] by the model of `$ready`.
macro_rules! scores {
    ($ready:expr) => {{
        let model = $ready.engine().model();
        read(
            |model| model.state().unwrap(),
            &Backend::new(),
            (model, model.config()),
            (&PROMPT, &CUTS),
        )
    }};
}

#[test]
fn a_rotation_of_its_own_gives_rheons_attention_over_rows_in_its_order() {
    let file = weights();
    let mut interleaved = built!(spec::<Interleaved>(InterleavedSpec(FREQUENCIES)), &file);
    let got = scores!(interleaved);

    // Rheon's rotation over the rows reordered: the same, but for the order of a head's sums.
    let mut halves = built!(spec::<Rotary>(FREQUENCIES), &halved(weights()));
    let want = scores!(halves);
    values::near(&got, &want, 1e-5, "rows reordered");

    // Over the rows as they are, other scores: the two pair other channels.
    let mut unordered = built!(spec::<Rotary>(FREQUENCIES), &file);
    let other = scores!(unordered);
    let apart = (got.iter().zip(&other)).any(|(&got, &other)| !values::within(got, other, 1e-3));
    assert!(apart, "{got:?}");
}
