//! What the crate's models share: sizes, ends and joins, made-up weights in memory, and a model built of them through the builder.

#![allow(dead_code, unused_macros, reason = "each test uses some of it")]

use rheon::{
    DType, Dense, TensorDesc, TensorFile,
    builder::composed::ComposedModel,
    cluster::{Device, Host, InMemory},
    cpu::{Backend, Cpu},
    decoder::{
        Table,
        spec::{Choices, Name, PlainSpec, Spec, TableSpec},
    },
    layers::residual::{NormRounding, Plain},
};
use rheon_testing::values;

pub const HIDDEN: usize = 16;
pub const INNER: usize = 32;
pub const VOCAB: usize = 40;
pub const LAYERS: usize = 2;

/// This host's cores.
pub fn cores() -> Device<Cpu, InMemory> {
    let desk = Host::local("desk");
    desk.device("cores").driven_by(Cpu).host_memory()
}

/// A model of choices `C`, `HIDDEN` wide, joined by plain norms, of untied ends and a last norm, under `model`; nothing declared yet.
pub fn bare<C: Choices<Shortcut = Plain, Ends = Table>>() -> Spec<C> {
    Spec::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: false,
        })
        .last("norm")
        .within("model")
}

/// `file` with made-up `f32` weights of `shape`, named `{name}.weight`: the same for a name.
pub fn put(file: &mut TensorFile, name: &str, shape: &[usize]) {
    made(file, format!("{name}.weight"), name, shape);
}

/// `file` with a made-up `f32` tensor of `shape`, named `name` in full: the same for a name.
pub fn put_tensor(file: &mut TensorFile, name: &str, shape: &[usize]) {
    made(file, name.into(), name, shape);
}

/// `file` with made-up `f32` values of `shape` as `tensor`, the same for a `seed`.
fn made(file: &mut TensorFile, tensor: String, seed: &str, shape: &[usize]) {
    let seed = seed
        .bytes()
        .fold(7, |seed, b| (seed * 31 + usize::from(b)) % 9973);
    let made = values::around(shape.iter().product(), seed, 0.5);
    let desc = TensorDesc::new(DType::F32, shape);
    let bytes = values::bytes(DType::F32, &made);
    file.insert(tensor, desc, bytes).unwrap();
}

/// Made-up weights of [`bare`]'s ends, last norm and each layer's two norms, and of `parts`, each named under its layer's, of its
/// shape.
pub fn weights(parts: &[(&str, [usize; 2])]) -> TensorFile {
    let mut file = TensorFile::default();
    put(&mut file, "model.embed_tokens", &[VOCAB, HIDDEN]);
    put(&mut file, "lm_head", &[VOCAB, HIDDEN]);
    put(&mut file, "model.norm", &[HIDDEN]);
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.{part}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            put(&mut file, &name(norm), &[HIDDEN]);
        }
        for (part, shape) in parts {
            put(&mut file, &name(part), shape);
        }
    }
    file
}

/// The feed's products, `INNER` wide, under `mlp`.
pub const FEED: [(&str, [usize; 2]); 3] = [
    ("mlp.gate_proj", [INNER, HIDDEN]),
    ("mlp.up_proj", [INNER, HIDDEN]),
    ("mlp.down_proj", [HIDDEN, INNER]),
];

/// `$spec`'s model through the builder, over `$file` in memory, on the CPU.
macro_rules! built {
    ($spec:expr, $file:expr) => {
        rheon::Engine::composed($spec)
            .with_tensors(rheon::family::Tensors::of($file).stored_as::<rheon::Dense>())
            .on(&$crate::made::cores())
            .build()
            .unwrap()
    };
}

/// A model of choices `C` on the CPU, its weights plain.
pub type Model<C> = ComposedModel<Backend, C, Dense>;
