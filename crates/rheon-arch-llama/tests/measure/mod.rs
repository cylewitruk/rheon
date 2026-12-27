//! The made-up Llama the stacked-`A` measurements train, and their arms.

use std::{collections::BTreeMap, sync::Arc};

use rheon_arch_llama::{self as llama, Config, LlamaChoices};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as Device, DType, Dense, ParamKey, ProductKey, TensorDesc, TensorSource, TensorView,
};
use rheon_decoder::{
    Decoder, NoExperts, Overlaid,
    spec::{self, Described},
};
use rheon_layers::base::{AddAt, ExactTerm, LowRank, LowRankRecord, Stacked, TermRecords};
use rheon_train::{Adam, CrossEntropy, Example, Trainer};

/// The made-up model's sizes, its layers unless a measurement says.
pub const HIDDEN: usize = 256;
pub const INNER: usize = 768;
pub const LAYERS: usize = 4;
pub const HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const VOCAB: usize = 512;
pub const ROWS: usize = 256;
pub const RANK: usize = 16;

/// Values without a pattern, small, of `seed`.
pub fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503)))
                % 1000;
            #[expect(clippy::cast_precision_loss, reason = "below a thousand")]
            let v = v as f32;
            (v / 1000.0 - 0.5) * 0.1
        })
        .collect()
}

/// The made-up model's weights, made from their names.
pub struct Weights(BTreeMap<String, (TensorDesc, Vec<u8>)>);

impl Weights {
    fn new(layers: usize) -> Self {
        let mut all = BTreeMap::new();
        let mut put = |name: String, shape: Vec<usize>, ones: bool| {
            let n = shape.iter().product();
            let seed = all.len();
            let v = if ones { vec![1.0; n] } else { values(n, seed) };
            let bytes = v.iter().flat_map(|v: &f32| v.to_le_bytes()).collect();
            all.insert(name, (TensorDesc::new(DType::F32, shape), bytes));
        };
        let kv = HIDDEN / HEADS * KV_HEADS;
        put("lm_head.weight".into(), vec![VOCAB, HIDDEN], false);
        put(
            "model.embed_tokens.weight".into(),
            vec![VOCAB, HIDDEN],
            false,
        );
        put("model.norm.weight".into(), vec![HIDDEN], true);
        for l in 0..layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            put(p("input_layernorm.weight"), vec![HIDDEN], true);
            put(p("post_attention_layernorm.weight"), vec![HIDDEN], true);
            put(p("self_attn.q_proj.weight"), vec![HIDDEN, HIDDEN], false);
            put(p("self_attn.k_proj.weight"), vec![kv, HIDDEN], false);
            put(p("self_attn.v_proj.weight"), vec![kv, HIDDEN], false);
            put(p("self_attn.o_proj.weight"), vec![HIDDEN, HIDDEN], false);
            put(p("mlp.gate_proj.weight"), vec![INNER, HIDDEN], false);
            put(p("mlp.up_proj.weight"), vec![INNER, HIDDEN], false);
            put(p("mlp.down_proj.weight"), vec![HIDDEN, INNER], false);
        }
        Self(all)
    }
}

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

pub fn config(layers: usize) -> Config {
    serde_json::from_value(serde_json::json!({
        "hidden_size": HIDDEN,
        "intermediate_size": INNER,
        "num_hidden_layers": layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "dtype": "float32",
    }))
    .unwrap()
}

/// Every product's address and its `[outputs, inputs]`.
pub fn products(layers: usize) -> Vec<(String, [usize; 2])> {
    let kv = HIDDEN / HEADS * KV_HEADS;
    let mut all = Vec::new();
    for layer in 0..layers {
        let (attention, feed) = (2 * layer, 2 * layer + 1);
        for (name, shape) in [
            ("queries", [HIDDEN, HIDDEN]),
            ("keys", [kv, HIDDEN]),
            ("values", [kv, HIDDEN]),
            ("output", [HIDDEN, HIDDEN]),
        ] {
            all.push((format!("parts.{attention}.keys.{name}"), shape));
        }
        for (name, shape) in [
            ("gate", [INNER, HIDDEN]),
            ("up", [INNER, HIDDEN]),
            ("down", [HIDDEN, INNER]),
        ] {
            all.push((format!("parts.{feed}.{name}"), shape));
        }
    }
    all.push(("ends.head".into(), [VOCAB, HIDDEN]));
    all
}

/// The made-up model of `layers` layers with terms of kind `T` on every product.
pub fn model<T: ExactTerm<Backend, Record = LowRankRecord<Backend>>>(layers: usize) -> Model<T> {
    let resolved = llama::spec(&config(layers)).unwrap().resolve().unwrap();
    let model = spec::build(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        &Weights::new(layers),
    )
    .unwrap();
    let mut records: TermRecords<LowRankRecord<Backend>> = BTreeMap::new();
    for (n, (product, [outputs, inputs])) in products(layers).into_iter().enumerate() {
        let record = LowRankRecord {
            a: Buffer::from_f32s(&values(RANK * inputs, 2 * n)),
            b: Buffer::from_f32s(&values(outputs * RANK, 2 * n + 1)),
            rank: RANK,
            scale: 2.0,
        };
        records.insert(
            ProductKey::parse(&product).unwrap(),
            (record, AddAt::Rounded),
        );
    }
    model.with_term_records(records).unwrap()
}

/// The made-up model with terms of kind `T`.
pub type Model<T> = Decoder<Described<LlamaChoices, Dense>, Backend, NoExperts, T, Overlaid>;
/// A trainer of model `A`.
pub type Train<A> = Trainer<Backend, A, Queue, CrossEntropy, Adam>;
pub type Queue = <Backend as Device>::Queue;

pub fn trainer<T: ExactTerm<Backend, Record = LowRankRecord<Backend>>>(
    layers: usize,
) -> Train<Model<T>> {
    let backend = Arc::new(Backend::new());
    let queue = backend.new_queue().unwrap();
    let keys = products(layers)
        .into_iter()
        .map(|(p, _)| ParamKey::Term(ProductKey::parse(&p).unwrap()))
        .collect();
    let model = model::<T>(layers);
    let running = model.config().clone();
    Trainer::new(
        (backend, queue),
        (model, running),
        keys,
        (CrossEntropy, Adam::default()),
    )
}

/// An update's two sequences.
pub fn update() -> Vec<Example> {
    (0..2)
        .map(|s| {
            let tokens: Vec<u32> = (0..=ROWS)
                .map(|i| u32::try_from((i * 31 + s * 7) % VOCAB).unwrap())
                .collect();
            Example {
                tokens: tokens[..ROWS].to_vec(),
                targets: tokens[1..].to_vec(),
                mask: vec![true; ROWS],
            }
        })
        .collect()
}

/// The three arms: terms one by one, stacked with nothing kept, and stacked with `h` kept.
pub struct Arms {
    pub separate: Train<Model<LowRank>>,
    pub unkept: Train<Model<Stacked<LowRank>>>,
    pub kept: Train<Model<Stacked<LowRank>>>,
}

impl Arms {
    pub fn new(layers: usize) -> Self {
        Self {
            separate: trainer::<LowRank>(layers),
            unkept: trainer::<Stacked<LowRank>>(layers).keeping(false),
            kept: trainer::<Stacked<LowRank>>(layers),
        }
    }

    /// Each arm's name.
    pub const NAMES: [&str; 3] = ["separate", "stacked, nothing kept", "stacked, kept"];

    /// Arm `n`'s update of `data`, and its loss.
    pub fn update(&mut self, n: usize, data: &[Example]) -> Option<f32> {
        match n {
            0 => self.separate.update(data),
            1 => self.unkept.update(data),
            _ => self.kept.update(data),
        }
        .unwrap()
    }
}
