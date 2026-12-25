//! A tiny GLM-5: its document, and made-up weights under the names a checkpoint has; and its folder, as a checkpoint's.

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use rheon_core::{
    Backend, DType, Drive, ExpertCatalog, ExpertStore, QuantFormat, Result, Set, TensorDesc,
    TensorFile, TensorSource, TensorView,
};
use rheon_decoder::{
    Decoder, DraftJoin, DraftLayout, Ends, ExpertPart, Feed, Layout, Model, TermsOf, TokenPart,
    spec::{Choices, Describe, OfScoresSpec, RouteOn, RouteSpec, Running, build_with},
};
use rheon_layers::{
    base::ExactTerm,
    moe::{MakeRouted, MoeBlock, Own, Swiglu},
};
use rheon_mixers::{Either, TokenMixer};
use rheon_testing::{fixtures::Fixtures, folder::Folder};
use rheon_weights_safetensors::write;
use serde_json::{Value, json};

use crate::{
    Config, Glm5Ops, HOME, LayerState, State,
    mixers::{Delta, Latent},
    spec::{self, Glm5, Glm5Choices},
};

pub mod loaded;
pub mod steps;

/// A GLM-5, built of its spec or by hand, as steps drive it: its settings, its layout, and a sequence's state that holds nothing yet.
pub trait Decoded<B: Backend>: Drive<B, State = State<B>> {
    /// Its settings.
    fn settings(&self) -> &Self::Config;

    /// Its parts, as the decoder lays them out, and its layer that guesses', if it has one.
    fn layout(&self) -> Result<(Layout, Option<DraftLayout>)>;

    /// The state of a sequence that holds nothing yet.
    fn empty(&self) -> Result<State<B>>;
}

impl<M, B, E, T, S> Decoded<B> for Decoder<M, B, E, T, S>
where
    M: Model<TokenMixer = Either<Delta, Latent>>,
    B: Backend,
    E: ExpertPart<B, M::Quant>,
    T: ExactTerm<B>,
    S: TermsOf<M, B>,
    Either<Delta, Latent>: TokenMixer<B, M::Quant, State = LayerState>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, Beside<LayerState> = LayerState>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
    Self: Drive<B, State = State<B>, Config = M::Config>,
{
    fn settings(&self) -> &M::Config {
        self.config()
    }

    fn layout(&self) -> Result<(Layout, Option<DraftLayout>)> {
        Ok((M::layout(self.config())?, M::draft(self.config())?))
    }

    fn empty(&self) -> Result<State<B>> {
        self.state()
    }
}

/// What steps of a GLM-5 ask of its settings, whether it is built of its spec or by hand: the state of the row that waits for the
/// token after it, where it guesses.
pub trait Waiting {
    /// That state's number, if it guesses.
    fn waiting(&self) -> Option<usize>;
}

/// After its layers' states and the one of its layer that guesses.
impl Waiting for Config {
    fn waiting(&self) -> Option<usize> {
        self.guessing.then(|| self.layers.len() + 1)
    }
}

/// As its layer that guesses' layout says.
impl<C: Choices> Waiting for Running<C> {
    fn waiting(&self) -> Option<usize> {
        let draft = self.resolved().draft()?;
        Some(usize::from(draft.layout().waiting))
    }
}

/// The tokens after the rows that a step of `tokens` pairs, for `state`, a sequence of a model of settings `settings`, which keeps
/// the first `kept` and after which `next` is read; without `next`, its last kept row waits. Fails unless it keeps at least one and at
/// most all.
pub fn successors<B: Backend>(
    settings: &impl Waiting,
    state: &State<B>,
    tokens: &[u32],
    kept: usize,
    next: Option<u32>,
) -> Result<Vec<u32>> {
    rheon_states::successors(waits(settings, state)?, tokens, kept, next)
}

/// Whether a row of `state`, a sequence of a model of settings `settings`, waits for the token after it.
pub fn waits<B: Backend>(settings: &impl Waiting, state: &State<B>) -> Result<bool> {
    settings
        .waiting()
        .map_or(Ok(false), |waiting| state.waits(waiting))
}

/// A model's routed experts with matrices in format `Q`: their catalog, and their store `S`.
pub type ExpertsOf<Q, S> = (Arc<ExpertCatalog<Set<Swiglu, Q, Own>>>, S);

/// GLM-5 of `config` built of its spec, of choices `Glm5Choices<R, W>`, on `backend`: its tensors read from `source` in `format`, its
/// routed experts `held`'s, a catalog and a store.
pub fn built<R, W, B, Q, S>(
    backend: Arc<B>,
    config: &Config,
    (format, source): (&Q, &impl TensorSource),
    held: ExpertsOf<Q, S>,
) -> Result<Glm5<B, Q, S, Glm5Choices<R, W>>>
where
    R: Describe<Description = RouteSpec<OfScoresSpec>>
        + RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Set<Swiglu, Q, Own>, R>,
    B: Glm5Ops<Q> + MoeBlock<Swiglu, Q>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let spec = spec::spec(config, HOME)?.chosen::<Glm5Choices<R, W>>();
    build_with(spec.resolve()?, backend, format, source, held)
}

/// The model's width.
pub const HIDDEN: usize = 8;
/// How many ids it has.
pub const VOCAB: usize = 11;
/// How many routed experts each of its layers that has them has.
pub const EXPERTS: u16 = 5;

/// The model's fixtures: its runs, its template and the text fixtures.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}

/// Delta attention and a dense layer, then both kinds of attention with experts.
pub fn document() -> String {
    r#"{
        "text_config": {
            "hidden_size": 8, "num_hidden_layers": 3, "vocab_size": 11, "rms_norm_eps": 1e-5,
            "layer_types": ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "num_attention_heads": 2, "q_lora_rank": 3, "kv_lora_rank": 5, "qk_nope_head_dim": 4, "v_head_dim": 3,
            "index_n_heads": 2, "index_head_dim": 3, "index_topk": 4, "index_kpool": 2,
            "linear_attn_config": {"num_heads": 2, "head_dim": 3, "short_conv_kernel_size": 3},
            "n_routed_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": 3, "intermediate_size": 6,
            "n_shared_experts": 2, "routed_scaling_factor": 1.5, "swiglu_limit": 2.0, "hc_mult": 3
        },
        "vision_config": {}
    }"#
    .into()
}

/// Puts a tensor `name` of `shape` into `w`, of made-up `f32`s that are the same for a name, in place of one it has.
pub fn add(w: &mut TensorFile, name: &str, shape: &[usize]) {
    let seed: usize = name.bytes().map(usize::from).sum();
    let values = (0..shape.iter().product::<usize>()).map(|i| {
        let v = u16::try_from((seed * 13 + i * 37 + i * i * 7) % 97).unwrap();
        f32::from(v) / 60.0 - 0.8
    });
    let bytes = values.flat_map(f32::to_le_bytes).collect();
    let tensor = (TensorDesc::new(DType::F32, shape), bytes);
    w.tensors.insert(name.into(), tensor);
}

/// The model's weights, under the names a checkpoint has.
pub fn weights() -> TensorFile {
    let mut w = TensorFile::default();
    let p = "model.language_model.";
    add(&mut w, &format!("{p}embed_tokens.weight"), &[VOCAB, HIDDEN]);
    add(&mut w, &format!("{p}norm.weight"), &[HIDDEN]);
    add(&mut w, "lm_head.weight", &[VOCAB, HIDDEN]);
    // Layer 3 guesses further ahead: it has no hyper-connections.
    let draft = format!("{p}layers.3");
    for norm in ["enorm", "hnorm", "shared_head.norm"] {
        add(&mut w, &format!("{draft}.{norm}.weight"), &[HIDDEN]);
    }
    add(
        &mut w,
        &format!("{draft}.eh_proj.weight"),
        &[HIDDEN, 2 * HIDDEN],
    );
    for layer in 0..4 {
        let l = format!("{p}layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            add(&mut w, &format!("{l}.{norm}.weight"), &[HIDDEN]);
        }
        for part in ["attn", "ffn"].into_iter().filter(|_| layer < 3) {
            add(&mut w, &format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
            add(&mut w, &format!("{l}.hc_{part}_base"), &[15]);
            add(&mut w, &format!("{l}.hc_{part}_scale"), &[3]);
        }
        let a = format!("{l}.self_attn");
        let parts: &[(&str, &[usize])] = if layer % 2 == 1 {
            &[
                ("q_a_proj.weight", &[3, HIDDEN]),
                ("q_a_layernorm.weight", &[3]),
                ("q_b_proj.weight", &[8, 3]),
                ("kv_a_proj_with_mqa.weight", &[5, HIDDEN]),
                ("kv_a_layernorm.weight", &[5]),
                ("kv_b_proj.weight", &[14, 5]),
                ("o_proj.weight", &[HIDDEN, 6]),
                ("indexer.wq_b.weight", &[6, 3]),
                ("indexer.wk.weight", &[3, HIDDEN]),
                ("indexer.k_norm.weight", &[3]),
                ("indexer.k_norm.bias", &[3]),
                ("indexer.weights_proj.weight", &[2, HIDDEN]),
                ("indexer.index_kpool_compress_gate", &[3, HIDDEN]),
                ("indexer.index_kpool_compress_ape", &[2, 3]),
            ]
        } else {
            &[
                ("q_proj.weight", &[6, HIDDEN]),
                ("k_proj.weight", &[6, HIDDEN]),
                ("v_proj.weight", &[6, HIDDEN]),
                ("f_a_proj.weight", &[2, HIDDEN]),
                ("f_b_proj.weight", &[6, 2]),
                ("g_a_proj.weight", &[2, HIDDEN]),
                ("g_b_proj.weight", &[6, 2]),
                ("b_proj.weight", &[2, HIDDEN]),
                ("o_proj.weight", &[HIDDEN, 6]),
                ("q_conv1d.weight", &[6, 1, 3]),
                ("k_conv1d.weight", &[6, 1, 3]),
                ("v_conv1d.weight", &[6, 1, 3]),
                ("A_log", &[2]),
                ("dt_bias", &[6]),
                ("o_norm.weight", &[3]),
            ]
        };
        for (name, shape) in parts {
            add(&mut w, &format!("{a}.{name}"), shape);
        }
        let (mlp, width) = match layer {
            0 => (format!("{l}.mlp"), 6),
            _ => (format!("{l}.mlp.shared_experts"), 6),
        };
        for (proj, shape) in [
            ("gate", [width, HIDDEN]),
            ("up", [width, HIDDEN]),
            ("down", [HIDDEN, width]),
        ] {
            add(&mut w, &format!("{mlp}.{proj}_proj.weight"), &shape);
        }
        if layer > 0 {
            add(
                &mut w,
                &format!("{l}.mlp.gate.weight"),
                &[usize::from(EXPERTS), HIDDEN],
            );
            add(
                &mut w,
                &format!("{l}.mlp.gate.e_score_correction_bias"),
                &[usize::from(EXPERTS)],
            );
            for expert in 0..EXPERTS {
                let name = format!("{l}.mlp.experts.{expert}");
                add(&mut w, &format!("{name}.gate_proj.weight"), &[3, HIDDEN]);
                add(&mut w, &format!("{name}.up_proj.weight"), &[3, HIDDEN]);
                add(&mut w, &format!("{name}.down_proj.weight"), &[HIDDEN, 3]);
            }
        }
    }
    w
}

/// Whether `name` is of an expert of layer `layer`, and of one that `held` doesn't name.
pub fn lacks(name: &str, layer: usize, held: &[usize]) -> bool {
    let of = format!("layers.{layer}.mlp.experts.");
    let expert = name
        .split_once(&of)
        .and_then(|(_, rest)| rest.split_once('.'));
    expert.is_some_and(|(expert, _)| !held.contains(&expert.parse().unwrap()))
}

/// The model, its weights rounded to `bf16`, unquantized, as a checkpoint's folder.
pub fn folder() -> Folder {
    folder_of(VOCAB)
}

/// [`folder`], whose config also names its layer that guesses, so that a model of it may guess.
pub fn guessing_folder() -> Folder {
    let folder = folder();
    let path = folder.0.join("config.json");
    let mut config: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    config["text_config"]["num_nextn_predict_layers"] = 1.into();
    fs::write(&path, config.to_string()).unwrap();
    folder
}

/// [`folder`], with `vocab` ids.
pub fn folder_of(vocab: usize) -> Folder {
    let folder = Folder::new("glm5");
    let mut document: Value = serde_json::from_str(&document()).unwrap();
    document["text_config"]["vocab_size"] = vocab.into();
    let mut weights = weights();
    for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
        add(&mut weights, name, &[vocab, HIDDEN]);
    }
    // A block that quantizes nothing: every matrix, by its tensors' names without the last part, isn't.
    let mut quantization = json!({"bits": 4, "group_size": 32});
    for name in weights.tensors.keys() {
        let matrix = name
            .rsplit_once('.')
            .map_or(name.as_str(), |(matrix, _)| matrix);
        quantization[matrix] = false.into();
    }
    document["quantization"] = quantization;
    fs::write(folder.0.join("config.json"), document.to_string()).unwrap();
    let rounded: BTreeMap<&str, (TensorDesc, Vec<u8>)> = (weights.tensors.iter())
        .map(|(name, (desc, bytes))| {
            let floats = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b));
            // The top half of a value rounded to `bf16` is its bits.
            let bf16 = floats
                .flat_map(|f| DType::BF16.round(f).to_bits().to_le_bytes()[2..].to_vec())
                .collect();
            let desc = TensorDesc::new(DType::BF16, desc.shape.clone());
            (name.as_str(), (desc, bf16))
        })
        .collect();
    let views = (rounded.iter())
        .map(|(name, (desc, bytes))| (*name, TensorView::new(desc.clone(), bytes).unwrap()));
    let file = write(views, &BTreeMap::new()).unwrap();
    fs::write(folder.0.join("model.safetensors"), file).unwrap();
    folder
}

/// Every text file of [`text_folder`].
pub const TEXT_FILES: [&str; 4] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
];

/// The model with the vocabulary of the text fixtures in `text` (a tokenizer written for text tests, shaped as GLM-5's, and in
/// `text.json` what transformers makes of it), and those of [`TEXT_FILES`] that `files` names beside it: GLM-5's template, the
/// others from `text`.
pub fn text_folder(text: &Path, files: &[&str]) -> Folder {
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(text.join("text.json")).unwrap()).unwrap();
    let vocab = expected["vocab"].as_u64().unwrap();
    let made = folder_of(usize::try_from(vocab).unwrap());
    for &name in files {
        let from = if name == "chat_template.jinja" {
            fixtures().path("chat/chat_template.jinja")
        } else {
            text.join(name)
        };
        fs::copy(from, made.0.join(name)).unwrap();
    }
    made
}
