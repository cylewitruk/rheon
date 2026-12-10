//! A tiny GLM-5 on the CPU backend, end to end.

use std::{
    assert_matches,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_arch_glm5::{
    AttentionKind, Choices, Config, Coverage, ExpertLimits, FeedForwardKind, Glm5, GlmExperts,
    LayerView, Parts, Preset, ProductLimits, State,
};
use rheon_backend_cpu::{Backend, Buffer, Writer};
use rheon_core::{
    Architecture as _, Backend as _, Commit, Completion as _, Cut, DType, Dense, DeviceBuffer as _,
    Drive, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, Experts, Guesses, Layered, ParamUse,
    Priority, Profile, RecordArithmetic, Result, Sequence, SequenceState as _, Set, Step,
    TensorDesc, TensorSource, TensorView, WeightArithmetic,
    capability::ExactOn,
    ir::{
        Bindings, Block, Bound, Passing, PlanCtx, Scored, Seeds, Stage, StateUse, StepPlan,
        StepShape, backward,
    },
    lower::{Arch, Lower, LowerCx},
};
use rheon_experts::{Keep, OnDemand, Recording, Resident, SourceReader};
use rheon_layers_attn::CacheRows;
use rheon_layers_base::{ChooseTokens, Choosing, ChoosingOn, ExactTerm, NoTerm, Outcome, Picker};
use rheon_layers_ffn::{SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    Best, ByParts, Fused, Kept, Lists, Normalize, OfScores, OnHost, Own, Parted, Sigmoid, Swiglu,
};
use rheon_parallel_expert::{
    Copied, Exchange, ExpertParallel, FromCatalog, Landing, Placement, hear,
};
use rheon_plan::{Pass, Takes};
use rheon_sample::{Chooser, Limit, Mode, Penalties, Pick, Reading, Sampling, TokenEngine};
use rheon_sched_single::{Held, Observe, Read as EngineRead, Settings as EngineSettings};
use rheon_transport::{Requests, Serves};
use rheon_transport_inproc::{Requester, Server};

type Routed = <Preset<Dense> as Parts>::Experts;
type Store = OnDemand<Backend, SourceReader<Routed, Weights>>;
/// The model with terms `T`.
type Termed<T> = Glm5<Backend, Preset<Dense>, Store, OnHost, T>;
type Model = Termed<NoTerm>;

const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const EXPERTS: u16 = 5;

/// Delta attention and a dense layer, then both kinds of attention with experts.
fn document() -> String {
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

fn config(t: DType) -> Config {
    serde_json::from_str::<Config>(&document())
        .unwrap()
        .with_dtype(t)
}

/// Made-up weights under the names a checkpoint has.
#[derive(Clone, Default)]
struct Weights(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Weights {
    fn add(&mut self, name: &str, shape: &[usize]) {
        let seed: usize = name.bytes().map(usize::from).sum();
        let values = (0..shape.iter().product::<usize>()).map(|i| {
            let v = u16::try_from((seed * 13 + i * 37 + i * i * 7) % 97).unwrap();
            f32::from(v) / 60.0 - 0.8
        });
        let bytes = values.flat_map(f32::to_le_bytes).collect();
        self.0
            .insert(name.into(), (TensorDesc::new(DType::F32, shape), bytes));
    }

    fn new() -> Self {
        let mut w = Self::default();
        let p = "model.language_model.";
        w.add(&format!("{p}embed_tokens.weight"), &[VOCAB, HIDDEN]);
        w.add(&format!("{p}norm.weight"), &[HIDDEN]);
        w.add("lm_head.weight", &[VOCAB, HIDDEN]);
        // Layer 3 guesses further ahead: it has no hyper-connections.
        let draft = format!("{p}layers.3");
        for norm in ["enorm", "hnorm", "shared_head.norm"] {
            w.add(&format!("{draft}.{norm}.weight"), &[HIDDEN]);
        }
        w.add(&format!("{draft}.eh_proj.weight"), &[HIDDEN, 2 * HIDDEN]);
        for layer in 0..4 {
            let l = format!("{p}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                w.add(&format!("{l}.{norm}.weight"), &[HIDDEN]);
            }
            for part in ["attn", "ffn"].into_iter().filter(|_| layer < 3) {
                w.add(&format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
                w.add(&format!("{l}.hc_{part}_base"), &[15]);
                w.add(&format!("{l}.hc_{part}_scale"), &[3]);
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
                w.add(&format!("{a}.{name}"), shape);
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
                w.add(&format!("{mlp}.{proj}_proj.weight"), &shape);
            }
            if layer > 0 {
                w.add(
                    &format!("{l}.mlp.gate.weight"),
                    &[usize::from(EXPERTS), HIDDEN],
                );
                w.add(
                    &format!("{l}.mlp.gate.e_score_correction_bias"),
                    &[usize::from(EXPERTS)],
                );
                for expert in 0..EXPERTS {
                    let name = format!("{l}.mlp.experts.{expert}");
                    w.add(&format!("{name}.gate_proj.weight"), &[3, HIDDEN]);
                    w.add(&format!("{name}.up_proj.weight"), &[3, HIDDEN]);
                    w.add(&format!("{name}.down_proj.weight"), &[HIDDEN, 3]);
                }
            }
        }
        w
    }
}

/// Widths of a wider made-up model: its hidden size, and its feeds' intermediate size.
#[derive(Clone, Copy)]
struct Widths {
    hidden: usize,
    inner: usize,
}

/// The wider model's document, with a layer that guesses further ahead if `drafts`.
fn wide_document(Widths { hidden, inner }: Widths, drafts: bool) -> String {
    let (layers, feeds, nextn) = if drafts {
        (
            r#""linear_attention", "deepseek_sparse_attention", "deepseek_sparse_attention""#,
            r#""dense", "sparse", "sparse""#,
            r#", "num_nextn_predict_layers": 1"#,
        )
    } else {
        (
            r#""linear_attention", "deepseek_sparse_attention""#,
            r#""dense", "sparse""#,
            "",
        )
    };
    format!(
        r#"{{
            "hidden_size": {hidden}, "num_hidden_layers": 2{nextn}, "vocab_size": 11, "rms_norm_eps": 1e-5,
            "layer_types": [{layers}], "mlp_layer_types": [{feeds}],
            "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 4, "v_head_dim": 16,
            "index_n_heads": 2, "index_head_dim": 3, "index_topk": 4, "index_kpool": 2,
            "linear_attn_config": {{"num_heads": 2, "head_dim": 16, "short_conv_kernel_size": 3}},
            "n_routed_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": {inner}, "intermediate_size": {inner},
            "n_shared_experts": 1, "routed_scaling_factor": 1.5, "swiglu_limit": 2.0, "hc_mult": 3
        }}"#
    )
}

impl Weights {
    /// The wider model's weights, with a layer that guesses further ahead if `drafts`: each matrix stored as `matrix` stores it, the
    /// routed experts' as `expert` does.
    #[expect(clippy::type_complexity, reason = "a table of names and shapes")]
    fn wide(
        Widths { hidden, inner }: Widths,
        drafts: bool,
        matrix: fn(&mut Self, &str, usize, usize),
        expert: fn(&mut Self, &str, usize, usize),
    ) -> Self {
        let mut w = Self::default();
        let p = "model.language_model.";
        matrix(&mut w, &format!("{p}embed_tokens"), VOCAB, hidden);
        matrix(&mut w, "lm_head", VOCAB, hidden);
        w.add(&format!("{p}norm.weight"), &[hidden]);
        for layer in 0..2 + usize::from(drafts) {
            let l = format!("{p}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                w.add(&format!("{l}.{norm}.weight"), &[hidden]);
            }
            for part in ["attn", "ffn"].into_iter().filter(|_| layer < 2) {
                w.add(&format!("{l}.hc_{part}_fn"), &[15, 3 * hidden]);
                w.add(&format!("{l}.hc_{part}_base"), &[15]);
                w.add(&format!("{l}.hc_{part}_scale"), &[3]);
            }
            let a = format!("{l}.self_attn");
            let (matrices, tensors): (&[(&str, usize, usize)], &[(&str, &[usize])]) = if layer == 0
            {
                (
                    &[
                        ("q_proj", 32, hidden),
                        ("k_proj", 32, hidden),
                        ("v_proj", 32, hidden),
                        ("f_a_proj", 32, hidden),
                        ("f_b_proj", 32, 32),
                        ("g_a_proj", 32, hidden),
                        ("g_b_proj", 32, 32),
                        ("b_proj", 2, hidden),
                        ("o_proj", hidden, 32),
                    ],
                    &[
                        ("q_conv1d.weight", &[32, 1, 3]),
                        ("k_conv1d.weight", &[32, 1, 3]),
                        ("v_conv1d.weight", &[32, 1, 3]),
                        ("A_log", &[2]),
                        ("dt_bias", &[32]),
                        ("o_norm.weight", &[16]),
                    ],
                )
            } else {
                (
                    &[
                        ("q_a_proj", 32, hidden),
                        ("q_b_proj", 8, 32),
                        ("kv_a_proj_with_mqa", 32, hidden),
                        ("kv_b_proj", 40, 32),
                        ("o_proj", hidden, 32),
                        ("indexer.wq_b", 6, 32),
                        ("indexer.wk", 3, hidden),
                        ("indexer.weights_proj", 2, hidden),
                    ],
                    &[
                        ("q_a_layernorm.weight", &[32]),
                        ("kv_a_layernorm.weight", &[32]),
                        ("indexer.k_norm.weight", &[3]),
                        ("indexer.k_norm.bias", &[3]),
                        ("indexer.index_kpool_compress_gate", &[3, hidden]),
                        ("indexer.index_kpool_compress_ape", &[2, 3]),
                    ],
                )
            };
            for (name, rows, cols) in matrices {
                matrix(&mut w, &format!("{a}.{name}"), *rows, *cols);
            }
            for (name, shape) in tensors {
                w.add(&format!("{a}.{name}"), shape);
            }
            let swiglu = |w: &mut Self, name: &str, store: fn(&mut Self, &str, usize, usize)| {
                store(w, &format!("{name}.gate_proj"), inner, hidden);
                store(w, &format!("{name}.up_proj"), inner, hidden);
                store(w, &format!("{name}.down_proj"), hidden, inner);
            };
            if layer == 2 {
                for norm in ["enorm", "hnorm", "shared_head.norm"] {
                    w.add(&format!("{l}.{norm}.weight"), &[hidden]);
                }
                matrix(&mut w, &format!("{l}.eh_proj"), hidden, 2 * hidden);
            }
            if layer == 0 {
                swiglu(&mut w, &format!("{l}.mlp"), matrix);
            } else {
                swiglu(&mut w, &format!("{l}.mlp.shared_experts"), matrix);
                for e in 0..EXPERTS {
                    swiglu(&mut w, &format!("{l}.mlp.experts.{e}"), expert);
                }
                w.add(
                    &format!("{l}.mlp.gate.weight"),
                    &[usize::from(EXPERTS), hidden],
                );
                let bias = format!("{l}.mlp.gate.e_score_correction_bias");
                let desc = TensorDesc::new(DType::F32, [usize::from(EXPERTS)]);
                let zeros = vec![0; desc.byte_len()];
                w.0.insert(bias, (desc, zeros));
            }
        }
        w
    }
}

/// The document, with a layer that guesses further ahead.
fn drafting(t: DType) -> Config {
    let document = document().replace(
        "\"num_hidden_layers\": 3",
        "\"num_hidden_layers\": 3, \"num_nextn_predict_layers\": 1",
    );
    serde_json::from_str::<Config>(&document)
        .unwrap()
        .with_dtype(t)
}

fn catalog() -> Arc<ExpertCatalog<Routed>> {
    catalog_of(&config(DType::F32))
}

fn catalog_of(config: &Config) -> Arc<ExpertCatalog<Routed>> {
    Arc::new(rheon_arch_glm5::catalog(config, &Dense, &Weights::new()).unwrap())
}

/// A store with room for one layer's experts and a half, so some are evicted.
fn experts() -> Store {
    let slots = u32::from(EXPERTS) * 3 / 2;
    OnDemand::new(
        Arc::new(Backend::new()),
        slots,
        SourceReader::new(catalog(), Weights::new()),
    )
    .unwrap()
}

fn model(t: DType) -> Model {
    model_of(config(t))
}

fn model_of(config: Config) -> Model {
    let backend = Arc::new(Backend::new());
    let catalog = catalog_of(&config);
    Glm5::load(
        backend,
        config,
        &Dense,
        &Weights::new(),
        catalog,
        experts(),
        &Coverage::default(),
    )
    .unwrap()
}

fn plan<T: ExactTerm<Backend>>(model: &Termed<T>, shape: StepShape) -> StepPlan<Backend> {
    plan_scoring(model, shape, Scored::Every)
}

fn plan_scoring<T: ExactTerm<Backend>>(
    model: &Termed<T>,
    shape: StepShape,
    scored: Scored,
) -> StepPlan<Backend> {
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    Termed::<T>::plan(model.config(), shape, &mut cx).unwrap()
}

type Seq = Sequence<State<Backend>, Backend>;

/// Runs a step of `tokens`, which holds `each[i]` tokens for sequence `i`. Returns the logits' bytes, and how the
/// step kept its first `accepted` tokens.
fn step(
    model: &Model,
    shape: StepShape,
    tokens: &[u32],
    sequences: &mut [&mut Seq],
    each: &[usize],
    accepted: &[usize],
) -> Result<(Vec<u8>, Vec<Commit>)> {
    let plan = plan(model, shape);
    step_of(model, &plan, tokens, sequences, (each, accepted))
}

/// The same, of `plan`.
fn step_of(
    model: &Model,
    plan: &StepPlan<Backend>,
    tokens: &[u32],
    sequences: &mut [&mut Seq],
    (each, accepted): (&[usize], &[usize]),
) -> Result<(Vec<u8>, Vec<Commit>)> {
    let shape = plan.shape();
    let queue = Backend::new().new_queue()?;
    let mut values = Bindings::new(plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
    let mut step = Step::new(&queue);
    for (sequence, &tokens) in sequences.iter_mut().zip(each) {
        // A check's rows may be kept in part.
        if matches!(shape, StepShape::Verify { .. }) {
            step.stage_checked(sequence, tokens)?;
        } else {
            step.stage(sequence, tokens)?;
        }
    }
    let boundaries = Model::boundaries(plan);
    let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    let mut routes = boundaries.iter();
    let members: Vec<&Seq> = sequences.iter().map(|s| &**s).collect();
    let picker = Picker {
        backend: &Backend::new(),
        dtype: model.config().dtype,
        width: model.config().vocab,
    };
    step.encode_segmented(
        &queue,
        plan,
        &(Arch(model), picker),
        &mut values,
        &members,
        &stages,
        |done, values| {
            let route = routes.next().expect("a boundary per route");
            model.land(done, route, values)
        },
    )?;
    drop(members);
    let commits = step.submit(&queue)?.finish(sequences, accepted)?;
    // A plan without a head scores nothing; one that picks gives its best tokens.
    let best = plan.stages().iter().find(|s| s.block == Block::Best);
    let head = best.or_else(|| plan.stages().iter().find(|s| s.block == Block::Head));
    let logits = head.map(|head| values.buffer(head.outputs[0]).map(Buffer::to_bytes));
    Ok((logits.transpose()?.unwrap_or_default(), commits))
}

/// Decodes `tokens` one by one, and returns all their logits.
fn decode(model: &Model, sequence: &mut Seq, tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|&token| {
            let shape = StepShape::Decode { sequences: 1 };
            step(model, shape, &[token], &mut [&mut *sequence], &[1], &[1])
                .unwrap()
                .0
        })
        .collect()
}

fn sequence<T: ExactTerm<Backend>>(model: &Termed<T>) -> Seq {
    Sequence::new(model.state().unwrap())
}

const TOKENS: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 10];

/// A prompt chunk that scores only its last row gives that row's scores, and leaves the same state.
#[test]
fn a_prompt_scored_at_its_last_row_gives_that_rows_scores() {
    let model = model(DType::BF16);
    let shape = StepShape::Prefill { tokens: 5 };
    let row = VOCAB * DType::BF16.size_bytes();
    let (mut every, mut last) = (sequence(&model), sequence(&model));
    let all = step(&model, shape, &TOKENS[..5], &mut [&mut every], &[5], &[5]).unwrap();
    let plan = plan_scoring(&model, shape, Scored::Last);
    let one = step_of(&model, &plan, &TOKENS[..5], &mut [&mut last], (&[5], &[5])).unwrap();
    assert_eq!(one.0, all.0[4 * row..]);
    let after = decode(&model, &mut every, &[9, 2]);
    assert_eq!(decode(&model, &mut last, &[9, 2]), after);
    // Other steps score every row, and a chunk of one row is its last.
    let verify = plan_scoring(&model, StepShape::Verify { draft: 2 }, Scored::Last);
    let one = plan_scoring(&model, StepShape::Prefill { tokens: 1 }, Scored::Last);
    for plan in [verify, one] {
        assert!(
            !plan
                .stages()
                .iter()
                .any(|s| s.block == Block::LastRows { mix: false })
        );
    }
    // A chunk that another follows scores nothing, and goes on the same.
    let mut none = sequence(&model);
    let plan = plan_scoring(&model, shape, Scored::Nothing);
    // It ends with the last attention: nothing after it is read.
    let last = plan.stages().last().map(|s| s.block.clone());
    assert_matches!(last, Some(Block::Attention { .. }));
    step_of(&model, &plan, &TOKENS[..5], &mut [&mut none], (&[5], &[5])).unwrap();
    assert_eq!(decode(&model, &mut none, &[9, 2]), after);
}

/// Its weights are loaded on request, and its experts are in the catalog if the checkpoint has them.
#[test]
fn layers_that_guess_are_loaded_on_request() {
    let config = drafting(DType::F32);
    assert_eq!((config.layers.len(), config.drafts.len()), (3, 1));
    assert_eq!(config_reads_layers(&catalog_of(&config)), [1, 2, 3]);
    assert_eq!(config_reads_layers(&catalog()), [1, 2]);
    let loaded = model_of(config).with_drafts(&Dense, &Weights::new(), &Coverage::default());
    assert!(loaded.is_ok());
    // Without its weights, or for a model that has none.
    let mut missing = Weights::new();
    missing
        .0
        .retain(|name, _| !name.contains("layers.3.eh_proj"));
    let refused =
        model_of(drafting(DType::F32)).with_drafts(&Dense, &missing, &Coverage::default());
    assert_matches!(refused.map(|_| ()), Err(Error::InvalidConfig(_)));
    let none = model(DType::F32).with_drafts(&Dense, &Weights::new(), &Coverage::default());
    assert_matches!(none.map(|_| ()), Err(Error::InvalidConfig(_)));
}

fn config_reads_layers(catalog: &ExpertCatalog<Routed>) -> Vec<u16> {
    catalog.layers().map(|(layer, _)| layer).collect()
}

#[test]
fn config_reads_a_checkpoints_document() {
    let c = config(DType::BF16);
    assert_eq!(
        c.layers,
        [
            (AttentionKind::Delta, FeedForwardKind::Dense),
            (AttentionKind::Latent, FeedForwardKind::Experts),
            (AttentionKind::Delta, FeedForwardKind::Experts),
        ]
    );
    assert_eq!(
        (c.clamp, c.streams, c.rounds, c.mix_eps),
        (Some(2.0), 3, 20, 1e-6)
    );
    assert_eq!(
        (c.delta.bound, c.router.normalize, c.router.scale),
        (-5.0, Normalize::Several, 1.5)
    );

    let refused = document().replace("\"v_head_dim\"", "\"qk_rope_head_dim\": 4, \"v_head_dim\"");
    assert!(serde_json::from_str::<Config>(&refused).is_err());
}

#[test]
fn the_plan_is_valid_and_ends_a_segment_after_each_router() {
    let model = model(DType::F32);
    let plan = plan(&model, StepShape::Decode { sequences: 1 });
    plan.validate().unwrap();
    let boundaries = Model::boundaries(&plan);
    assert_eq!(boundaries.len(), 2);
    for b in boundaries {
        assert_matches!(plan.stages()[b.stage - 1].block, Block::Router { .. });
    }
    // Shared experts run beside the routed ones, and are added after them.
    let adds = plan.stages().iter().filter(|s| s.block == Block::Add);
    for add in adds {
        let routed = plan.producer(add.inputs[0]).unwrap();
        assert_matches!(plan.stages()[routed].block, Block::Moe { .. });
    }
}

#[test]
fn a_prompt_matches_decoding_it_token_by_token() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    for t in [DType::F32, DType::BF16] {
        let model = model(t);
        exact(&model);
        let mut whole = sequence(&model);
        let shape = StepShape::Prefill { tokens: 9 };
        let (prompt, _) = step(&model, shape, &TOKENS, &mut [&mut whole], &[9], &[9]).unwrap();
        let mut pieces = sequence(&model);
        assert_eq!(prompt, decode(&model, &mut pieces, &TOKENS), "{t:?}");
        assert_eq!((whole.position(), pieces.position()), (9, 9));
        // Both continue the same way.
        assert_eq!(
            decode(&model, &mut whole, &[7, 8]),
            decode(&model, &mut pieces, &[7, 8])
        );
    }
}

/// Layers all of whose experts are loaded go on without the host, with the same bytes, for prompts and decoded tokens. Others stop.
#[test]
fn layers_whose_experts_stay_go_on() {
    type Finding = Glm5<Backend, Preset<Dense>, Resident<Backend>, Lists<Backend, Routed>>;
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let backend = Backend::new();
    let run = |model: &Finding, shape, sequence: &mut Seq, tokens: &[u32]| {
        let queue = backend.new_queue().unwrap();
        let plan = Finding::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
        let mut values = Bindings::new(&plan);
        let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let input = Bound::Buffer(Buffer::from_bytes(bytes));
        values.bind(plan.inputs()[0], input).unwrap();
        let mut step = Step::new(&queue);
        step.stage(sequence, tokens.len()).unwrap();
        let (cuts, lands) = model.cuts(&plan);
        let mut landed = lands.iter();
        let lowerer = (Arch(model),);
        step.encode_segmented(
            &queue,
            &plan,
            &lowerer,
            &mut values,
            &[&*sequence],
            &cuts,
            |done, values| model.land(done, landed.next().unwrap(), values),
        )
        .unwrap();
        let running = step.submit(&queue).unwrap();
        running.finish(&mut [sequence], &[tokens.len()]).unwrap();
        let logits = plan.stages().last().unwrap().outputs[0];
        let layers: Vec<_> = lands.iter().map(|land| land.layer).collect();
        (layers, values.buffer(logits).unwrap().to_bytes())
    };
    for t in [DType::F32, DType::BF16] {
        let slow = model(t);
        // All experts; all of the first layer's; and one of those is missing.
        for (first, second, stops) in [(5, 5, &[][..]), (5, 4, &[2]), (4, 5, &[1]), (4, 4, &[1, 2])]
        {
            let config = config(t);
            let catalog = catalog_of(&config);
            let reader = SourceReader::new(Arc::clone(&catalog), Weights::new());
            let keys = [(1, first), (2, second)].into_iter();
            let keys =
                keys.flat_map(|(layer, n)| (0..n).map(move |expert| ExpertKey { layer, expert }));
            let store = Resident::load(&backend, &reader, keys).unwrap();
            let shared = Arc::new(backend);
            let coverage = Coverage::default();
            let fast: Finding = Glm5::load(
                shared,
                config,
                &Dense,
                &Weights::new(),
                catalog,
                store,
                &coverage,
            )
            .unwrap()
            .with_routed(Lists::new)
            .unwrap();
            exact(&fast);
            if !stops.is_empty() {
                let shape = StepShape::Decode { sequences: 1 };
                let plan =
                    Finding::plan(fast.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
                let layers: Vec<_> = fast.cuts(&plan).1.iter().map(|land| land.layer).collect();
                assert_eq!(layers, stops);
                continue;
            }
            let (mut a, mut b) = (Sequence::new(fast.state().unwrap()), sequence(&slow));
            let shape = StepShape::Prefill { tokens: 6 };
            let (landed, got) = run(&fast, shape, &mut a, &TOKENS[..6]);
            let (want, _) = step(&slow, shape, &TOKENS[..6], &mut [&mut b], &[6], &[6]).unwrap();
            assert_eq!((landed, got), (Vec::new(), want), "{t:?}");
            for token in &TOKENS[6..] {
                let shape = StepShape::Decode { sequences: 1 };
                let (_, got) = run(&fast, shape, &mut a, &[*token]);
                assert_eq!(got, decode(&slow, &mut b, &[*token]), "{t:?}");
            }
        }
    }
}

/// Each call's layer and experts.
type Told = Vec<(u16, Vec<u16>)>;

/// Means to keep experts below a number, and notes what it's told.
struct Noting(u16, Arc<Mutex<Told>>);

impl Keep for Noting {
    fn used(&mut self, layer: u16, ids: &[u16], _: Priority) -> bool {
        self.1.lock().unwrap().push((layer, ids.to_vec()));
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }

    fn stays(&self, key: ExpertKey) -> bool {
        key.expert < self.0
    }
}

/// Layers start early with the experts that are kept. Their answers, and what the store's rule is told, are the same for any of them, also
/// where a request needs the room of those that are kept.
#[test]
fn layers_that_start_early_give_the_same() {
    type Early = Glm5<
        Backend,
        Preset<Dense>,
        OnDemand<Backend, SourceReader<Routed, Weights>, Noting>,
        Kept<Backend, Routed>,
    >;
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let backend = Backend::new();
    for t in [DType::F32, DType::BF16] {
        let mut answers = Vec::new();
        for (below, slots) in [(0, 5), (1, 8), (3, 10), (5, 10), (5, 12), (5, 5)] {
            let config = config(t);
            let catalog = catalog_of(&config);
            let reader = SourceReader::new(Arc::clone(&catalog), Weights::new());
            let told = Arc::default();
            let rule = Noting(below, Arc::clone(&told));
            let shared = Arc::new(backend);
            let store = OnDemand::with_rule(Arc::clone(&shared), slots, reader, rule).unwrap();
            let coverage = Coverage::default();
            let weights = Weights::new();
            let model = Glm5::load(shared, config, &Dense, &weights, catalog, store, &coverage);
            let model: Early = model.unwrap().with_routed(Kept::new).unwrap();
            exact(&model);
            let queue = backend.new_queue().unwrap();
            let mut sequence = Sequence::new(model.state().unwrap());
            let (mut logits, mut started) = (Vec::new(), 0);
            for tokens in [&TOKENS[..3], &TOKENS[3..4], &TOKENS[4..5], &TOKENS[5..]] {
                let shape = match tokens.len() {
                    1 => StepShape::Decode { sequences: 1 },
                    tokens => StepShape::Prefill { tokens },
                };
                let plan = Early::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
                let mut values = Bindings::new(&plan);
                let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                let input = Bound::Buffer(Buffer::from_bytes(bytes));
                values.bind(plan.inputs()[0], input).unwrap();
                let mut step = Step::new(&queue);
                step.stage(&mut sequence, tokens.len()).unwrap();
                let (cuts, lands) = model.cuts(&plan);
                assert_eq!(lands.len(), 2);
                let mut landed = lands.iter();
                step.encode_segmented(
                    &queue,
                    &plan,
                    &(Arch(&model),),
                    &mut values,
                    &[&sequence],
                    &cuts,
                    |at, values| model.land(at, landed.next().unwrap(), values),
                )
                .unwrap();
                let running = step.submit(&queue).unwrap();
                started += running.completions().count() - 3;
                running
                    .finish(&mut [&mut sequence], &[tokens.len()])
                    .unwrap();
                let last = plan.stages().last().unwrap().outputs[0];
                logits.extend(values.buffer(last).unwrap().to_bytes());
            }
            assert_eq!(started == 0, below == 0, "{below} {slots}");
            let told: Vec<_> = told.lock().unwrap().clone();
            answers.push((logits, told));
        }
        for answer in &answers[1..] {
            assert!(*answer == answers[0], "{t:?}");
        }
    }
}

/// Only the block's own layer and activations count, not the router's.
#[test]
fn a_block_starts_early_with_its_own_experts_once_its_rows_are_there() {
    let model = model(DType::F32);
    let mut plan = plan(&model, StepShape::Decode { sequences: 1 });
    let blocks = |plan: &StepPlan<Backend>| -> Vec<_> {
        let boundaries = Model::boundaries(plan).into_iter();
        boundaries
            .map(|b| b.block.map(|block| (block.layer, block.is_next)))
            .collect()
    };
    assert_eq!(blocks(&plan), [Some((1, true)), Some((2, true))]);
    let at = |plan: &StepPlan<Backend>, wanted: u16| {
        let mut stages = plan.stages().iter();
        stages.position(|s| matches!(s.block, Block::Moe { layer, .. } if layer == wanted))
    };
    let (first, second) = (at(&plan, 1).unwrap(), at(&plan, 2).unwrap());
    // The first router's picks, of the second layer's experts.
    if let Block::Moe { layer, .. } = &mut plan.stages_mut()[first].block {
        *layer = 2;
    }
    assert_eq!(blocks(&plan), [Some((2, true)), Some((2, true))]);
    // Rows that the route's readers make, after the route.
    let later = plan.stages()[second].inputs[0];
    plan.stages_mut()[first].inputs[0] = later;
    assert_eq!(blocks(&plan)[0], Some((2, false)));
    // Two readers.
    let route = plan.stages()[first].inputs[1];
    plan.stages_mut()[second].inputs[1] = route;
    assert_eq!(blocks(&plan), [None, None]);
}

/// Past the rows that a memory has room for at first: decoding, a fork, and going back give the same as a prompt. A step that keeps nothing
/// may be one that would have moved.
#[test]
fn a_conversation_that_outgrows_its_memory_goes_on_the_same() {
    let model = model(DType::F32);
    let tokens: Vec<u32> = (0..530).map(|i| (i * 7 + i / 5) % 11).collect();
    let shape = |tokens| StepShape::Prefill { tokens };
    let mut whole = sequence(&model);
    let (all, _) = step(
        &model,
        shape(530),
        &tokens,
        &mut [&mut whole],
        &[530],
        &[530],
    )
    .unwrap();
    let logits = |from: usize, to: usize| &all[from * VOCAB * 4..to * VOCAB * 4];
    let mut pieces = sequence(&model);
    let (got, _) = step(
        &model,
        shape(200),
        &tokens[..200],
        &mut [&mut pieces],
        &[200],
        &[200],
    )
    .unwrap();
    assert!(got == logits(0, 200));
    assert!(decode(&model, &mut pieces, &tokens[200..256]) == *logits(200, 256));
    let checkpoint = pieces.checkpoint();
    // A step that writes nothing, where one that did would move. Then one that moves, and isn't kept, and one that is.
    let queue = Backend::new().new_queue().unwrap();
    let mut nothing = Step::new(&queue);
    nothing.stage(&mut pieces, 1).unwrap();
    let running = nothing.submit(&queue).unwrap();
    running.finish(&mut [&mut pieces], &[0]).unwrap();
    let (_, commits) = step(&model, shape(1), &[3], &mut [&mut pieces], &[1], &[0]).unwrap();
    assert_eq!((commits, pieces.position()), (vec![Commit::Truncated], 256));
    assert!(decode(&model, &mut pieces, &tokens[256..262]) == *logits(256, 262));
    let mut fork = sequence(&model);
    fork.restore(checkpoint).unwrap();
    assert!(decode(&model, &mut fork, &tokens[256..259]) == *logits(256, 259));
    let (got, _) = step(
        &model,
        shape(268),
        &tokens[262..],
        &mut [&mut pieces],
        &[268],
        &[268],
    )
    .unwrap();
    assert!(got == *logits(262, 530));
    assert!(decode(&model, &mut fork, &tokens[259..262]) == *logits(259, 262));
}

/// Some layers go on and others stop, in one step.
#[test]
fn layers_that_stop_and_those_that_go_on_mix() {
    type Finding = Glm5<Backend, Preset<Dense>, First, Lists<Backend, Routed>>;

    /// The first layer's experts stay; the others' come by request.
    struct First(Store, Resident<Backend>);

    impl rheon_core::ExpertStore<Backend> for First {
        fn request(
            &self,
            layer: u16,
            ids: &[u16],
            prio: rheon_core::Priority,
        ) -> Result<Vec<rheon_core::Lease<Backend>>> {
            assert_eq!(layer, 2, "the first layer's are never asked for");
            self.0.request(layer, ids, prio)
        }

        fn stay(&self, layer: u16) -> Result<Vec<rheon_core::Lease<Backend>>> {
            self.1.stay(layer)
        }
    }

    let backend = Backend::new();
    let config = config(DType::BF16);
    let catalog = catalog_of(&config);
    let reader = SourceReader::new(Arc::clone(&catalog), Weights::new());
    let keys = (0..EXPERTS).map(|expert| ExpertKey { layer: 1, expert });
    let store = First(experts(), Resident::load(&backend, &reader, keys).unwrap());
    let shared = Arc::new(backend);
    let coverage = Coverage::default();
    let model: Finding = Glm5::load(
        shared,
        config,
        &Dense,
        &Weights::new(),
        catalog,
        store,
        &coverage,
    )
    .unwrap()
    .with_routed(Lists::new)
    .unwrap();
    let queue = backend.new_queue().unwrap();
    let shape = StepShape::Prefill { tokens: 9 };
    let plan = Finding::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    let mut values = Bindings::new(&plan);
    let bytes = TOKENS.iter().flat_map(|t| t.to_le_bytes()).collect();
    let input = Bound::Buffer(Buffer::from_bytes(bytes));
    values.bind(plan.inputs()[0], input).unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut pass = Step::new(&queue);
    pass.stage(&mut sequence, 9).unwrap();
    let (cuts, lands) = model.cuts(&plan);
    assert_matches!(cuts[..], [Cut::Submit(_), Cut::Land(_)]);
    let mut landed = lands.iter();
    pass.encode_segmented(
        &queue,
        &plan,
        &(Arch(&model),),
        &mut values,
        &[&sequence],
        &cuts,
        |done, values| model.land(done, landed.next().unwrap(), values),
    )
    .unwrap();
    let running = pass.submit(&queue).unwrap();
    running.finish(&mut [&mut sequence], &[9]).unwrap();
    let logits = plan.stages().last().unwrap().outputs[0];
    let slow = self::model(DType::BF16);
    let mut other = self::sequence(&slow);
    let (want, _) = step(&slow, shape, &TOKENS, &mut [&mut other], &[9], &[9]).unwrap();
    assert_eq!(values.buffer(logits).unwrap().to_bytes(), want);
}

/// The model's own parts, but experts and routing step by step.
struct Stepwise;

impl Parts for Stepwise {
    type Experts = Set<Swiglu, Dense, ByParts>;
    type Route = Parted<Sigmoid, Best, OfScores>;
}

/// The same bytes as the kernels, in both profiles, for prompts and decoded tokens.
#[test]
fn parts_give_what_the_kernels_give() {
    type Mine = <Stepwise as Parts>::Experts;
    type Slow = Glm5<Backend, Stepwise, OnDemand<Backend, SourceReader<Mine, Weights>>>;
    for (t, profile) in [
        (DType::F32, Profile::Native),
        (DType::BF16, Profile::Native),
        (DType::BF16, Profile::Replay),
    ] {
        let config = config(t).with_profile(profile);
        let catalog: Arc<ExpertCatalog<Mine>> =
            Arc::new(rheon_arch_glm5::catalog(&config, &Dense, &Weights::new()).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Weights::new());
        let store = OnDemand::new(Arc::new(Backend::new()), 7, reader).unwrap();
        let slow: Slow = Glm5::load(
            Arc::new(Backend::new()),
            config.clone(),
            &Dense,
            &Weights::new(),
            catalog,
            store,
            &Coverage::default(),
        )
        .unwrap();
        let fast = model_of(config);
        let shape = StepShape::Prefill { tokens: 9 };
        let tokens = TOKENS
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>();
        let queue = Backend::new().new_queue().unwrap();
        let backend = Backend::new();
        let plan = Slow::plan(slow.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
        let mut values = Bindings::new(&plan);
        let input = Bound::Buffer(Buffer::from_bytes(tokens));
        values.bind(plan.inputs()[0], input).unwrap();
        let mut sequence = Sequence::new(slow.state().unwrap());
        let mut pass = Step::new(&queue);
        pass.stage(&mut sequence, 9).unwrap();
        let boundaries = Slow::boundaries(&plan);
        let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
        let mut routes = boundaries.iter();
        pass.encode_segmented(
            &queue,
            &plan,
            &(Arch(&slow),),
            &mut values,
            &[&sequence],
            &stages,
            |done, values| slow.land(done, routes.next().unwrap(), values),
        )
        .unwrap();
        pass.submit(&queue)
            .unwrap()
            .finish(&mut [&mut sequence], &[9])
            .unwrap();
        let logits = plan.stages().last().unwrap().outputs[0];
        let got = values.buffer(logits).unwrap().to_bytes();
        let mut one = self::sequence(&fast);
        let (want, _) = step(&fast, shape, &TOKENS, &mut [&mut one], &[9], &[9]).unwrap();
        assert!(got == want, "{t:?} {profile:?}");
    }
}

#[test]
fn logits_depend_on_earlier_tokens() {
    let model = model(DType::F32);
    let last =
        |tokens: &[u32]| decode(&model, &mut sequence(&model), tokens).split_off(8 * VOCAB * 4);
    let mut other = TOKENS;
    other[0] = 0;
    assert_ne!(last(&TOKENS), last(&other));
}

#[test]
fn sequences_in_one_step_equal_their_solo_runs() {
    let model = model(DType::BF16);
    let (mut a, mut b) = (sequence(&model), sequence(&model));
    decode(&model, &mut a, &TOKENS[..6]);
    decode(&model, &mut b, &TOKENS[6..8]);
    let shape = StepShape::Decode { sequences: 2 };
    let (together, _) = step(
        &model,
        shape,
        &[7, 2],
        &mut [&mut a, &mut b],
        &[1, 1],
        &[1, 1],
    )
    .unwrap();

    let (mut c, mut d) = (sequence(&model), sequence(&model));
    decode(&model, &mut c, &TOKENS[..6]);
    decode(&model, &mut d, &TOKENS[6..8]);
    let alone = [decode(&model, &mut c, &[7]), decode(&model, &mut d, &[2])].concat();
    assert_eq!(together, alone);
    assert_eq!(decode(&model, &mut a, &[3]), decode(&model, &mut c, &[3]));
}

/// Any first part of a check's rows is kept as if those rows had been decoded alone, also its recurrent states. Then a checkpoint and a
/// fork from it go on the same way.
#[test]
fn checked_rows_are_kept_in_part() {
    let model = model(DType::BF16);
    for kept in 1..=3 {
        let mut checked = sequence(&model);
        decode(&model, &mut checked, &TOKENS[..5]);
        let shape = StepShape::Verify { draft: 2 };
        let rows = [9, 2, 0];
        let (logits, commits) =
            step(&model, shape, &rows, &mut [&mut checked], &[3], &[kept]).unwrap();
        assert_eq!(
            (commits, checked.position()),
            (vec![Commit::Truncated], 5 + kept)
        );

        let mut plain = sequence(&model);
        decode(&model, &mut plain, &TOKENS[..5]);
        assert_eq!(logits, decode(&model, &mut plain, &rows));
        let mut plain = sequence(&model);
        decode(&model, &mut plain, &[&TOKENS[..5], &rows[..kept]].concat());
        let mut fork = sequence(&model);
        fork.restore(checked.checkpoint()).unwrap();
        let next = decode(&model, &mut plain, &[4, 6]);
        assert_eq!(decode(&model, &mut checked, &[4, 6]), next, "{kept}");
        assert_eq!(decode(&model, &mut fork, &[4, 6]), next, "{kept}");
    }
}

/// A step that wasn't staged as a check keeps nothing of fewer rows: they are asked for again.
#[test]
fn a_step_that_is_not_a_check_replays_when_cut_short() {
    let model = model(DType::BF16);
    let mut draft = sequence(&model);
    decode(&model, &mut draft, &TOKENS[..5]);
    let checkpoint = draft.checkpoint();
    let shape = StepShape::Prefill { tokens: 3 };
    let (_, commits) = step(&model, shape, &[9, 2, 0], &mut [&mut draft], &[3], &[2]).unwrap();
    assert_eq!((commits, draft.position()), (vec![Commit::Replay], 5));
    draft.restore(checkpoint).unwrap();
    decode(&model, &mut draft, &[9, 2]);

    let mut plain = sequence(&model);
    decode(&model, &mut plain, &[&TOKENS[..5], &[9, 2]].concat());
    assert_eq!(
        decode(&model, &mut draft, &[4, 6]),
        decode(&model, &mut plain, &[4, 6])
    );
}

/// Nothing is computed, so nothing is kept.
#[test]
fn a_step_without_tokens_changes_nothing() {
    let model = model(DType::BF16);
    let (mut empty, mut plain) = (sequence(&model), sequence(&model));
    for sequence in [&mut empty, &mut plain] {
        decode(&model, sequence, &TOKENS[..5]);
    }
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    step.stage(&mut empty, 0).unwrap();
    let running = step.submit(&queue).unwrap();
    let commits = running.finish(&mut [&mut empty], &[0]).unwrap();
    assert_eq!((commits, empty.position()), (vec![Commit::Truncated], 5));
    assert_eq!(
        decode(&model, &mut empty, &TOKENS[5..]),
        decode(&model, &mut plain, &TOKENS[5..])
    );
}

#[test]
fn a_fork_does_not_change_the_sequence_it_came_from() {
    let model = model(DType::BF16);
    let mut parent = sequence(&model);
    decode(&model, &mut parent, &TOKENS[..5]);
    let mut child = sequence(&model);
    child.restore(parent.checkpoint()).unwrap();
    // The child completes a block that the parent began, with other tokens.
    decode(&model, &mut child, &[8, 8, 8]);
    let mut plain = sequence(&model);
    decode(&model, &mut plain, &TOKENS[..5]);
    assert_eq!(
        decode(&model, &mut parent, &TOKENS[5..]),
        decode(&model, &mut plain, &TOKENS[5..])
    );
}

#[test]
fn a_missing_weight_is_named() {
    let mut weights = Weights::new();
    weights
        .0
        .remove("model.language_model.layers.1.self_attn.q_a_proj.weight");
    let backend = Arc::new(Backend::new());
    let loaded = Model::load(
        backend,
        config(DType::F32),
        &Dense,
        &weights,
        catalog(),
        experts(),
        &Coverage::default(),
    );
    assert_matches!(loaded.err(), Some(Error::InvalidConfig(e)) if e.contains("layers.1.self_attn.q_a_proj"));
}

#[test]
fn a_sequence_does_not_depend_on_how_many_share_its_step() {
    let model = model(DType::BF16);
    // Past `topk`, where the index chooses keys.
    let start = |seed: u32| {
        let mut s = sequence(&model);
        let tokens: Vec<u32> = (0..7).map(|i| (seed * 3 + i * 5) % 11).collect();
        decode(&model, &mut s, &tokens);
        s
    };
    let mut solo = start(0);
    let alone = decode(&model, &mut solo, &[4]);
    let next = decode(&model, &mut solo, &[6]);
    for width in [2, 16, 17] {
        let mut all: Vec<Seq> = (0..width).map(start).collect();
        let mut members: Vec<&mut Seq> = all.iter_mut().collect();
        let n = members.len();
        let (shape, tokens) = (StepShape::Decode { sequences: n }, vec![4; n]);
        let (logits, _) = step(
            &model,
            shape,
            &tokens,
            &mut members,
            &vec![1; n],
            &vec![1; n],
        )
        .unwrap();
        assert_eq!(logits[..alone.len()], alone, "{width}");
        assert_eq!(decode(&model, &mut all[0], &[6]), next, "{width}");
    }
}

#[test]
fn a_long_prompt_chunk_rounds_in_stages() {
    // Longer than the rows that keep decode's arithmetic, so it differs from decoding in bf16 only.
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 2) % 11).collect();
    for (t, same) in [(DType::F32, true), (DType::BF16, false)] {
        let model = model(t);
        let shape = StepShape::Prefill { tokens: 20 };
        let mut whole = sequence(&model);
        let (prompt, _) = step(&model, shape, &tokens, &mut [&mut whole], &[20], &[20]).unwrap();
        assert_eq!(
            prompt == decode(&model, &mut sequence(&model), &tokens),
            same,
            "{t:?}"
        );
    }
}

/// Lowers as the model does, and copies what each layer of the sequence holds before the step.
struct Copying<'a>(&'a Model, RefCell<Vec<Vec<u8>>>);

impl Lower<Backend, State<Backend>> for Copying<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, State<Backend>>) -> Result<()> {
        if let Block::Attention { sublayer, .. } = stage.block {
            let size = self.0.config().dtype.size_bytes();
            let rows = |segments: &[CacheRows<'_, Backend>], width: usize| -> Vec<u8> {
                let row = width * size;
                let held = |s: &CacheRows<'_, Backend>| {
                    s.buffer.to_bytes()[s.start * row..(s.start + s.rows) * row].to_vec()
                };
                segments.iter().flat_map(held).collect()
            };
            let mut held = self.1.borrow_mut();
            match cx.sequences.held(sublayer / 2)?.remove(0) {
                LayerView::Delta(own) => {
                    held.extend([own.window.to_bytes(), own.state.to_bytes()]);
                }
                LayerView::Latent(view) => {
                    let cache = view.record(&Backend::new(), cx.batch)?;
                    let index = cache.index.unwrap();
                    held.push(rows(&cache.latents, 5));
                    held.extend([&index.keys, &index.gates, &index.pooled].map(|s| rows(s, 3)));
                }
                _ => unreachable!("only attention is held here"),
            }
        }
        self.0.lower(stage, cx)
    }
}

/// Counts the index rows that the model is given of the layer that has an index, and the buffers that they're in.
struct IndexRows<'a>(&'a Model, &'a RefCell<Vec<[usize; 2]>>);

impl Lower<Backend, State<Backend>> for IndexRows<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, State<Backend>>) -> Result<()> {
        if let Block::Attention { sublayer, .. } = stage.block
            && let LayerView::Latent(view) = cx.sequences.held(sublayer / 2)?.remove(0)
        {
            let cache = view.record(&Backend::new(), cx.batch)?;
            let index = cache.index.unwrap();
            for rows in [&index.keys, &index.gates] {
                let held = rows.iter().map(|r| r.rows).sum();
                self.1.borrow_mut().push([held, rows.len()]);
            }
        }
        self.0.lower(stage, cx)
    }
}

/// Only the rows of the unfinished block, of two, are kept for the index, whether they came one by one or in a prompt.
#[test]
fn index_rows_of_finished_blocks_are_dropped() {
    let model = model(DType::F32);
    for (prompt, begun) in [(1, 1), (4, 0), (7, 1), (0, 1), (0, 0)] {
        let mut sequence = sequence(&model);
        if prompt > 0 {
            let shape = StepShape::Prefill { tokens: prompt };
            let tokens = &TOKENS[..prompt];
            step(
                &model,
                shape,
                tokens,
                &mut [&mut sequence],
                &[prompt],
                &[prompt],
            )
            .unwrap();
        } else {
            decode(&model, &mut sequence, &TOKENS[..8 + begun]);
        }
        let queue = Backend::new().new_queue().unwrap();
        let plan = plan(&model, StepShape::Decode { sequences: 1 });
        let mut values = Bindings::new(&plan);
        let token = Buffer::from_bytes(1_u32.to_le_bytes().to_vec());
        values.bind(plan.inputs()[0], Bound::Buffer(token)).unwrap();
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, 1).unwrap();
        let counts = RefCell::default();
        let counting = IndexRows(&model, &counts);
        let boundaries = Model::boundaries(&plan);
        let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
        let mut routes = boundaries.iter();
        step.encode_segmented(
            &queue,
            &plan,
            &(counting,),
            &mut values,
            &[&sequence],
            &stages,
            |at, values| model.land(at, routes.next().unwrap(), values),
        )
        .unwrap();
        assert_eq!(*counts.borrow(), [[begun, begun]; 2], "{prompt} {begun}");
    }
}

/// What `sequence` holds, layer by layer, seen by a step that is then dropped.
fn held(model: &Model, sequence: &mut Seq) -> Vec<Vec<u8>> {
    let queue = Backend::new().new_queue().unwrap();
    let plan = plan(model, StepShape::Decode { sequences: 1 });
    let mut values = Bindings::new(&plan);
    let token = Buffer::from_bytes(1_u32.to_le_bytes().to_vec());
    values.bind(plan.inputs()[0], Bound::Buffer(token)).unwrap();
    let mut step = Step::new(&queue);
    step.stage(sequence, 1).unwrap();
    let boundaries = Model::boundaries(&plan);
    let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    let mut routes = boundaries.iter();
    let copying = Copying(model, RefCell::default());
    step.encode_segmented(
        &queue,
        &plan,
        &(&copying,),
        &mut values,
        &[&*sequence],
        &stages,
        |done, values| model.land(done, routes.next().unwrap(), values),
    )
    .unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [sequence], &[0])
        .unwrap();
    copying.1.into_inner()
}

/// Below and above `topk`, and the 16 rows that replays tell apart.
#[test]
fn how_a_prompt_is_cut_changes_nothing_in_the_native_profile() {
    let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + i * i) % 11).collect();
    for t in [DType::F32, DType::BF16] {
        let model = model_of(config(t).with_profile(Profile::Native));
        // The logits of every row, and what the sequence holds afterwards.
        let read = |cuts: &[usize]| {
            let mut sequence = sequence(&model);
            let mut logits = Vec::new();
            let mut rest = &tokens[..];
            for &rows in cuts {
                let (piece, after) = rest.split_at(rows);
                let shape = StepShape::Prefill { tokens: rows };
                let one = &mut [&mut sequence];
                logits.extend(step(&model, shape, piece, one, &[rows], &[rows]).unwrap().0);
                rest = after;
            }
            logits.extend(decode(&model, &mut sequence, rest));
            let held = held(&model, &mut sequence);
            logits.extend(decode(&model, &mut sequence, &[8, 2, 5]));
            (logits, held)
        };
        let decoded = read(&[]);
        for cuts in [
            &[40][..],
            &[16, 24],
            &[17, 23],
            &[1, 39],
            &[3, 1, 17, 16],
            &[5; 8],
            &[33],
        ] {
            assert!(read(cuts) == decoded, "{t:?} {cuts:?}");
        }
    }
}

#[test]
fn verified_rows_equal_decoded_ones_in_the_native_profile() {
    let model = model_of(config(DType::BF16).with_profile(Profile::Native));
    let (mut verified, mut decoded) = (sequence(&model), sequence(&model));
    decode(&model, &mut verified, &TOKENS[..5]);
    decode(&model, &mut decoded, &TOKENS[..5]);
    let shape = StepShape::Verify { draft: 3 };
    let rows = &TOKENS[5..];
    let (logits, _) = step(&model, shape, rows, &mut [&mut verified], &[4], &[4]).unwrap();
    assert_eq!(logits, decode(&model, &mut decoded, rows));
    assert_eq!(
        decode(&model, &mut verified, &[7]),
        decode(&model, &mut decoded, &[7])
    );
}

/// The document with `setting` added.
fn with(setting: &str) -> serde_json::Result<Config> {
    serde_json::from_str(
        &document().replace("\"hidden_size\"", &format!("{setting}, \"hidden_size\"")),
    )
}

#[test]
fn settings_that_are_not_built_are_refused() {
    for setting in [
        r#""attention_bias": true"#,
        r#""hidden_act": "gelu""#,
        r#""num_key_value_heads": 1"#,
        r#""index_kpool_always_select_tail": false"#,
        // Layer 1 has latent attention.
        r#""indexer_types": ["full", "shared", "full"]"#,
        r#""indexer_types": ["full"]"#,
        r#""index_topk_pattern": "FSF""#,
        r#""index_topk_pattern": ["full", "shared", "full"]"#,
        r#""index_topk_freq": 2, "index_skip_topk_offset": 1"#,
        r#""swiglu_limit": null"#,
    ] {
        assert!(with(setting).is_err(), "{setting}");
    }
    for setting in [
        r#""attention_bias": false, "hidden_act": "silu", "tie_word_embeddings": false"#,
        r#""num_key_value_heads": 2"#,
        // Only layer 1 has to choose, and the list goes before the rest.
        r#""indexer_types": ["shared", "full", "shared"], "index_topk_pattern": "SSS""#,
        r#""index_topk_pattern": "SFS", "index_topk_freq": 9"#,
        r#""index_topk_freq": 2"#,
    ] {
        assert!(with(setting).is_ok(), "{setting}");
    }
    let unknown = document().replace("indexed_attention", "window_attention");
    assert!(serde_json::from_str::<Config>(&unknown).is_err());
}

#[test]
fn a_catalog_made_for_other_settings_is_refused() {
    let load = |config: Config| {
        Model::load(
            Arc::new(Backend::new()),
            config,
            &Dense,
            &Weights::new(),
            catalog_of(&self::config(DType::F32)),
            experts(),
            &Coverage::default(),
        )
        .map(|_| ())
    };
    load(config(DType::F32)).unwrap();
    assert_matches!(load(config(DType::BF16)), Err(Error::InvalidConfig(_)));
    let mut other = config(DType::F32);
    other.clamp = Some(1.0);
    assert_matches!(load(other), Err(Error::InvalidConfig(_)));
    // A setting that isn't a number is still the same setting.
    let mut strange = config(DType::F32);
    strange.clamp = Some(f32::NAN);
    model_of(strange);
}

/// The model's experts, whose record has a vector between its matrices.
struct Longer;

impl Experts for Longer {
    type Kind = Swiglu;
    type Quant = Dense;
    type By = Own;
}

impl GlmExperts for Longer {
    fn params(config: &Config, layer: usize) -> Result<SwigluParams> {
        Routed::params(config, layer)
    }

    fn names(name: &str) -> Vec<String> {
        Routed::names(name)
    }

    fn arithmetic(choices: SwigluWeights<WeightArithmetic>) -> RecordArithmetic {
        let stored = WeightArithmetic::Stored;
        [choices.gate, stored, choices.up, stored, choices.down].into()
    }
}

/// A config states, for experts whose records hold fixed stored vectors between their matrices, each step's choice where it goes.
#[test]
fn experts_arithmetic_follows_their_records() {
    let [fused, rounded, stored] = [
        WeightArithmetic::Fused,
        WeightArithmetic::Rounded,
        WeightArithmetic::Stored,
    ];
    let native = config(DType::BF16).with_profile(Profile::Native);
    let longer = ExpertArithmetic::<Longer>::expert_arithmetic(&native, 1);
    let as_it_runs = RecordArithmetic::from([fused, stored, fused, stored, fused]);
    assert_eq!(longer, [as_it_runs]);
    let own = ExpertArithmetic::<Routed>::expert_arithmetic(&native, 1);
    assert_eq!(own, [RecordArithmetic::from([fused; 3])]);
    let mut replay = config(DType::BF16).with_profile(Profile::Replay);
    replay.limits = Some(ProductLimits {
        forward: Vec::new(),
        wide: 13,
        transposed: 4,
        experts: ExpertLimits {
            sorted: 64,
            picks: 16,
            per_expert: 1,
        },
    });
    let longer = ExpertArithmetic::<Longer>::expert_arithmetic(&replay, 1);
    let all_rounded = RecordArithmetic::from([rounded, stored, rounded, stored, rounded]);
    assert_eq!(longer, [RecordArithmetic::default(), all_rounded]);
}

struct LongerParts;

impl Parts for LongerParts {
    type Experts = Longer;
    type Route = Fused;
}

/// A replaced expert says which of its matrices the model's choices are for, in the plan and where a plan is checked.
#[test]
fn choices_reach_the_matrices_that_the_expert_names() {
    type Mine = Glm5<Backend, LongerParts, OnDemand<Backend, SourceReader<Longer, Weights>>>;
    let mut config = config(DType::BF16);
    config.limits = Some(ProductLimits {
        forward: Vec::new(),
        wide: 13,
        transposed: 4,
        experts: ExpertLimits {
            sorted: 2,
            picks: 2,
            per_expert: 1,
        },
    });
    let catalog: Arc<ExpertCatalog<Longer>> =
        Arc::new(rheon_arch_glm5::catalog(&config, &Dense, &Weights::new()).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Weights::new());
    let model = Mine::load(
        Arc::new(Backend::new()),
        config.clone(),
        &Dense,
        &Weights::new(),
        catalog,
        OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap(),
        &Coverage::default(),
    )
    .unwrap();
    let backend = Backend::new();
    let shape = StepShape::Prefill { tokens: 40 };
    let mut plan = Mine::plan(&config, shape, &mut PlanCtx::new(&backend)).unwrap();
    let (rounded, stored) = (WeightArithmetic::Rounded, WeightArithmetic::Stored);
    let mut found = 0;
    for stage in plan.stages() {
        if let Block::Moe { arithmetic, .. } = &stage.block {
            let choices = [0, 1, 2, 3, 4].map(|matrix| arithmetic.at(matrix));
            assert_eq!(choices, [rounded, stored, rounded, stored, rounded]);
            found += 1;
        }
    }
    assert!(found > 0);
    model.accepts(&plan).unwrap();
    // The model's own experts' choices are for others.
    for stage in plan.stages_mut() {
        if let Block::Moe { arithmetic, .. } = &mut stage.block {
            *arithmetic = [rounded; 3].into();
        }
    }
    assert_matches!(model.accepts(&plan), Err(Error::InvalidConfig(_)));
}

#[test]
fn the_rank_of_the_query_is_checked_if_it_is_given() {
    let load = |replacement: &str| {
        let document = document();
        assert!(document.contains(r#""q_lora_rank": 3, "#));
        let document = document.replace(r#""q_lora_rank": 3, "#, replacement);
        let config = serde_json::from_str::<Config>(&document).ok()?;
        let loaded = Model::load(
            Arc::new(Backend::new()),
            config.with_dtype(DType::F32),
            &Dense,
            &Weights::new(),
            catalog(),
            experts(),
            &Coverage::default(),
        );
        Some(loaded.map(|_| ()))
    };
    assert_matches!(load(r#""q_lora_rank": 3, "#), Some(Ok(())));
    assert_matches!(load(""), Some(Ok(())));
    assert_matches!(load(r#""q_lora_rank": 4, "#), Some(Err(Error::Shape(_))));
    assert!(load(r#""q_lora_rank": null, "#).is_none());
}

#[test]
fn the_whole_model_says_whether_the_head_is_tied() {
    let outer = |tied: bool| {
        let document = document();
        let nested = document.replacen('{', &format!(r#"{{ "tie_word_embeddings": {tied},"#), 1);
        let inner = format!(r#""tie_word_embeddings": {}, "hidden_size""#, !tied);
        serde_json::from_str::<Config>(&nested.replace(r#""hidden_size""#, &inner))
    };
    assert!(outer(true).is_err());
    assert!(outer(false).is_ok());
}

#[test]
fn missing_settings_are_those_of_the_public_code() {
    let without = |names: &[&str]| {
        let mut document = document();
        for name in names {
            let start = document.find(&format!("\"{name}\"")).unwrap();
            let rest = &document[start..];
            let nested = rest.find('{').filter(|&at| at < rest.find(',').unwrap());
            let end =
                nested.map_or_else(|| rest.find(',').unwrap(), |_| rest.find('}').unwrap() + 1);
            let comma = rest[end..].find(',').unwrap() + end + 1;
            document.replace_range(start..start + comma, "");
        }
        serde_json::from_str::<Config>(&document).unwrap()
    };
    let c = without(&["swiglu_limit", "n_shared_experts", "linear_attn_config"]);
    assert_eq!((c.clamp, c.shared_experts), (Some(10.0), 1));
    assert_eq!(
        (c.delta.heads, c.delta.dim, c.delta.taps, c.delta.bound),
        (64, 128, 4, -5.0)
    );
    let c = with(r#""swiglu_limit_unused": 0"#).unwrap();
    assert_eq!(c.profile, Profile::Replay);
    let kpool = document().replace(
        "\"index_topk\": 4, \"index_kpool\": 2",
        "\"index_topk\": 32",
    );
    let c = serde_json::from_str::<Config>(&kpool).unwrap();
    assert_eq!(c.latent.index.unwrap().block, 16);
    let zero = document().replace("\"swiglu_limit\": 2.0", "\"swiglu_limit\": 0.0");
    assert_eq!(
        serde_json::from_str::<Config>(&zero).unwrap().clamp,
        Some(0.0)
    );
}

#[test]
fn nested_glm_delta_attention_go_before_flat_ones() {
    let nested =
        r#""linear_attn_config": {"num_heads": 2, "head_dim": 3, "short_conv_kernel_size": 3}"#;
    let delta = |replacement: &str| {
        let document = document();
        assert!(document.contains(nested));
        serde_json::from_str::<Config>(&document.replace(nested, replacement)).map(|c| c.delta)
    };
    let flat = r#""linear_num_heads": 5, "linear_head_dim": 6, "linear_conv_kernel_dim": 7, "linear_lower_bound": -2.0"#;
    let d = delta(flat).unwrap();
    assert_eq!((d.heads, d.dim, d.taps, d.bound), (5, 6, 7, -2.0));
    let d = delta(&format!(
        r#"{flat}, "linear_attn_config": {{"head_dim": 9, "gate_lower_bound": -3.0}}"#
    ))
    .unwrap();
    assert_eq!((d.heads, d.dim, d.taps, d.bound), (5, 9, 7, -3.0));
    // Without a value, a safe gate has the usual bound, and another has none, which isn't built.
    let d = delta(&format!(
        r#"{flat}, "linear_attn_config": {{"gate_lower_bound": null}}"#
    ))
    .unwrap();
    assert_eq!(d.bound, -5.0);
    let unsafe_gate = r#""linear_attn_config": {"gate_lower_bound": null, "safe_gate": false}"#;
    assert!(delta(unsafe_gate).is_err());
    assert!(delta(r#""linear_lower_bound": null"#).is_err());
    assert_eq!(
        delta(r#""linear_lower_bound": null, "linear_attn_config": {}"#)
            .unwrap()
            .bound,
        -5.0
    );
}

#[test]
fn a_profile_decides_what_a_single_pick_weighs() {
    let parsed = |setting: &str| with(setting).unwrap();
    let one = parsed(r#""swiglu_limit_unused": 0"#);
    let native = one.clone().with_profile(Profile::Native);
    assert_eq!(native.router.normalize, Normalize::Always);
    assert_eq!(
        native.with_profile(Profile::Replay).router.normalize,
        Normalize::Several
    );
    let never = parsed(r#""norm_topk_prob": false"#).with_profile(Profile::Native);
    assert_eq!(never.router.normalize, Normalize::Never);
}

#[test]
fn a_checkpoint_of_another_model_is_refused() {
    let (one, other) = (model(DType::F32), model(DType::F32));
    let mut from = sequence(&one);
    decode(&one, &mut from, &TOKENS[..3]);
    let mut into = sequence(&other);
    let refused = into.restore(from.checkpoint()).unwrap_err();
    assert_eq!(into.position(), 0);
    // Nor does the state itself take it, so it can't be wrapped in a sequence of the other model.
    let refused = other.state().unwrap().restore(refused).unwrap_err();
    // The same model takes it.
    let mut fork = sequence(&one);
    fork.restore(refused).unwrap();
    assert_eq!(fork.position(), 3);
}

#[test]
fn a_sequence_of_another_model_is_refused() {
    let (one, other) = (model(DType::F32), model(DType::F32));
    let mut foreign = sequence(&other);
    let shape = StepShape::Decode { sequences: 1 };
    let got = step(&one, shape, &[1], &mut [&mut foreign], &[1], &[1]);
    assert_matches!(got, Err(Error::InvalidConfig(_)));
    assert_eq!(foreign.position(), 0);
}

#[test]
fn weights_with_swapped_axes_are_refused() {
    for (name, shape) in [
        ("mlp.gate.weight", [HIDDEN, usize::from(EXPERTS)]),
        ("self_attn.kv_b_proj.weight", [5, 14]),
        ("hc_attn_fn", [3 * HIDDEN, 15]),
        ("self_attn.indexer.index_kpool_compress_ape", [3, 2]),
        ("self_attn.indexer.index_kpool_compress_gate", [HIDDEN, 3]),
        ("mlp.shared_experts.gate_proj.weight", [3, 4]),
        ("mlp.shared_experts.down_proj.weight", [6, HIDDEN]),
    ] {
        let mut weights = Weights::new();
        let name = format!("model.language_model.layers.1.{name}");
        weights.add(&name, &shape);
        let backend = Arc::new(Backend::new());
        let loaded = Model::load(
            backend,
            config(DType::F32),
            &Dense,
            &weights,
            catalog(),
            experts(),
            &Coverage::default(),
        );
        assert_matches!(loaded.err(), Some(Error::Shape(e)) if e.contains(name.trim_end_matches(".weight")), "{name}");
    }
    let mut weights = Weights::new();
    let name = "model.language_model.layers.0.self_attn.q_conv1d.weight";
    weights.add(name, &[3, 1, 6]);
    let backend = Arc::new(Backend::new());
    let loaded = Model::load(
        backend,
        config(DType::F32),
        &Dense,
        &weights,
        catalog(),
        experts(),
        &Coverage::default(),
    );
    assert_matches!(loaded.err(), Some(Error::Shape(_)));
}

#[test]
fn a_decay_offset_may_be_flat_or_by_head() {
    let decoded = |shape: &[usize]| {
        let mut weights = Weights::new();
        for layer in [0, 2] {
            let name = format!("model.language_model.layers.{layer}.self_attn.dt_bias");
            let (_, bytes) = weights.0[&name].clone();
            weights
                .0
                .insert(name, (TensorDesc::new(DType::F32, shape), bytes));
        }
        let backend = Arc::new(Backend::new());
        let model = Model::load(
            backend,
            config(DType::F32),
            &Dense,
            &weights,
            catalog(),
            experts(),
            &Coverage::default(),
        )
        .unwrap();
        decode(&model, &mut sequence(&model), &TOKENS)
    };
    assert_eq!(decoded(&[6]), decoded(&[2, 3]));
    let mut weights = Weights::new();
    weights.add("model.language_model.layers.0.self_attn.dt_bias", &[3, 2]);
    let backend = Arc::new(Backend::new());
    let loaded = Model::load(
        backend,
        config(DType::F32),
        &Dense,
        &weights,
        catalog(),
        experts(),
        &Coverage::default(),
    );
    assert_matches!(loaded.err(), Some(Error::Shape(_)));
}

#[test]
fn settings_changed_after_parsing_are_checked_when_loading() {
    let load = |change: fn(&mut Config)| {
        let mut config = config(DType::F32);
        change(&mut config);
        Model::load(
            Arc::new(Backend::new()),
            config,
            &Dense,
            &Weights::new(),
            catalog(),
            experts(),
            &Coverage::default(),
        )
        .err()
    };
    for change in [
        (|c| c.latent.index.as_mut().unwrap().block = 0) as fn(&mut Config),
        |c| c.latent.index = None,
        |c| c.profile = Profile::Native,
        |c| c.router.normalize = Normalize::Always,
        |c| c.delta.hidden = 4,
        |c| c.router.dtype = DType::BF16,
        |c| c.router.top = 0,
    ] {
        assert_matches!(load(change), Some(Error::InvalidConfig(_)));
    }
}

#[test]
fn a_matrix_on_its_side_is_refused_even_with_one_row() {
    let narrow = || {
        let mut config = config(DType::F32);
        config.intermediate = 1;
        config
    };
    let load = |gate: [usize; 2]| {
        let mut weights = Weights::new();
        let mlp = "model.language_model.layers.0.mlp";
        weights.add(&format!("{mlp}.gate_proj.weight"), &gate);
        weights.add(&format!("{mlp}.up_proj.weight"), &[1, HIDDEN]);
        weights.add(&format!("{mlp}.down_proj.weight"), &[HIDDEN, 1]);
        Model::load(
            Arc::new(Backend::new()),
            narrow(),
            &Dense,
            &weights,
            catalog(),
            experts(),
            &Coverage::default(),
        )
        .err()
    };
    assert!(load([1, HIDDEN]).is_none());
    assert_matches!(load([HIDDEN, 1]), Some(Error::Shape(_)));
}

#[test]
fn states_and_plans_check_the_settings_they_are_given() {
    let mut no_block = config(DType::F32);
    no_block.latent.index.as_mut().unwrap().block = 0;
    let state = State::new(Arc::new(Backend::new()), Arc::new(no_block));
    assert_matches!(state.err(), Some(Error::InvalidConfig(_)));

    let mut deep = config(DType::F32);
    deep.layers = vec![deep.layers[0]; (1 << 15) + 1];
    let backend = Backend::new();
    let shape = StepShape::Decode { sequences: 1 };
    let plan = Model::plan(&deep, shape, &mut PlanCtx::new(&backend));
    assert_matches!(plan.err(), Some(Error::InvalidConfig(_)));
}

#[test]
fn sizes_that_make_no_sense_are_refused() {
    for (from, to) in [
        ("\"index_kpool\": 2", "\"index_kpool\": 0"),
        ("\"index_kpool\": 2", "\"index_kpool\": 3"),
        ("\"hidden_size\": 8", "\"hidden_size\": 0"),
        (
            "\"hidden_size\": 8",
            "\"hidden_size\": 18446744073709551615",
        ),
        ("\"num_experts_per_tok\": 2", "\"num_experts_per_tok\": 6"),
        ("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 9"),
        (
            "\"short_conv_kernel_size\": 3",
            "\"short_conv_kernel_size\": 0",
        ),
    ] {
        let document = document();
        assert!(document.contains(from), "{from}");
        let got = serde_json::from_str::<Config>(&document.replace(from, to));
        assert!(got.is_err(), "{to}");
    }
}

/// Lowers as the model does, but keeps a writer to the first layer's next state.
struct Keeping<'a>(&'a Model, RefCell<Option<Writer>>);

impl Lower<Backend, State<Backend>> for Keeping<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, State<Backend>>) -> Result<()> {
        if stage.block
            == (Block::Attention {
                sublayer: 0,
                passing: Passing::NONE,
            })
        {
            let LayerView::Delta(own) = cx.sequences.held(0)?.remove(0) else {
                unreachable!("layer 0 is recurrent");
            };
            *self.1.borrow_mut() = Some(own.next_state.writer());
        }
        self.0.lower(stage, cx)
    }
}

#[test]
fn a_step_with_a_writer_left_does_not_publish() {
    let model = model(DType::F32);
    let queue = Backend::new().new_queue().unwrap();
    let plan = plan(&model, StepShape::Decode { sequences: 1 });
    let run = |keep: bool| {
        let mut sequence = sequence(&model);
        let mut values = Bindings::new(&plan);
        let token = Buffer::from_bytes(1_u32.to_le_bytes().to_vec());
        values.bind(plan.inputs()[0], Bound::Buffer(token)).unwrap();
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, 1).unwrap();
        let boundaries = Model::boundaries(&plan);
        let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
        let mut routes = boundaries.iter();
        let keeping = Keeping(&model, RefCell::new(None));
        step.encode_segmented(
            &queue,
            &plan,
            &keeping,
            &mut values,
            &[&sequence],
            &stages,
            |done, values| model.land(done, routes.next().expect("a boundary per route"), values),
        )
        .unwrap();
        if !keep {
            keeping.1.borrow_mut().take();
        }
        let got = step
            .submit(&queue)
            .unwrap()
            .finish(&mut [&mut sequence], &[1]);
        (got, sequence.position())
    };
    assert_matches!(run(true), (Err(Error::Pinned), 0));
    assert_matches!(run(false), (Ok(_), 1));
}

mod quantized {
    //! The same model in 4 bits. A group is 32 values, so every matrix's rows are 32 or 64 wide.

    use std::{
        borrow::Cow,
        ops::Range,
        slice,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use rheon_core::{ExpertKey, RecordArithmetic, WeightArithmetic};
    use rheon_experts::Reader;
    use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineWeight};

    use super::*;

    const WIDTHS: Widths = Widths {
        hidden: 64,
        inner: 32,
    };
    const GROUP: usize = 32;

    type Packed = <Preset<Affine> as Parts>::Experts;
    type Quantized = Glm5<Backend, Preset<Affine>, OnDemand<Backend, Counted>>;

    /// Counts the records read, from a source it shares with the model.
    struct Counted {
        reader: SourceReader<Packed, Arc<Weights>>,
        reads: Arc<AtomicUsize>,
    }

    impl Reader for Counted {
        fn size(&self) -> usize {
            self.reader.size()
        }

        fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
            self.reader.parts(key)
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            self.reads
                .fetch_add(usize::from(part == 0), Ordering::SeqCst);
            self.reader.read(key, part)
        }
    }

    fn format() -> Affine {
        serde_json::from_str(r#"{"bits": 4, "group_size": 32, "mode": "affine"}"#).unwrap()
    }

    impl Weights {
        /// A 4-bit matrix.
        fn add_quantized(&mut self, name: &str, rows: usize, cols: usize) {
            let seed: usize = name.bytes().map(usize::from).sum();
            let words = (0..rows * cols / 8).flat_map(|i| {
                let word = u32::try_from((seed + i * 7919) % 65_537)
                    .unwrap()
                    .wrapping_mul(0x9E37_79B9);
                word.to_le_bytes()
            });
            let weight = TensorDesc::new(DType::U32, [rows, cols / 8]);
            self.0
                .insert(format!("{name}.weight"), (weight, words.collect()));
            for (part, spread, base) in [("scales", 400.0, 0.002), ("biases", -300.0, -0.1)] {
                let n = rows * cols / GROUP;
                let values = (0..n).map(|i| {
                    let v = f32::from(u16::try_from((seed + i * 31) % 23).unwrap());
                    half::bf16::from_f32(base + v / spread / 23.0)
                });
                let desc = TensorDesc::new(DType::BF16, [rows, cols / GROUP]);
                self.0.insert(
                    format!("{name}.{part}"),
                    (desc, values.flat_map(half::bf16::to_le_bytes).collect()),
                );
            }
        }

        fn quantized() -> Self {
            Self::wide(WIDTHS, false, Self::add_quantized, Self::add_quantized)
        }
    }

    fn config(t: DType) -> Config {
        serde_json::from_str::<Config>(&wide_document(WIDTHS, false))
            .unwrap()
            .with_dtype(t)
    }

    /// The model with `format` weights from `weights`, room for `slots` experts, and a count of the records it reads.
    fn load(
        config: Config,
        coverage: &Coverage<AffineLayout>,
        format: &Affine,
        weights: Weights,
        slots: u32,
    ) -> Result<(Quantized, Arc<AtomicUsize>)> {
        let (backend, weights) = (Arc::new(Backend::new()), Arc::new(weights));
        let catalog = Arc::new(rheon_arch_glm5::catalog(&config, format, &weights)?);
        let reads = Arc::new(AtomicUsize::new(0));
        let reader = Counted {
            reader: SourceReader::new(Arc::clone(&catalog), Arc::clone(&weights)),
            reads: Arc::clone(&reads),
        };
        let store = OnDemand::new(Arc::clone(&backend), slots, reader)?;
        let model = Glm5::load(backend, config, format, &weights, catalog, store, coverage)?;
        // Loading the model reads no experts, and the reader keeps the source alive.
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        drop(weights);
        Ok((model, reads))
    }

    fn model(t: DType, slots: u32) -> (Quantized, Arc<AtomicUsize>) {
        load(
            config(t),
            &Coverage::default(),
            &format(),
            Weights::quantized(),
            slots,
        )
        .unwrap()
    }

    /// Runs `tokens` after `sequence`, as a step of `shape`, and returns their logits.
    fn step(
        model: &Quantized,
        shape: StepShape,
        sequence: &mut Sequence<State<Backend>, Backend>,
        tokens: &[u32],
    ) -> Result<Vec<u8>> {
        let (backend, queue) = (Backend::new(), Backend::new().new_queue()?);
        let plan = Quantized::plan(model.config(), shape, &mut PlanCtx::new(&backend))?;
        let mut values = Bindings::new(&plan);
        let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
        let mut step = Step::new(&queue);
        step.stage(sequence, tokens.len())?;
        let boundaries = Quantized::boundaries(&plan);
        let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
        let mut routes = boundaries.iter();
        step.encode_segmented(
            &queue,
            &plan,
            &(Arch(model),),
            &mut values,
            &[&*sequence],
            &stages,
            |done, values| {
                let route = routes.next().expect("a boundary per route");
                model.land(done, route, values)
            },
        )?;
        step.submit(&queue)?
            .finish(&mut [sequence], &[tokens.len()])?;
        let logits = plan.stages().last().unwrap().outputs[0];
        Ok(values.buffer(logits)?.to_bytes())
    }

    /// Decodes `tokens` one by one, and returns all their logits.
    fn decode(model: &Quantized, tokens: &[u32]) -> Vec<u8> {
        let mut sequence = Sequence::new(model.state().unwrap());
        let shape = StepShape::Decode { sequences: 1 };
        tokens
            .iter()
            .flat_map(|&token| step(model, shape, &mut sequence, &[token]).unwrap())
            .collect()
    }

    /// The logits of a prompt chunk of `tokens`.
    fn prompt(model: &Quantized, tokens: &[u32]) -> Vec<u8> {
        let shape = StepShape::Prefill {
            tokens: tokens.len(),
        };
        let mut sequence = Sequence::new(model.state().unwrap());
        step(model, shape, &mut sequence, tokens).unwrap()
    }

    #[test]
    fn a_four_bit_model_runs_and_eviction_changes_nothing() {
        for t in [DType::F32, DType::BF16] {
            // Room for every expert, and for one row's picks only, so experts are evicted and read again.
            let (roomy, once) = model(t, u32::from(EXPERTS));
            let (tight, again) = model(t, 2);
            let all = decode(&roomy, &TOKENS);
            assert_eq!(all, decode(&tight, &TOKENS), "{t:?}");
            let (once, again) = (once.load(Ordering::SeqCst), again.load(Ordering::SeqCst));
            assert!(
                once <= usize::from(EXPERTS) && again > once,
                "{once} {again}"
            );
            let last = &all[all.len() - 4..];
            assert_ne!(last, [0; 4]);
        }
    }

    #[test]
    fn a_four_bit_model_matches_its_dequantized_copy_closely() {
        // The same weights, written out in full: the products add up in another order, so the match isn't exact.
        let mut full = Weights::default();
        let quantized = Weights::quantized();
        for (name, (desc, bytes)) in &quantized.0 {
            let Some(matrix) = name
                .strip_suffix(".weight")
                .filter(|_| desc.dtype == DType::U32)
            else {
                if !name.ends_with(".scales") && !name.ends_with(".biases") {
                    full.0.insert(name.clone(), (desc.clone(), bytes.clone()));
                }
                continue;
            };
            let part = |part: &str| quantized.require(&format!("{matrix}.{part}")).unwrap();
            let params = rheon_quant_mlx::AffineParams::new(4, GROUP).unwrap();
            let weight = rheon_quant_mlx::AffineWeight::new(
                &part("weight"),
                &part("scales"),
                &part("biases"),
                params,
            )
            .unwrap();
            let values = if matrix.ends_with("embed_tokens") {
                (0..weight.rows())
                    .flat_map(|row| weight.embedding(row))
                    .collect()
            } else {
                weight.dequantize()
            };
            let desc = TensorDesc::new(DType::F32, [weight.rows(), weight.cols()]);
            full.0.insert(
                name.clone(),
                (
                    desc,
                    values.into_iter().flat_map(f32::to_le_bytes).collect(),
                ),
            );
        }
        let t = DType::F32;
        let plain = Affine {
            default: None,
            ..format()
        };
        let (dense, _) = load(config(t), &Coverage::default(), &plain, full, 5).unwrap();
        let floats = |bytes: Vec<u8>| -> Vec<f32> {
            bytes
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        let (a, b) = (
            floats(decode(&model(t, 5).0, &TOKENS)),
            floats(decode(&dense, &TOKENS)),
        );
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 2e-2 * b.abs().max(1.0), "{a} {b}");
        }
    }

    /// Dense layers and shared experts are stacked where their gate and up have one layout. Routed experts never are.
    #[test]
    fn gates_and_ups_of_one_layout_are_stacked() {
        let stacked = |format: &Affine, weights| {
            let config = config(DType::F32);
            let (model, _) = load(config, &Coverage::default(), format, weights, 5).unwrap();
            assert_eq!(model.feed_forward(2), None);
            [0, 1].map(|layer| model.feed_forward(layer).unwrap().stacked)
        };
        assert_eq!(stacked(&format(), Weights::quantized()), [true, true]);
        for (layer, name) in [(0, "0.mlp"), (1, "1.mlp.shared_experts")] {
            let name = format!("model.language_model.layers.{name}.up_proj");
            let mut weights = Weights::quantized();
            weights.add(&format!("{name}.weight"), &[32, WIDTHS.hidden]);
            let mut format = format();
            format.overrides.insert(name, None);
            let mut want = [true, true];
            want[layer] = false;
            assert_eq!(stacked(&format, weights), want);
        }
    }

    #[test]
    fn an_expert_on_its_side_or_in_another_format_is_refused() {
        let refused = |change: fn(&mut Weights)| {
            let mut weights = Weights::quantized();
            change(&mut weights);
            let config = config(DType::F32);
            rheon_arch_glm5::catalog::<Packed>(&config, &format(), &weights).unwrap_err()
        };
        let name = "model.language_model.layers.1.mlp.experts.3";
        assert_eq!(name, EXPERT);
        let sideways =
            refused(|w| w.add_quantized(&format!("{EXPERT}.gate_proj"), WIDTHS.hidden, 32));
        assert_matches!(sideways, Error::Shape(_));
        let other = refused(|w| w.add(&format!("{EXPERT}.up_proj.scales"), &[32, 2]));
        assert_matches!(other, Error::Shape(_));
        let missing = refused(|w| {
            w.0.remove(&format!("{EXPERT}.down_proj.biases"));
        });
        assert_matches!(missing, Error::InvalidConfig(_));
    }

    const EXPERT: &str = "model.language_model.layers.1.mlp.experts.3";

    /// Limits that this small model reaches: everything rounds from 17 rows, and experts from 34 picks.
    fn limited() -> Config {
        let mut config = config(DType::BF16);
        config.limits = Some(ProductLimits {
            forward: Vec::new(),
            wide: 13,
            transposed: 4,
            experts: ExpertLimits {
                sorted: 34,
                picks: 16,
                per_expert: 4,
            },
        });
        config
    }

    const LAYOUT: fn() -> AffineLayout = || AffineLayout::Quantized {
        params: AffineParams::new(4, GROUP).unwrap(),
        scales: DType::BF16,
    };

    fn coverage() -> Coverage<AffineLayout> {
        Coverage {
            forward: vec![LAYOUT()],
            transposed: vec![LAYOUT()],
            experts: vec![LAYOUT()],
        }
    }

    /// The weights of a model whose matrices have values of both signs, so that each has an effect on the logits.
    fn centered() -> Weights {
        let mut weights = Weights::quantized();
        let names: Vec<String> = weights.0.keys().cloned().collect();
        for name in names.iter().filter_map(|n| n.strip_suffix(".scales")) {
            let of = |part: &str| format!("{name}.{part}");
            let scales: Vec<f32> = {
                let (_, bytes) = &weights.0[&of("scales")];
                let values = bytes.as_chunks().0.iter();
                values
                    .map(|&b| half::bf16::from_le_bytes(b).to_f32() * 10.0)
                    .collect()
            };
            for (part, factor) in [("scales", 1.0), ("biases", -7.4)] {
                let values = scales.iter().map(|v| half::bf16::from_f32(v * factor));
                let bytes = values.flat_map(half::bf16::to_le_bytes).collect();
                weights.0.get_mut(&of(part)).unwrap().1 = bytes;
            }
        }
        weights
    }

    /// Replaces matrices `names` by unquantized copies of their rounded weights.
    fn copied(names: &[String]) -> (Affine, Weights) {
        let mut weights = centered();
        let mut format = serde_json::json!({"bits": 4, "group_size": 32, "mode": "affine"});
        for name in names {
            format[name] = false.into();
            let [packed, scales, biases] = ["weight", "scales", "biases"]
                .map(|part| weights.0.remove(&format!("{name}.{part}")).unwrap());
            let [packed, scales, biases] = [&packed, &scales, &biases]
                .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap());
            let params = AffineParams::new(4, GROUP).unwrap();
            let matrix = AffineWeight::new(&packed, &scales, &biases, params).unwrap();
            let values = (0..matrix.rows()).flat_map(|row| matrix.embedding(row));
            let desc = TensorDesc::new(DType::BF16, [matrix.rows(), matrix.cols()]);
            let bytes = values.flat_map(|v| half::bf16::from_f32(v).to_le_bytes());
            let tensor = (desc, bytes.collect());
            weights.0.insert(format!("{name}.weight"), tensor);
        }
        (serde_json::from_value(format).unwrap(), weights)
    }

    /// Every set of matrices that one choice covers.
    fn choices() -> Vec<Vec<String>> {
        let l = |layer: usize, parts: &[&str]| -> Vec<String> {
            let name = format!("model.language_model.layers.{layer}");
            parts.iter().map(|part| format!("{name}.{part}")).collect()
        };
        let mut sets: Vec<Vec<String>> = vec![
            l(
                0,
                &[
                    "q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj",
                ]
                .map(|p| format!("self_attn.{p}"))
                .each_ref()
                .map(|p| &**p),
            ),
            l(0, &["mlp.gate_proj", "mlp.up_proj"]),
            l(0, &["mlp.down_proj"]),
            l(
                1,
                &["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"],
            ),
            l(1, &["mlp.shared_experts.down_proj"]),
        ];
        for part in ["f_b_proj", "g_b_proj", "o_proj"] {
            sets.push(l(0, &[&format!("self_attn.{part}")]));
        }
        for part in [
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
            "indexer.wq_b",
            "indexer.wk",
            "indexer.weights_proj",
        ] {
            sets.push(l(1, &[&format!("self_attn.{part}")]));
        }
        for part in ["gate", "up", "down"] {
            let experts = (0..EXPERTS).map(|e| format!("mlp.experts.{e}.{part}_proj"));
            let experts: Vec<String> = experts.collect();
            let experts: Vec<&str> = experts.iter().map(|e| &**e).collect();
            sets.push(l(1, &experts));
        }
        sets
    }

    /// Prompts of `n` tokens.
    fn prompts(n: u32) -> impl Iterator<Item = Vec<u32>> {
        (0..3).map(move |seed| {
            (0..n)
                .map(|i| (i * 7 + i * i * seed + seed + 2) % 11)
                .collect()
        })
    }

    /// The model without a clamp, which hides small differences, with matrices `names` replaced by their copies.
    fn unclamped(mut config: Config, names: &[String]) -> Quantized {
        config.clamp = None;
        let (format, weights) = copied(names);
        let loaded = load(config, &coverage(), &format, weights, u32::from(EXPERTS));
        loaded.unwrap().0
    }

    /// The choices that a difference in the logits can show. The others only choose which keys are read.
    fn shown() -> Vec<Vec<String>> {
        let mut sets = choices();
        sets.retain(|names| !names[0].contains(".indexer."));
        sets
    }

    #[test]
    fn a_long_chunk_uses_rounded_weights_everywhere_but_in_the_head() {
        let (rounding, storing) = (
            unclamped(limited(), &[]),
            unclamped(config(DType::BF16), &[]),
        );
        let long: Vec<_> = prompts(17)
            .map(|tokens| {
                (
                    prompt(&rounding, &tokens),
                    prompt(&storing, &tokens),
                    tokens,
                )
            })
            .collect();
        // Without limits, a long chunk doesn't round its weights.
        assert!(long.iter().any(|(rounded, stored, _)| rounded != stored));
        let shown = shown();
        // Each set alone, then all at once.
        for names in choices().iter().chain([&choices().concat()]) {
            let copy = unclamped(limited(), names);
            let storing = unclamped(config(DType::BF16), names);
            let mut changed = false;
            for (rounded, stored, tokens) in &long {
                assert_eq!(prompt(&copy, tokens), *rounded, "{names:?}");
                changed = prompt(&storing, tokens) != *stored;
                if changed {
                    break;
                }
            }
            // So the comparison above can tell the two choices apart.
            assert!(
                changed || !shown.contains(names),
                "{names:?} changes nothing"
            );
        }
        let head = unclamped(limited(), &["lm_head".into()]);
        assert!(
            long.iter()
                .any(|(rounded, _, tokens)| prompt(&head, tokens) != *rounded)
        );
    }

    #[test]
    fn a_short_chunk_equals_its_rows_decoded_one_by_one() {
        let (limited_model, plain) = (
            unclamped(limited(), &[]),
            unclamped(config(DType::BF16), &[]),
        );
        let short: Vec<_> = prompts(16)
            .map(|tokens| (decode(&plain, &tokens), tokens))
            .collect();
        for (one_by_one, tokens) in &short {
            assert_eq!(prompt(&limited_model, tokens), *one_by_one);
            assert_eq!(prompt(&plain, tokens), *one_by_one);
            assert_eq!(decode(&limited_model, tokens), *one_by_one);
        }
        // Replacing weights by their rounded copies changes the chunk, so it doesn't round them.
        for names in shown() {
            let copy = unclamped(limited(), &names);
            let mut pairs = short.iter();
            assert!(
                pairs.any(|(one_by_one, t)| prompt(&copy, t) != *one_by_one),
                "{names:?}"
            );
        }
    }

    #[test]
    fn a_plan_holds_the_choices_of_its_blocks() {
        // Below the limit for experts, so that the routed ones differ from the shared ones.
        let mut fewer = limited();
        fewer.limits.as_mut().unwrap().experts.sorted = 35;
        let few = Choices::new(&fewer, StepShape::Prefill { tokens: 17 });
        assert_ne!(few.experts(), few.feed_forward(1));
        let backend = Backend::new();
        for (config, rows) in [(limited(), 16), (limited(), 17), (fewer, 17)] {
            let shape = StepShape::Prefill { tokens: rows };
            let plan = Quantized::plan(&config, shape, &mut PlanCtx::new(&backend)).unwrap();
            let choices = Choices::new(&config, shape);
            let mut found = Vec::new();
            for stage in plan.stages() {
                match &stage.block {
                    Block::FeedForward {
                        sublayer,
                        arithmetic,
                    } => {
                        let layer = usize::from(sublayer / 2);
                        assert_eq!(*arithmetic, choices.feed_forward(layer).into());
                        found.push(*sublayer);
                    }
                    Block::Moe {
                        layer, arithmetic, ..
                    } => {
                        assert_eq!(*arithmetic, choices.experts().into());
                        found.push(100 + layer);
                    }
                    _ => {}
                }
            }
            assert_eq!(found, [1, 101, 3]);
        }
    }

    #[test]
    fn limits_apply_only_to_what_they_cover() {
        let with = |config: Config, coverage: &Coverage<AffineLayout>, names: &[String]| {
            let (format, weights) = copied(names);
            load(config, coverage, &format, weights, 5).map(drop)
        };
        with(limited(), &coverage(), &[]).unwrap();
        // Each kind of product on its own.
        let all = coverage();
        for uncovered in [
            Coverage {
                forward: Vec::new(),
                ..all.clone()
            },
            Coverage {
                transposed: Vec::new(),
                ..all.clone()
            },
            Coverage {
                experts: Vec::new(),
                ..all.clone()
            },
        ] {
            let got = with(limited(), &uncovered, &[]);
            assert_matches!(got, Err(Error::InvalidConfig(_)), "{uncovered:?}");
            with(config(DType::BF16), &uncovered, &[]).unwrap();
        }
        let got = with(limited().with_dtype(DType::F32), &all, &[]);
        assert_matches!(got, Err(Error::Unsupported(_)));
        with(config(DType::F32), &all, &[]).unwrap();
        // Part of a stack, which the reference can't stack.
        for part in ["self_attn.k_proj", "mlp.up_proj"] {
            let name = format!("model.language_model.layers.0.{part}");
            let got = with(limited(), &all, slice::from_ref(&name));
            assert_matches!(got, Err(Error::InvalidConfig(e)) if e.contains(part), "{part}");
            with(config(DType::BF16), &all, &[name]).unwrap();
        }
        // Unquantized matrices need no coverage.
        with(limited(), &all, &choices().concat()).unwrap();
    }

    #[test]
    fn a_plan_made_with_other_limits_is_refused() {
        let backend = Backend::new();
        let tokens: Vec<u32> = vec![1; 17];
        let shape = StepShape::Prefill { tokens: 17 };
        let (with, without) = (limited(), config(DType::BF16));
        let pairs = [(&with, &without), (&without, &with)];
        for (own, other) in pairs {
            let loaded = load(own.clone(), &coverage(), &format(), Weights::quantized(), 5);
            let model = loaded.unwrap().0;
            let mut sequence = Sequence::new(model.state().unwrap());
            let foreign = Quantized::plan(other, shape, &mut PlanCtx::new(&backend)).unwrap();
            let queue = Backend::new().new_queue().unwrap();
            let mut values = Bindings::new(&foreign);
            let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            values
                .bind(
                    foreign.inputs()[0],
                    Bound::Buffer(Buffer::from_bytes(bytes)),
                )
                .unwrap();
            let mut step = Step::new(&queue);
            step.stage(&mut sequence, 17).unwrap();
            let got = step.encode(&foreign, &(Arch(&model),), &mut values, &[&sequence]);
            assert_matches!(got, Err(Error::InvalidConfig(e)) if e.contains("limits"));
            // Nothing was encoded, so the same step takes the model's own plan; its routers aren't read here.
            let own_plan = Quantized::plan(own, shape, &mut PlanCtx::new(&backend)).unwrap();
            model.accepts(&own_plan).unwrap();
            // A pass that loses a choice is refused too.
            let mut lost = own_plan;
            for stage in lost.stages_mut() {
                if let Block::Moe { arithmetic, .. } = &mut stage.block {
                    let kept = arithmetic.clone();
                    *arithmetic = other_choice(&kept);
                }
            }
            assert_matches!(model.accepts(&lost), Err(Error::InvalidConfig(_)));
        }
    }

    fn other_choice(of: &RecordArithmetic) -> RecordArithmetic {
        if *of == RecordArithmetic::default() {
            RecordArithmetic::from([WeightArithmetic::Rounded; 3])
        } else {
            RecordArithmetic::default()
        }
    }
}

/// A model whose layer 3 guesses further ahead, with guessing on. In the native profile, how steps are cut changes nothing.
fn guessing_model() -> Model {
    guessing_model_of(&Weights::new())
}

/// The same, of `weights`.
fn guessing_model_of(weights: &Weights) -> Model {
    guessing_model_holding(weights, u32::from(EXPERTS) * 3 / 2)
}

/// The same, its store holding `slots` experts at once.
fn guessing_model_holding(weights: &Weights, slots: u32) -> Model {
    guessing_model_recorded(weights, slots, None)
}

/// The same, its store noting its loads in `recording`, if given.
fn guessing_model_recorded(
    weights: &Weights,
    slots: u32,
    recording: Option<Arc<Recording>>,
) -> Model {
    let config = drafting(DType::F32).with_profile(Profile::Native);
    let catalog = catalog_of(&config);
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let mut store = OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap();
    if let Some(recording) = recording {
        store = store.with_recording(recording);
    }
    let backend = Arc::new(Backend::new());
    let model = Glm5::load(
        backend,
        config,
        &Dense,
        weights,
        catalog,
        store,
        &Coverage::default(),
    );
    model
        .unwrap()
        .with_drafts(&Dense, weights, &Coverage::default())
        .unwrap()
}

fn token_buffer(tokens: &[u32]) -> Buffer {
    Buffer::from_bytes(tokens.iter().flat_map(|t| t.to_le_bytes()).collect())
}

/// The shape of a step of `rows` tokens, after which `next` is read; without it, a prompt chunk.
const fn guess_shape(rows: usize, next: Option<u32>) -> StepShape {
    match (next, rows) {
        (None, tokens) => StepShape::Prefill { tokens },
        (Some(_), 1) => StepShape::Decode { sequences: 1 },
        (Some(_), rows) => StepShape::Verify { draft: rows - 1 },
    }
}

/// The logits of each head of `plan`: of the step's rows, then of the guess, if one is made.
fn heads(plan: &StepPlan<Backend>, values: &Bindings<Backend>) -> Vec<Vec<u8>> {
    let heads = plan.stages().iter().filter(|s| s.block == Block::Head);
    heads
        .map(|s| values.buffer(s.outputs[0]).unwrap().to_bytes())
        .collect()
}

/// What a step gives: the logits of its rows, of the guess after them if one is made, and the outputs of the blocks it was asked
/// to watch, in their order.
type Guessed = (Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>);

/// Runs a step of `tokens` for `sequence`, whose first `kept` are kept and after which `next` is read, and finishes it keeping
/// `finished`.
fn guess_step_as<T: ExactTerm<Backend>>(
    model: &Termed<T>,
    sequence: &mut Seq,
    (tokens, kept, next): (&[u32], usize, Option<u32>),
    finished: usize,
    watch: &[Block],
) -> Result<Guessed> {
    guess_step_passing(
        model,
        &(),
        sequence,
        (tokens, kept, next),
        (finished, watch),
    )
}

/// As [`guess_step_as`], its plan rewritten by `passes`, which lower what they insert.
fn guess_step_passing<T, P>(
    model: &Termed<T>,
    passes: &P,
    sequence: &mut Seq,
    (tokens, kept, next): (&[u32], usize, Option<u32>),
    (finished, watch): (usize, &[Block]),
) -> Result<Guessed>
where
    T: ExactTerm<Backend>,
    P: Pass<Backend>,
    for<'a> P::Lower<'a, Routed>: Lower<Backend, State<Backend>> + Takes<Routed>,
{
    let shape = guess_shape(tokens.len(), next);
    let after = sequence.state().successors(tokens, kept, next)?;
    let queue = Backend::new().new_queue()?;
    let mut plan = plan(model, shape);
    passes.run(&mut plan)?;
    let mut values = Bindings::new(&plan);
    let watched: Vec<_> = watch
        .iter()
        .map(|block| {
            plan.stages()
                .iter()
                .find(|s| s.block == *block)
                .unwrap()
                .outputs[0]
        })
        .collect();
    for &value in &watched {
        values.keep(value);
    }
    values.bind(plan.inputs()[0], Bound::Buffer(token_buffer(tokens)))?;
    let (_, input) = Termed::<T>::draft_input(&plan).expect("a layer that guesses");
    values.bind(input, Bound::Buffer(token_buffer(&after)))?;
    let mut step = Step::new(&queue);
    if matches!(shape, StepShape::Verify { .. }) {
        step.stage_checked(sequence, tokens.len())?;
    } else {
        step.stage(sequence, tokens.len())?;
    }
    let (cuts, landings) = Drive::cuts(model, &plan);
    let mut landings = landings.iter();
    let lowerers = (Arch(model), rheon_plan::lowerer(passes, model));
    step.encode_segmented(
        &queue,
        &plan,
        &lowerers,
        &mut values,
        &[&*sequence],
        &cuts,
        |done, values| Drive::land(model, done, landings.next().unwrap(), values),
    )?;
    step.submit(&queue)?.finish(&mut [sequence], &[finished])?;
    let mut heads = heads(&plan, &values).into_iter();
    let watched = watched
        .iter()
        .map(|&value| values.buffer(value).unwrap().to_bytes());
    Ok((heads.next().unwrap(), heads.next(), watched.collect()))
}

/// Runs a check of `tokens` whose device decides what it keeps, and finishes it keeping `finish` rows, or what it decided. Returns
/// the decision and the guess after it.
fn device_check(
    model: &Model,
    sequence: &mut Seq,
    tokens: &[u32],
    finish: Option<usize>,
) -> Result<(rheon_core::Decision, Vec<u32>)> {
    let backend = Backend::new();
    let shape = StepShape::Verify {
        draft: tokens.len() - 1,
    };
    let plan = Model::plan(
        model.config(),
        shape,
        &mut PlanCtx::new(&backend).deciding(true),
    )?;
    let mut values = Bindings::new(&plan);
    let stage = |block: Block| plan.stages().iter().filter(move |s| s.block == block);
    let record = stage(Block::DraftInput { decided: true })
        .next()
        .unwrap()
        .outputs[1];
    let guess = stage(Block::Best).nth(1).unwrap().outputs[0];
    values.keep(record);
    values.keep(guess);
    values.bind(plan.inputs()[0], Bound::Buffer(token_buffer(tokens)))?;
    let queue = backend.new_queue()?;
    let waited = sequence.state().waits();
    let mut step = Step::new(&queue);
    step.stage_checked(sequence, tokens.len())?;
    let boundaries = Model::boundaries(&plan);
    let cuts: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    let mut routes = boundaries.iter();
    let picker = Picker {
        backend: &backend,
        dtype: model.config().dtype,
        width: model.config().vocab,
    };
    step.encode_segmented(
        &queue,
        &plan,
        &(Arch(model), picker),
        &mut values,
        &[&*sequence],
        &cuts,
        |done, values| model.land(done, routes.next().unwrap(), values),
    )?;
    let submitted = step.submit(&queue)?;
    for done in submitted.completions() {
        done.wait_host()?;
    }
    let decision =
        rheon_core::Decision::read(&values.buffer(record)?.to_bytes(), tokens.len(), waited)
            .unwrap();
    submitted.finish(&mut [sequence], &[finish.unwrap_or(decision.kept)])?;
    let ids = values.buffer(guess)?.to_bytes();
    Ok((
        decision,
        ids.as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect(),
    ))
}

/// A check whose device decides keeps what the host would from the same picks: the same decision, guess, and steps after it. A
/// finish with another count is refused, and one with none keeps nothing.
#[test]
fn checks_decided_on_the_device_keep_what_the_host_would() {
    let model = guessing_model();
    let history = |sequence: &mut Seq| {
        guess_step(&model, sequence, &TOKENS[..5], 5, None);
        guess_step(&model, sequence, &[7], 1, Some(2));
    };
    // What the check's first row picks: the guess that is right.
    let mut probe = sequence(&model);
    history(&mut probe);
    let first = picks(&guess_step(&model, &mut probe, &[2, 0], 1, Some(0)).0)[0];
    for guess in [first, (first + 1) % u32::try_from(VOCAB).unwrap()] {
        let (mut host, mut device) = (sequence(&model), sequence(&model));
        history(&mut host);
        history(&mut device);
        let tokens = [2, guess];
        let (decision, guessed) = device_check(&model, &mut device, &tokens, None).unwrap();
        let (logits, host_guess) = guess_step(
            &model,
            &mut host,
            &tokens,
            decision.kept,
            Some(decision.next),
        );
        assert_eq!(
            decision,
            rheon_core::decide(&picks(&logits), &tokens),
            "{guess}"
        );
        assert_eq!(decision.kept, if guess == first { 2 } else { 1 });
        assert_eq!(guessed, picks(&host_guess.unwrap()));
        let after = |sequence: &mut Seq| guess_step(&model, sequence, &[decision.next], 1, Some(3));
        assert_eq!(after(&mut device), after(&mut host));
    }
    // Checks of what the layer that guesses guessed, right or not, for as long as the pooled index fills its blocks.
    let (mut host, mut device) = (sequence(&model), sequence(&model));
    history(&mut host);
    history(&mut device);
    let (mut held, mut guess) = (2, first);
    for round in 0..9 {
        let tokens = [held, guess];
        let (decision, guessed) = device_check(&model, &mut device, &tokens, None).unwrap();
        let (logits, host_guess) = guess_step(
            &model,
            &mut host,
            &tokens,
            decision.kept,
            Some(decision.next),
        );
        assert_eq!(
            decision,
            rheon_core::decide(&picks(&logits), &tokens),
            "round {round}"
        );
        assert_eq!(guessed, picks(&host_guess.unwrap()), "round {round}");
        (held, guess) = (decision.next, guessed[0]);
    }
    let after = |sequence: &mut Seq| guess_step(&model, sequence, &[held], 1, Some(3));
    assert_eq!(after(&mut device), after(&mut host));
    // Another count than decided is refused; none keeps nothing.
    let mut wrong = sequence(&model);
    history(&mut wrong);
    let refused = device_check(&model, &mut wrong, &[2, first], Some(1));
    assert_matches!(refused, Err(Error::InvalidConfig(_)));
    let (mut none, mut untouched) = (sequence(&model), sequence(&model));
    history(&mut none);
    history(&mut untouched);
    device_check(&model, &mut none, &[2, first], Some(0)).unwrap();
    let after = |sequence: &mut Seq| guess_step(&model, sequence, &[2], 1, Some(3));
    assert_eq!(after(&mut none), after(&mut untouched));
}

/// The same, finished keeping what it kept.
fn guess_step<T: ExactTerm<Backend>>(
    model: &Termed<T>,
    sequence: &mut Seq,
    tokens: &[u32],
    kept: usize,
    next: Option<u32>,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let (logits, guess, _) =
        guess_step_as(model, sequence, (tokens, kept, next), kept, &[]).unwrap();
    (logits, guess)
}

/// The guesses after a prompt don't depend on how it's cut, nor on whether it's read a token at a time. Odd cuts leave a row
/// waiting where it finishes a block of the index in the next chunk.
#[test]
fn guesses_do_not_depend_on_how_a_prompt_is_cut() {
    let model = guessing_model();
    let tokens: Vec<u32> = (0..12).map(|i| (i * 7 + i * i) % 11).collect();
    let read = |cuts: &[usize]| {
        let mut sequence = sequence(&model);
        let mut rest = &tokens[..];
        for &rows in cuts {
            let (piece, after) = rest.split_at(rows);
            assert_eq!(guess_step(&model, &mut sequence, piece, rows, None).1, None);
            rest = after;
        }
        // The rest a token at a time, each with the one after it.
        for (at, &token) in rest.iter().enumerate() {
            let next = rest.get(at + 1).copied().unwrap_or(4);
            guess_step(&model, &mut sequence, &[token], 1, Some(next));
        }
        [(4, 7), (7, 2)]
            .map(|(token, next)| guess_step(&model, &mut sequence, &[token], 1, Some(next)))
    };
    let decoded = read(&[]);
    assert!(decoded.iter().all(|(_, guess)| guess.is_some()));
    for cuts in [
        &[12][..],
        &[5, 7],
        &[1, 11],
        &[3, 3, 3, 3],
        &[11],
        &[6],
        &[1],
    ] {
        assert_eq!(read(cuts), decoded, "{cuts:?}");
    }
}

/// With limits, the extra layer's weights are checked on their own: its source needn't have the model's others.
#[test]
fn layers_that_guess_load_alone_with_limits() {
    let mut config = drafting(DType::BF16);
    config.limits = Some(ProductLimits {
        forward: Vec::new(),
        wide: 13,
        transposed: 4,
        experts: ExpertLimits {
            sorted: 34,
            picks: 16,
            per_expert: 4,
        },
    });
    let mut alone = Weights::new();
    alone.0.retain(|name, _| name.contains("layers.3."));
    let loaded = model_of(config).with_drafts(&Dense, &alone, &Coverage::default());
    assert!(loaded.is_ok());
}

/// A check that keeps some of its rows guesses as they would, read a token at a time, and leaves the same state.
#[test]
fn a_check_guesses_as_its_kept_rows_one_by_one() {
    let model = guessing_model();
    let rows = [9, 2, 0];
    for kept in 1..=3 {
        let mut checked = sequence(&model);
        guess_step(&model, &mut checked, &TOKENS[..5], 5, None);
        let (_, guess) = guess_step(&model, &mut checked, &rows, kept, Some(8));
        let mut plain = sequence(&model);
        guess_step(&model, &mut plain, &TOKENS[..5], 5, None);
        let mut last = None;
        for at in 0..kept {
            let next = rows.get(at + 1).copied().filter(|_| at + 1 < kept);
            let next = next.unwrap_or(8);
            last = guess_step(&model, &mut plain, &rows[at..=at], 1, Some(next)).1;
        }
        assert_eq!((guess.is_some(), &guess), (true, &last), "{kept}");
        assert_eq!(
            guess_step(&model, &mut checked, &[8], 1, Some(3)),
            guess_step(&model, &mut plain, &[8], 1, Some(3)),
            "{kept}"
        );
    }
}

/// A check that decided how many rows it keeps refuses another count. Keeping none changes nothing.
#[test]
fn a_check_keeps_only_what_it_decided() {
    let model = guessing_model();
    let mut checked = sequence(&model);
    guess_step(&model, &mut checked, &TOKENS[..5], 5, None);
    let rows: &[u32] = &[9, 2, 0];
    for finished in [1, 3] {
        let refused = guess_step_as(&model, &mut checked, (rows, 2, Some(8)), finished, &[]);
        assert_matches!(refused, Err(Error::InvalidConfig(_)), "{finished}");
        assert_eq!(checked.position(), 5);
    }
    guess_step_as(&model, &mut checked, (rows, 2, Some(8)), 0, &[]).unwrap();
    let mut plain = sequence(&model);
    guess_step(&model, &mut plain, &TOKENS[..5], 5, None);
    assert_eq!(
        guess_step(&model, &mut checked, &[6], 1, Some(3)),
        guess_step(&model, &mut plain, &[6], 1, Some(3))
    );
}

/// A fork of a sequence whose last row waits pairs that row with its own next token.
#[test]
fn a_fork_pairs_the_row_that_waits_with_its_own_token() {
    let model = guessing_model();
    let mut first = sequence(&model);
    guess_step(&model, &mut first, &TOKENS[..5], 5, None);
    assert!(first.state().waits());
    let mut fork = sequence(&model);
    fork.restore(first.checkpoint()).unwrap();
    let one = guess_step(&model, &mut first, &[5], 1, Some(2));
    let other = guess_step(&model, &mut fork, &[7], 1, Some(2));
    assert_ne!(one.1, other.1);
    let mut fresh = sequence(&model);
    guess_step(&model, &mut fresh, &TOKENS[..5], 5, None);
    assert_eq!(guess_step(&model, &mut fresh, &[7], 1, Some(2)), other);
}

/// A plan that picks gives each row's best token, as the scores of one that doesn't say, for prompt chunks and decodes.
#[test]
fn picked_tokens_are_the_best_of_the_scores() {
    let model = model(DType::F32);
    let backend = Backend::new();
    let picking = |shape| {
        Model::plan(
            model.config(),
            shape,
            &mut PlanCtx::new(&backend).picking(true),
        )
        .unwrap()
    };
    let (mut plain, mut picked) = (sequence(&model), sequence(&model));
    let prompt = StepShape::Prefill { tokens: 4 };
    let (scores, _) = step(&model, prompt, &TOKENS[..4], &mut [&mut plain], &[4], &[4]).unwrap();
    let (best, _) = step_of(
        &model,
        &picking(prompt),
        &TOKENS[..4],
        &mut [&mut picked],
        (&[4], &[4]),
    )
    .unwrap();
    let ids = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    };
    assert_eq!(ids(&best), picks(&scores));
    // A chunk that scores nothing, then one that scores its last row: that row's pick.
    let (mut first, mut second) = (sequence(&model), sequence(&model));
    let chunks = |scored| {
        let mut cx = PlanCtx::new(&backend).scoring(scored).picking(true);
        Model::plan(model.config(), prompt, &mut cx).unwrap()
    };
    step_of(
        &model,
        &chunks(Scored::Nothing),
        &TOKENS[..4],
        &mut [&mut first],
        (&[4], &[4]),
    )
    .unwrap();
    let (last, _) = step_of(
        &model,
        &chunks(Scored::Last),
        &TOKENS[4..8],
        &mut [&mut first],
        (&[4], &[4]),
    )
    .unwrap();
    step(&model, prompt, &TOKENS[..4], &mut [&mut second], &[4], &[4]).unwrap();
    let (every, _) = step(
        &model,
        prompt,
        &TOKENS[4..8],
        &mut [&mut second],
        &[4],
        &[4],
    )
    .unwrap();
    assert_eq!(ids(&last), picks(&every)[3..]);
    let decode = StepShape::Decode { sequences: 1 };
    for &token in &TOKENS[4..] {
        let (scores, _) = step(&model, decode, &[token], &mut [&mut plain], &[1], &[1]).unwrap();
        let (best, _) = step_of(
            &model,
            &picking(decode),
            &[token],
            &mut [&mut picked],
            (&[1], &[1]),
        )
        .unwrap();
        assert_eq!(ids(&best), picks(&scores));
    }
}

/// The best of `logits`, rows of `VOCAB` `f32` scores.
fn picks(logits: &[u8]) -> Vec<u32> {
    let scores: Vec<f32> = logits
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let best = |row: &[f32]| {
        let at = (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)));
        u32::try_from(at.unwrap()).unwrap()
    };
    scores
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .map(|row| best(row))
        .collect()
}

/// How many rows a check keeps, and the token after them.
type Decision = (usize, u32);

/// A check of `rows` for `sequence`, where the host reads the scores mid-step and `decide` says from them how many rows are kept
/// and the token after them. The tokens after the pairs' rows that it binds end with `extra`. Returns the guess's logits, and what
/// was decided.
fn decide_mid_step(
    model: &Model,
    sequence: &mut Seq,
    (rows, extra): (&[u32], &[u32]),
    mut decide: impl FnMut(&[u8]) -> Result<Decision>,
) -> Result<(Option<Vec<u8>>, Decision)> {
    let shape = StepShape::Verify {
        draft: rows.len() - 1,
    };
    let queue = Backend::new().new_queue()?;
    let plan = plan(model, shape);
    let mut values = Bindings::new(&plan);
    values.bind(plan.inputs()[0], Bound::Buffer(token_buffer(rows)))?;
    let (draft, input) = Model::draft_input(&plan).unwrap();
    let head = plan.stages().iter().find(|s| s.block == Block::Head);
    let logits = head.unwrap().outputs[0];
    let mut step = Step::new(&queue);
    step.stage_checked(sequence, rows.len())?;
    let boundaries = Model::boundaries(&plan);
    let mut cuts: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    cuts.push(Cut::Land(draft));
    cuts.sort_by_key(|cut| cut.stage());
    let (mut lands, mut routes) = (cuts.iter().map(|cut| cut.stage()), boundaries.iter());
    let mut decided = None;
    step.encode_segmented(
        &queue,
        &plan,
        &(Arch(model),),
        &mut values,
        &[&*sequence],
        &cuts,
        |done, values| {
            if lands.next() != Some(draft) {
                return model.land(done, routes.next().unwrap(), values);
            }
            done.wait()?;
            let (kept, next) = decide(&values.buffer(logits)?.to_bytes())?;
            let mut after = sequence.state().successors(rows, kept, Some(next))?;
            after.extend(extra);
            decided = Some((kept, next));
            values.bind(input, Bound::Buffer(token_buffer(&after)))
        },
    )?;
    let (kept, next) = decided.unwrap();
    step.submit(&queue)?.finish(&mut [sequence], &[kept])?;
    Ok((heads(&plan, &values).pop(), (kept, next)))
}

/// The host reads the scores mid-step, and decides there what is kept and the token after it. The guess is the one of a step
/// that knew it before.
#[test]
fn the_host_decides_what_is_kept_mid_step() {
    let model = guessing_model();
    let mut checked = sequence(&model);
    guess_step(&model, &mut checked, &TOKENS[..5], 5, None);
    let rows: &[u32] = &[9, 2, 0];
    let (guess, (kept, next)) = decide_mid_step(&model, &mut checked, (rows, &[]), |logits| {
        let picks = picks(logits);
        let right = picks
            .iter()
            .zip(&rows[1..])
            .take_while(|(a, b)| a == b)
            .count();
        Ok((right + 1, picks[right]))
    })
    .unwrap();
    let mut known = sequence(&model);
    guess_step(&model, &mut known, &TOKENS[..5], 5, None);
    assert_eq!(
        guess,
        guess_step(&model, &mut known, rows, kept, Some(next)).1
    );
}

/// A failure after the model's head publishes nothing: where the host decides, or in the extra layer, once the decision is bound.
/// The check can then be run again.
#[test]
fn a_failure_after_the_head_changes_nothing() {
    let model = guessing_model();
    let mut checked = sequence(&model);
    guess_step(&model, &mut checked, &TOKENS[..5], 5, None);
    let rows: &[u32] = &[9, 2, 0];
    let failed = decide_mid_step(&model, &mut checked, (rows, &[]), |_| {
        Err(Error::Backend("refused".into()))
    });
    assert_matches!(failed, Err(Error::Backend(_)));
    assert_eq!((checked.position(), checked.state().waits()), (5, true));
    // One token more than the step has room for: the extra layer's input refuses it.
    let failed = decide_mid_step(&model, &mut checked, (rows, &[1]), |_| Ok((3, 8)));
    assert_matches!(failed, Err(Error::Shape(_)));
    assert_eq!((checked.position(), checked.state().waits()), (5, true));
    let mut known = sequence(&model);
    guess_step(&model, &mut known, &TOKENS[..5], 5, None);
    assert_eq!(
        guess_step(&model, &mut checked, rows, 2, Some(8)),
        guess_step(&model, &mut known, rows, 2, Some(8))
    );
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// `T(weight · T(x / sqrt(mean(x²) + eps)))`, in `f32`.
fn rms_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "a few values")]
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (mean + 1e-5).sqrt().recip();
    x.iter().zip(weight).map(|(v, w)| w * (v * scale)).collect()
}

/// The extra layer's input, worked out here from the model's rows and the tokens after them: each token's embedding, normed, then
/// its row, normed, side by side, through the product. The prompt's last row waited for the decoded token.
#[test]
fn the_extra_layers_input_is_its_formula() {
    let model = guessing_model();
    let mut sequence = sequence(&model);
    let watch = [
        Block::ResidualMerge {
            norm: 0,
            previous: false,
        },
        Block::DraftInput { decided: false },
    ];
    let prompt = (&TOKENS[..5], 5, None);
    let (_, _, prompt) = guess_step_as(&model, &mut sequence, prompt, 5, &watch).unwrap();
    let decoded = (&TOKENS[5..6], 1, Some(2));
    let (_, _, decoded) = guess_step_as(&model, &mut sequence, decoded, 1, &watch).unwrap();
    let rows = |bytes: &[u8]| {
        floats(bytes)
            .chunks(HIDDEN)
            .map(<[f32]>::to_vec)
            .collect::<Vec<_>>()
    };
    let (prompt_rows, decoded_rows) = (rows(&prompt[0]), rows(&decoded[0]));
    let weights = Weights::new();
    let get = |name: &str| floats(&weights.0[&format!("model.language_model.{name}")].1);
    let (embed, enorm, hnorm) = (
        get("embed_tokens.weight"),
        get("layers.3.enorm.weight"),
        get("layers.3.hnorm.weight"),
    );
    let join = get("layers.3.eh_proj.weight");
    let pairs = [(&prompt_rows[4], TOKENS[5]), (&decoded_rows[0], 2)];
    let want: Vec<f32> = pairs
        .iter()
        .flat_map(|(row, token)| {
            let at = usize::try_from(*token).unwrap() * HIDDEN;
            let sides = [
                rms_norm(&embed[at..at + HIDDEN], &enorm),
                rms_norm(row, &hnorm),
            ]
            .concat();
            let product =
                |weights: &[f32]| weights.iter().zip(&sides).map(|(w, v)| w * v).sum::<f32>();
            join.chunks(2 * HIDDEN).map(product).collect::<Vec<_>>()
        })
        .collect();
    let got = floats(&decoded[1]);
    assert_eq!(got.len(), want.len());
    let near = |(got, want): (&f32, &f32)| (got - want).abs() <= 1e-4 * want.abs().max(1.0);
    assert!(got.iter().zip(&want).all(near), "{got:?} {want:?}");
}

type Engine =
    rheon_sched_single::Engine<Backend, Model, (), <Backend as rheon_core::Backend>::Queue>;

/// An engine over a tiny model of `f32`, reading prompts in chunks of 4.
fn new_engine(settings: EngineSettings) -> Engine {
    let model = model(DType::F32);
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = Backend::new().new_queue().unwrap();
    rheon_sched_single::Engine::new(
        Arc::new(Backend::new()),
        model,
        config,
        state,
        queue,
        (),
        settings,
        (),
    )
    .unwrap()
}

fn settings() -> EngineSettings {
    EngineSettings {
        chunk: 4,
        ..EngineSettings::default()
    }
}

/// The picks of reading `prompt`, then decoding `more` tokens one by one, by steps by hand.
fn by_hand(prompt: &[u32], more: usize) -> Vec<u32> {
    let model = model(DType::F32);
    let mut sequence = sequence(&model);
    let shape = StepShape::Prefill {
        tokens: prompt.len(),
    };
    let n = [prompt.len()];
    let logits = step(&model, shape, prompt, &mut [&mut sequence], &n, &n)
        .unwrap()
        .0;
    let mut out = vec![*picks(&logits).last().unwrap()];
    while out.len() <= more {
        let logits = decode(&model, &mut sequence, &[*out.last().unwrap()]);
        out.push(picks(&logits)[0]);
    }
    out
}

#[test]
fn an_engine_decodes_as_steps_by_hand_do() {
    let prompt = &TOKENS[..6];
    let want = by_hand(prompt, 3);
    for picks_on_device in [true, false] {
        let mut engine = new_engine(EngineSettings {
            picks_on_device,
            ..settings()
        });
        let read = engine.read(prompt).unwrap();
        assert_eq!(
            read,
            EngineRead {
                reused: 0,
                read: 6,
                again: 0,
                stopped: false,
            }
        );
        let got: Vec<u32> = (0..4).map(|_| engine.decode().unwrap()).collect();
        assert_eq!(got, want, "{picks_on_device}");
        assert_eq!(engine.tokens(), [prompt, &want[..3]].concat());
        assert_eq!(engine.held(), Held::Returned(want[3]));
    }
}

#[test]
fn greedy_through_the_chooser_interface_picks_as_before() {
    let prompt = &TOKENS[..6];
    let want = by_hand(prompt, 3);
    for picks_on_device in [true, false] {
        let mut engine = new_engine(EngineSettings {
            picks_on_device,
            ..settings()
        });
        let (read, picks) = choose_reply(&mut engine, prompt, &Chooser::greedy(), 4);
        assert_eq!(
            read,
            EngineRead {
                reused: 0,
                read: 6,
                again: 0,
                stopped: false,
            }
        );
        assert_eq!(tokens_of(&picks), want, "{picks_on_device}");
    }
}

fn sampler(seed: u64) -> Chooser {
    Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 1.5,
            top_k: None,
            top_p: 1.0,
            min_p: 0.0,
            seed,
        }),
        reply_from: 6,
        ..Chooser::greedy()
    }
}

/// Reads `prompt` with `chooser`, and decodes `n` tokens with it.
fn choose_reply(
    engine: &mut impl TokenEngine,
    prompt: &[u32],
    chooser: &Chooser,
    n: usize,
) -> (EngineRead, Vec<Pick>) {
    let read = engine.read(prompt, chooser, &Limit::None).unwrap();
    let picks = (0..n)
        .map(|_| engine.decode(chooser, &Limit::None).unwrap())
        .collect();
    (read, picks)
}

fn tokens_of(picks: &[Pick]) -> Vec<u32> {
    picks.iter().map(|pick| pick.token).collect()
}

/// A fresh engine's reply to `prompt` with `chooser`.
fn fresh_reply(prompt: &[u32], chooser: &Chooser, n: usize) -> Vec<Pick> {
    choose_reply(&mut new_engine(settings()), prompt, chooser, n).1
}

#[test]
fn sampled_picks_follow_the_seed_not_how_the_prompt_was_cut_or_resumed() {
    let prompt = &TOKENS[..6];
    let want = fresh_reply(prompt, &sampler(7), 6);
    assert_ne!(
        tokens_of(&want),
        by_hand(prompt, 5),
        "the sampler should part from greedy here"
    );
    for chunk in [1, 2, 5, 9] {
        let mut engine = new_engine(EngineSettings {
            chunk,
            ..settings()
        });
        assert_eq!(
            choose_reply(&mut engine, prompt, &sampler(7), 6).1,
            want,
            "chunk {chunk}"
        );
    }
    // Resumed: the reply so far read with the prompt, its later tokens drawn at the same positions.
    let mut engine = new_engine(settings());
    let first = choose_reply(&mut engine, prompt, &sampler(7), 3).1;
    let resumed = [prompt, &tokens_of(&first)].concat();
    let (_, rest) = choose_reply(&mut engine, &resumed, &sampler(7), 3);
    assert_eq!([first, rest].concat(), want);
    // A guessing model samples as one that doesn't: no guess is checked.
    let mut guessing = engine_of(guessing_model());
    let mut plain = engine_of(not_guessing_model());
    assert_eq!(
        choose_reply(&mut guessing, &TOKENS, &sampler(3), 6).1,
        choose_reply(&mut plain, &TOKENS, &sampler(3), 6).1
    );
}

#[test]
fn a_held_pick_is_chosen_again_when_the_request_differs() {
    let prompt = &TOKENS[..6];
    // A changed-seed retry: chosen again from the kept scores, nothing read again, as a fresh engine.
    let mut engine = new_engine(EngineSettings {
        picks_on_device: false,
        ..settings()
    });
    choose_reply(&mut engine, prompt, &sampler(1), 2);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    assert_eq!(
        read,
        EngineRead {
            reused: 6,
            read: 0,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(picks, fresh_reply(prompt, &sampler(2), 4));
    // A device-greedy pick, then a sampled request: no scores were kept, so the prompt's last token is read again.
    let mut engine = new_engine(settings());
    choose_reply(&mut engine, prompt, &Chooser::greedy(), 1);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    assert!(read.again > 0, "{read:?}");
    assert_eq!(picks, fresh_reply(prompt, &sampler(2), 4));
    // Then greedy with log probabilities: chosen again from the scores the sampled read kept, with them.
    let logprobs = Chooser {
        logprobs: Some(2),
        ..Chooser::greedy()
    };
    let (read, picks) = choose_reply(&mut engine, prompt, &logprobs, 3);
    assert_eq!(read.again, 0, "{read:?}");
    assert_eq!(tokens_of(&picks), by_hand(prompt, 2));
    assert!(
        picks
            .iter()
            .all(|pick| pick.logprobs.as_ref().is_some_and(|l| l.top.len() == 2))
    );
    // Two choices of one prompt, each as a fresh engine's.
    let second = Chooser {
        choice: 1,
        ..sampler(2)
    };
    assert_eq!(
        choose_reply(&mut engine, prompt, &second, 4).1,
        fresh_reply(prompt, &second, 4)
    );
    // A penalized request on a pick chosen without penalties: chosen again, then penalized as a fresh engine.
    let penalized = Chooser {
        penalties: Penalties {
            presence: 2.0,
            frequency: 0.5,
        },
        reply_from: 6,
        ..Chooser::greedy()
    };
    assert_eq!(
        choose_reply(&mut engine, prompt, &penalized, 5).1,
        fresh_reply(prompt, &penalized, 5)
    );
}

#[test]
fn a_pick_whose_point_was_evicted_is_read_from_the_start() {
    let few = || EngineSettings {
        points: 1,
        ..settings()
    };
    let mut engine = new_engine(few());
    choose_reply(&mut engine, &TOKENS[..6], &Chooser::greedy(), 1);
    choose_reply(&mut engine, &TOKENS[1..7], &Chooser::greedy(), 1);
    let (read, picks) = choose_reply(&mut engine, &TOKENS[..6], &sampler(4), 3);
    assert_eq!(
        read,
        EngineRead {
            reused: 0,
            read: 6,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(picks, fresh_reply(&TOKENS[..6], &sampler(4), 3));
}

#[test]
fn a_request_at_an_accepted_guess_is_chosen_as_fresh() {
    let prompt = &TOKENS[..5];
    let mut plain = engine_of(not_guessing_model());
    plain.read(prompt).unwrap();
    let [first, second] = [(); 2].map(|()| plain.decode().unwrap());
    let mut engine = engine_of(guessing_model());
    engine.read(prompt).unwrap();
    engine.decode().unwrap();
    // A right draft: the state pairs the pick after it.
    engine.check(&[second]).unwrap();
    let boundary = [prompt, &[first, second]].concat();
    let chooser = Chooser {
        reply_from: 5,
        ..sampler(9)
    };
    let picks = choose_reply(&mut engine, &boundary, &chooser, 3).1;
    let mut fresh = engine_of(guessing_model());
    assert_eq!(picks, choose_reply(&mut fresh, &boundary, &chooser, 3).1);
}

/// Sets a stop flag once `after` steps are published.
struct StopAfter {
    flag: Arc<AtomicBool>,
    after: usize,
    published: AtomicUsize,
}

impl Observe for StopAfter {
    fn finished(&self, _kept: usize) {
        if self.published.fetch_add(1, Ordering::Relaxed) + 1 == self.after {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

/// An engine like [`new_engine`]'s whose stop flag is set once `after` steps are published (at once, for 0).
fn stopping_engine(settings: EngineSettings, after: usize) -> (Stopping, Arc<AtomicBool>) {
    let model = model(DType::F32);
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let flag = Arc::new(AtomicBool::new(after == 0));
    let observe = StopAfter {
        flag: Arc::clone(&flag),
        after,
        published: AtomicUsize::new(0),
    };
    let queue = Backend::new().new_queue().unwrap();
    let engine = rheon_sched_single::Engine::new(
        Arc::new(Backend::new()),
        model,
        config,
        state,
        queue,
        (),
        settings,
        observe,
    )
    .unwrap();
    (engine, flag)
}

type Stopping = rheon_sched_single::Engine<
    Backend,
    Model,
    (),
    <Backend as rheon_core::Backend>::Queue,
    StopAfter,
>;

/// An engine whose read of `prompt`, marked at `mark`, was stopped once `after` steps were published, and that read; its flag is
/// cleared after.
fn stopped_read(
    settings: EngineSettings,
    prompt: &[u32],
    mark: Option<usize>,
    after: usize,
) -> (Stopping, EngineRead) {
    let (mut engine, flag) = stopping_engine(settings, after);
    let reading = Reading {
        mark,
        stop: Some(&flag),
    };
    let read = TokenEngine::read_with(
        &mut engine,
        prompt,
        &Chooser::greedy(),
        &Limit::None,
        reading,
    )
    .unwrap();
    flag.store(false, Ordering::Relaxed);
    (engine, read)
}

#[test]
fn a_read_stopped_between_chunks_leaves_an_engine_that_reads_on_as_a_fresh_one() {
    // Chunks of 4: the prompt of 9 is read as 4, 4, 1; with a mark at 5, as 4, 1, 4. With saved points and without.
    let longer = [&TOKENS[..], &[7, 7]].concat();
    let parted = [&TOKENS[..5], &[7, 7, 7]].concat();
    let greedy = Chooser::greedy();
    for points in [8, 0] {
        let settings = EngineSettings {
            points,
            ..settings()
        };
        for mark in [None, Some(5)] {
            let chunks: &[usize] = if mark.is_some() {
                &[4, 1, 4]
            } else {
                &[4, 4, 1]
            };
            for after in 0..=chunks.len() {
                let what = format!("points {points}, mark {mark:?}, stopped after {after} steps");
                let (_, read) = stopped_read(settings.clone(), &TOKENS, mark, after);
                let stopped = after < chunks.len();
                let committed: usize = chunks[..after].iter().sum();
                assert_eq!(
                    read,
                    EngineRead {
                        reused: 0,
                        read: committed,
                        again: 0,
                        stopped,
                    },
                    "{what}"
                );
                for prompt in [&TOKENS[..], &longer, &parted] {
                    let (mut engine, _) = stopped_read(settings.clone(), &TOKENS, mark, after);
                    assert_eq!(
                        tokens_of(&choose_reply(&mut engine, prompt, &greedy, 3).1),
                        tokens_of(&fresh_reply(prompt, &greedy, 3)),
                        "{what}, then {prompt:?}"
                    );
                }
                // A conversation that parts at 5 goes on from where a stopped read is, up to the part; after a whole read, only
                // from the mark's saved point.
                if mark.is_some() {
                    let (mut engine, _) = stopped_read(settings.clone(), &TOKENS, mark, after);
                    let reused = choose_reply(&mut engine, &parted, &greedy, 0).0.reused;
                    let want = match (stopped, points) {
                        (true, _) => committed.min(5),
                        (false, 0) => 0,
                        (false, _) => 5,
                    };
                    assert_eq!(reused, want, "{what}");
                }
            }
        }
    }
}

#[test]
fn a_read_stopped_at_once_keeps_the_point_it_went_on_from() {
    // A saved point after 4 holds its pick; a read that goes on from it stops before its first chunk.
    let greedy = Chooser::greedy();
    let (mut engine, flag) = stopping_engine(settings(), usize::MAX);
    choose_reply(&mut engine, &TOKENS[..4], &greedy, 0);
    flag.store(true, Ordering::Relaxed);
    let reading = Reading {
        mark: None,
        stop: Some(&flag),
    };
    let read =
        TokenEngine::read_with(&mut engine, &TOKENS, &greedy, &Limit::None, reading).unwrap();
    assert_eq!((read.read, read.stopped), (0, true));
    flag.store(false, Ordering::Relaxed);
    for prompt in [&TOKENS[..4], &TOKENS[..]] {
        assert_eq!(
            tokens_of(&choose_reply(&mut engine, prompt, &greedy, 3).1),
            tokens_of(&fresh_reply(prompt, &greedy, 3)),
            "{prompt:?}"
        );
    }
}

#[test]
fn a_marked_read_saves_a_point_inside_it() {
    // A conversation whose next turn parts before the prompt's end reuses up to the mark.
    let mut engine = new_engine(settings());
    TokenEngine::read_with(
        &mut engine,
        &TOKENS[..8],
        &Chooser::greedy(),
        &Limit::None,
        Reading {
            mark: Some(5),
            stop: None,
        },
    )
    .unwrap();
    let parted = [&TOKENS[..5], &[7, 7, 7]].concat();
    let read = TokenEngine::read(&mut engine, &parted, &Chooser::greedy(), &Limit::None).unwrap();
    assert_eq!(
        read,
        EngineRead {
            reused: 5,
            read: 3,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(
        fresh_reply(&parted, &Chooser::greedy(), 3),
        choose_reply(&mut engine, &parted, &Chooser::greedy(), 3).1
    );
    // Without the mark, only the start is shared.
    let mut plain = new_engine(settings());
    TokenEngine::read(&mut plain, &TOKENS[..8], &Chooser::greedy(), &Limit::None).unwrap();
    assert_eq!(
        TokenEngine::read(&mut plain, &parted, &Chooser::greedy(), &Limit::None)
            .unwrap()
            .reused,
        0
    );
}

#[test]
fn limits_narrow_the_engine_s_picks() {
    let prompt = &TOKENS[..6];
    let best = by_hand(prompt, 0)[0];
    let greedy = Chooser::greedy();
    let limited = |engine: &mut Engine, limit: &Limit| {
        TokenEngine::read(engine, prompt, &greedy, limit).unwrap();
        TokenEngine::decode(engine, &greedy, limit).unwrap().token
    };
    let mut engine = new_engine(settings());
    assert_ne!(limited(&mut engine, &Limit::Banned(vec![best])), best);
    assert_eq!(limited(&mut engine, &Limit::Forced(best)), best);
    // The limit decode is given is the returned pick's: a held pick chosen under another is chosen again.
    TokenEngine::read(&mut engine, prompt, &greedy, &Limit::Forced(1)).unwrap();
    assert_eq!(
        TokenEngine::decode(&mut engine, &greedy, &Limit::Forced(2))
            .unwrap()
            .token,
        2
    );
    // A limit on a decoded pick; a forced id past the vocabulary fails.
    assert_eq!(
        TokenEngine::decode(&mut engine, &greedy, &Limit::Allowed(vec![0]))
            .unwrap()
            .token,
        0
    );
    let past = Limit::Forced(u32::try_from(VOCAB).unwrap());
    assert_matches!(
        TokenEngine::decode(&mut engine, &greedy, &past),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn penalties_count_only_the_reply_whatever_reads_the_prompt() {
    // A prompt whose greedy first pick is already in it: counting any prompt id would penalize that pick.
    let (prompt, first) = (2..TOKENS.len())
        .flat_map(|end| (0..end).map(move |start| &TOKENS[start..end]))
        .map(|prompt| (prompt, by_hand(prompt, 0)[0]))
        .find(|(prompt, first)| prompt.len() > 2 && prompt.contains(first))
        .expect("a prompt that holds its first pick");
    let penalized = Chooser {
        penalties: Penalties {
            presence: 100.0,
            frequency: 0.0,
        },
        reply_from: prompt.len(),
        ..Chooser::greedy()
    };
    for chunk in [1, 2, 3, 9] {
        let mut engine = new_engine(EngineSettings {
            chunk,
            ..settings()
        });
        assert_eq!(
            choose_reply(&mut engine, prompt, &penalized, 1).1[0].token,
            first,
            "chunk {chunk}"
        );
        // Again from the kept point, and from a marked read whose mark is inside the prompt.
        assert_eq!(
            choose_reply(&mut engine, prompt, &penalized, 1).1[0].token,
            first,
            "chunk {chunk}, reused"
        );
        let mut marked = new_engine(EngineSettings {
            chunk,
            ..settings()
        });
        TokenEngine::read_with(
            &mut marked,
            prompt,
            &penalized,
            &Limit::None,
            Reading {
                mark: Some(prompt.len() - 1),
                stop: None,
            },
        )
        .unwrap();
        assert_eq!(
            TokenEngine::decode(&mut marked, &penalized, &Limit::None)
                .unwrap()
                .token,
            first,
            "chunk {chunk}, marked"
        );
    }
}

/// A slot that chooses on the device as the backend does, or gives `outcome` for every row; and counts its choices.
#[derive(Clone, Default)]
struct Gives {
    outcome: Option<Outcome>,
    chose: Arc<AtomicUsize>,
}

impl Gives {
    fn outcome(outcome: Outcome) -> Self {
        Self {
            outcome: Some(outcome),
            ..Self::default()
        }
    }

    fn chose(&self) -> usize {
        self.chose.load(Ordering::Relaxed)
    }
}

impl<B: ChooseTokens> ChoosingOn<B> for Gives {
    fn chooses(&self, backend: &B, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        backend.chooses(chooser, dtype, width)
    }

    fn choose(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        width: usize,
        scores: &B::Buffer,
        choosing: Choosing<'_>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.chose.fetch_add(1, Ordering::Relaxed);
        match self.outcome {
            None => backend.choose_tokens(batch, dtype, width, scores, choosing, out),
            Some(outcome) => {
                let bytes: Vec<u8> = outcome
                    .words()
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                rheon_core::BufferWriter::write(&out.writer(), 0, &bytes)
            }
        }
    }
}

type ChoosingEngine = rheon_sched_single::Engine<
    Backend,
    Model,
    (),
    <Backend as rheon_core::Backend>::Queue,
    (),
    Gives,
>;

/// An engine over the tiny model, choosing by `on`.
fn choosing_engine(chunk: usize, on: &Gives) -> ChoosingEngine {
    new_engine(EngineSettings {
        chunk,
        ..settings()
    })
    .choosing(on.clone())
}

fn penalized_sampler(seed: u64) -> Chooser {
    Chooser {
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.25,
        },
        ..sampler(seed)
    }
}

#[test]
fn choices_on_the_device_are_the_host_s() {
    let prompt = &TOKENS[..6];
    let penalized = Chooser {
        penalties: Penalties {
            presence: 2.0,
            frequency: 0.5,
        },
        reply_from: 6,
        ..Chooser::greedy()
    };
    let top = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.7,
            top_k: Some(3),
            top_p: 0.9,
            min_p: 0.05,
            seed: 11,
        }),
        reply_from: 6,
        ..Chooser::greedy()
    };
    for chooser in [sampler(7), penalized, penalized_sampler(5), top] {
        let want = fresh_reply(prompt, &chooser, 6);
        for chunk in [1, 2, 5, 9] {
            let on = Gives::default();
            let mut engine = choosing_engine(chunk, &on);
            assert_eq!(
                choose_reply(&mut engine, prompt, &chooser, 6).1,
                want,
                "{chooser:?}, chunk {chunk}"
            );
            // The prompt's pick, returned first, and each one after it.
            assert_eq!(on.chose(), 6, "{chooser:?}, chunk {chunk}");
        }
        // Resumed from the reply so far.
        let mut engine = choosing_engine(4, &Gives::default());
        let first = choose_reply(&mut engine, prompt, &chooser, 3).1;
        let resumed = [prompt, &tokens_of(&first)].concat();
        let (_, rest) = choose_reply(&mut engine, &resumed, &chooser, 3);
        assert_eq!([first, rest].concat(), want, "{chooser:?}, resumed");
    }
    // A guessing model, whose rounds decide in the step: the choice is read at the landing.
    let on = Gives::default();
    let mut guessing = engine_of(guessing_model()).choosing(on.clone());
    let mut plain = engine_of(not_guessing_model());
    assert_eq!(
        choose_reply(&mut guessing, &TOKENS, &penalized_sampler(3), 6).1,
        choose_reply(&mut plain, &TOKENS, &penalized_sampler(3), 6).1
    );
    assert!(on.chose() > 0);
}

#[test]
fn plain_greedy_limits_and_log_probabilities_are_not_chosen_on_the_device() {
    let prompt = &TOKENS[..6];
    let on = Gives::default();
    let mut engine = choosing_engine(4, &on);
    let logprobs = Chooser {
        logprobs: Some(2),
        ..sampler(2)
    };
    assert_eq!(
        choose_reply(&mut engine, prompt, &Chooser::greedy(), 3).1,
        fresh_reply(prompt, &Chooser::greedy(), 3)
    );
    assert_eq!(
        choose_reply(&mut engine, prompt, &logprobs, 3).1,
        fresh_reply(prompt, &logprobs, 3)
    );
    TokenEngine::read(&mut engine, prompt, &sampler(2), &Limit::Banned(vec![0])).unwrap();
    TokenEngine::decode(&mut engine, &sampler(2), &Limit::Allowed(vec![1, 2])).unwrap();
    assert_eq!(on.chose(), 0);
}

#[test]
fn a_held_pick_chosen_on_the_device_is_chosen_again_by_reading_again() {
    let prompt = &TOKENS[..6];
    let mut engine = choosing_engine(4, &Gives::default());
    choose_reply(&mut engine, prompt, &sampler(1), 2);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    assert!(read.again > 0, "{read:?}");
    assert_eq!(picks, fresh_reply(prompt, &sampler(2), 4));
}

#[test]
fn a_row_the_device_leaves_to_the_host_is_chosen_there_and_kept() {
    let prompt = &TOKENS[..6];
    let on = Gives::outcome(Outcome::OnHost);
    let mut engine = choosing_engine(4, &on);
    assert_eq!(
        choose_reply(&mut engine, prompt, &sampler(1), 4).1,
        fresh_reply(prompt, &sampler(1), 4)
    );
    assert_eq!(on.chose(), 4);
    assert_eq!(engine.device_choices(), [4, 4]);
    // A changed seed at the prompt's point: chosen again from the row read for the host, nothing read again.
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    assert_eq!(
        read,
        EngineRead {
            reused: 6,
            read: 0,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(picks, fresh_reply(prompt, &sampler(2), 4));
    // At the landing of a round that decides in the step.
    let mut guessing = engine_of(guessing_model()).choosing(Gives::outcome(Outcome::OnHost));
    let mut plain = engine_of(not_guessing_model());
    assert_eq!(
        choose_reply(&mut guessing, &TOKENS, &sampler(3), 6).1,
        choose_reply(&mut plain, &TOKENS, &sampler(3), 6).1
    );
}

#[test]
fn what_the_device_s_choice_gives_is_checked() {
    let prompt = &TOKENS[..6];
    for outcome in [
        Outcome::NotNumbers,
        Outcome::NothingLeft,
        Outcome::Pick(u32::try_from(VOCAB).unwrap()),
    ] {
        let mut engine = choosing_engine(4, &Gives::outcome(outcome));
        assert_matches!(
            TokenEngine::read(&mut engine, prompt, &sampler(1), &Limit::None),
            Err(Error::Shape(_)),
            "{outcome:?}"
        );
        // At a landing that decides in the step, before what follows is bound.
        let mut guessing = engine_of(guessing_model()).choosing(Gives::outcome(outcome));
        TokenEngine::read(&mut guessing, &TOKENS, &Chooser::greedy(), &Limit::None).unwrap();
        TokenEngine::decode(&mut guessing, &Chooser::greedy(), &Limit::None).unwrap();
        assert_matches!(
            TokenEngine::decode(&mut guessing, &sampler(1), &Limit::None),
            Err(Error::Shape(_)),
            "{outcome:?}, at a landing"
        );
    }
}

#[test]
fn a_follow_up_reads_only_what_it_adds() {
    let prompt = &TOKENS[..5];
    let mut engine = new_engine(settings());
    engine.read(prompt).unwrap();
    let pick = engine.decode().unwrap();
    // The same prompt again reads nothing, and its pick comes again.
    assert_eq!(
        engine.read(prompt).unwrap(),
        EngineRead {
            reused: 5,
            read: 0,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(engine.decode().unwrap(), pick);
    // The pick, read with a tool's output.
    let follow = [prompt, &[pick], &[7, 2]].concat();
    assert_eq!(
        engine.read(&follow).unwrap(),
        EngineRead {
            reused: 5,
            read: 3,
            again: 0,
            stopped: false,
        }
    );
    let mut fresh = new_engine(settings());
    fresh.read(&follow).unwrap();
    for _ in 0..3 {
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
    // Another token in place of the pick.
    let other = (pick + 1) % u32::try_from(VOCAB).unwrap();
    let changed = [prompt, &[other]].concat();
    assert_eq!(
        engine.read(&changed).unwrap(),
        EngineRead {
            reused: 5,
            read: 1,
            again: 0,
            stopped: false,
        }
    );
    let mut fresh = new_engine(settings());
    fresh.read(&changed).unwrap();
    assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
}

#[test]
fn a_given_draft_keeps_what_the_model_agrees_with() {
    let prompt = &TOKENS[..5];
    let want = by_hand(prompt, 4);
    let mut engine = new_engine(settings());
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), want[0]);
    // One right, then one wrong: the model's own in its place.
    let wrong = (want[2] + 1) % u32::try_from(VOCAB).unwrap();
    assert_eq!(engine.check(&[want[1], wrong]).unwrap(), want[1..3]);
    assert_eq!(engine.tokens(), [prompt, &want[..2]].concat());
    assert_eq!(engine.held(), Held::Returned(want[2]));
    // All right.
    assert_eq!(engine.check(&[want[3]]).unwrap(), want[3..5]);
    assert_eq!(engine.decode().unwrap(), by_hand(prompt, 5)[5]);
}

#[test]
fn an_end_token_is_returned_once_and_a_tool_goes_on_after_it() {
    let prompt = &TOKENS[..5];
    let end = by_hand(prompt, 0)[0];
    let mut engine = new_engine(EngineSettings {
        ends: Some(vec![end]),
        ..settings()
    });
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), end);
    assert_matches!(engine.decode(), Err(Error::InvalidConfig(_)));
    let tool = [prompt, &[end], &[4, 4]].concat();
    assert_eq!(
        engine.read(&tool).unwrap(),
        EngineRead {
            reused: 5,
            read: 3,
            again: 0,
            stopped: false,
        }
    );
    let mut fresh = new_engine(settings());
    fresh.read(&tool).unwrap();
    assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
}

#[test]
fn the_least_recently_used_point_goes_first() {
    let (first, second) = (&TOKENS[..4], &TOKENS[4..8]);
    let mut engine = new_engine(EngineSettings {
        points: 1,
        ..settings()
    });
    engine.read(first).unwrap();
    engine.read(second).unwrap();
    assert_eq!(
        engine.read(first).unwrap(),
        EngineRead {
            reused: 0,
            read: 4,
            again: 0,
            stopped: false,
        }
    );
    // A marked start is kept like any point.
    engine.mark();
    engine.read(second).unwrap();
    let longer = [first, &[1]].concat();
    assert_eq!(
        engine.read(&longer).unwrap(),
        EngineRead {
            reused: 0,
            read: 5,
            again: 0,
            stopped: false,
        }
    );
}

#[test]
fn a_reset_reuses_saved_points_and_marks_keep_what_is_held() {
    let prompt = &TOKENS[..5];
    let mut engine = new_engine(settings());
    engine.read(prompt).unwrap();
    let pick = engine.decode().unwrap();
    // Marked after the pick was returned: a point of its own, beside the prompt's end where it wasn't.
    engine.mark();
    engine.reset().unwrap();
    assert_eq!(
        engine.read(prompt).unwrap(),
        EngineRead {
            reused: 5,
            read: 0,
            again: 0,
            stopped: false,
        }
    );
    assert_eq!(engine.held(), Held::Ready(pick));
    assert_eq!(engine.decode().unwrap(), pick);
    // Nothing more to read changes nothing.
    rheon_core::EngineApi::prefill(&mut engine, &[]).unwrap();
    assert_eq!(
        (engine.tokens(), engine.held()),
        (prompt, Held::Returned(pick))
    );
    rheon_core::EngineApi::prefill(&mut engine, &[3]).unwrap();
    assert_eq!(engine.tokens(), [prompt, &[pick, 3]].concat());
}

type SharedModel = Glm5<Backend, Preset<Dense>, Arc<Store>>;
/// An engine whose experts are split between ranks, asked over links `L`, its replies coming back as `M` says.
type SplitEngine<L = Requester, G = (), M = Copied> = rheon_sched_single::Engine<
    Backend,
    SharedModel,
    ExpertParallel<Backend, Routed, L, Arc<Store>, G, M>,
    <Backend as rheon_core::Backend>::Queue,
>;

/// How serving ranks behave.
#[derive(Clone, Copy, Default)]
struct How {
    /// Replies wait, the more the lower the rank, so they come back in reverse order.
    late: bool,
    /// Each rank fails its first request.
    fail_first: bool,
}

/// A serving rank: answers only for the experts that the placement gives it.
struct Serving {
    link: Server,
    rank: u16,
    placement: Placement,
    delay: Duration,
    fail_first: AtomicBool,
}

impl Serves for Serving {
    type Request = <Server as Serves>::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        let Some(request) = self.link.next(until)? else {
            return Ok(None);
        };
        let asked =
            rheon_parallel_expert::unpack(rheon_transport::Request::bytes(&request)).unwrap();
        let theirs = |&(_, expert): &(_, u16)| {
            let key = ExpertKey {
                layer: asked.layer,
                expert,
            };
            self.placement.owner(key) != self.rank
        };
        if asked.picks.picks.iter().any(theirs) {
            self.link.fail(request, "an expert of another rank")?;
            return Err(Error::InvalidConfig("an expert of another rank".into()));
        }
        Ok(Some(request))
    }

    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()> {
        thread::sleep(self.delay);
        if self.fail_first.swap(false, Ordering::Relaxed) {
            return self.link.fail(request, "on purpose");
        }
        self.link.reply(request, reply)
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        self.link.fail(request, why)
    }
}

/// An engine on rank 0 that asks ranks `1..ranks` for the experts `placement` gives them. Each serving rank has its own store, and
/// returns how many requests it answered.
fn split_engine(
    ranks: u16,
    placement: &Placement,
    how: How,
) -> (SplitEngine, Vec<thread::JoinHandle<usize>>) {
    let (links, servers) = serving(ranks, placement, how);
    (engine_asking(placement, links), servers)
}

/// Ranks `1..ranks`, each serving the experts `placement` gives it from a store of its own: the links to ask them over, and each's
/// count of requests it answered.
fn serving(
    ranks: u16,
    placement: &Placement,
    how: How,
) -> (BTreeMap<u16, Requester>, Vec<thread::JoinHandle<usize>>) {
    (1..ranks)
        .map(|rank| {
            let (requester, link) = rheon_transport_inproc::link();
            let late = if how.late { ranks - rank } else { 0 };
            let serving = Serving {
                link,
                rank,
                placement: placement.clone(),
                delay: Duration::from_millis(2 * u64::from(late)),
                fail_first: AtomicBool::new(how.fail_first),
            };
            let server = thread::spawn(move || {
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                let (catalog, store) = (catalog(), experts());
                rheon_parallel_expert::serve(&serving, &backend, &queue, &catalog, &store).unwrap()
            });
            ((rank, requester), server)
        })
        .unzip()
}

/// An engine on rank 0 that asks the other ranks for the experts `placement` gives them, over `links`.
fn engine_asking<L: Requests + 'static>(
    placement: &Placement,
    links: BTreeMap<u16, L>,
) -> SplitEngine<L> {
    engine_guessing(placement, links, |_| ())
}

/// The same, telling the guesser that `guesses` makes of its store what each layer asked for and saw.
fn engine_guessing<L: Requests + 'static, G: Guesses + 'static>(
    placement: &Placement,
    links: BTreeMap<u16, L>,
    guesses: impl FnOnce(Arc<Store>) -> G,
) -> SplitEngine<L, G> {
    engine_exchanging(placement, links, guesses)
}

/// The same, its replies coming back as `M` says.
fn engine_exchanging<L: Requests + 'static, G: Guesses + 'static, M: Exchange<Backend, L>>(
    placement: &Placement,
    links: BTreeMap<u16, L>,
    guesses: impl FnOnce(Arc<Store>) -> G,
) -> SplitEngine<L, G, M> {
    let backend = Arc::new(Backend::new());
    let config = config(DType::F32);
    let store = Arc::new(experts());
    let model = Glm5::load(
        Arc::clone(&backend),
        config.clone(),
        &Dense,
        &Weights::new(),
        catalog_of(&config),
        Arc::clone(&store),
        &Coverage::default(),
    )
    .unwrap();
    let guesses = guesses(Arc::clone(&store));
    let pass = ExpertParallel::exchanging(Arc::clone(&backend), placement.clone(), links, store)
        .guessing(guesses);
    let state = model.state().unwrap();
    let queue = backend.new_queue().unwrap();
    rheon_sched_single::Engine::new(backend, model, config, state, queue, pass, settings(), ())
        .unwrap()
}

/// Every expert of every layer where `rule` says.
fn placed(rule: impl Fn(ExpertKey) -> u16) -> Placement {
    let layers = config_reads_layers(&catalog());
    let layers = layers
        .into_iter()
        .map(|layer| (layer, usize::from(EXPERTS)));
    Placement::by_rule(0, layers, rule)
}

/// What a conversation needs of an engine, of either kind.
trait Talks {
    fn read(&mut self, tokens: &[u32]) -> Result<EngineRead>;
    fn decode(&mut self) -> Result<u32>;
}

impl Talks for Engine {
    fn read(&mut self, tokens: &[u32]) -> Result<EngineRead> {
        Self::read(self, tokens)
    }

    fn decode(&mut self) -> Result<u32> {
        Self::decode(self)
    }
}

impl<L: Requests + 'static, G: Guesses + 'static, M: Exchange<Backend, L>> Talks
    for SplitEngine<L, G, M>
{
    fn read(&mut self, tokens: &[u32]) -> Result<EngineRead> {
        Self::read(self, tokens)
    }

    fn decode(&mut self) -> Result<u32> {
        Self::decode(self)
    }
}

/// The picks of reading a prompt of three chunks and decoding, then of a follow-up and more decoding.
fn conversation(engine: &mut impl Talks) -> Vec<u32> {
    engine.read(&TOKENS).unwrap();
    let mut picks: Vec<u32> = (0..3).map(|_| engine.decode().unwrap()).collect();
    let follow = [&TOKENS[..], &picks, &[7, 2]].concat();
    engine.read(&follow).unwrap();
    picks.extend((0..3).map(|_| engine.decode().unwrap()));
    picks
}

/// How many requests each serving rank answered, once `engine` is gone.
fn answered(engine: SplitEngine, servers: Vec<thread::JoinHandle<usize>>) -> Vec<usize> {
    drop(engine);
    servers.into_iter().map(|s| s.join().unwrap()).collect()
}

#[test]
fn experts_split_between_ranks_give_the_single_ranks_tokens() {
    type Rule = fn(u16, ExpertKey) -> u16;
    let want = conversation(&mut new_engine(settings()));
    let cases: [(&str, Rule, &[u16]); 5] = [
        ("all here", |_, _| 0, &[2]),
        ("all on one other", |_, _| 1, &[2, 3]),
        ("by expert", |ranks, key| key.expert % ranks, &[2, 3, 4]),
        // Rank 2 has a link but none of the experts.
        ("one with none", |_, key| key.expert % 2, &[3]),
        (
            "by layer",
            |ranks, key| (key.layer + key.expert / 2) % ranks,
            &[2, 4],
        ),
    ];
    let layers = config_reads_layers(&catalog());
    for (name, rule, ranks) in cases {
        for &ranks in ranks {
            let placement = placed(|key| rule(ranks, key));
            let (mut engine, servers) = split_engine(ranks, &placement, How::default());
            assert_eq!(conversation(&mut engine), want, "{name}, {ranks} ranks");
            // A rank without experts is never asked; those with some are, together.
            let owns = |rank| {
                let of = |&layer: &u16| {
                    (0..EXPERTS).any(|expert| rule(ranks, ExpertKey { layer, expert }) == rank)
                };
                layers.iter().any(of)
            };
            let answered = answered(engine, servers);
            for (rank, &count) in (1..).zip(&answered) {
                assert!(
                    owns(rank) || count == 0,
                    "{name}, {ranks} ranks, rank {rank}"
                );
            }
            let peers_own = (1..ranks).any(owns);
            assert_eq!(
                answered.iter().sum::<usize>() > 0,
                peers_own,
                "{name}, {ranks} ranks"
            );
        }
    }
}

#[test]
fn replies_that_come_late_are_waited_for() {
    let want = conversation(&mut new_engine(settings()));
    let (mut engine, servers) = split_engine(
        3,
        &placed(|key| key.expert % 3),
        How {
            late: true,
            ..How::default()
        },
    );
    assert_eq!(conversation(&mut engine), want);
    assert!(answered(engine, servers).iter().all(|&n| n > 0));
}

#[test]
fn a_failed_reply_fails_the_read_and_a_retry_gives_the_same() {
    let want = conversation(&mut new_engine(settings()));
    let (mut engine, servers) = split_engine(
        2,
        &placed(|key| key.expert % 2),
        How {
            fail_first: true,
            ..How::default()
        },
    );
    assert_matches!(engine.read(&TOKENS), Err(_));
    assert_eq!(engine.tokens(), [] as [u32; 0]);
    assert_eq!(conversation(&mut engine), want);
    drop(answered(engine, servers));
}

/// A link whose every call fails, or one that works.
enum Link {
    Broken,
    Working(Requester),
}

impl Requests for Link {
    type Ticket = <Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        match self {
            Self::Broken => Err(Error::Backend("broken".into())),
            Self::Working(link) => link.submit(tag, request, reply, until),
        }
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        match self {
            Self::Broken => Err(Error::Backend("broken".into())),
            Self::Working(link) => link.wait(ticket, into, until),
        }
    }

    fn stop(&self) -> Result<()> {
        match self {
            Self::Broken => Err(Error::Backend("broken".into())),
            Self::Working(link) => link.stop(),
        }
    }
}

#[test]
fn stopping_tells_every_rank_after_one_fails() {
    let (requester, server) = rheon_transport_inproc::link();
    let links = BTreeMap::from([(1, Link::Broken), (2, Link::Working(requester))]);
    let backend = Arc::new(Backend::new());
    let pass: ExpertParallel<Backend, Routed, Link, ()> =
        ExpertParallel::new(backend, Placement::default(), links, ());
    assert_matches!(pass.stop(), Err(Error::Backend(_)));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_matches!(server.next(Some(soon)), Ok(None));
}

#[test]
fn experts_split_over_jaccl_links_give_the_single_ranks_tokens() {
    let want = conversation(&mut new_engine(settings()));
    // One channel, and a small one besides.
    for small in [None, Some([1, 1])] {
        let slots = rheon_transport_jaccl::Slots { large: 2, small };
        let (asks, serves) = rheon_transport_jaccl::in_process(slots).unwrap();
        let asks = Arc::new(asks);
        let serving = thread::spawn(move || {
            let backend = Backend::new();
            let queue = backend.new_queue().unwrap();
            let (catalog, store) = (catalog(), experts());
            rheon_parallel_expert::serve(&serves, &backend, &queue, &catalog, &store).unwrap()
        });
        let placement = placed(|key| key.expert % 2);
        let mut engine = engine_asking(&placement, BTreeMap::from([(1, Arc::clone(&asks))]));
        assert_eq!(conversation(&mut engine), want, "{small:?}");
        asks.stop().unwrap();
        assert!(serving.join().unwrap() > 0);
    }
}

/// An engine over `model`, reading prompts in chunks of 4.
fn engine_of(model: Model) -> Engine {
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = Backend::new().new_queue().unwrap();
    let backend = Arc::new(Backend::new());
    rheon_sched_single::Engine::new(backend, model, config, state, queue, (), settings(), ())
        .unwrap()
}

/// The guessing model's, without its guessing.
fn not_guessing_model() -> Model {
    model_of(drafting(DType::F32).with_profile(Profile::Native))
}

/// The picks of a conversation, and how many of the model's own guesses were checked and how many were right.
fn guessed_conversation(engine: &mut Engine) -> (Vec<u32>, [usize; 2]) {
    let mut counts = [0, 0];
    let mut decode = |engine: &mut Engine| {
        let guess = engine.guess();
        let pick = engine.decode().unwrap();
        counts[0] += usize::from(guess.is_some());
        counts[1] += usize::from(guess.is_some() && guess == Some(pick));
        pick
    };
    engine.read(&TOKENS).unwrap();
    let mut picks: Vec<u32> = (0..6).map(|_| decode(engine)).collect();
    let follow = [&TOKENS[..], &picks, &[7, 2]].concat();
    engine.read(&follow).unwrap();
    picks.extend((0..6).map(|_| decode(engine)));
    (picks, counts)
}

#[test]
fn an_engine_whose_model_guesses_gives_the_tokens_of_one_that_doesnt() {
    let (want, none) = guessed_conversation(&mut engine_of(not_guessing_model()));
    assert_eq!(none, [0, 0]);
    let (got, [checked, right]) = guessed_conversation(&mut engine_of(guessing_model()));
    assert_eq!(got, want);
    assert!(checked > 0, "no guess was checked");
    assert!(right <= checked);
}

#[test]
fn a_point_whose_state_pairs_its_pick_goes_on_only_with_that_pick() {
    let prompt = &TOKENS[..5];
    // The model's picks after the prompt, from one that doesn't guess.
    let mut plain = engine_of(not_guessing_model());
    plain.read(prompt).unwrap();
    let [first, second] = [(); 2].map(|()| plain.decode().unwrap());
    let mut engine = engine_of(guessing_model());
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), first);
    // A right draft: the round decides in the step, and pairs the pick after it in the model's state.
    let kept = engine.check(&[second]).unwrap();
    assert_eq!(kept[0], second);
    let after = *kept.last().unwrap();
    // Another token in place of that pick: read again from the prompt's point, whose last row waits; then the same as a fresh read,
    // picks and guesses alike.
    let other = (after + 1) % u32::try_from(VOCAB).unwrap();
    let changed = [prompt, &[first, second, other]].concat();
    assert_eq!(
        engine.read(&changed).unwrap(),
        EngineRead {
            reused: 5,
            read: 3,
            again: 0,
            stopped: false,
        }
    );
    let mut fresh = engine_of(guessing_model());
    fresh.read(&changed).unwrap();
    for _ in 0..4 {
        assert_eq!(engine.guess(), fresh.guess());
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
}

/// Guesses of the experts that `rank` runs by `placement`, for `store`: all of the next layer's, so that each rank has some.
fn lookahead(
    store: Arc<Store>,
    placement: &Placement,
    rank: u16,
) -> Arc<rheon_predict::Lookahead<Backend, Store>> {
    let routers = rheon_arch_glm5::routers(&config(DType::F32), &Weights::new()).unwrap();
    let gates = routers
        .into_iter()
        .map(|(layer, router)| {
            (
                layer,
                rheon_predict::Gate::<Sigmoid, Best>::new(
                    router.weight,
                    router.bias.len(),
                    DType::F32,
                    router.bias,
                )
                .unwrap(),
            )
        })
        .collect();
    let far = rheon_predict::Far {
        counts: vec![usize::from(EXPERTS)],
        per_row: false,
        every_row: true,
        many: 128,
        keep_late: true,
        measure: None,
    };
    let placement = placement.clone();
    let owns = move |key| placement.owner(key) == rank;
    Arc::new(rheon_predict::Lookahead::new(store, gates, far, owns).unwrap())
}

#[test]
fn experts_guessed_ahead_on_both_ranks_change_no_tokens() {
    let want = conversation(&mut new_engine(settings()));
    let placement = placed(|key| key.expert % 2);
    let (asks, serves) = rheon_transport_inproc::link();
    let theirs = placement.clone();
    let serving = thread::spawn(move || {
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        let store = Arc::new(experts());
        let guesses = lookahead(Arc::clone(&store), &theirs, 1);
        let with = (None, &guesses);
        let catalog = catalog();
        rheon_parallel_expert::serve_with(&serves, (&backend, &queue), &catalog, &*store, with)
            .unwrap();
        guesses.counts()
    });
    let mut ours = None;
    let guessing = |store| {
        let guesses = lookahead(store, &placement, 0);
        ours = Some(Arc::clone(&guesses));
        guesses
    };
    let mut engine = engine_guessing(&placement, BTreeMap::from([(1, asks)]), guessing);
    assert_eq!(conversation(&mut engine), want);
    drop(engine);
    let [lead, helper] = [ours.unwrap().counts(), serving.join().unwrap()];
    assert!(lead[0] > 0 && helper[0] > 0, "{lead:?} {helper:?}");
}

#[test]
fn a_dropped_pick_after_a_right_guess_reads_again_only_that_round() {
    let mut engine = engine_of(guessing_model());
    engine.read(&TOKENS).unwrap();
    // Until a round's guess is right: its second pick is held, and paired in the model's state.
    let mut said = vec![engine.decode().unwrap()];
    while !matches!(engine.held(), Held::Ready(_)) {
        said.push(engine.decode().unwrap());
        assert!(said.len() < 40, "no guess was right");
    }
    let Held::Ready(held) = engine.held() else {
        unreachable!()
    };
    // The caller stops before that pick, and goes on with another token: the round's start is gone on from, not the prompt's.
    let other = (held + 1) % u32::try_from(VOCAB).unwrap();
    let changed = [&TOKENS[..], &said, &[other]].concat();
    let read = engine.read(&changed).unwrap();
    assert_eq!(read.read, 3, "{read:?}");
    let mut fresh = engine_of(guessing_model());
    fresh.read(&changed).unwrap();
    for _ in 0..4 {
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
}

/// A guesser of experts.
type Guessing = Arc<rheon_predict::Lookahead<Backend, Store>>;

/// An engine of the made-up model with its extra layer on rank 0, its experts split by `placement` over `links` and guessed ahead;
/// and its guesser.
fn drafting_split<L: Requests + 'static>(
    placement: &Placement,
    links: BTreeMap<u16, L>,
) -> (SplitEngine<L, Guessing>, Guessing) {
    let backend = Arc::new(Backend::new());
    let config = drafting(DType::F32).with_profile(Profile::Native);
    // With the extra layer's experts, which run here.
    let slots = u32::from(EXPERTS) * 3 / 2;
    let reader = SourceReader::new(catalog_of(&config), Weights::new());
    let store = Arc::new(OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap());
    let model: SharedModel = Glm5::load(
        Arc::clone(&backend),
        config.clone(),
        &Dense,
        &Weights::new(),
        catalog_of(&config),
        Arc::clone(&store),
        &Coverage::default(),
    )
    .unwrap()
    .with_drafts(&Dense, &Weights::new(), &Coverage::default())
    .unwrap();
    let config = model.config().clone();
    let guesses = lookahead(Arc::clone(&store), placement, 0);
    let pass = ExpertParallel::new(Arc::clone(&backend), placement.clone(), links, store)
        .guessing(Arc::clone(&guesses));
    let state = model.state().unwrap();
    let queue = backend.new_queue().unwrap();
    let engine =
        rheon_sched_single::Engine::new(backend, model, config, state, queue, pass, settings(), ())
            .unwrap();
    (engine, guesses)
}

#[test]
fn both_guesses_on_both_ranks_change_no_tokens() {
    let want = conversation(&mut engine_of(not_guessing_model()));
    let placement = placed(|key| key.expert % 2);
    let (asks, serves) = rheon_transport_inproc::link();
    let theirs = placement.clone();
    let serving = thread::spawn(move || {
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        let store = Arc::new(experts());
        let guesses = lookahead(Arc::clone(&store), &theirs, 1);
        let catalog = catalog_of(&drafting(DType::F32).with_profile(Profile::Native));
        let with = (None, &guesses);
        rheon_parallel_expert::serve_with(&serves, (&backend, &queue), &catalog, &*store, with)
            .unwrap()
    });
    let (mut engine, _) = drafting_split(&placement, BTreeMap::from([(1, asks)]));
    assert_eq!(conversation(&mut engine), want);
    drop(engine);
    assert!(serving.join().unwrap() > 0);
}

/// One host alone is one rank, with no links: guessing experts there changes no tokens, through prompts, decoding and checks of the
/// model's own guesses.
#[test]
fn both_guesses_on_one_rank_change_no_tokens() {
    let want = conversation(&mut engine_of(not_guessing_model()));
    let (mut engine, guesses) = drafting_split(&placed(|_| 0), BTreeMap::<u16, Requester>::new());
    assert_eq!(conversation(&mut engine), want);
    assert!(guesses.counts()[0] > 0);
}

#[test]
fn one_rank_without_a_guesser_plans_as_the_plain_engine() {
    let plain = new_engine(settings());
    let alone = engine_guessing(&placed(|_| 0), BTreeMap::<u16, Requester>::new(), |_| {
        None::<Guessing>
    });
    for shape in [
        StepShape::Prefill { tokens: 4 },
        StepShape::Decode { sequences: 1 },
    ] {
        let landings = |scored| [plain.landings(shape, scored), alone.landings(shape, scored)];
        let [want, got] = landings(Scored::Every).map(Result::unwrap);
        assert_eq!(got, want, "{shape:?}");
    }
}

/// A layer, a row its router saw, and what that row picked.
type Pair = (u16, Vec<f32>, Vec<u16>);

/// What each layer's router saw and picked, row by row, on the rank that routes: a layer's picks come before its rows.
#[derive(Default)]
struct Heard {
    picked: Mutex<BTreeMap<u16, Vec<Vec<u16>>>>,
    pairs: Mutex<Vec<Pair>>,
}

impl Guesses for Heard {
    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        let picked = self.picked.lock().unwrap().remove(&layer).unwrap();
        let width = x.len() / dtype.size_bytes() / rows;
        let view = TensorView::new(TensorDesc::new(dtype, [rows, width]), x).unwrap();
        let values = view.to_f32s().unwrap();
        let rows = values.chunks_exact(width).zip(picked);
        let mut pairs = self.pairs.lock().unwrap();
        pairs.extend(rows.map(|(row, picks)| (layer, row.to_vec(), picks)));
    }

    fn picked(&self, layer: u16, route: &rheon_core::Routing) {
        let rows = route.rows.iter().map(|row| row.ids.clone()).collect();
        self.picked.lock().unwrap().insert(layer, rows);
    }
}

#[test]
fn each_layers_gate_picks_what_its_route_picks() {
    let heard = Arc::new(Heard::default());
    let told = Arc::clone(&heard);
    let mut engine = engine_guessing(&placed(|_| 0), BTreeMap::<u16, Requester>::new(), |_| told);
    conversation(&mut engine);
    let config = config(DType::F32);
    let top = config.router.top;
    let routers = rheon_arch_glm5::routers(&config, &Weights::new()).unwrap();
    let pairs = heard.pairs.lock().unwrap();
    assert!(!pairs.is_empty());
    for (layer, row, picks) in pairs.iter() {
        let router = &routers[layer];
        let gate = rheon_predict::Gate::<Sigmoid, Best>::new(
            router.weight.clone(),
            router.bias.len(),
            DType::F32,
            router.bias.clone(),
        )
        .unwrap();
        let mut guessed = gate.best(row, top);
        let mut picks = picks.clone();
        guessed.sort_unstable();
        picks.sort_unstable();
        assert_eq!(guessed, picks, "layer {layer}");
    }
}

/// Slots of the small channel that every decoded and prompt exchange of the made-up model fits.
const SMALL_SLOTS: rheon_transport_jaccl::Slots = rheon_transport_jaccl::Slots {
    large: 2,
    small: Some([1, 1]),
};

type ZeroLink = Arc<
    rheon_transport_jaccl::Link<
        jaccl_rs::fake::FakeLink,
        rheon_transport_jaccl::Zero<Backend, jaccl_rs::fake::FakeLink>,
    >,
>;

/// Links without copies to `ranks - 1` serving ranks, each answering on its own thread, reading requests where they landed.
fn zero_copy_ranks(ranks: u16) -> (BTreeMap<u16, ZeroLink>, Vec<thread::JoinHandle<u64>>) {
    (1..ranks)
        .map(|rank| {
            let pins = Arc::new(Backend::new());
            let (asks, answering) =
                rheon_transport_jaccl::in_process_zero_copy(SMALL_SLOTS, [Arc::clone(&pins), pins])
                    .unwrap();
            let server = thread::spawn(move || {
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                let (catalog, store) = (catalog(), experts());
                let on = (&backend, &queue);
                rheon_parallel_expert::serve_in_place(
                    &answering,
                    on,
                    &catalog,
                    &store,
                    (None, &()),
                )
                .unwrap();
                answering.counts().unwrap().in_place.load(Ordering::Relaxed)
            });
            ((rank, Arc::new(asks)), server)
        })
        .unzip()
}

#[test]
fn replies_that_land_give_the_single_ranks_tokens() {
    type Rule = fn(ExpertKey) -> u16;
    let want = conversation(&mut new_engine(settings()));
    let cases: [(u16, Rule); 3] = [
        (2, |key| key.expert % 2),
        // Two peers: one's replies land, the other's are copied, as one lands a combine.
        (3, |key| key.expert % 3),
        (2, |_| 1),
    ];
    for (ranks, rule) in cases {
        let placement = placed(rule);
        let (links, servers) = zero_copy_ranks(ranks);
        let asking: Vec<_> = links.values().map(Arc::clone).collect();
        let mut engine: SplitEngine<ZeroLink, (), Landing> =
            engine_exchanging(&placement, links, |_| ());
        assert_eq!(conversation(&mut engine), want, "{ranks} ranks");
        let policy = engine_policy(&engine);
        drop(engine);
        let landed: u64 = (asking.iter())
            .map(|link| link.counts().unwrap().landed.load(Ordering::Relaxed))
            .sum();
        for link in &asking {
            link.stop().unwrap();
        }
        let in_place: Vec<u64> = servers.into_iter().map(|s| s.join().unwrap()).collect();
        assert!(landed > 0, "{ranks} ranks");
        assert!(
            in_place.iter().all(|&n| n > 0),
            "{ranks} ranks: {in_place:?}"
        );
        assert_eq!(policy > 0, ranks > 2, "{ranks} ranks");
    }
}

/// How many exchanges an engine's pass copied as another's reply of the layer landed.
fn engine_policy(engine: &SplitEngine<ZeroLink, (), Landing>) -> u64 {
    engine.passes().copied_by_policy()
}

#[test]
fn guesses_give_way_to_what_is_needed() {
    // Room for one expert, which a guess takes.
    let reader = SourceReader::new(catalog(), Weights::new());
    let store = Arc::new(OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap());
    let guesses = lookahead(Arc::clone(&store), &placed(|_| 0), 0);
    // A prompt's rows at layer 1: layer 2's experts are guessed, as many as fit.
    guesses.saw(1, &[], DType::F32, 128);
    assert!(guesses.counts()[0] > 0);
    // Each of layer 2's experts, needed in turn: none waits behind the guess.
    for expert in 0..EXPERTS {
        let picks = rheon_core::Picks {
            rows: 1,
            picks: vec![(
                rheon_core::PickId {
                    row: 0,
                    position: 0,
                },
                expert,
            )],
            weights: Vec::new(),
        };
        let needed = rheon_parallel_expert::needed(&*store, &guesses, 2, &picks);
        assert_eq!(needed.unwrap().len(), 1, "expert {expert}");
    }
}

/// The rank that routes lacks every expert of layer 1 and one of layer 3: it agrees with the serving rank, learns their tensors from
/// it, and builds the catalog of the whole folder; split, the two give one host's tokens.
#[test]
fn a_lead_that_lacks_experts_learns_them_from_the_helper_and_gives_one_hosts_tokens() {
    let want = conversation(&mut new_engine(settings()));
    let glm = config(DType::F32);
    let names = rheon_arch_glm5::expert_names::<Routed>(&glm).unwrap();
    let lacks = |name: &str| {
        name.contains("layers.1.mlp.experts.") || name.contains("layers.3.mlp.experts.2.")
    };
    let whole = Weights::new();
    let partial = Weights(
        whole
            .0
            .iter()
            .filter(|(name, _)| !lacks(name))
            .map(|(n, v)| (n.clone(), v.clone()))
            .collect(),
    );
    let (requester, server) = rheon_transport_inproc::link();
    let helper = thread::spawn(move || {
        let (backend, catalog, store) = (Backend::new(), catalog(), experts());
        let (names, tensors) = (
            rheon_arch_glm5::expert_names::<Routed>(&config(DType::F32)).unwrap(),
            Weights::new(),
        );
        let mut answers = FromCatalog {
            catalog: &*catalog,
            names: &names,
            tensors: &tensors,
            agree: |theirs: &[u8]| match theirs {
                b"glm" => Ok(()),
                _ => Err(Error::InvalidConfig("other settings".into())),
            },
            ready: |_: &Placement| Ok(()),
        };
        hear(&server, &mut answers).unwrap().unwrap();
        let queue = backend.new_queue().unwrap();
        rheon_parallel_expert::serve(&server, &backend, &queue, &catalog, &store).unwrap()
    });
    rheon_parallel_expert::agree(&requester, b"glm").unwrap();
    let described = rheon_parallel_expert::described(&requester, &Dense, &partial, &names).unwrap();
    let learned =
        rheon_arch_glm5::catalog::<Routed>(&glm, &Dense, &Layered(&partial, described)).unwrap();
    let full = catalog();
    for (layer, experts) in full.layers() {
        for expert in 0..EXPERTS {
            let key = ExpertKey { layer, expert };
            assert_eq!(
                learned.layout(key).unwrap(),
                full.layout(key).unwrap(),
                "{key:?}"
            );
            assert_eq!(
                learned.tensors(key).unwrap(),
                full.tensors(key).unwrap(),
                "{key:?}"
            );
        }
        assert_eq!(learned.layer(layer).unwrap().count(), experts.count());
    }
    // What this host lacks runs there, and every other odd expert.
    let layers: Vec<(u16, usize)> = full
        .layers()
        .map(|(layer, experts)| (layer, experts.count()))
        .collect();
    let owner = |key: ExpertKey| {
        u16::from(key.layer == 1 || (key.layer == 3 && key.expert == 2) || key.expert % 2 == 1)
    };
    let placement = Placement::by_rule(0, layers, owner);
    rheon_parallel_expert::tell(&requester, &placement).unwrap();
    let backend = Arc::new(Backend::new());
    let store = Arc::new(experts());
    // The model's own weights come from this host's tensors alone.
    let model = Glm5::load(
        Arc::clone(&backend),
        glm.clone(),
        &Dense,
        &partial,
        Arc::new(learned),
        Arc::clone(&store),
        &Coverage::default(),
    )
    .unwrap();
    let pass = ExpertParallel::new(
        Arc::clone(&backend),
        placement,
        BTreeMap::from([(1, requester)]),
        store,
    );
    let state = model.state().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut engine: SplitEngine =
        rheon_sched_single::Engine::new(backend, model, glm, state, queue, pass, settings(), ())
            .unwrap();
    assert_eq!(conversation(&mut engine), want);
    drop(engine);
    assert!(helper.join().unwrap() > 0);
}

/// For each forward value with a gradient in `derived`, the places of its contributions, in the order they are added.
fn sums(
    derived: &rheon_core::ir::Backward<Backend>,
) -> BTreeMap<rheon_core::ir::ValueId, Vec<u32>> {
    let stages = derived.plan.stages();
    let made = |v| {
        stages
            .iter()
            .find(|s| s.outputs.contains(&v))
            .map_or(u32::MAX, |s| s.origin)
    };
    let sums = derived.gradients.iter().map(|&(forward, gradient)| {
        let places = match stages.iter().find(|s| s.outputs == [gradient]) {
            Some(sum) if matches!(sum.block, Block::GradSum { .. }) => {
                sum.inputs.iter().map(|&v| made(v)).collect()
            }
            _ => vec![made(gradient)],
        };
        (forward, places)
    });
    sums.collect()
}

/// Marks every attention, feed and block of experts of `plan` as trained, and returns the places of those stages.
fn train_all(plan: &mut StepPlan<Backend>) -> BTreeSet<u32> {
    let uses: Vec<_> = plan
        .stages()
        .iter()
        .enumerate()
        .filter_map(|(at, stage)| {
            let used = match stage.block {
                Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } => {
                    ParamUse::Part(sublayer)
                }
                Block::Moe { layer, .. } => ParamUse::Experts(layer),
                _ => return None,
            };
            Some((at, used))
        })
        .collect();
    let mut places = BTreeSet::new();
    for (at, used) in uses {
        plan.train(at, [used]).unwrap();
        places.insert(plan.stages()[at].origin);
    }
    places
}

#[test]
fn every_trained_stage_of_a_prompt_has_a_backward_on_one_rank_and_several() {
    let model = model(DType::F32);
    let mut one = None;
    for ranks in [1_u16, 2, 3] {
        let mut plan = plan(&model, StepShape::Prefill { tokens: 4 });
        let trained = train_all(&mut plan);
        if ranks > 1 {
            let layers = plan.stages().iter().filter_map(|s| match s.block {
                Block::Moe { layer, .. } => Some((layer, (0..5).map(|e| e % ranks).collect())),
                _ => None,
            });
            let placement = Placement::new(0, layers.collect());
            let links = (1..ranks)
                .map(|rank| (rank, rheon_transport_inproc::link().0))
                .collect();
            let pass: ExpertParallel<Backend, Routed, Requester, ()> =
                ExpertParallel::new(Arc::new(Backend::new()), placement, links, ());
            rheon_plan::Pass::run(&pass, &mut plan).unwrap();
        }
        let heads = plan.stages().iter().filter(|s| s.block == Block::Head);
        let seeds = Seeds {
            values: heads.flat_map(|s| s.outputs.clone()).collect(),
            ..Seeds::default()
        };
        let derived = backward(&plan, &seeds).unwrap();
        let stages = derived.plan.stages();
        let with_back: BTreeSet<_> = stages
            .iter()
            .filter(|s| matches!(s.block, Block::Back(_)))
            .map(|s| s.origin)
            .collect();
        assert!(
            trained.is_subset(&with_back),
            "{ranks} ranks: {trained:?} not in {with_back:?}"
        );
        // Each value's gradient sums the same contributions, in the same order, on every count of ranks.
        let each = sums(&derived);
        match &one {
            None => one = Some(each),
            Some(one) => assert_eq!(&each, one, "{ranks} ranks"),
        }
    }
}

/// Terms on the products of a GLM-5 whose layer 3 guesses: at their identity, every byte of the plain model; each alone, the model
/// with that product's matrix merged with it; and what the model refuses of them.
#[path = "../../rheon-backend-cpu/tests/common/grown.rs"]
mod grown;

mod terms {
    use std::{env, fs, process};

    use rheon_arch_glm5::Glm5Terms;
    use rheon_core::DenseMatrix;
    use rheon_core::Queue as _;
    use rheon_experts::recording::Event;
    use rheon_layers_base::{
        Adapted, AddAt, Contribution, Linear, LowRank, LowRankRecord, Product, ProductGrads,
        TermBack as _, TermFile, TermGrads, TermRows, TermSlot, TermUse, Version, Written, decode,
        encode, product_back_with, product_with,
    };
    use rheon_weights_safetensors::{Safetensors, save};

    use super::*;
    use crate::grown::Grown;

    const RANK: usize = 2;
    const SCALE: f32 = 1.5;

    type Lora = LowRankRecord<Backend>;

    /// Each product that takes a term: its tensor's name and shape, in the order of [`terms`]: each layer's gate, up and down, the
    /// head, then the join, if the model guesses.
    fn products(model: &Model) -> Vec<(String, [usize; 2])> {
        let p = "model.language_model.";
        let mut all = Vec::new();
        let layers = (0..).map_while(|layer| Some((layer, model.feed_forward(layer)?)));
        for (layer, params) in layers {
            let mlp = match layer {
                0 => format!("{p}layers.0.mlp"),
                _ => format!("{p}layers.{layer}.mlp.shared_experts"),
            };
            let (hidden, inner) = (params.hidden, params.intermediate);
            for (proj, shape) in [
                ("gate", [inner, hidden]),
                ("up", [inner, hidden]),
                ("down", [hidden, inner]),
            ] {
                all.push((format!("{mlp}.{proj}_proj.weight"), shape));
            }
        }
        all.push(("lm_head.weight".into(), [VOCAB, HIDDEN]));
        if model.config().guessing {
            all.push((format!("{p}layers.3.eh_proj.weight"), [HIDDEN, 2 * HIDDEN]));
        }
        all
    }

    /// Made-up factors `A` and `B` of a term on a product of `shape`, `B` zero if `zero`.
    fn factors([outputs, inputs]: [usize; 2], seed: usize, zero: bool) -> [Vec<f32>; 2] {
        let made = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    f32::from(u16::try_from((seed * 31 + i * 17 + i * i * 3) % 89).unwrap()) / 89.0
                        - 0.5
                })
                .collect()
        };
        let b = if zero {
            vec![0.0; outputs * RANK]
        } else {
            made(outputs * RANK, seed + 1)
        };
        [made(RANK * inputs, seed), b]
    }

    fn lora(shape: [usize; 2], seed: usize, zero: bool) -> Lora {
        let [a, b] = factors(shape, seed, zero);
        LowRankRecord {
            a: Buffer::from_f32s(&a),
            b: Buffer::from_f32s(&b),
            rank: RANK,
            scale: SCALE,
        }
    }

    /// Terms of `slot` on each of `products`, by its place there and its shape.
    fn terms<R>(
        products: &[(String, [usize; 2])],
        mut slot: impl FnMut(usize, [usize; 2]) -> TermSlot<R>,
    ) -> Glm5Terms<R> {
        let mut each = products
            .iter()
            .enumerate()
            .map(|(k, (_, shape))| slot(k, *shape));
        let mut next = || each.next().unwrap();
        // Three a layer, the head, and the join if there is one.
        let (layers, join) = (products.len() / 3, products.len() % 3 == 2);
        let feed_forwards = (0..layers)
            .map(|_| SwigluWeights {
                gate: next(),
                up: next(),
                down: next(),
            })
            .collect();
        let head = next();
        Glm5Terms {
            feed_forwards,
            head,
            join: if join { next() } else { None },
        }
    }

    /// The logits and guesses of decoding [`TOKENS`] a token a step.
    fn read<T: ExactTerm<Backend>>(model: &Termed<T>) -> Vec<f32> {
        read_passing(model, &())
    }

    /// The same, each step's plan rewritten by `passes`.
    fn read_passing<T, P>(model: &Termed<T>, passes: &P) -> Vec<f32>
    where
        T: ExactTerm<Backend>,
        P: Pass<Backend>,
        for<'a> P::Lower<'a, Routed>: Lower<Backend, State<Backend>> + Takes<Routed>,
    {
        let mut sequence = sequence(model);
        let mut out = Vec::new();
        for (at, &token) in TOKENS.iter().enumerate() {
            let next = TOKENS.get(at + 1).copied().unwrap_or(4);
            let step = (&[token][..], 1, Some(next));
            let (logits, guess, _) =
                guess_step_passing(model, passes, &mut sequence, step, (1, &[])).unwrap();
            out.extend(floats(&logits));
            out.extend(guess.as_deref().map_or_else(Vec::new, floats));
        }
        out
    }

    /// How far `got` is from `want`, of the larger of each value and one.
    fn off(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        assert!(got.iter().chain(want).all(|v| v.is_finite()));
        let far = got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0));
        far.fold(0.0, f32::max)
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn at_their_identity_terms_leave_every_byte_of_the_plain_model() {
        let plain = guessing_model();
        let want = read(&plain);
        let products = products(&plain);
        assert_eq!(products.len(), 14);
        let identity = terms(&products, |k, shape| {
            Some((lora(shape, 2 * k, true), AddAt::Rounded))
        });
        let adapted = guessing_model().with_terms::<LowRank>(identity).unwrap();
        assert_eq!(bits(&read(&adapted)), bits(&want));
    }

    /// A term on one product, as the model with that product's matrix merged (`W + s · B · A`), within the rounding of the other
    /// order, and far from the plain model: so each term reaches its own product, the right way round.
    #[test]
    fn each_term_alone_is_the_model_with_its_matrix_merged() {
        let plain = guessing_model();
        let want = read(&plain);
        let products = products(&plain);
        for (k, (name, [outputs, inputs])) in products.iter().enumerate() {
            let seed = 100 + 2 * k;
            let only = terms(&products, |at, shape| {
                (at == k).then(|| (lora(shape, seed, false), AddAt::Rounded))
            });
            let got = read(&guessing_model().with_terms::<LowRank>(only).unwrap());
            let [down, up] = factors([*outputs, *inputs], seed, false);
            let mut merged = Weights::new();
            let (_, bytes) = merged.0.get_mut(name).unwrap();
            let base = floats(bytes);
            let values = (0..outputs * inputs).map(|at| {
                let (o, i) = (at / inputs, at % inputs);
                let sum: f32 = (0..RANK)
                    .map(|r| up[o * RANK + r] * down[r * inputs + i])
                    .sum();
                base[at] + SCALE * sum
            });
            *bytes = values.flat_map(f32::to_le_bytes).collect();
            let reference = read(&guessing_model_of(&merged));
            let (near, moved) = (off(&got, &reference), off(&got, &want));
            // Measured: at most 1.3e-6 from the merged model, at least 0.14 from the plain one.
            assert!(near <= 4e-6, "{name}: {near} from its merged model");
            assert!(moved >= 0.1, "{name}: {moved} from the plain model");
        }
    }

    #[test]
    fn terms_that_dont_fit_are_refused_as_the_model_is_built() {
        let products = products(&guessing_model());
        let identity = || {
            terms(&products, |k, shape| {
                Some((lora(shape, 2 * k, true), AddAt::Rounded))
            })
        };
        let refused =
            |terms: Glm5Terms<Lora>| guessing_model().with_terms::<LowRank>(terms).map(|_| ());
        // A head's of a wider product.
        let mut wide = identity();
        wide.head = Some((lora([VOCAB + 1, HIDDEN], 1, true), AddAt::Rounded));
        assert_matches!(refused(wide), Err(Error::Shape(_)));
        // A layer too few.
        let mut few = identity();
        few.feed_forwards.pop();
        assert_matches!(refused(few), Err(Error::InvalidConfig(_)));
        // A join's for a model without a layer that guesses.
        let mut joined = Glm5Terms::empty(3);
        joined.join = Some((lora([HIDDEN, 2 * HIDDEN], 1, true), AddAt::Rounded));
        let alone = model(DType::F32).with_terms::<LowRank>(joined).map(|_| ());
        assert_matches!(alone, Err(Error::InvalidConfig(_)));
    }

    /// A layer with routed experts and no shared ones has no feed-forward layer of its own: it takes no terms of one.
    #[test]
    fn a_layer_without_a_feed_forward_layer_takes_no_terms_of_one() {
        let document = document().replace("\"n_shared_experts\": 2", "\"n_shared_experts\": 0");
        let config = serde_json::from_str::<Config>(&document)
            .unwrap()
            .with_dtype(DType::F32);
        let without = || model_of(config.clone());
        assert_eq!(without().feed_forward(1), None);
        without()
            .with_terms::<LowRank>(Glm5Terms::empty(3))
            .unwrap();
        let mut gated = Glm5Terms::empty(3);
        gated.feed_forwards[1].gate = Some((lora([6, HIDDEN], 1, true), AddAt::Rounded));
        let refused = without().with_terms::<LowRank>(gated).map(|_| ());
        assert_matches!(refused, Err(Error::InvalidConfig(_)));
    }

    #[test]
    fn a_model_with_terms_refuses_sequences_of_the_model_without() {
        let plain = guessing_model();
        let mut base = sequence(&plain);
        let identity = terms(&products(&plain), |k, shape| {
            Some((lora(shape, 2 * k, true), AddAt::Rounded))
        });
        let adapted = plain.with_terms::<LowRank>(identity).unwrap();
        let ran = guess_step_as(
            &adapted,
            &mut base,
            (&TOKENS[..1], 1, Some(TOKENS[1])),
            1,
            &[],
        );
        let Err(Error::InvalidConfig(why)) = ran.map(|_| ()) else {
            panic!("a sequence of the model without terms ran");
        };
        assert!(why.contains("another model"), "{why}");
    }

    /// Of no tensors: its `c` in its record's metadata, by its bits.
    impl TermFile<Backend> for Grown {
        const KIND: &'static str = "grown";
        const FIELDS: &'static [&'static str] = &[];

        fn write(_: &Backend, &c: &f32) -> Result<Written> {
            let mut written = Written::default();
            written.metadata.insert("c", format!("{:08x}", c.to_bits()));
            Ok(written)
        }

        fn read(
            _: &Backend,
            _: &BTreeMap<&str, TensorView<'_>>,
            metadata: &BTreeMap<&str, &str>,
        ) -> Result<f32> {
            let c = metadata
                .get("c")
                .and_then(|bits| u32::from_str_radix(bits, 16).ok());
            c.map(f32::from_bits)
                .ok_or_else(|| Error::InvalidConfig("a grown term without its c".into()))
        }
    }

    /// A term kind of no tensors, its records in metadata alone, written and read back: the same model.
    #[test]
    fn a_term_of_metadata_alone_is_written_and_read_back() {
        let plain = guessing_model();
        let products = products(&plain);
        let grown = terms(&products, |k, _| {
            Some((
                0.25 + 0.01 * f32::from(u8::try_from(k).unwrap()),
                AddAt::Rounded,
            ))
        });
        let adapted = guessing_model().with_terms::<Grown>(grown).unwrap();
        let base = Version {
            name: "made-up-glm5".into(),
            revision: "1".into(),
        };
        let named = Adapted {
            base: base.clone(),
            terms: Version {
                name: "grown".into(),
                revision: "1".into(),
            },
        };
        let file =
            encode::<Backend, Grown>(&Backend::new(), &named, adapted.term_records().unwrap())
                .unwrap();
        assert!(file.tensors.is_empty());
        let (_, records) = decode::<Backend, Grown>(&Backend::new(), &file, &base).unwrap();
        assert_eq!(records.len(), 14);
        let model = guessing_model();
        let terms = model.terms_of(records).unwrap();
        let again = model.with_terms::<Grown>(terms).unwrap();
        assert_eq!(bits(&read(&again)), bits(&read(&adapted)));
    }

    /// A term from outside that reads the base output: at its identity every byte; on each product alone, the model with that
    /// product's matrix grown as the term grows its output, `(1 + c) · W`.
    #[test]
    fn a_term_from_outside_that_reads_the_base_output() {
        let plain = guessing_model();
        let want = read(&plain);
        let products = products(&plain);
        let zero = terms(&products, |_, _| Some((0.0, AddAt::Rounded)));
        let got = read(&guessing_model().with_terms::<Grown>(zero).unwrap());
        assert_eq!(bits(&got), bits(&want));
        for (k, (name, _)) in products.iter().enumerate() {
            let only = terms(&products, |at, _| {
                (at == k).then_some((0.5, AddAt::Rounded))
            });
            let got = read(&guessing_model().with_terms::<Grown>(only).unwrap());
            let mut grown = Weights::new();
            let (_, bytes) = grown.0.get_mut(name).unwrap();
            *bytes = floats(bytes)
                .into_iter()
                .flat_map(|w| (1.5 * w).to_le_bytes())
                .collect();
            let reference = read(&guessing_model_of(&grown));
            let (near, moved) = (off(&got, &reference), off(&got, &want));
            // Measured: at most 7.2e-7 from the grown model, at least 0.17 from the plain one.
            assert!(near <= 2e-6, "{name}: {near} from its grown model");
            assert!(moved >= 0.1, "{name}: {moved} from the plain model");
        }
    }

    /// Terms with nonzero values on every product of `model`.
    fn some(model: &Model) -> Glm5Terms<Lora> {
        terms(&products(model), |k, shape| {
            Some((lora(shape, 2 * k, false), AddAt::Rounded))
        })
    }

    /// With terms on every product, a store that evicts experts and loads them again gives the bytes of one that loads each once,
    /// guessing on.
    #[test]
    fn a_model_with_terms_streams_its_experts_as_it_holds_them() {
        let made = |slots| {
            let recording = Recording::new();
            let model =
                guessing_model_recorded(&Weights::new(), slots, Some(Arc::clone(&recording)));
            let terms = some(&model);
            let read = read(&model.with_terms::<LowRank>(terms).unwrap());
            let mut loads: BTreeMap<(u16, u16), usize> = BTreeMap::new();
            for line in recording.lines() {
                if let Event::Issued { layer, expert, .. } = line.event {
                    *loads.entry((layer, expert)).or_default() += 1;
                }
            }
            (read, loads)
        };
        let (held, once) = made(u32::from(EXPERTS) * 4);
        let (streamed, again) = made(5);
        assert!(once.values().all(|&n| n == 1), "{once:?}");
        assert!(again.values().any(|&n| n > 1), "{again:?}");
        assert_eq!(bits(&streamed), bits(&held));
        assert_ne!(bits(&held), bits(&read(&guessing_model())));
    }

    /// With terms on every product, experts split between 2 and 3 emulated ranks give one rank's logits and guesses, bytes and all,
    /// which the terms change.
    #[test]
    fn a_model_with_terms_splits_its_experts_as_one_rank_runs_them() {
        type Rule = fn(ExpertKey) -> u16;
        let adapted = || {
            let model = guessing_model();
            let terms = some(&model);
            model.with_terms::<LowRank>(terms).unwrap()
        };
        let one = read(&adapted());
        assert_ne!(bits(&one), bits(&read(&guessing_model())));
        let rules: [(u16, Rule); 2] = [
            (2, |key| key.expert % 2),
            (3, |key| (key.layer + key.expert) % 3),
        ];
        for (ranks, rule) in rules {
            let placement = placed(rule);
            let (links, servers) = serving(ranks, &placement, How::default());
            let pass = ExpertParallel::new(Arc::new(Backend::new()), placement, links, experts());
            let got = read_passing(&adapted(), &pass);
            assert_eq!(bits(&got), bits(&one), "{ranks} ranks");
            drop(pass);
            for (rank, server) in (1..).zip(servers) {
                assert!(server.join().unwrap() > 0, "{ranks} ranks, rank {rank}");
            }
        }
    }

    /// A biased product doesn't yet take a term that reads its base output.
    #[test]
    fn a_biased_product_refuses_a_term_that_reads_its_base_output() {
        let backend = Backend::new();
        let bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = TensorView::new(TensorDesc::new(DType::F32, [2, 2]), &bytes).unwrap();
        let matrix =
            Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap();
        let product = Product::<_, Backend> {
            matrix,
            bias: Some(Buffer::from_f32s(&[0.5, 0.5])),
        };
        let usage = TermUse {
            dtype: DType::F32,
            arithmetic: WeightArithmetic::Stored,
            at: AddAt::Rounded,
            inputs: 2,
            outputs: 2,
        };
        let (x, mut out) = (
            Buffer::from_f32s(&[1.0, 1.0]),
            Buffer::from_f32s(&[0.0, 0.0]),
        );
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let got = product.encode_with::<Dense, Grown>(
            &backend,
            &mut batch,
            usage,
            Some(&0.5),
            &x,
            &mut out,
        );
        assert_matches!(got, Err(Error::Unsupported(_)));
    }

    /// Terms written to a file and read back give the same records and the same model, at addresses of GLM-5's own.
    #[test]
    fn terms_written_to_a_file_and_read_back_are_the_same() {
        let plain = guessing_model();
        let adapted = guessing_model()
            .with_terms::<LowRank>(some(&plain))
            .unwrap();
        let want = read(&adapted);
        let base = Version {
            name: "made-up-glm5".into(),
            revision: "1".into(),
        };
        let named = Adapted {
            base: base.clone(),
            terms: Version {
                name: "lora".into(),
                revision: "1".into(),
            },
        };
        let records = adapted.term_records().unwrap();
        let mut keys: Vec<String> = records.keys().map(ToString::to_string).collect();
        keys.sort();
        assert_eq!(keys.len(), 14);
        assert!(keys.contains(&"layers.3.feed.up".to_string()));
        assert!(keys.contains(&"join".to_string()) && keys.contains(&"head".to_string()));
        let file = encode::<Backend, LowRank>(&Backend::new(), &named, records).unwrap();
        let dir = env::temp_dir().join(format!("rheon-glm5-terms-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("terms.safetensors");
        save(&path, &file).unwrap();
        let back = Safetensors::read(&path).unwrap().to_file().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let (got_name, records) =
            decode::<Backend, LowRank>(&Backend::new(), &back, &base).unwrap();
        assert_eq!(got_name, named);
        let model = guessing_model();
        let terms = model.terms_of(records).unwrap();
        let again = model.with_terms::<LowRank>(terms).unwrap();
        assert_eq!(bits(&read(&again)), bits(&want));
        let rewritten =
            encode::<Backend, LowRank>(&Backend::new(), &named, again.term_records().unwrap());
        assert_eq!(rewritten.unwrap(), file);
    }

    /// A product of a grown term, `T(base + T(c · base))` in `f32`, of rows `x`.
    fn grown_product(matrix: &<Backend as Linear<Dense>>::Matrix, c: f32, x: &[f32]) -> Vec<f32> {
        let backend = Backend::new();
        let [outputs, inputs] = Linear::<Dense>::shape(&backend, matrix);
        let mut out = Buffer::from_f32s(&vec![0.0; x.len() / inputs * outputs]);
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let (slot, types) = (
            Some((&c, AddAt::Rounded)),
            (DType::F32, WeightArithmetic::Stored),
        );
        let x = Buffer::from_f32s(x);
        product_with::<Backend, Dense, Grown>(
            &backend, &mut batch, types, matrix, slot, &x, &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_f32s()
    }

    /// `Σ dy · f(v)` moved along each value of `v` by central differences. `f` is linear in what it moves, so a wide step makes no
    /// error of its own.
    fn central(f: &dyn Fn(&[f32]) -> Vec<f32>, v: &[f32], dy: &[f32]) -> Vec<f32> {
        const STEP: f32 = 0.5;
        let loss = |v: &[f32]| -> f64 {
            f(v).iter()
                .zip(dy)
                .map(|(y, d)| f64::from(*y) * f64::from(*d))
                .sum()
        };
        (0..v.len())
            .map(|i| {
                let moved = |by: f32| {
                    let mut v = v.to_vec();
                    v[i] += by;
                    loss(&v)
                };
                #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
                let slope = ((moved(STEP) - moved(-STEP)) / f64::from(2.0 * STEP)) as f32;
                slope
            })
            .collect()
    }

    /// Through the base output: `dx = Wᵀ · (dy + c · dy)` and `dc = Σ dy · base`, against numerical gradients within 1e-4 of the
    /// larger of a value and one. Its share of `dx`, written, is zeros; rows of the base output other than `x`'s are refused before
    /// anything is folded.
    #[test]
    fn a_term_that_reads_the_base_output_has_a_backward_through_it() {
        let backend = Backend::new();
        let [outputs, inputs, rows] = [4, 5, 3];
        let made = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| f32::from(u8::try_from((i * 37 + seed * 101) % 23).unwrap()) / 11.0 - 1.0)
                .collect()
        };
        let (weights, x, dy, c) = (
            made(outputs * inputs, 1),
            made(rows * inputs, 2),
            made(rows * outputs, 3),
            0.3,
        );
        let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(TensorDesc::new(DType::F32, [outputs, inputs]), &bytes).unwrap();
        let matrix =
            Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap();
        let types = (DType::F32, WeightArithmetic::Stored);
        let (xb, dyb) = (Buffer::from_f32s(&x), Buffer::from_f32s(&dy));
        let mut base = Buffer::from_f32s(&vec![0.0; rows * outputs]);
        let mut dx = Buffer::from_f32s(&vec![0.0; rows * inputs]);
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let stored = WeightArithmetic::Stored;
        Linear::<Dense>::matmul(
            &backend,
            &mut batch,
            DType::F32,
            stored,
            &matrix,
            &xb,
            &mut base,
        )
        .unwrap();
        let mut grads = Grown::grads(&backend, &c).unwrap();
        let rows_of = TermRows {
            x: &xb,
            base: Some(&base),
            dy: &dyb,
            kept: None,
        };
        let slot = Some(((&c, Some(&mut grads)), AddAt::Rounded));
        let back = product_back_with::<Backend, Dense, Grown>;
        let asked = ProductGrads::input(Some(Contribution::written(&mut dx)));
        back(&backend, &mut batch, types, &matrix, slot, rows_of, asked).unwrap();
        let dc = Grown::finish(&backend, &mut batch, grads).unwrap();
        queue.commit(batch).wait_host().unwrap();
        let near = |got: &[f32], want: &[f32], case: &str| {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "{case}: {got:?} instead of {want:?}"
                );
            }
        };
        near(
            &dx.to_f32s(),
            &central(&|x| grown_product(&matrix, c, x), &x, &dy),
            "dx",
        );
        near(
            &dc.to_f32s(),
            &central(&|c| grown_product(&matrix, c[0], &x), &[c], &dy),
            "dc",
        );

        let usage = TermUse {
            dtype: DType::F32,
            arithmetic: WeightArithmetic::Stored,
            at: AddAt::Rounded,
            inputs,
            outputs,
        };
        let mut batch = queue.batch();
        let mut share = Buffer::from_f32s(&vec![7.0; rows * inputs]);
        let asked = TermGrads {
            params: None,
            dx: Some(Contribution::written(&mut share)),
            dbase: None,
        };
        Grown::back(&backend, &mut batch, usage, &c, rows_of, asked).unwrap();
        let mut grads = Grown::grads(&backend, &c).unwrap();
        let short = Buffer::from_f32s(&x[..inputs]);
        let mismatched = TermRows {
            x: &short,
            base: Some(&base),
            dy: &dyb,
            kept: None,
        };
        let slot = Some(((&c, Some(&mut grads)), AddAt::Rounded));
        let asked = ProductGrads::input(None);
        let refused = back(
            &backend, &mut batch, types, &matrix, slot, mismatched, asked,
        );
        assert_matches!(refused, Err(Error::Shape(_)));
        let dc = Grown::finish(&backend, &mut batch, grads).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(share.to_f32s(), vec![0.0; rows * inputs]);
        assert_eq!(dc.to_f32s(), [0.0]);
    }
}

mod escaped {
    //! The wider model with a layer that guesses, its experts in `bf16`, plain or [escaped](rheon_core::escaped), split over ranks.

    use std::mem;

    use rheon_core::{DenseLayout, Described, escape, named};

    use super::*;

    const WIDTHS: Widths = Widths {
        hidden: 128,
        inner: 128,
    };

    /// A matrix of `f32` values.
    fn plain(w: &mut Weights, name: &str, rows: usize, cols: usize) {
        w.add(&format!("{name}.weight"), &[rows, cols]);
    }

    /// A matrix's `bf16` values, some far smaller than the rest, so that some exponents escape.
    fn values(name: &str, rows: usize, cols: usize) -> Vec<u8> {
        let seed: usize = name.bytes().map(usize::from).sum();
        (0..rows * cols)
            .flat_map(|i| {
                let v = f32::from(u16::try_from((seed * 13 + i * 37 + i * i * 7) % 97).unwrap());
                let v = v / 60.0 - 0.8;
                let v = if (i + seed) % 29 == 3 { v * 1e-9 } else { v };
                half::bf16::from_f32(v).to_le_bytes()
            })
            .collect()
    }

    /// A matrix of `bf16` values.
    fn bf16(w: &mut Weights, name: &str, rows: usize, cols: usize) {
        let desc = TensorDesc::new(DType::BF16, [rows, cols]);
        w.0.insert(format!("{name}.weight"), (desc, values(name, rows, cols)));
    }

    /// The same matrix, escaped.
    fn escaped(w: &mut Weights, name: &str, rows: usize, cols: usize) {
        let bytes = values(name, rows, cols);
        let view = TensorView::new(TensorDesc::new(DType::BF16, [rows, cols]), &bytes).unwrap();
        let (layout, parts) = escape(&DenseLayout::Plain(DType::BF16), [rows, cols], &[view])
            .unwrap()
            .unwrap();
        for (name, desc, bytes) in named::<Dense>(name, &layout, [rows, cols], parts).unwrap() {
            w.0.insert(name, (desc, bytes));
        }
    }

    /// The model's weights, its routed experts escaped or not.
    fn weights(escaping: bool) -> Weights {
        let expert = if escaping { escaped } else { bf16 };
        Weights::wide(WIDTHS, true, plain, expert)
    }

    fn config() -> Config {
        serde_json::from_str::<Config>(&wide_document(WIDTHS, true))
            .unwrap()
            .with_dtype(DType::F32)
            .with_profile(Profile::Native)
    }

    fn catalog(weights: &impl TensorSource) -> Arc<ExpertCatalog<Routed>> {
        Arc::new(rheon_arch_glm5::catalog(&config(), &Dense, weights).unwrap())
    }

    /// The expert a tensor of `name` is part of, if any.
    fn expert_of(name: &str) -> Option<ExpertKey> {
        let (_, rest) = name.split_once(".layers.")?;
        let (layer, rest) = rest.split_once('.')?;
        let (_, rest) = rest.split_once("mlp.experts.")?;
        let (expert, _) = rest.split_once('.')?;
        Some(ExpertKey {
            layer: layer.parse().ok()?,
            expert: expert.parse().ok()?,
        })
    }

    /// Of `weights`, those `here` keeps, and the names and descriptors alone of the experts' tensors it doesn't.
    fn split(
        weights: Weights,
        here: impl Fn(ExpertKey) -> bool,
    ) -> (Weights, Vec<(String, TensorDesc)>) {
        let (kept, others): (HashMap<_, _>, HashMap<_, _>) =
            (weights.0.into_iter()).partition(|(name, _)| expert_of(name).is_none_or(&here));
        let descs = others.into_iter().map(|(name, (desc, _))| (name, desc));
        (Weights(kept), descs.collect())
    }

    /// Ranks `1..` serving every expert from stores of their own: each escaped or not as `escaping` says, with `slots` slots.
    fn serving(
        escaping: &[bool],
        slots: &[u32],
    ) -> (BTreeMap<u16, Requester>, Vec<thread::JoinHandle<usize>>) {
        (1..)
            .zip(escaping.iter().zip(slots))
            .map(|(rank, (&escaping, &slots))| {
                let (requester, link) = rheon_transport_inproc::link();
                let server = thread::spawn(move || {
                    let (backend, weights) = (Backend::new(), weights(escaping));
                    let queue = backend.new_queue().unwrap();
                    let catalog = catalog(&weights);
                    let reader = SourceReader::new(Arc::clone(&catalog), weights);
                    let store = OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap();
                    rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store).unwrap()
                });
                ((rank, requester), server)
            })
            .unzip()
    }

    /// Rank 0 of `1 + peers.len()`: the odd experts on the peers if any, each escaped or not as `peers` says, with the budgets
    /// `slots`; rank 0 holds the even ones, escaped if `ours`, and describes the others as their owner stores them.
    struct Routing {
        own: Weights,
        described: Described,
        placement: Placement,
        links: BTreeMap<u16, Requester>,
        servers: Vec<thread::JoinHandle<usize>>,
    }

    impl Routing {
        fn new(ours: bool, peers: &[bool], slots: &[u32]) -> Self {
            let ranks = u16::try_from(peers.len() + 1).unwrap();
            let owner = move |key: ExpertKey| match key.expert % 2 {
                1 if ranks > 1 => 1 + key.expert / 2 % (ranks - 1),
                _ => 0,
            };
            let (own, _) = split(weights(ours), |key| owner(key) == 0);
            // Each peer's experts as that peer stores them.
            let descs = (1..ranks).flat_map(|rank| {
                let escaping = peers[usize::from(rank) - 1];
                split(weights(escaping), |key| owner(key) != rank).1
            });
            let described = Described::new(descs, Vec::new());
            let catalog = catalog(&Layered(&own, &described));
            let layers = (catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
            let placement = Placement::by_rule(0, layers, owner);
            let (links, servers) = serving(peers, slots);
            Self {
                own,
                described,
                placement,
                links,
                servers,
            }
        }

        fn catalog(&self) -> Arc<ExpertCatalog<Routed>> {
            catalog(&Layered(&self.own, &self.described))
        }

        /// A store of rank 0's own experts.
        fn store(&self) -> Store {
            let reader = SourceReader::new(self.catalog(), self.own.clone());
            OnDemand::new(Arc::new(Backend::new()), 8, reader).unwrap()
        }

        /// The model on rank 0, with drafts, its experts in `experts`.
        fn model<S>(&self, experts: S) -> Glm5<Backend, Preset<Dense>, S> {
            let source = Layered(&self.own, &self.described);
            let backend = Arc::new(Backend::new());
            let catalog = self.catalog();
            let coverage = Coverage::default();
            Glm5::load(
                backend,
                config(),
                &Dense,
                &source,
                catalog,
                experts,
                &coverage,
            )
            .unwrap()
            .with_drafts(&Dense, &source, &coverage)
            .unwrap()
        }

        /// The pass that asks the peers for theirs, rank 0's own from `experts`.
        fn pass<S>(&mut self, experts: S) -> ExpertParallel<Backend, Routed, Requester, S> {
            let links = mem::take(&mut self.links);
            ExpertParallel::new(
                Arc::new(Backend::new()),
                self.placement.clone(),
                links,
                experts,
            )
        }

        /// An engine of the model, asking the peers.
        fn engine(&mut self) -> SplitEngine {
            let store = Arc::new(self.store());
            let model: SharedModel = self.model(Arc::clone(&store));
            let config = model.config().clone();
            let pass = self.pass(store);
            let state = model.state().unwrap();
            let backend = Arc::new(Backend::new());
            let queue = backend.new_queue().unwrap();
            rheon_sched_single::Engine::new(
                backend,
                model,
                config,
                state,
                queue,
                pass,
                settings(),
                (),
            )
            .unwrap()
        }

        /// The raw logits of every head of a conversation run a step at a time, asking the peers: a prompt in two chunks, a decode,
        /// a check kept whole, one kept only to its first token, and a decode after it.
        fn logits(&mut self) -> Vec<Vec<u8>> {
            let model: Model = self.model(self.store());
            let store = self.store();
            let pass = self.pass(store);
            let mut sequence = sequence(&model);
            let mut out = Vec::new();
            for (tokens, kept, next) in [
                (&TOKENS[..5], 5, None),
                (&TOKENS[5..], 4, None),
                (&[7][..], 1, Some(2)),
                (&[2, 8, 4][..], 3, Some(1)),
                (&[1, 6, 3][..], 1, Some(5)),
                (&[5][..], 1, Some(0)),
            ] {
                let step = (tokens, kept, next);
                let (rows, guess, _) =
                    guess_step_passing(&model, &pass, &mut sequence, step, (kept, &[])).unwrap();
                // A prompt chunk guesses nothing; a decode and a check guess the next token.
                assert_eq!(guess.is_some(), next.is_some());
                out.push(rows);
                out.extend(guess);
            }
            out
        }

        /// How many requests each peer answered, once what asked them is gone.
        fn answered(self) -> Vec<usize> {
            self.servers
                .into_iter()
                .map(|s| s.join().unwrap())
                .collect()
        }
    }

    /// Each pick of a conversation, with the log probabilities it reports as bits: the prompt, picks, a given draft and picks again.
    fn talk(engine: &mut SplitEngine) -> Vec<Vec<u32>> {
        let all = Chooser {
            logprobs: Some(u8::try_from(VOCAB - 1).unwrap()),
            ..Chooser::greedy()
        };
        let pick = |engine: &mut SplitEngine| {
            let pick = TokenEngine::decode(engine, &all, &Limit::None).unwrap();
            let logprobs = pick.logprobs.unwrap();
            let mut bits = vec![pick.token, logprobs.chosen.to_bits()];
            bits.extend(
                logprobs
                    .top
                    .iter()
                    .flat_map(|l| [l.token, l.logprob.to_bits()]),
            );
            bits
        };
        engine.read(&TOKENS).unwrap();
        let mut said: Vec<Vec<u32>> = (0..4).map(|_| pick(engine)).collect();
        // Greedy picks, the model checking its own drafts.
        said.extend((0..4).map(|_| vec![engine.decode().unwrap()]));
        // A given draft it agrees with: its own next picks, found and gone back from. A held pick comes before the draft.
        let ready = usize::from(matches!(engine.held(), Held::Ready(_)));
        let point = engine.checkpoint();
        let right: Vec<u32> = (0..4).map(|_| engine.decode().unwrap()).collect();
        engine.restore(point).unwrap();
        let kept = engine.check(&right[ready..ready + 2]).unwrap();
        assert_eq!(kept, right[..ready + 3], "{right:?}");
        said.push(kept);
        // A given draft it turns down; then picks again.
        said.push(engine.check(&[0, 0, 0]).unwrap());
        said.extend((0..4).map(|_| pick(engine)));
        said
    }

    #[test]
    fn ranks_of_plain_and_escaped_experts_give_one_plain_ranks_logits() {
        // Every routed expert's matrices escape some exponents.
        let escaping = catalog(&weights(true));
        for (layer, experts) in escaping.layers() {
            for expert in 0..u16::try_from(experts.count()).unwrap() {
                let layout = escaping.layout(ExpertKey { layer, expert }).unwrap();
                let escapes = layout.matrices().iter().map(|m| match m.layout {
                    DenseLayout::Escaped { escapes } => escapes,
                    DenseLayout::Plain(_) => 0,
                });
                assert!(escapes.clone().all(|n| n > 0), "{layer}.{expert}");
            }
        }
        let cases = [
            (true, &[][..], &[][..]),
            (false, &[true][..], &[3][..]),
            (true, &[false][..], &[10][..]),
            (true, &[true, false][..], &[2, 6][..]),
            (false, &[true, true][..], &[5, 1][..]),
        ];
        // Every head's logits, step by step.
        let want = Routing::new(false, &[], &[]).logits();
        for (ours, peers, slots) in cases {
            let mut routing = Routing::new(ours, peers, slots);
            assert_eq!(routing.logits(), want, "ours {ours}, peers {peers:?}");
            let answered = routing.answered();
            assert!(answered.iter().all(|&n| n > 0), "{answered:?}");
        }
        // Through the engine: its picks, their log probabilities, the model's own drafts, and a given draft it turns down.
        let want = talk(&mut Routing::new(false, &[], &[]).engine());
        assert!(want[9].len() < 4, "the draft is taken: {:?}", want[9]);
        for (ours, peers, slots) in cases {
            let mut routing = Routing::new(ours, peers, slots);
            let mut engine = routing.engine();
            assert_eq!(talk(&mut engine), want, "ours {ours}, peers {peers:?}");
            drop(engine);
            let answered = routing.answered();
            assert!(answered.iter().all(|&n| n > 0), "{answered:?}");
        }
    }
}
