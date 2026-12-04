//! A tiny GLM-5 on the CPU backend, end to end.

use std::{
    assert_matches,
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use rheon_arch_glm5::{
    AttentionKind, Choices, Config, Coverage, ExpertLimits, FeedForwardKind, Glm5, GlmExperts,
    LayerView, Parts, Preset, ProductLimits, State,
};
use rheon_backend_cpu::{Backend, Buffer, Writer};
use rheon_core::{
    Architecture as _, Backend as _, Commit, Cut, DType, Dense, DeviceBuffer as _, Error,
    ExpertCatalog, ExpertKey, Experts, Priority, Profile, RecordArithmetic, Result, Sequence,
    SequenceState as _, Set, Step, TensorDesc, TensorSource, TensorView, WeightArithmetic,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, PlanCtx, Stage, StateUse, StepPlan, StepShape},
    lower::{Arch, Lower, LowerCx},
};
use rheon_experts::{Keep, OnDemand, Resident, SourceReader};
use rheon_layers_attn::CacheRows;
use rheon_layers_ffn::{SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    Best, ByParts, Fused, Kept, Lists, Normalize, OfScores, Own, Parted, Sigmoid, Swiglu,
};

type Routed = <Preset<Dense> as Parts>::Experts;
type Store = OnDemand<Backend, SourceReader<Routed, Weights>>;
type Model = Glm5<Backend, Preset<Dense>, Store>;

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
#[derive(Default)]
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
        for layer in 0..3 {
            let l = format!("{p}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                w.add(&format!("{l}.{norm}.weight"), &[HIDDEN]);
            }
            for part in ["attn", "ffn"] {
                w.add(&format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
                w.add(&format!("{l}.hc_{part}_base"), &[15]);
                w.add(&format!("{l}.hc_{part}_scale"), &[3]);
            }
            let a = format!("{l}.self_attn");
            let parts: &[(&str, &[usize])] = if layer == 1 {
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

fn plan(model: &Model, shape: StepShape) -> StepPlan<Backend> {
    let backend = Backend::new();
    Model::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap()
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
    let queue = Backend::new().new_queue()?;
    let plan = plan(model, shape);
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
    let mut step = Step::new(&queue);
    for (sequence, &tokens) in sequences.iter_mut().zip(each) {
        step.stage(sequence, tokens)?;
    }
    let boundaries = Model::boundaries(&plan);
    let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    let mut routes = boundaries.iter();
    let members: Vec<&Seq> = sequences.iter().map(|s| &**s).collect();
    step.encode_segmented(
        &queue,
        &plan,
        &(Arch(model),),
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
    let logits = plan.stages().last().unwrap().outputs[0];
    Ok((values.buffer(logits)?.to_bytes(), commits))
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

fn sequence(model: &Model) -> Seq {
    Sequence::new(model.state().unwrap())
}

const TOKENS: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 10];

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

#[test]
fn a_rejected_draft_replays_from_the_checkpoint() {
    let model = model(DType::BF16);
    let mut draft = sequence(&model);
    decode(&model, &mut draft, &TOKENS[..5]);
    let checkpoint = draft.checkpoint();
    let shape = StepShape::Verify { draft: 3 };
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
        if let Block::Attention { sublayer } = stage.block {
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
        if let Block::Attention { sublayer } = stage.block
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
    let shape = StepShape::Verify { draft: 4 };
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
fn nested_settings_of_delta_attention_go_before_flat_ones() {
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
        if stage.block == (Block::Attention { sublayer: 0 }) {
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

    const WIDE: usize = 64;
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

    fn document() -> String {
        r#"{
            "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 11, "rms_norm_eps": 1e-5,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"], "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 4, "v_head_dim": 16,
            "index_n_heads": 2, "index_head_dim": 3, "index_topk": 4, "index_kpool": 2,
            "linear_attn_config": {"num_heads": 2, "head_dim": 16, "short_conv_kernel_size": 3},
            "n_routed_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "intermediate_size": 32,
            "n_shared_experts": 1, "routed_scaling_factor": 1.5, "swiglu_limit": 2.0, "hc_mult": 3
        }"#
        .into()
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

        #[expect(clippy::type_complexity, reason = "a table of names and shapes")]
        fn quantized() -> Self {
            let mut w = Self::default();
            let p = "model.language_model.";
            w.add_quantized(&format!("{p}embed_tokens"), VOCAB, WIDE);
            w.add_quantized("lm_head", VOCAB, WIDE);
            w.add(&format!("{p}norm.weight"), &[WIDE]);
            for layer in 0..2 {
                let l = format!("{p}layers.{layer}");
                for norm in ["input_layernorm", "post_attention_layernorm"] {
                    w.add(&format!("{l}.{norm}.weight"), &[WIDE]);
                }
                for part in ["attn", "ffn"] {
                    w.add(&format!("{l}.hc_{part}_fn"), &[15, 3 * WIDE]);
                    w.add(&format!("{l}.hc_{part}_base"), &[15]);
                    w.add(&format!("{l}.hc_{part}_scale"), &[3]);
                }
                let a = format!("{l}.self_attn");
                let (matrices, tensors): (&[(&str, usize, usize)], &[(&str, &[usize])]) =
                    if layer == 0 {
                        (
                            &[
                                ("q_proj", 32, WIDE),
                                ("k_proj", 32, WIDE),
                                ("v_proj", 32, WIDE),
                                ("f_a_proj", 32, WIDE),
                                ("f_b_proj", 32, 32),
                                ("g_a_proj", 32, WIDE),
                                ("g_b_proj", 32, 32),
                                ("b_proj", 2, WIDE),
                                ("o_proj", WIDE, 32),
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
                                ("q_a_proj", 32, WIDE),
                                ("q_b_proj", 8, 32),
                                ("kv_a_proj_with_mqa", 32, WIDE),
                                ("kv_b_proj", 40, 32),
                                ("o_proj", WIDE, 32),
                                ("indexer.wq_b", 6, 32),
                                ("indexer.wk", 3, WIDE),
                                ("indexer.weights_proj", 2, WIDE),
                            ],
                            &[
                                ("q_a_layernorm.weight", &[32]),
                                ("kv_a_layernorm.weight", &[32]),
                                ("indexer.k_norm.weight", &[3]),
                                ("indexer.k_norm.bias", &[3]),
                                ("indexer.index_kpool_compress_gate", &[3, WIDE]),
                                ("indexer.index_kpool_compress_ape", &[2, 3]),
                            ],
                        )
                    };
                for (name, rows, cols) in matrices {
                    w.add_quantized(&format!("{a}.{name}"), *rows, *cols);
                }
                for (name, shape) in tensors {
                    w.add(&format!("{a}.{name}"), shape);
                }
                let mut swiglu = |name: &str| {
                    w.add_quantized(&format!("{name}.gate_proj"), 32, WIDE);
                    w.add_quantized(&format!("{name}.up_proj"), 32, WIDE);
                    w.add_quantized(&format!("{name}.down_proj"), WIDE, 32);
                };
                if layer == 0 {
                    swiglu(&format!("{l}.mlp"));
                } else {
                    swiglu(&format!("{l}.mlp.shared_experts"));
                    (0..EXPERTS).for_each(|expert| swiglu(&format!("{l}.mlp.experts.{expert}")));
                    w.add(
                        &format!("{l}.mlp.gate.weight"),
                        &[usize::from(EXPERTS), WIDE],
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

    fn config(t: DType) -> Config {
        serde_json::from_str::<Config>(&document())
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
            weights.add(&format!("{name}.weight"), &[32, WIDE]);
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
        let sideways = refused(|w| w.add_quantized(&format!("{EXPERT}.gate_proj"), WIDE, 32));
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
                    Block::Moe { layer, arithmetic } => {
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
