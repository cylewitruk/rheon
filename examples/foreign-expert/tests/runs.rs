//! The crate's expert and picks: in a whole model, with experts stored in two ways, and split over two emulated hosts.

use std::{collections::HashMap, sync::Arc};

use foreign_expert::{Mine, MyParts, Squared, SquaredParams, experts_of};
use rheon_arch_glm5::{Checkpoint, Config, Coverage, Glm5};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Architecture as _, Backend as _, CombineOrder, Completion as _, DType, Dense,
    Drive as _, Expert as _, ExpertCatalog, ExpertKey, Picks, Priority, Queue as _,
    RecordArithmetic, Records as _, RouteRow, Routing, Sequence, Step, TensorDesc, TensorSource,
    TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, StepShape, ValueKind},
    lower::Arch,
};
use rheon_decoder::Landing;
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::moe::{
    ByParts, MoeCombine as _, PickRows, RunsExperts, Sum, pick_order, request,
};

const HIDDEN: usize = 8;
const INNER: usize = 3;
const EXPERTS: usize = 5;
/// Every expert fits: a step of three words needs them all.
const SLOTS: u32 = 5;
const TOP: usize = 2;
const VOCAB: usize = 11;

#[derive(Clone, Default)]
struct Weights(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// Small values that `bf16` holds exactly, so that how an expert is stored doesn't change what it makes.
fn values(name: &str, len: usize) -> Vec<f32> {
    let seed: usize = name.bytes().map(usize::from).sum();
    let value = |i: usize| ((seed * 13 + i * 37 + i * i * 7) % 63) as f32 / 32.0 - 1.0;
    (0..len).map(value).collect()
}

impl Weights {
    fn add(&mut self, name: &str, dtype: DType, shape: &[usize]) {
        let values = values(name, shape.iter().product());
        let bytes = match dtype {
            DType::BF16 => values
                .iter()
                .flat_map(|v| v.to_le_bytes()[2..].to_vec())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let desc = TensorDesc::new(dtype, shape);
        self.0.insert(name.into(), (desc, bytes));
    }

    fn f32(&mut self, name: &str, shape: &[usize]) {
        self.add(name, DType::F32, shape);
    }

    /// Every second expert is stored in half the bytes.
    fn expert(&mut self, name: &str, expert: usize) {
        let dtype = [DType::F32, DType::BF16][expert % 2];
        self.add(&format!("{name}.up.weight"), dtype, &[INNER, HIDDEN]);
        self.add(&format!("{name}.offset.weight"), DType::F32, &[INNER, 1]);
        self.add(&format!("{name}.down.weight"), dtype, &[HIDDEN, INNER]);
    }
}

fn params() -> SquaredParams {
    SquaredParams {
        activations: Activations {
            dtype: DType::F32,
            width: HIDDEN,
        },
        inner: INNER,
    }
}

fn layer() -> (Arc<ExpertCatalog<Mine>>, Weights) {
    let mut weights = Weights::default();
    let mut names = Vec::new();
    for e in 0..EXPERTS {
        weights.expert(&e.to_string(), e);
        names.push(["up", "offset", "down"].map(|p| format!("{e}.{p}")).into());
    }
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &weights, 0, params(), &names).unwrap();
    (Arc::new(catalog), weights)
}

/// What expert `expert` makes of `x`, from its definition.
fn plain(expert: usize, x: &[f32]) -> Vec<f32> {
    let matrix = |part: &str, len| values(&format!("{expert}.{part}.weight"), len);
    let product = |m: &[f32], x: &[f32]| -> Vec<f32> {
        let rows = m.chunks(x.len());
        rows.map(|m| m.iter().zip(x).map(|(m, x)| m * x).sum())
            .collect()
    };
    let up = product(&matrix("up", INNER * HIDDEN), x);
    let offset = matrix("offset", INNER);
    let act: Vec<f32> = up
        .iter()
        .zip(&offset)
        .map(|(u, o)| (u + o).max(0.0))
        .map(|u| u * u)
        .collect();
    product(&matrix("down", HIDDEN * INNER), &act)
}

fn route() -> Routing {
    let row = |ids: [u16; 2], weights: [f32; 2]| RouteRow {
        ids: ids.into(),
        weights: weights.into(),
    };
    Routing {
        rows: vec![row([3, 0], [0.25, 0.5]), row([4, 3], [1.0, 2.0])],
        order: CombineOrder::ExpertId,
    }
}

#[test]
fn experts_stored_in_two_ways_run_whole_and_split() {
    let (catalog, weights) = layer();
    let records = catalog.layer(0).unwrap();
    assert_eq!(records.layouts().len(), 2);
    let size = |expert| records.of(ExpertKey { layer: 0, expert }).unwrap().size();
    assert!(size(1) < size(0));

    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = || {
        let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
        OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap()
    };
    let x = values("x", 2 * HIDDEN);
    let input = Buffer::from_f32s(&x);
    let (route, rows) = (route(), params().activations);
    let none = RecordArithmetic::default();

    let whole = store();
    let mut batch = queue.batch();
    let experts = request(&whole, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let mut out = backend.alloc(&rows.rows(2)).unwrap();
    <ByParts as RunsExperts<Backend, Mine>>::block(
        &backend,
        &mut batch,
        records.params(),
        records,
        &none,
        &input,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let got = out.to_f32s();

    // As the definition says.
    for (row, (route, got)) in route.rows.iter().zip(got.chunks(HIDDEN)).enumerate() {
        let mut want = vec![0.0_f32; HIDDEN];
        for (&id, weight) in route.ids.iter().zip(&route.weights) {
            let made = plain(id.into(), &x[row * HIDDEN..][..HIDDEN]);
            want.iter_mut()
                .zip(made)
                .for_each(|(w, m)| *w += weight * m);
        }
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{got:?} {want:?}");
        }
    }

    // Two hosts, each with its own store: one has the even experts, the other the odd ones.
    let hosts = [store(), store()];
    let mut batch = queue.batch();
    let parts: Vec<_> = hosts
        .iter()
        .zip([0, 1])
        .map(|(store, odd)| {
            let picks = Picks::select(&route, |id| id % 2 == odd);
            let experts = request(store, 0, &picks, Priority::Demand).unwrap();
            let picks = pick_order(&experts);
            let mut made = backend.alloc(&rows.rows(picks.len())).unwrap();
            <ByParts as RunsExperts<Backend, Mine>>::experts(
                &backend,
                &mut batch,
                records.params(),
                records,
                &none,
                &input,
                experts,
                &mut made,
            )
            .unwrap();
            (picks, made)
        })
        .collect();
    let parts: Vec<_> = parts
        .iter()
        .map(|(picks, rows)| PickRows { picks, rows })
        .collect();
    let mut split = backend.alloc(&rows.rows(2)).unwrap();
    backend
        .moe_combine(
            &mut batch,
            &Squared::activations(&params()),
            &route,
            &parts,
            Sum::Weighted,
            &mut split,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(out.to_bytes(), split.to_bytes());
}

fn config() -> Config {
    let document = r#"{
        "hidden_size": 8, "num_hidden_layers": 2, "vocab_size": 11, "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "linear_attention"], "mlp_layer_types": ["dense", "sparse"],
        "num_attention_heads": 2, "q_lora_rank": 3, "kv_lora_rank": 5, "qk_nope_head_dim": 4, "v_head_dim": 3,
        "index_n_heads": 2, "index_head_dim": 3, "index_topk": 4, "index_kpool": 2,
        "linear_attn_config": {"num_heads": 2, "head_dim": 3, "short_conv_kernel_size": 3},
        "n_routed_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": 3, "intermediate_size": 6,
        "n_shared_experts": 0, "routed_scaling_factor": 1.5, "swiglu_limit": 2.0, "hc_mult": 3
    }"#;
    serde_json::from_str::<Config>(document)
        .unwrap()
        .with_dtype(DType::F32)
}

fn checkpoint() -> Weights {
    let mut w = Weights::default();
    let p = "model.language_model.";
    w.f32(&format!("{p}embed_tokens.weight"), &[VOCAB, HIDDEN]);
    w.f32(&format!("{p}norm.weight"), &[HIDDEN]);
    w.f32("lm_head.weight", &[VOCAB, HIDDEN]);
    for layer in 0..2 {
        let l = format!("{p}layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            w.f32(&format!("{l}.{norm}.weight"), &[HIDDEN]);
        }
        for part in ["attn", "ffn"] {
            w.f32(&format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
            w.f32(&format!("{l}.hc_{part}_base"), &[15]);
            w.f32(&format!("{l}.hc_{part}_scale"), &[3]);
        }
        let a = format!("{l}.self_attn");
        for (name, shape) in [
            ("q_proj.weight", &[6, HIDDEN][..]),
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
        ] {
            w.f32(&format!("{a}.{name}"), shape);
        }
    }
    for (proj, shape) in [
        ("gate", [6, HIDDEN]),
        ("up", [6, HIDDEN]),
        ("down", [HIDDEN, 6]),
    ] {
        w.f32(&format!("{p}layers.0.mlp.{proj}_proj.weight"), &shape);
    }
    w.f32(&format!("{p}layers.1.mlp.gate.weight"), &[EXPERTS, HIDDEN]);
    for e in 0..EXPERTS {
        w.expert(&format!("{p}layers.1.mlp.experts.{e}"), e);
    }
    w
}

#[test]
fn a_whole_model_runs_with_the_crates_own_parts() {
    type Store = OnDemand<Backend, SourceReader<Mine, Weights>>;
    type Model = Glm5<Backend, MyParts, Store>;
    let (config, weights) = (config(), checkpoint());
    let catalog: Arc<ExpertCatalog<Mine>> =
        Arc::new(rheon_arch_glm5::catalog(&config, &Dense, &weights).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap();
    let checkpoint = Checkpoint {
        format: &Dense,
        tensors: &weights,
        coverage: &Coverage::default(),
    };
    let model: Model = rheon_arch_glm5::load(
        Arc::new(Backend::new()),
        config,
        checkpoint,
        (catalog, store),
    )
    .unwrap();

    let tokens: [u32; 3] = [3, 1, 4];
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    // Each sequence has as many tokens. The router may be told other tokens than the model is.
    let run_with = |shape: StepShape,
                    sequences: &mut [&mut Sequence<_, Backend>],
                    tokens: &[u32],
                    told: Option<&[u32]>| {
        let mut plan = Model::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
        let other = told.map(|told| (plan.input(ValueKind::Tokens), told));
        for stage in plan.stages_mut() {
            if let (Block::Router { .. }, Some((other, _))) = (&stage.block, other) {
                stage.inputs[1] = other;
            }
        }
        plan.validate().unwrap();
        let mut values = Bindings::new(&plan);
        for (value, tokens) in [(plan.inputs()[0], tokens)].into_iter().chain(other) {
            let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            let input = Bound::Buffer(Buffer::from_bytes(bytes));
            values.bind(value, input).unwrap();
        }
        let each = tokens.len() / sequences.len();
        let mut step = Step::new(&queue);
        for sequence in &mut *sequences {
            step.stage(sequence, each).unwrap();
        }
        let views: Vec<_> = sequences.iter().map(|s| &**s).collect();
        let (stages, landings) = model.cuts(&plan);
        let mut landings = landings.iter();
        let mut picked = Vec::new();
        step.encode_segmented(
            &queue,
            &plan,
            &(Arch(&model),),
            &mut values,
            &views,
            &stages,
            |done, values| {
                let landing = landings.next().unwrap();
                model.land(done, landing, values)?;
                let Landing::Route(boundary) = landing else {
                    unreachable!("only routes land");
                };
                let route = values.route(boundary.route)?;
                picked.extend(route.rows.iter().map(|r| r.ids.clone()));
                Ok(())
            },
        )
        .unwrap();
        step.submit(&queue)
            .unwrap()
            .finish(sequences, &vec![each; sequences.len()])
            .unwrap();
        let logits = plan.stages().last().unwrap().outputs[0];
        (picked, values.buffer(logits).unwrap().to_f32s())
    };
    let run = |shape, sequence: &mut Sequence<_, Backend>, tokens: &[u32]| {
        run_with(shape, &mut [sequence], tokens, None)
    };
    let mut whole = Sequence::new(model.state().unwrap());
    let (picked, logits) = run(StepShape::Prefill { tokens: 3 }, &mut whole, &tokens);
    let want: Vec<Vec<u16>> = tokens
        .iter()
        .map(|&t| experts_of(t as usize, TOP, EXPERTS).collect())
        .collect();
    assert_eq!(picked, want);
    assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|v| *v != 0.0));

    // Word by word, the same picks and the same scores.
    let mut one = Sequence::new(model.state().unwrap());
    let decoded: Vec<_> = tokens
        .iter()
        .map(|&t| run(StepShape::Decode { sequences: 1 }, &mut one, &[t]))
        .collect();
    assert_eq!(
        decoded.iter().flat_map(|d| d.0.clone()).collect::<Vec<_>>(),
        want
    );
    assert_eq!(
        decoded.iter().flat_map(|d| d.1.clone()).collect::<Vec<_>>(),
        logits
    );

    // Two sequences in one step, whose routers read other tokens.
    let mut pair = [(); 2].map(|()| Sequence::new(model.state().unwrap()));
    let [a, b] = &mut pair;
    let shape = StepShape::Decode { sequences: 2 };
    let (picked, _) = run_with(shape, &mut [a, b], &[3, 1], Some(&[7, 2]));
    let want: Vec<Vec<u16>> = [7, 2].map(|t| experts_of(t, TOP, EXPERTS).collect()).into();
    assert_eq!(picked, want);
}
