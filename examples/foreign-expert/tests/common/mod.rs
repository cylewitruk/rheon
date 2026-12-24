//! What the tests of the crate's model share: a made-up GLM-5 of its experts, its tensors and settings, the model built of its spec, and
//! a step of any model of it.

#![allow(dead_code, reason = "each test uses some of it")]

use std::sync::Arc;

use foreign_expert::{Squared, Words, spec};
use rheon_arch_glm5::Config;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, DType, Dense, Drive, ExpertCatalog, Sequence, Set, Step, TensorDesc, TensorFile,
    ir::{Bindings, Block, Bound, PlanCtx, StepShape, ValueKind},
    lower::Arch,
};
use rheon_decoder::{
    Landing,
    spec::{Built, build_with},
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::moe::ByParts;

pub const HIDDEN: usize = 8;
pub const INNER: usize = 3;
pub const EXPERTS: usize = 5;
/// Every expert fits: a step of three words needs them all.
pub const SLOTS: u32 = 5;
pub const TOP: usize = 2;
pub const VOCAB: usize = 11;

/// The crate's experts, unquantized, run by parts.
pub type Mine = Set<Squared, Dense, ByParts>;
/// A store of them that reads them as they are asked for.
pub type Store = OnDemand<Backend, SourceReader<Mine, TensorFile>>;
/// The model of the crate's experts and route, built of its spec.
pub type Model = Built<Words, Backend, Dense, Store>;

/// Small values that `bf16` holds exactly, so that how an expert is stored doesn't change what it makes.
pub fn values(name: &str, len: usize) -> Vec<f32> {
    let seed: usize = name.bytes().map(usize::from).sum();
    let value = |i: usize| ((seed * 13 + i * 37 + i * i * 7) % 63) as f32 / 32.0 - 1.0;
    (0..len).map(value).collect()
}

/// Adds tensor `name` of `shape` in `dtype` to `w`, of its made-up values.
pub fn add(w: &mut TensorFile, name: &str, dtype: DType, shape: &[usize]) {
    let values = values(name, shape.iter().product());
    let bytes = match dtype {
        DType::BF16 => values
            .iter()
            .flat_map(|v| v.to_le_bytes()[2..].to_vec())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    w.insert(name.into(), TensorDesc::new(dtype, shape), bytes)
        .unwrap();
}

/// The same, in `f32`.
pub fn f32(w: &mut TensorFile, name: &str, shape: &[usize]) {
    add(w, name, DType::F32, shape);
}

/// Adds the expert named `name`, the `expert`th: every second one is stored in half the bytes.
pub fn expert(w: &mut TensorFile, name: &str, expert: usize) {
    let dtype = [DType::F32, DType::BF16][expert % 2];
    add(w, &format!("{name}.up.weight"), dtype, &[INNER, HIDDEN]);
    add(w, &format!("{name}.offset.weight"), DType::F32, &[INNER, 1]);
    add(w, &format!("{name}.down.weight"), dtype, &[HIDDEN, INNER]);
}

/// Two layers of delta attention, a dense layer and then the crate's experts, without shared ones.
pub fn config() -> Config {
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

/// The model's tensors, under the names a checkpoint has.
pub fn checkpoint() -> TensorFile {
    let mut w = TensorFile::default();
    let p = "model.language_model.";
    f32(&mut w, &format!("{p}embed_tokens.weight"), &[VOCAB, HIDDEN]);
    f32(&mut w, &format!("{p}norm.weight"), &[HIDDEN]);
    f32(&mut w, "lm_head.weight", &[VOCAB, HIDDEN]);
    for layer in 0..2 {
        let l = format!("{p}layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            f32(&mut w, &format!("{l}.{norm}.weight"), &[HIDDEN]);
        }
        for part in ["attn", "ffn"] {
            f32(&mut w, &format!("{l}.hc_{part}_fn"), &[15, 3 * HIDDEN]);
            f32(&mut w, &format!("{l}.hc_{part}_base"), &[15]);
            f32(&mut w, &format!("{l}.hc_{part}_scale"), &[3]);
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
            f32(&mut w, &format!("{a}.{name}"), shape);
        }
    }
    for (proj, shape) in [
        ("gate", [6, HIDDEN]),
        ("up", [6, HIDDEN]),
        ("down", [HIDDEN, 6]),
    ] {
        f32(
            &mut w,
            &format!("{p}layers.0.mlp.{proj}_proj.weight"),
            &shape,
        );
    }
    f32(
        &mut w,
        &format!("{p}layers.1.mlp.gate.weight"),
        &[EXPERTS, HIDDEN],
    );
    for e in 0..EXPERTS {
        expert(&mut w, &format!("{p}layers.1.mlp.experts.{e}"), e);
    }
    w
}

/// The model of `config`, built of its spec from `weights`, its experts of its own catalog, read on demand.
pub fn built(config: &Config, weights: &TensorFile) -> Model {
    let resolved = spec(config).unwrap().resolve().unwrap();
    let experts = resolved.experts().unwrap();
    let layers = experts.iter().map(|(names, params)| (names, *params));
    let catalog = Arc::new(ExpertCatalog::held(&Dense, weights, layers).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap();
    let backend = Arc::new(Backend::new());
    build_with(resolved, backend, &Dense, weights, (catalog, store)).unwrap()
}

/// A step of `shape` of `model`, of settings `config`, over `sequences`, as many of `tokens` each, its routers told the tokens `told`
/// where given, else the step's: what each row picked, and every row's logits.
pub fn run_with<A, P>(
    (model, config): (&A, &A::Config),
    shape: StepShape,
    sequences: &mut [&mut Sequence<A::State, Backend>],
    tokens: &[u32],
    told: Option<&[u32]>,
) -> (Vec<Vec<u16>>, Vec<f32>)
where
    A: Drive<Backend, Landing = Landing<P>>,
{
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut plan = A::plan(config, shape, &mut PlanCtx::new(&backend)).unwrap();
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

    // Each route that lands is noted as it lands.
    let views: Vec<_> = sequences.iter().map(|s| &**s).collect();
    let (stages, landings) = model.cuts(&plan);
    let mut landings = landings.iter();
    let mut picked = Vec::new();
    step.encode_segmented(
        &queue,
        &plan,
        &(Arch(model),),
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
}
