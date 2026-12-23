//! A made-up Qwen3.5 with experts against its authors' public code: three layers of gated delta attention and one of attention over
//! all rows, each with routed experts stored stacked and a shared expert. `fixtures/generate.py` records the logits of each first part
//! of its layers. Its prompt's backward is derived on one rank and with its experts split over two and three.

use std::{fs, path::Path, sync::Arc};

use half::bf16;
use rheon_arch_qwen35::{Config, Qwen35, catalog, load, names, spec, stacks};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Completion as _, Dense, Drive, ExpertKey, QuantFormat, Sequence, Step,
    TensorSource as _, best_token,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_decoder::Work;
use rheon_experts::{Home, Resident, SourceReader, Stacked};
use rheon_parallel_expert::{backward_suite, testing::Trained};
use rheon_quant_mlx::Affine;
use rheon_sched_single::testing::{Loaded, Subject};
use rheon_weights_safetensors::Safetensors;

type Model<Q = Dense> = Qwen35<Backend, Q, Resident<Backend>>;
type Source = Arc<Stacked<Arc<Safetensors<Vec<u8>>>>>;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn source() -> Source {
    source_of("made_up")
}

fn source_of(name: &str) -> Source {
    let file = Safetensors::read(&fixture(&format!("{name}.safetensors"))).unwrap();
    Arc::new(Stacked {
        source: Arc::new(file),
        stacks: stacks(),
    })
}

fn document(name: &str) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(fixture(&format!("{name}.json"))).unwrap()).unwrap()
}

fn config() -> Config {
    serde_json::from_value(document("made_up")).unwrap()
}

/// The model cut to its first `layers` layers, every expert loaded.
fn model(source: &Source, layers: usize) -> Model {
    let mut config = config();
    config.layers.truncate(layers);
    model_of(source, &config, &Dense)
}

/// The model of `config`, stored in `format`, every expert loaded.
fn model_of<Q: QuantFormat>(source: &Source, config: &Config, format: &Q) -> Model<Q>
where
    Backend: rheon_layers::base::Embedding<Q>
        + rheon_layers::base::BiasedLinear<Q>
        + rheon_layers::ffn::FeedForward<Q>
        + rheon_layers::ssm::GatedDelta<Q>
        + rheon_layers::moe::MoeBlock<rheon_layers::moe::Swiglu, Q>,
{
    let layers = config.layers.len();
    let catalog = Arc::new(catalog(config, format, source).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
    let keys = (0..layers).flat_map(|layer| {
        (0..config.experts).map(move |e| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(e).unwrap(),
        })
    });
    let backend = Arc::new(Backend::new());
    let store = Resident::load(&*backend, &reader, keys).unwrap();
    load(backend, config, format, source, catalog, store).unwrap()
}

/// The scores of `tokens`, read as one step by a model of `layers` layers, cut after each router, whose route lands on the host.
fn step<A: Drive<Backend>>(
    (model, config, layers): (&A, &A::Config, usize),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
) -> Vec<f32> {
    scored((model, config, layers), sequence, tokens, Scored::Every)
}

/// The same, scoring the rows that `scored` says if it is a prompt chunk: none, if it scores none.
fn scored<A: Drive<Backend>>(
    (model, config, layers): (&A, &A::Config, usize),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    scored: Scored,
) -> Vec<f32> {
    let shape = if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    let backend = Backend::new();
    let plan = A::plan(config, shape, &mut PlanCtx::new(&backend).scoring(scored)).unwrap();
    let (cuts, lands) = model.cuts(&plan);
    // A chunk that scores nothing has no use for the last layer's experts.
    let layers = layers - usize::from(scored == Scored::Nothing && tokens.len() > 1);
    assert_eq!(lands.len(), layers);
    let moe = plan
        .stages()
        .iter()
        .filter(|s| matches!(s.block, Block::Moe { .. }));
    assert_eq!(moe.count(), layers);
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    step.stage(sequence, tokens.len()).unwrap();
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &[&*sequence],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [sequence], &[tokens.len()]).unwrap();
    let last = plan.stages().last().unwrap();
    if last.block != Block::Head {
        return Vec::new();
    }
    let last = last.outputs[0];
    let bytes = values.buffer(last).unwrap().to_bytes();
    (bytes.as_chunks().0.iter())
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect()
}

fn tokens(source: &Source) -> Vec<u32> {
    let tokens = source.require("tokens").unwrap();
    (tokens.bytes().as_chunks().0.iter())
        .map(|&t| u32::from_le_bytes(t))
        .collect()
}

/// Within `tolerance` of `want`, relative to the larger of a value and one: the sums of products, and the recurrence, run in other
/// orders.
fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    let worst = (got.iter().zip(want))
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0_f32, f32::max);
    assert!(worst <= tolerance, "{worst} off");
}

/// Each row's best token, as the engine picks it.
fn picks(scores: &[f32], vocab: usize) -> Vec<u32> {
    let best = |row: &[f32]| best_token(row.iter().copied());
    scores.chunks(vocab).map(best).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The whole model, every expert loaded: its prompt's backward on one rank and on several.
struct Whole;

impl Subject for Whole {
    type Backend = Backend;
    type Model = Model;

    fn model(&self) -> Loaded<Backend, Model> {
        let model = model(&source(), config().layers.len());
        let (config, state) = (model.config().clone(), model.state().unwrap());
        Loaded {
            backend: Arc::new(Backend::new()),
            model,
            config,
            state,
        }
    }

    fn prompt(&self) -> Vec<u32> {
        tokens(&source())
    }

    fn vocab(&self) -> u32 {
        u32::try_from(config().vocab).unwrap()
    }
}

impl Trained for Whole {
    const EXPERTS: bool = true;
    const DRAFTS: bool = false;
}

backward_suite!(Whole);

/// Every layer's routed experts stacked, as described; the shared expert beside them apart.
#[test]
fn routed_experts_are_stacked_and_the_shared_one_apart() {
    let (source, config) = (source(), config());
    let resolved = spec(&config, names::<Dense>(&source).unwrap())
        .unwrap()
        .resolve()
        .unwrap();
    let experts = resolved.experts().unwrap();
    assert_eq!(experts.len(), config.layers.len());
    for (names, params) in &experts {
        assert!(params.stacked, "{}", names.layer);
    }

    let model = model(&source, config.layers.len());
    let shared: Vec<bool> = (model.loaded().parts.iter())
        .filter_map(|part| match &part.work {
            Work::Experts(_, Some((params, _))) => Some(params.feed.stacked),
            _ => None,
        })
        .collect();
    assert_eq!(shared, vec![false; config.layers.len()]);
}

#[test]
fn each_first_part_of_the_layers_is_the_authors() {
    let source = source();
    let tokens = tokens(&source);
    for layers in 1..=config().layers.len() {
        let model = model(&source, layers);
        let mut sequence = Sequence::new(model.state().unwrap());
        let scores = step((&model, model.config(), layers), &mut sequence, &tokens);
        let want = source.require(&format!("logits.{layers}")).unwrap();
        let want = want.to_f32s().unwrap();
        assert!(scores.iter().chain(&want).all(|v| v.is_finite()));
        if layers == 1 {
            // A layer of delta attention and experts rounds as the authors' code does.
            assert_eq!(bits(&scores), bits(&want));
        }
        // Then about one of bf16's steps a layer, measured: 0, 0.0039, 0.0039 and 0.0078.
        let layers_f32 = f32::from(u8::try_from(layers).unwrap());
        close(&scores, &want, layers_f32 / 256.0);
        let vocab = config().vocab;
        assert_eq!(picks(&scores, vocab), picks(&want, vocab), "{layers}");
    }
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let source = source();
    let (tokens, model) = (tokens(&source), model(&source, 4));
    exact(&model);
    let at_hand = (&model, model.config(), 4);
    let mut whole = Sequence::new(model.state().unwrap());
    let all = step(at_hand, &mut whole, &tokens);
    let mut pieces = Sequence::new(model.state().unwrap());
    let mut parts = step(at_hand, &mut pieces, &tokens[..5]);
    parts.extend(step(at_hand, &mut pieces, &tokens[5..11]));
    for &token in &tokens[11..] {
        parts.extend(step(at_hand, &mut pieces, &[token]));
    }
    assert_eq!(bits(&parts), bits(&all));
}

#[test]
fn a_branch_goes_on_from_where_it_was_made() {
    let source = source();
    let (tokens, model) = (tokens(&source), model(&source, 4));
    let at_hand = (&model, model.config(), 4);
    let mut sequence = Sequence::new(model.state().unwrap());
    let all = step(at_hand, &mut sequence, &tokens);
    let vocab = config().vocab;
    let mut trunk = Sequence::new(model.state().unwrap());
    step(at_hand, &mut trunk, &tokens[..7]);
    let made = trunk.checkpoint();
    // The trunk goes another way first.
    step(at_hand, &mut trunk, &[1, 2, 3]);
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let rest = step(at_hand, &mut branch, &tokens[7..]);
    assert_eq!(bits(&rest), bits(&all[7 * vocab..]));
}

/// The layer and row whose router ties exactly in the converted reference.
const TIED: (usize, usize) = (2, 3);

#[test]
fn a_checkpoint_as_mlx_converts_it_is_read() {
    let (source, document) = (source_of("converted"), document("converted"));
    let gaps = source.require("gaps").unwrap().to_f32s().unwrap();
    let ties: Vec<usize> = (0..gaps.len()).filter(|&at| gaps[at] == 0.0).collect();
    assert_eq!(ties, [TIED.0 * gaps.len() / 4 + TIED.1]);
    let format: Affine = serde_json::from_value(document["quantization"].clone()).unwrap();
    let full: Config = serde_json::from_value(document).unwrap();
    let vocab = full.vocab;
    for layers in 1..=full.layers.len() {
        let mut config = full.clone();
        config.layers.truncate(layers);
        let model = model_of(&source, &config, &format);
        let mut sequence = Sequence::new(model.state().unwrap());
        let at_hand = (&model, model.config(), layers);
        let scores = step(at_hand, &mut sequence, &tokens(&source));
        let want = source
            .require(&format!("logits.{layers}"))
            .unwrap()
            .to_f32s()
            .unwrap();
        assert!(scores.iter().chain(&want).all(|v| v.is_finite()));
        assert_eq!(picks(&scores, vocab), picks(&want, vocab), "{layers}");
        // The authors' products use weights rounded to bf16, rheon's as stored. In the third layer, row 3's router ties its last pick
        // with the next expert exactly, the only tie of all: from there that row may take the other.
        assert_eq!(scores.len(), want.len());
        let off = |(g, w): (&[f32], &[f32])| {
            let off = g
                .iter()
                .zip(w)
                .map(|(g, w)| (g - w).abs() / w.abs().max(1.0));
            off.fold(0.0_f32, f32::max)
        };
        let rows: Vec<f32> = scores
            .chunks(vocab)
            .zip(want.chunks(vocab))
            .map(off)
            .collect();
        let layers_f32 = f32::from(u8::try_from(layers).unwrap());
        for (row, off) in rows.iter().enumerate() {
            let limit = if layers >= 3 && row == TIED.1 {
                0.125
            } else {
                layers_f32 / 64.0
            };
            assert!(*off <= limit, "{layers} {row}: {rows:?}");
        }
    }
}

#[test]
fn a_prompt_scores_its_last_row_alone_or_nothing() {
    let source = source();
    let (tokens, model) = (tokens(&source), model(&source, 4));
    let (at_hand, vocab) = ((&model, model.config(), 4), config().vocab);
    let mut whole = Sequence::new(model.state().unwrap());
    let all = step(at_hand, &mut whole, &tokens);
    let mut chunks = Sequence::new(model.state().unwrap());
    let none = scored(at_hand, &mut chunks, &tokens[..5], Scored::Nothing);
    assert_eq!(none, [0.0_f32; 0]);
    let last = scored(at_hand, &mut chunks, &tokens[5..11], Scored::Last);
    assert_eq!(bits(&last), bits(&all[10 * vocab..11 * vocab]));
    for (at, &token) in tokens.iter().enumerate().skip(11) {
        let row = step(at_hand, &mut chunks, &[token]);
        assert_eq!(bits(&row), bits(&all[at * vocab..(at + 1) * vocab]));
    }
}

#[test]
fn names_are_under_the_homes_prefix_or_from_the_root() {
    let config = config();
    let named = |home| spec(&config, home).unwrap().resolve().unwrap().names();

    // Under a prefix, its last dot is the spec's own; the head is from the root.
    let usual = named(Home::new("language_model.model.", "language_model.lm_head"));
    for name in [
        "language_model.model.embed_tokens",
        "language_model.lm_head",
        "language_model.model.norm",
        "language_model.model.layers.0.mlp.gate",
    ] {
        assert!(usual.contains(name), "{name}: {usual:?}");
    }

    // Without one, every name is from the root.
    let root = named(Home::new("", "lm_head"));
    for name in [
        "embed_tokens",
        "lm_head",
        "norm",
        "layers.0.linear_attn.in_proj_qkv",
        "layers.3.self_attn.q_proj",
    ] {
        assert!(root.contains(name), "{name}: {root:?}");
    }
    assert!(!root.iter().any(|name| name.starts_with('.')), "{root:?}");
}
