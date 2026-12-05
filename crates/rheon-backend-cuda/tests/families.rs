//! Made-up Llamas and a made-up Qwen3.5 on the device, against their authors' public code, as their crates record it; and rows that
//! don't depend on how a prompt is cut, or on the other sequences of a step.

use std::{fs, path::Path, sync::Arc};

use rheon_arch_llama::Llama;
use rheon_arch_qwen35::{Qwen35, catalog, stacks};
use rheon_backend_cuda::Backend;
use rheon_core::{
    Architecture, Backend as _, Commit, Completion as _, DType, Dense, Drive as _, ExpertKey,
    ReadBack as _, Sequence, Step, TensorDesc, TensorSource, TensorView, best_token,
    ir::{Bindings, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader, Stacked};
use rheon_mixers::{Grouped, Keys};
use rheon_states::States;
use rheon_weights_safetensors::Safetensors;

/// A fixture of another crate's tests.
fn fixture(krate: &str, name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(krate)
        .join("tests/fixtures")
        .join(name)
}

fn shape(rows: usize) -> StepShape {
    match rows {
        1 => StepShape::Decode { sequences: 1 },
        tokens => StepShape::Prefill { tokens },
    }
}

fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
    TensorView::new(desc, bytes).unwrap().to_f32s().unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// How far apart two lists are, relative to the largest of the second; infinite if one has a NaN.
fn apart(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(0.0_f32, |top, v| top.max(v.abs()));
    let most = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, |top, v| {
            if v.is_nan() {
                f32::INFINITY
            } else {
                top.max(v)
            }
        });
    most / largest
}

/// Each row's best token.
fn picks(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| best_token(row.iter().copied()))
        .collect()
}

/// Runs a step of `sequences`, each with as many of `tokens`, keeping `accepted` rows of each, and returns the last stage's bytes
/// and the commits.
fn go<A: Architecture<Backend>>(
    backend: &Arc<Backend>,
    model: &A,
    config: &A::Config,
    sequences: &mut [&mut Sequence<A::State, Backend>],
    (tokens, shape, accepted): (&[u32], StepShape, &[usize]),
) -> (Vec<u8>, Vec<Commit>) {
    let plan = A::plan(config, shape, &mut PlanCtx::new(&**backend)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    let rows = tokens.len() / sequences.len();
    for s in sequences.iter_mut() {
        step.stage(s, rows).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let tokens = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), &bytes).unwrap())
        .unwrap();
    values
        .bind(plan.inputs()[0], Bound::Buffer(tokens))
        .unwrap();
    let members: Vec<&Sequence<A::State, Backend>> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, &Arch(model), &mut values, &members)
        .unwrap();
    let commits = step
        .submit(&queue)
        .unwrap()
        .finish(sequences, accepted)
        .unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    (
        backend.read_back(values.buffer(last).unwrap()).unwrap(),
        commits,
    )
}

mod llama {
    use super::*;

    pub type Model = Llama<Backend, Dense>;
    pub type State = States<Backend, <Grouped as Keys<Backend, Dense>>::State>;

    /// A recorded run of a made-up Llama: its weights, config, and each step's tokens and scores.
    pub struct Run(pub Safetensors<Vec<u8>>, pub rheon_arch_llama::Config);

    /// Its weights.
    struct Weights<'a>(&'a Run);

    impl TensorSource for Weights<'_> {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            self.0.0.get(&format!("w.{name}"))
        }
    }

    impl Run {
        pub fn read(case: &str) -> Self {
            let file = Safetensors::read(&fixture(
                "rheon-arch-llama",
                &format!("model_{case}.safetensors"),
            ))
            .unwrap();
            let config = serde_json::from_str(&file.metadata()["config"]).unwrap();
            Self(file, config)
        }

        pub fn dtype(&self) -> DType {
            self.1.dtype.unwrap()
        }

        pub fn steps(&self) -> impl Iterator<Item = usize> + '_ {
            (0..).take_while(|step| self.0.get(&format!("{step}.tokens")).is_some())
        }

        pub fn tokens(&self, step: usize) -> Vec<u32> {
            let tensor = self.0.get(&format!("{step}.tokens")).unwrap();
            tensor
                .bytes()
                .as_chunks()
                .0
                .iter()
                .map(|&t| u32::from_le_bytes(t))
                .collect()
        }

        pub fn scores(&self, step: usize) -> Vec<f32> {
            self.0
                .get(&format!("{step}.scores"))
                .unwrap()
                .to_f32s()
                .unwrap()
        }

        pub fn model(&self, backend: &Arc<Backend>) -> Model {
            rheon_arch_llama::load(Arc::clone(backend), self.1.clone(), &Dense, &Weights(self))
                .unwrap()
        }
    }

    pub const CASES: [&str; 5] = [
        "plain_f32",
        "plain_bf16",
        "biased_f32",
        "biased_bf16",
        "confirm_bf16",
    ];
}

/// The scores of `tokens` as a prompt.
fn llama_prompt(
    backend: &Arc<Backend>,
    run: &llama::Run,
    model: &llama::Model,
    sequence: &mut Sequence<llama::State, Backend>,
    tokens: &[u32],
) -> Vec<f32> {
    let step = (
        tokens,
        StepShape::Prefill {
            tokens: tokens.len(),
        },
        &[tokens.len()][..],
    );
    floats(
        run.dtype(),
        &go(backend, model, model.config(), &mut [sequence], step).0,
    )
}

#[test]
#[ignore = "needs a CUDA device"]
fn llama_runs_are_close_to_the_authors_code() {
    let backend = Arc::new(Backend::new().unwrap());
    for case in llama::CASES {
        let run = llama::Run::read(case);
        let model = run.model(&backend);
        let mut sequence = Sequence::new(model.state().unwrap());
        for step in run.steps() {
            let got = llama_prompt(&backend, &run, &model, &mut sequence, &run.tokens(step));
            let off = apart(&got, &run.scores(step));
            // As the CPU's: what one ordering of sums against another costs.
            let limit = if run.dtype() == DType::F32 {
                1e-5
            } else {
                0.05
            };
            assert!(off <= limit, "{case} {step}: {off}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn llama_rows_do_not_depend_on_how_a_prompt_is_cut_or_beside_others() {
    let backend = Arc::new(Backend::new().unwrap());
    for case in llama::CASES {
        let run = llama::Run::read(case);
        let model = run.model(&backend);
        let vocab = run.1.vocab;
        let tokens: Vec<u32> = run.steps().flat_map(|step| run.tokens(step)).collect();
        let fresh = || Sequence::new(model.state().unwrap());
        let whole = llama_prompt(&backend, &run, &model, &mut fresh(), &tokens);
        for cuts in [vec![1; tokens.len()], vec![3, 9, tokens.len() - 12]] {
            let (mut sequence, mut at) = (fresh(), 0);
            for rows in cuts {
                let got = llama_prompt(
                    &backend,
                    &run,
                    &model,
                    &mut sequence,
                    &tokens[at..at + rows],
                );
                assert_eq!(
                    bits(&got),
                    bits(&whole[at * vocab..(at + rows) * vocab]),
                    "{case}"
                );
                at += rows;
            }
        }
        // Two sequences of unlike lengths, a row of each.
        let (mut a, mut b) = (fresh(), fresh());
        llama_prompt(&backend, &run, &model, &mut a, &tokens[..9]);
        llama_prompt(&backend, &run, &model, &mut b, &tokens[..2]);
        let step = (
            &[tokens[9], tokens[2]][..],
            StepShape::Decode { sequences: 2 },
            &[1, 1][..],
        );
        let (got, _) = go(
            &backend,
            &model,
            model.config(),
            &mut [&mut a, &mut b],
            step,
        );
        let got = floats(run.dtype(), &got);
        assert_eq!(
            bits(&got[..vocab]),
            bits(&whole[9 * vocab..10 * vocab]),
            "{case}"
        );
        assert_eq!(
            bits(&got[vocab..]),
            bits(&whole[2 * vocab..3 * vocab]),
            "{case}"
        );
        // A check of which two rows are kept, then a checkpoint and a fork.
        let mut own = fresh();
        llama_prompt(&backend, &run, &model, &mut own, &tokens[..5]);
        let step = (&tokens[5..11], StepShape::Verify { draft: 5 }, &[2][..]);
        let (_, commits) = go(&backend, &model, model.config(), &mut [&mut own], step);
        assert_eq!((commits, own.position()), (vec![Commit::Truncated], 7));
        let before = own.checkpoint();
        llama_prompt(&backend, &run, &model, &mut own, &tokens[8..10]);
        own.restore(before.clone()).unwrap();
        let mut fork = fresh();
        fork.restore(before).unwrap();
        for sequence in [&mut own, &mut fork] {
            let got = llama_prompt(&backend, &run, &model, sequence, &tokens[7..9]);
            assert_eq!(bits(&got), bits(&whole[7 * vocab..9 * vocab]), "{case}");
        }
    }
}

mod qwen {
    use super::*;

    pub type Model = Qwen35<Backend, Dense, Resident<Backend>>;
    pub type Source = Arc<Stacked<Arc<Safetensors<Vec<u8>>>>>;

    pub fn source() -> Source {
        let file = Safetensors::read(&fixture("rheon-arch-qwen35", "made_up.safetensors")).unwrap();
        Arc::new(Stacked {
            source: Arc::new(file),
            stacks: stacks(),
        })
    }

    pub fn config() -> rheon_arch_qwen35::Config {
        let document = fs::read_to_string(fixture("rheon-arch-qwen35", "made_up.json")).unwrap();
        serde_json::from_str(&document).unwrap()
    }

    /// The model cut to its first `layers` layers, every expert loaded.
    pub fn model(backend: &Arc<Backend>, source: &Source, layers: usize) -> Model {
        let mut config = config();
        config.layers.truncate(layers);
        let catalog = Arc::new(catalog(&config, &Dense, source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
        let experts = config.experts;
        let keys = (0..layers).flat_map(|layer| {
            (0..experts).map(move |expert| ExpertKey {
                layer: u16::try_from(layer).unwrap(),
                expert: u16::try_from(expert).unwrap(),
            })
        });
        let store = Resident::load(&**backend, &reader, keys).unwrap();
        rheon_arch_qwen35::load(Arc::clone(backend), config, &Dense, source, catalog, store)
            .unwrap()
    }

    pub fn tokens(source: &Source) -> Vec<u32> {
        let tokens = source.require("tokens").unwrap();
        tokens
            .bytes()
            .as_chunks()
            .0
            .iter()
            .map(|&t| u32::from_le_bytes(t))
            .collect()
    }
}

type QwenSequence = Sequence<<qwen::Model as Architecture<Backend>>::State, Backend>;

/// The scores of `tokens`, read as one step, cut after each router, whose route lands on the host.
fn qwen_step(
    backend: &Arc<Backend>,
    model: &qwen::Model,
    sequence: &mut QwenSequence,
    tokens: &[u32],
) -> Vec<f32> {
    qwen_steps(backend, model, &mut [sequence], tokens, shape(tokens.len()))
}

/// The same for `sequences`, each with as many of `tokens`, as a step of `shape`.
fn qwen_steps(
    backend: &Arc<Backend>,
    model: &qwen::Model,
    sequences: &mut [&mut QwenSequence],
    tokens: &[u32],
    shape: StepShape,
) -> Vec<f32> {
    let config = model.config();
    let mut cx = PlanCtx::new(&**backend).scoring(Scored::Every);
    let plan = <qwen::Model as Architecture<Backend>>::plan(config, shape, &mut cx).unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    let rows = tokens.len() / sequences.len();
    for sequence in sequences.iter_mut() {
        step.stage(sequence, rows).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let input = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), &bytes).unwrap())
        .unwrap();
    values.bind(plan.inputs()[0], Bound::Buffer(input)).unwrap();
    let members: Vec<&QwenSequence> = sequences.iter().map(|s| &**s).collect();
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &members,
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(sequences, &vec![rows; sequences.len()])
        .unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    floats(
        DType::BF16,
        &backend.read_back(values.buffer(last).unwrap()).unwrap(),
    )
}

#[test]
#[ignore = "needs a CUDA device"]
fn qwen_layers_are_close_to_the_authors_code() {
    let backend = Arc::new(Backend::new().unwrap());
    let source = qwen::source();
    let tokens = qwen::tokens(&source);
    for layers in 1..=qwen::config().layers.len() {
        let model = qwen::model(&backend, &source, layers);
        let mut sequence = Sequence::new(model.state().unwrap());
        let scores = qwen_step(&backend, &model, &mut sequence, &tokens);
        let want = source
            .require(&format!("logits.{layers}"))
            .unwrap()
            .to_f32s()
            .unwrap();
        assert_eq!(scores.len(), want.len(), "{layers}");
        assert!(
            scores.iter().chain(&want).all(|v| v.is_finite()),
            "{layers}"
        );
        // As the CPU's bound: about one of bf16's steps a layer, relative to the larger of a value and one. The CPU's first layer
        // also equals the authors' bits; on the device, whose `exp` is its own, that is to be measured, not assumed.
        let worst = scores
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0_f32, f32::max);
        assert!(
            worst <= f32::from(u8::try_from(layers).unwrap()) / 256.0,
            "{layers}: {worst}"
        );
        let vocab = model.config().vocab;
        assert_eq!(picks(&scores, vocab), picks(&want, vocab), "{layers}");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn qwen_prompt_in_pieces_then_decoding_is_the_whole() {
    let backend = Arc::new(Backend::new().unwrap());
    let source = qwen::source();
    let (tokens, model) = (qwen::tokens(&source), qwen::model(&backend, &source, 4));
    let all = qwen_step(
        &backend,
        &model,
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    let mut pieces = Sequence::new(model.state().unwrap());
    let mut parts = qwen_step(&backend, &model, &mut pieces, &tokens[..5]);
    parts.extend(qwen_step(&backend, &model, &mut pieces, &tokens[5..11]));
    for &token in &tokens[11..] {
        parts.extend(qwen_step(&backend, &model, &mut pieces, &[token]));
    }
    assert_eq!(bits(&parts), bits(&all));
}

/// Two sequences of unlike lengths, a row of each in one step: each row as in its own run.
#[test]
#[ignore = "needs a CUDA device"]
fn qwen_rows_beside_others_are_their_own() {
    let backend = Arc::new(Backend::new().unwrap());
    let source = qwen::source();
    let (tokens, model) = (qwen::tokens(&source), qwen::model(&backend, &source, 4));
    let vocab = model.config().vocab;
    let fresh = || Sequence::new(model.state().unwrap());
    let whole = qwen_step(&backend, &model, &mut fresh(), &tokens[..10]);
    let (mut a, mut b) = (fresh(), fresh());
    qwen_step(&backend, &model, &mut a, &tokens[..9]);
    qwen_step(&backend, &model, &mut b, &tokens[..2]);
    let shape = StepShape::Decode { sequences: 2 };
    let got = qwen_steps(
        &backend,
        &model,
        &mut [&mut a, &mut b],
        &[tokens[9], tokens[2]],
        shape,
    );
    assert_eq!(bits(&got[..vocab]), bits(&whole[9 * vocab..10 * vocab]));
    assert_eq!(bits(&got[vocab..]), bits(&whole[2 * vocab..3 * vocab]));
}
