//! Made-up Llamas on each device backend, against their authors' public code as the fixtures record it; and rows that don't depend on
//! how a prompt is cut, or on the other sequences of a step. Each test is written once, generic over the backend, and declared on
//! each.

use std::{fmt::Debug, sync::Arc};

use rheon_arch_llama::{self as llama, Config, Llama};
use rheon_core::{
    Architecture, Commit, DType, Dense, ReadBack, Sequence, Step, TensorDesc, TensorSource,
    TensorView,
    ir::{Bindings, Bound, PlanCtx, StepShape},
    lower::Arch,
};
use rheon_decoder::spec;
use rheon_layers::{
    attn::{Attend, Rotate, sources::All},
    base::{BiasedLinear, CopyRows, Embedding},
    ffn::FeedForward,
    residual::{Plain, Residual},
};
use rheon_testing::{
    fixtures,
    values::{bits, floats},
};
use rheon_weights_safetensors::Safetensors;

/// What the model asks of a backend, which the tests read from.
trait Runs:
    Debug
    + Attend<All>
    + BiasedLinear<Dense>
    + CopyRows
    + Embedding<Dense>
    + FeedForward<Dense>
    + ReadBack
    + Residual<Plain>
    + Rotate
{
}

impl<B> Runs for B where
    B: Debug
        + Attend<All>
        + BiasedLinear<Dense>
        + CopyRows
        + Embedding<Dense>
        + FeedForward<Dense>
        + ReadBack
        + Residual<Plain>
        + Rotate
{
}

/// A made-up Llama on `B`.
type Model<B> = Llama<B, Dense>;
/// What a sequence of it holds.
type State<B> = <Model<B> as Architecture<B>>::State;

/// A recorded run of a made-up Llama: its weights, config, and each step's tokens and scores.
struct Run(Safetensors<Vec<u8>>, Config);

/// Its weights.
struct Weights<'a>(&'a Run);

impl TensorSource for Weights<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.0.0.get(&format!("w.{name}"))
    }
}

impl Run {
    /// The run that the fixture of `case` records.
    fn read(case: &str) -> Self {
        let path = fixtures!().path(&format!("model_{case}.safetensors"));
        let file = Safetensors::read(&path).unwrap();
        let config = serde_json::from_str(&file.metadata()["config"]).unwrap();
        Self(file, config)
    }

    /// Its activations' type.
    fn dtype(&self) -> DType {
        self.1.dtype.unwrap()
    }

    /// Its steps.
    fn steps(&self) -> impl Iterator<Item = usize> + '_ {
        (0..).take_while(|step| self.0.get(&format!("{step}.tokens")).is_some())
    }

    /// The tokens of `step`.
    fn tokens(&self, step: usize) -> Vec<u32> {
        let tensor = self.0.get(&format!("{step}.tokens")).unwrap();
        let tokens = tensor.bytes().as_chunks().0.iter();
        tokens.map(|&t| u32::from_le_bytes(t)).collect()
    }

    /// The authors' scores of `step`.
    fn scores(&self, step: usize) -> Vec<f32> {
        let tensor = self.0.get(&format!("{step}.scores")).unwrap();
        tensor.to_f32s().unwrap()
    }

    /// The model, on `backend`.
    fn model<B: Runs>(&self, backend: &Arc<B>) -> Model<B> {
        let resolved = llama::spec(&self.1).unwrap().resolve().unwrap();
        spec::build(resolved, Arc::clone(backend), &Dense, &Weights(self)).unwrap()
    }
}

/// The recorded runs.
const CASES: [&str; 5] = [
    "plain_f32",
    "plain_bf16",
    "biased_f32",
    "biased_bf16",
    "confirm_bf16",
];

/// How far apart two lists are, relative to the largest of the second; infinite if one has a NaN.
fn apart(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(0.0_f32, |top, v| top.max(v.abs()));
    let pairs = got.iter().zip(want).map(|(g, w)| (g - w).abs());
    let most = pairs.fold(0.0_f32, |top, v| {
        if v.is_nan() {
            f32::INFINITY
        } else {
            top.max(v)
        }
    });
    most / largest
}

/// Runs a step of `sequences`, each with as many of `tokens`, keeping `accepted` rows of each, and returns the scores and the
/// commits.
fn go<B: Runs>(
    backend: &B,
    (run, model): (&Run, &Model<B>),
    sequences: &mut [&mut Sequence<State<B>, B>],
    (tokens, shape, accepted): (&[u32], StepShape, &[usize]),
) -> (Vec<f32>, Vec<Commit>) {
    let plan = Model::<B>::plan(model.config(), shape, &mut PlanCtx::new(backend)).unwrap();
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
    let members: Vec<&Sequence<State<B>, B>> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, &Arch(model), &mut values, &members)
        .unwrap();
    drop(members);
    let commits = step
        .submit(&queue)
        .unwrap()
        .finish(sequences, accepted)
        .unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    let scores = backend.read_back(values.buffer(last).unwrap()).unwrap();
    (floats(run.dtype(), &scores), commits)
}

/// The scores of `tokens` as a prompt.
fn prompt<B: Runs>(
    backend: &B,
    model: (&Run, &Model<B>),
    sequence: &mut Sequence<State<B>, B>,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let step = (tokens, shape, &[tokens.len()][..]);
    go(backend, model, &mut [sequence], step).0
}

fn a_whole_run_is_close_to_the_authors_code<B: Runs + Clone>(backend: &B) {
    let shared = Arc::new(backend.clone());
    for case in CASES {
        let run = Run::read(case);
        let model = run.model(&shared);
        let mut sequence = Sequence::new(model.state().unwrap());
        for step in run.steps() {
            let got = prompt(backend, (&run, &model), &mut sequence, &run.tokens(step));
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

fn a_row_is_the_same_however_a_prompt_is_cut_and_beside_others<B: Runs + Clone>(backend: &B) {
    let shared = Arc::new(backend.clone());
    for case in CASES {
        let run = Run::read(case);
        let model = run.model(&shared);
        let at_hand = (&run, &model);
        let vocab = run.1.vocab;
        let tokens: Vec<u32> = run.steps().flat_map(|step| run.tokens(step)).collect();
        let fresh = || Sequence::new(model.state().unwrap());
        let whole = prompt(backend, at_hand, &mut fresh(), &tokens);
        for cuts in [vec![1; tokens.len()], vec![3, 9, tokens.len() - 12]] {
            let (mut sequence, mut at) = (fresh(), 0);
            for rows in cuts {
                let got = prompt(backend, at_hand, &mut sequence, &tokens[at..at + rows]);
                let want = &whole[at * vocab..(at + rows) * vocab];
                assert_eq!(bits(&got), bits(want), "{case}");
                at += rows;
            }
        }
        // Two sequences of unlike lengths, a row of each.
        let (mut a, mut b) = (fresh(), fresh());
        prompt(backend, at_hand, &mut a, &tokens[..9]);
        prompt(backend, at_hand, &mut b, &tokens[..2]);
        let next = [tokens[9], tokens[2]];
        let step = (&next[..], StepShape::Decode { sequences: 2 }, &[1, 1][..]);
        let (got, _) = go(backend, at_hand, &mut [&mut a, &mut b], step);
        let rows = |at: usize| bits(&whole[at * vocab..(at + 1) * vocab]);
        assert_eq!(bits(&got[..vocab]), rows(9), "{case}");
        assert_eq!(bits(&got[vocab..]), rows(2), "{case}");
        // A check of which two rows are kept, then a checkpoint and a fork.
        let mut own = fresh();
        prompt(backend, at_hand, &mut own, &tokens[..5]);
        let step = (&tokens[5..11], StepShape::Verify { draft: 5 }, &[2][..]);
        let (_, commits) = go(backend, at_hand, &mut [&mut own], step);
        assert_eq!((commits, own.position()), (vec![Commit::Truncated], 7));
        let before = own.checkpoint();
        prompt(backend, at_hand, &mut own, &tokens[8..10]);
        own.restore(before.clone()).unwrap();
        let mut fork = fresh();
        fork.restore(before).unwrap();
        for sequence in [&mut own, &mut fork] {
            let got = prompt(backend, at_hand, sequence, &tokens[7..9]);
            assert_eq!(bits(&got), bits(&whole[7 * vocab..9 * vocab]), "{case}");
        }
    }
}

/// Declares the tests on the backend an expression gives, each with the attributes after it.
macro_rules! on_each_device {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        rheon_testing::tests_on! {
            [$(#[$attr])*] $backend, [super]:
            a_whole_run_is_close_to_the_authors_code,
            a_row_is_the_same_however_a_prompt_is_cut_and_beside_others,
        }
    };
}

#[cfg(target_os = "macos")]
mod metal {
    use rheon_backend_metal::Backend;
    use rheon_core::{Dense, capability::ExactOn};
    use rheon_decoder::{
        Decoder, NoFeed,
        spec::{Composed, Described},
    };
    use rheon_mixers::Attention;

    on_each_device!(Backend::new().unwrap());

    /// Its attention claims it on Metal, as its cut tests show; its gated feed doesn't yet.
    #[test]
    fn attention_alone_is_exact() {
        fn exact<A: ExactOn<Backend>>() {}
        exact::<Decoder<Described<Composed<Attention, NoFeed>, Dense>, Backend>>();
    }
}

mod cuda {
    on_each_device!(rheon_backend_cuda::Backend::new().unwrap(), #[ignore = "needs a CUDA device"]);
}
