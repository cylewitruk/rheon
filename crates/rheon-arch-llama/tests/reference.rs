//! Every stage of made-up Llamas, on the CPU backend, against their authors' public code.
//!
//! Each stage gets the authors' inputs, so a difference is shown where it begins. `fixtures/generate_models.py` records their runs.

use std::{
    assert_matches,
    cell::{Cell, RefCell},
    collections::HashMap,
    iter,
    path::Path,
    sync::Arc,
};

use rheon_arch_llama::{Config, Llama, load};
use rheon_backend_cpu::{Backend, Buffer, Queue};
use rheon_core::{
    Architecture as _, Backend as _, Commit, DType, Dense, Drive as _, Error, ProductKey, Result,
    Step, TensorDesc, TensorSource, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Stage, StateUse, StepPlan, StepShape, ValueId},
    lower::{Arch, Lower, LowerCx},
};
use rheon_decoder::{
    Decoder, DecoderTerms, Gated, NoDraft, NoExperts, NoTokens, Table,
    spec::{
        self, AttentionSpec, Composed, Described, GatedSpec, GroupedSpec, HeadSizes, Name,
        PlainSpec, Spec, TableSpec,
    },
};
use rheon_layers::{
    base::{AddAt, ExactTerm, LowRank, LowRankRecord},
    ffn::SwigluArithmetic,
    residual::{NormRounding, Plain},
};
use rheon_mixers::{Attention, Grouped, Keys};
use rheon_states::{Paired, States};
use rheon_weights_safetensors::Safetensors;

type Model = Llama<Backend, Dense>;
type FromSpec = Decoder<Described<Composed<Attention>, Dense>, Backend>;

/// A model of Llama's choices, whatever settings it has: Llama's own, or one described in code.
trait Llamas:
    rheon_decoder::Model<
        Quant = Dense,
        Mixer = Attention,
        Feed = Gated,
        Tokens = NoTokens,
        Shortcut = Plain,
        Ends = Table,
        Join = NoDraft,
    >
{
}

impl<M> Llamas for M where
    M: rheon_decoder::Model<
            Quant = Dense,
            Mixer = Attention,
            Feed = Gated,
            Tokens = NoTokens,
            Shortcut = Plain,
            Ends = Table,
            Join = NoDraft,
        >
{
}
type State = States<Backend, Paired<<Grouped as Keys<Backend, Dense>>::State>>;
type Sequence = rheon_core::Sequence<State, Backend>;

/// A recorded run.
struct Run {
    file: Safetensors<Vec<u8>>,
    config: Config,
}

/// Counts how often each tensor is asked for.
struct Checkpoint<'a>(&'a Run, Cell<usize>);

impl TensorSource for Checkpoint<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.1
            .set(self.1.get() + usize::from(name.contains("embed_tokens")));
        self.0.file.get(&format!("w.{name}"))
    }
}

impl Run {
    fn read(case: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/model_{case}.safetensors"));
        let file = Safetensors::read(&path).unwrap();
        let config = serde_json::from_str(&file.metadata()["config"]).unwrap();
        Self { file, config }
    }

    fn dtype(&self) -> DType {
        self.config.dtype.unwrap()
    }

    fn tensor(&self, step: usize, name: &str) -> TensorView<'_> {
        self.file
            .get(&format!("{step}.{name}"))
            .unwrap_or_else(|| panic!("no {name} in step {step}"))
    }

    fn floats(&self, step: usize, name: &str) -> Vec<f32> {
        self.tensor(step, name).to_f32s().unwrap()
    }

    fn buffer(&self, step: usize, name: &str) -> Buffer {
        Buffer::from_bytes(self.tensor(step, name).bytes().to_vec())
    }

    fn steps(&self) -> impl Iterator<Item = usize> {
        (0..).take_while(|step| self.file.get(&format!("{step}.tokens")).is_some())
    }

    fn tokens(&self, step: usize) -> Vec<u32> {
        let tensor = self.tensor(step, "tokens");
        let tokens = tensor.bytes().as_chunks().0.iter();
        tokens.map(|&t| u32::from_le_bytes(t)).collect()
    }

    fn model(&self) -> Model {
        load(
            Arc::new(Backend::new()),
            self.config.clone(),
            &Dense,
            &Checkpoint(self, Cell::new(0)),
        )
        .unwrap()
    }
}

fn floats(dtype: DType, buffer: &Buffer) -> Vec<f32> {
    let bytes = buffer.to_bytes();
    let desc = TensorDesc::new(dtype, [bytes.len() / dtype.size_bytes()]);
    TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
}

/// The recorded names of a plan's values, by the stage that makes them. A mix isn't recorded.
fn names(plan: &StepPlan<Backend>) -> Vec<Vec<String>> {
    let blocks = plan.stages().iter().map(|s| &s.block);
    let mut part = 0;
    blocks
        .map(|block| {
            let before = part;
            if let Block::ResidualEnter { sublayer, .. } | Block::ResidualStep { next: sublayer } =
                block
            {
                part = *sublayer;
            }
            match block {
                Block::Embed => vec!["embedded".into()],
                Block::ResidualEnter { .. } => vec![format!("{part}.input")],
                Block::Attention { .. } | Block::FeedForward { .. } => {
                    vec![format!("{part}.output")]
                }
                Block::ResidualStep { .. } => {
                    vec![format!("{before}.streams"), format!("{part}.input")]
                }
                Block::ResidualExit { .. } => vec![format!("{part}.streams")],
                Block::ResidualMerge { .. } => vec!["merged".into()],
                Block::Head => vec!["scores".into()],
                other => panic!("no name for {other:?}"),
            }
        })
        .collect()
}

/// Lowers as the model does, with the authors' inputs, and keeps what rheon made.
struct Forced<'a> {
    model: &'a Model,
    run: &'a Run,
    step: usize,
    names: HashMap<ValueId, String>,
    made: RefCell<HashMap<String, Bound<Backend>>>,
}

impl Lower<Backend, State> for Forced<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.model.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.model.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, State>) -> Result<()> {
        for input in &stage.inputs {
            let Some(name) = self.names.get(input) else {
                continue;
            };
            let own = cx.values.take(*input)?;
            self.made.borrow_mut().entry(name.clone()).or_insert(own);
            let theirs = self.run.buffer(self.step, name);
            cx.values.bind(*input, Bound::Buffer(theirs))?;
        }
        self.model.lower(stage, cx)
    }
}

fn queue() -> Queue {
    Backend::new().new_queue().unwrap()
}

fn plan<M: Llamas, T: ExactTerm<Backend>>(
    model: &Decoder<M, Backend, NoExperts, T>,
    shape: StepShape,
) -> StepPlan<Backend> {
    let backend = Backend::new();
    let cx = &mut PlanCtx::new(&backend);
    Decoder::<M, Backend, NoExperts, T>::plan(model.config(), shape, cx).unwrap()
}

fn shape(rows: usize) -> StepShape {
    match rows {
        1 => StepShape::Decode { sequences: 1 },
        tokens => StepShape::Prefill { tokens },
    }
}

/// Runs every step with the authors' inputs, and returns what rheon made, by step and name.
fn forced(run: &Run) -> Vec<HashMap<String, Vec<f32>>> {
    let model = run.model();
    let mut sequence = Sequence::new(model.state().unwrap());
    run.steps()
        .map(|step| {
            let rows = run.tokens(step).len();
            let plan = plan(&model, shape(rows));
            let stages = plan.stages().iter().zip(names(&plan));
            let names = stages
                .flat_map(|(stage, names)| stage.outputs.clone().into_iter().zip(names))
                .collect();
            let lowerer = Forced {
                model: &model,
                run,
                step,
                names,
                made: RefCell::default(),
            };
            let mut values = Bindings::new(&plan);
            let tokens = Bound::Buffer(run.buffer(step, "tokens"));
            values.bind(plan.inputs()[0], tokens).unwrap();
            let queue = queue();
            let mut pass = Step::new(&queue);
            pass.stage(&mut sequence, rows).unwrap();
            pass.encode(&plan, &lowerer, &mut values, &[&sequence])
                .unwrap();
            let done = pass.submit(&queue).unwrap();
            done.finish(&mut [&mut sequence], &[rows]).unwrap();
            let last = plan.stages().last().unwrap().outputs[0];
            let mut made = lowerer.made.into_inner();
            made.insert("scores".into(), values.take(last).unwrap());
            made.into_iter()
                .map(|(name, bound)| match bound {
                    Bound::Buffer(buffer) => (name, floats(run.dtype(), &buffer)),
                    other => panic!("{name} is {other:?}"),
                })
                .collect()
        })
        .collect()
}

/// How far apart two lists are, relative to the largest of the second.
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

const CASES: [&str; 5] = [
    "plain_f32",
    "plain_bf16",
    "biased_f32",
    "biased_bf16",
    "confirm_bf16",
];

/// The distance of two lists.
fn distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let squares = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2));
    squares.sum::<f64>()
}

#[test]
fn every_stage_is_close_to_the_authors_code() {
    for case in CASES {
        let run = Run::read(case);
        let parts = 2 * run.config.layers;
        // In `bf16`, what comes after a part that rounds elsewhere is theirs again, so only roundings are between.
        let limit = match run.dtype() {
            DType::F32 => 2e-6,
            _ => 0.02,
        };
        for (step, made) in forced(&run).into_iter().enumerate() {
            // Both ends, what is merged, and the input, the output and the stream of each part.
            assert_eq!(made.len(), 3 + 3 * parts, "{case}");
            for (name, got) in &made {
                let off = apart(got, &run.floats(step, name));
                assert!(off <= limit, "{case} {step} {name}: {off}");
            }
        }
    }
}

#[test]
fn parts_are_closer_to_the_exact_answer_than_the_authors_code() {
    for case in CASES.into_iter().filter(|case| case.ends_with("bf16")) {
        let run = Run::read(case);
        let width = run.config.hidden;
        let steps = forced(&run);
        // Attention in prompts, and row by row, and the other parts.
        for (kind, prompts) in [(0, true), (0, false), (1, true), (1, false)] {
            let (mut ours, mut theirs) = (0.0, 0.0);
            for (step, made) in steps.iter().enumerate() {
                if (run.tokens(step).len() > 1) != prompts {
                    continue;
                }
                for part in (0..2 * run.config.layers).filter(|part| part % 2 == kind) {
                    let exact = run.floats(step, &format!("{part}.exact"));
                    let name = format!("{part}.output");
                    ours += distance(&made[&name], &exact);
                    theirs += distance(&run.floats(step, &name), &exact);
                    let rows = made[&name].chunks(width).zip(exact.chunks(width));
                    for (row, (got, want)) in rows.enumerate() {
                        let off = apart(got, want);
                        assert!(off <= 0.025, "{case} {step} {part} {row}: {off}");
                    }
                }
            }
            assert!(ours <= theirs, "{case} {kind} {prompts}: {ours} {theirs}");
        }
    }
}

/// Runs `tokens` for `sequences`, as many of each, and returns the scores and what was kept.
fn go<M: Llamas, T: ExactTerm<Backend>>(
    model: &Decoder<M, Backend, NoExperts, T>,
    sequences: &mut [&mut Sequence],
    tokens: &[u32],
    shape: StepShape,
    accepted: &[usize],
) -> (Vec<f32>, Vec<Commit>) {
    let plan = plan(model, shape);
    let queue = queue();
    let mut step = Step::new(&queue);
    let rows = tokens.len() / sequences.len();
    for s in sequences.iter_mut() {
        step.stage(s, rows).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let members: Vec<&Sequence> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, &Arch(model), &mut values, &members)
        .unwrap();
    let commits = step
        .submit(&queue)
        .unwrap()
        .finish(sequences, accepted)
        .unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    let scores = values.buffer(last).unwrap();
    (floats(model.loaded().shortcut.dtype, scores), commits)
}

fn prompt<M: Llamas, T: ExactTerm<Backend>>(
    model: &Decoder<M, Backend, NoExperts, T>,
    sequence: &mut Sequence,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    go(model, &mut [sequence], tokens, shape, &[tokens.len()]).0
}

#[test]
fn a_whole_run_is_close_to_the_authors_code() {
    for case in CASES {
        let run = Run::read(case);
        let model = run.model();
        let mut sequence = Sequence::new(model.state().unwrap());
        for step in run.steps() {
            let got = prompt(&model, &mut sequence, &run.tokens(step));
            let off = apart(&got, &run.floats(step, "scores"));
            let limit = match run.dtype() {
                DType::F32 => 1e-5,
                _ => 0.05,
            };
            assert!(off <= limit, "{case} {step}: {off}");
        }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn a_row_is_the_same_however_a_prompt_is_cut_and_beside_others() {
    for case in CASES {
        let run = Run::read(case);
        let model = run.model();
        let vocab = run.config.vocab;
        let tokens: Vec<u32> = run.steps().flat_map(|step| run.tokens(step)).collect();
        let mut sequence = Sequence::new(model.state().unwrap());
        let whole = prompt(&model, &mut sequence, &tokens);
        for cuts in [vec![1; tokens.len()], vec![3, 9, tokens.len() - 12]] {
            let mut sequence = Sequence::new(model.state().unwrap());
            let mut at = 0;
            for rows in cuts {
                let got = prompt(&model, &mut sequence, &tokens[at..at + rows]);
                assert_eq!(
                    bits(&got),
                    bits(&whole[at * vocab..(at + rows) * vocab]),
                    "{case}"
                );
                at += rows;
            }
        }
        // Two sequences of unlike lengths, a row of each.
        let [mut a, mut b] = [(); 2].map(|()| Sequence::new(model.state().unwrap()));
        prompt(&model, &mut a, &tokens[..9]);
        prompt(&model, &mut b, &tokens[..2]);
        let (next, shape) = ([tokens[9], tokens[2]], StepShape::Decode { sequences: 2 });
        let (got, _) = go(&model, &mut [&mut a, &mut b], &next, shape, &[1, 1]);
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
        // A check of which two rows are kept, and then a checkpoint and a fork.
        let mut own = Sequence::new(model.state().unwrap());
        prompt(&model, &mut own, &tokens[..5]);
        let shape = StepShape::Verify { draft: 5 };
        let (_, commits) = go(&model, &mut [&mut own], &tokens[5..11], shape, &[2]);
        assert_eq!((commits, own.position()), (vec![Commit::Truncated], 7));
        let before = own.checkpoint();
        prompt(&model, &mut own, &tokens[8..10]);
        own.restore(before.clone()).unwrap();
        let mut fork = Sequence::new(model.state().unwrap());
        fork.restore(before).unwrap();
        for sequence in [&mut own, &mut fork] {
            let got = prompt(&model, sequence, &tokens[7..9]);
            assert_eq!(bits(&got), bits(&whole[7 * vocab..9 * vocab]), "{case}");
        }
    }
}

/// A checkpoint with other tensors in place of some, or without them.
struct Changed<'a>(&'a Run, Vec<(&'static str, Option<Held>)>);

/// A tensor, held.
type Held = (TensorDesc, Vec<u8>);

impl TensorSource for Changed<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        match self.1.iter().find(|(changed, _)| *changed == name) {
            None => self.0.file.get(&format!("w.{name}")),
            Some((_, tensor)) => {
                let (desc, bytes) = tensor.as_ref()?;
                Some(TensorView::new(desc.clone(), bytes).unwrap())
            }
        }
    }
}

const EMBEDDING: &str = "model.embed_tokens.weight";
const HEAD: &str = "lm_head.weight";

fn changed(config: &Config, checkpoint: &Changed<'_>) -> Result<Model> {
    load(Arc::new(Backend::new()), config.clone(), &Dense, checkpoint)
}

#[test]
fn tied_ends_are_one_matrix_that_is_read_once() {
    for (case, tied) in [("biased_f32", true), ("plain_f32", false)] {
        let run = Run::read(case);
        let checkpoint = Checkpoint(&run, Cell::new(0));
        let model = load(
            Arc::new(Backend::new()),
            run.config.clone(),
            &Dense,
            &checkpoint,
        )
        .unwrap();
        let ends = &model.loaded().ends.1;
        assert_eq!(Arc::ptr_eq(&ends.embedding, &ends.head), tied);
        assert!(checkpoint.1.get() <= 2);
        assert_eq!(run.file.get("w.lm_head.weight").is_none(), tied);
    }
}

#[test]
fn ends_are_tied_under_either_name_unless_they_differ() {
    ends_tied_as(changed);
}

#[test]
fn ends_described_in_code_are_tied_as_llamas_are() {
    ends_tied_as(|config, checkpoint| from_spec(config, checkpoint));
}

/// Ends tied under either name unless they differ, as `changed` loads a model of a changed checkpoint.
fn ends_tied_as<M: Llamas>(changed: impl Fn(&Config, &Changed<'_>) -> Result<Decoder<M, Backend>>) {
    let run = Run::read("biased_f32");
    let tensor = run.file.get(&format!("w.{EMBEDDING}")).unwrap();
    let held = || (tensor.desc().clone(), tensor.bytes().to_vec());
    let mut other = held();
    other.1[2] ^= 0x40;
    let score = |model: &Decoder<M, Backend>| {
        let mut sequence = Sequence::new(model.state().unwrap());
        bits(&prompt(model, &mut sequence, &run.tokens(0)))
    };
    let llama = run.model();
    let mut sequence = Sequence::new(llama.state().unwrap());
    let whole = bits(&prompt(&llama, &mut sequence, &run.tokens(0)));
    for (checkpoint, tied, same) in [
        // Only the other name, both alike, and both unlike.
        (vec![(EMBEDDING, None), (HEAD, Some(held()))], true, true),
        (vec![(HEAD, Some(held()))], true, true),
        (vec![(HEAD, Some(other))], false, false),
    ] {
        let model = changed(&run.config, &Changed(&run, checkpoint)).unwrap();
        let ends = &model.loaded().ends.1;
        assert_eq!(Arc::ptr_eq(&ends.embedding, &ends.head), tied);
        assert_eq!(score(&model) == whole, same);
        // Also without a type in the settings.
        let mut config = run.config.clone();
        config.dtype = None;
        let checkpoint = Changed(&run, vec![(EMBEDDING, None), (HEAD, Some(held()))]);
        let model = changed(&config, &checkpoint).unwrap();
        assert_eq!(model.loaded().shortcut.dtype, DType::F32);
        assert_eq!(score(&model), whole);
    }
    // The same bytes in another shape.
    let mut turned = held();
    turned.0 = TensorDesc::new(DType::F32, [run.config.hidden, run.config.vocab]);
    let checkpoint = Changed(&run, vec![(HEAD, Some(turned))]);
    assert!(changed(&run.config, &checkpoint).is_err());
    let none = Changed(&run, vec![(EMBEDDING, None)]);
    assert!(changed(&run.config, &none).is_err());
    // Not tied, they are two matrices, also if they are alike.
    let mut config = run.config.clone();
    config.tied = false;
    let model = changed(&config, &Changed(&run, vec![(HEAD, Some(held()))])).unwrap();
    let ends = &model.loaded().ends.1;
    assert!(!Arc::ptr_eq(&ends.embedding, &ends.head));
    assert!(changed(&config, &Changed(&run, Vec::new())).is_err());
}

#[test]
fn layers_share_one_table_of_frequencies() {
    let model = Run::read("biased_f32").model();
    let tables: Vec<_> = model
        .loaded()
        .parts
        .iter()
        .filter_map(|part| match &part.work {
            rheon_decoder::Work::Mixer((_, _, weights)) => Some(&weights.rotation),
            rheon_decoder::Work::Feed(_)
            | rheon_decoder::Work::Experts(..)
            | rheon_decoder::Work::Tokens(_) => None,
        })
        .collect();
    assert_eq!(tables.len(), 3);
    assert!(tables.iter().all(|t| Arc::ptr_eq(t, tables[0])));
}

#[test]
fn without_a_type_activations_are_as_the_weights() {
    for (case, dtype) in [("plain_f32", DType::F32), ("plain_bf16", DType::BF16)] {
        let mut run = Run::read(case);
        run.config.dtype = None;
        assert_eq!(run.model().loaded().shortcut.dtype, dtype);
    }
    // A norm in another type changes nothing.
    let mut run = Run::read("plain_bf16");
    run.config.dtype = None;
    let norm = run.file.get("w.model.norm.weight").unwrap();
    let values = norm.to_f32s().unwrap();
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wide = (TensorDesc::new(DType::F32, [values.len()]), bytes);
    let checkpoint = Changed(&run, vec![("model.norm.weight", Some(wide))]);
    let model = changed(&run.config, &checkpoint).unwrap();
    assert_eq!(model.loaded().shortcut.dtype, DType::BF16);
    let of = |model: &Model| {
        let mut sequence = Sequence::new(model.state().unwrap());
        bits(&prompt(model, &mut sequence, &run.tokens(0)))
    };
    assert_eq!(of(&model), of(&run.model()));
}

#[test]
fn a_sequence_of_another_model_is_refused() {
    let run = Run::read("plain_f32");
    let (model, other) = (run.model(), run.model());
    let plan = plan(&model, shape(1));
    let queue = queue();
    let mut sequence = Sequence::new(other.state().unwrap());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 1).unwrap();
    let mut values = Bindings::new(&plan);
    values
        .bind(
            plan.inputs()[0],
            Bound::Buffer(Buffer::from_bytes(vec![0; 4])),
        )
        .unwrap();
    let outcome = step.encode(&plan, &Arch(&model), &mut values, &[&sequence]);
    assert_matches!(outcome, Err(Error::InvalidConfig(_)));
}

#[test]
fn weights_that_dont_fit_or_arent_there_are_refused() {
    let run = Run::read("biased_f32");
    let refused = |change: &dyn Fn(&mut Config)| {
        let mut config = run.config.clone();
        change(&mut config);
        let checkpoint = Checkpoint(&run, Cell::new(0));
        load(Arc::new(Backend::new()), config, &Dense, &checkpoint).is_err()
    };
    assert!(!refused(&|_| {}));
    let changes: [&dyn Fn(&mut Config); 9] = [
        &|c| c.vocab += 1,
        &|c| c.hidden += 1,
        &|c| c.intermediate += 1,
        &|c| c.layers += 1,
        &|c| c.heads *= 2,
        &|c| c.key_heads = 4,
        &|c| c.key_heads = 3,
        &|c| c.tied = false,
        &|c| c.head = 12,
    ];
    for (at, change) in changes.into_iter().enumerate() {
        assert!(refused(change), "{at}");
    }
}

#[test]
fn a_model_without_layers_scores_embeddings() {
    let mut run = Run::read("plain_f32");
    run.config.layers = 0;
    let model = run.model();
    let mut sequence = Sequence::new(model.state().unwrap());
    let got = prompt(&model, &mut sequence, &run.tokens(0));
    let rows = run.tokens(0).len();
    assert_eq!(got.len(), rows * run.config.vocab);
    assert!(
        got.iter().all(|v| v.is_finite())
            && iter::zip(&got, &got[1..]).any(|(a, b)| a.to_bits() != b.to_bits())
    );
}

/// Llama of `config` described in code: its layers' attention and feed, under the names its checkpoints give them.
fn spec_of(c: &Config) -> Spec<Composed<Attention>> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "rounded to f32"
    )]
    let scale = (c.head as f64).sqrt().recip() as f32;
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: c.heads,
            key_heads: c.key_heads,
            key: c.head,
            value: c.head,
            scale,
        },
        shift: 0,
        keys: GroupedSpec {
            biased: c.attention_bias,
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: c.frequencies,
    };
    let feed = GatedSpec {
        biased: c.feed_bias,
        ..GatedSpec::new(c.intermediate, SwigluArithmetic::DEFAULT)
    };
    let spec = Spec::new(c.hidden)
        .joins(PlainSpec {
            eps: c.norm_eps,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: c.tied,
        })
        .layers(c.layers, |layer| {
            layer
                .mixer(attention.clone(), "self_attn")
                .after("input_layernorm");
            layer
                .feed(feed.clone(), "mlp")
                .after("post_attention_layernorm");
        })
        .last("norm")
        .within("model")
        .stops(&c.ends);
    match c.dtype {
        Some(dtype) => spec.rows(dtype),
        None => spec,
    }
}

/// Llama of `config` described in code, built from `source`: each part sharing its declaration's weights.
fn from_spec(config: &Config, source: &impl TensorSource) -> Result<FromSpec> {
    let resolved = spec_of(config).resolve()?;
    spec::build(resolved, Arc::new(Backend::new()), &Dense, source)
}

#[test]
fn llama_described_in_code_loads_its_weights_and_gives_its_bytes() {
    for case in CASES {
        let run = Run::read(case);
        let llama = run.model();
        let mut sequence = Sequence::new(llama.state().unwrap());
        let want = bits(&prompt(&llama, &mut sequence, &run.tokens(0)));

        // Its row type said, or read from the embedding.
        let mut unsaid = run.config.clone();
        unsaid.dtype = None;
        for config in [&run.config, &unsaid] {
            let model = from_spec(config, &Checkpoint(&run, Cell::new(0))).unwrap();
            assert_eq!(model.loaded().shortcut, llama.loaded().shortcut, "{case}");
            assert_eq!(model.ends(), llama.ends(), "{case}");
            let mut sequence = Sequence::new(model.state().unwrap());
            let got = bits(&prompt(&model, &mut sequence, &run.tokens(0)));
            assert_eq!(got, want, "{case}");
        }
    }
}

/// `model` with a made-up low-rank term on the first feed's up product, as the plan addresses it.
fn adapted<M: Llamas>(
    model: Decoder<M, Backend>,
    c: &Config,
) -> Decoder<M, Backend, NoExperts, LowRank> {
    const RANK: usize = 2;
    let made = |n: usize, seed: f32| -> Vec<f32> {
        let mut at = seed;
        let mut next = || {
            at += 0.37;
            at.sin() * 0.3
        };
        (0..n).map(|_| next()).collect()
    };
    let record = LowRankRecord {
        a: Buffer::from_f32s(&made(RANK * c.hidden, 1.0)),
        b: Buffer::from_f32s(&made(c.intermediate * RANK, 2.0)),
        rank: RANK,
        scale: 0.5,
    };
    let product = ProductKey::parse("parts.1.up").unwrap();
    let records = [(product, (record, AddAt::Rounded))].into();
    let terms = DecoderTerms::from_records(model.loaded(), records).unwrap();
    model.with_terms(terms).unwrap()
}

#[test]
fn a_term_on_a_part_of_llama_described_in_code_is_one_on_llamas() {
    let run = Run::read("plain_f32");
    let tokens = run.tokens(0);
    let llama = adapted(run.model(), &run.config);
    let described = from_spec(&run.config, &Checkpoint(&run, Cell::new(0))).unwrap();
    let described = adapted(described, &run.config);
    assert_eq!(scored(&described, &tokens), scored(&llama, &tokens));

    // The term changes the scores.
    assert_ne!(scored(&run.model(), &tokens), scored(&llama, &tokens));
}

/// The bits of `model`'s scores of `tokens` as a prompt.
fn scored<M: Llamas, T: ExactTerm<Backend>>(
    model: &Decoder<M, Backend, NoExperts, T>,
    tokens: &[u32],
) -> Vec<u32> {
    let mut sequence = Sequence::new(model.state().unwrap());
    bits(&prompt(model, &mut sequence, tokens))
}
