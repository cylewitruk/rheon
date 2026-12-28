//! LoRA on the `plain_f32` Llama: its gradients against its authors' code differentiated by `torch` and against numerical ones, one
//! update against `torch.optim.Adam`'s, and what an update keeps and refuses. `fixtures/generate_train.py` records the reference.

#[path = "train/chunks.rs"]
mod chunks;
#[path = "train/device.rs"]
mod device;
#[path = "train/resident_moe.rs"]
mod resident_moe;
#[path = "train/resume.rs"]
mod resume;
#[path = "sequences/mod.rs"]
mod sequences;
#[path = "train/stacked.rs"]
mod stacked;

use std::{
    assert_matches,
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    ptr,
    sync::Arc,
};

use rheon_arch_llama::{self as llama, Config, Llama, LlamaChoices};
use rheon_backend_cpu::{Backend, Buffer, Completion, Signal};
use rheon_core::{
    Architecture, Backend as Device, Batch as _, Completion as _, DType, Dense, Error, ParamKey,
    ParamUse, ProductKey, Queue as _, Result, Sequence, Step, TensorSource, TensorView,
    capability::{Stats as _, Trains},
    ir::{Bindings, Block, Bound, PlanCtx, Seeds, StepPlan, StepShape, backward},
    lower::{self, Arch, ArchBack, ArchStats, Lower},
};
use rheon_decoder::DecoderError;
use rheon_decoder::{
    Decoder, NoExperts, Overlaid,
    spec::{self, Described},
};
use rheon_layers::base::{
    AddAt, ExactTerm, LowRank, LowRankRecord, SavesTerms, TermRecords, TokenStats as _, Version,
};
use rheon_testing::cause;
use rheon_testing::{
    fixtures,
    values::{bits, near},
};
use rheon_train::{Adam, CrossEntropy, Example, Folds, Optimizer, Run, SavesState, Trainer};
use rheon_weights_safetensors::Safetensors;
use sequences::update;

/// Tensor `name` of fixture `file`, as `f32`s, read once a thread: numerical gradients ask for it for each value they move.
fn fixture(file: &str, name: &str) -> Vec<f32> {
    thread_local! {
        static READ: RefCell<HashMap<(String, String), Vec<f32>>> = RefCell::new(HashMap::new());
    }
    let key = (file.to_owned(), name.to_owned());
    READ.with_borrow_mut(|read| {
        (read.entry(key))
            .or_insert_with(|| fixtures!(file, name))
            .clone()
    })
}

/// The model with terms of kind `T`.
type Of<T> = Decoder<Described<LlamaChoices, Dense>, Backend, NoExperts, T, Overlaid>;
type Adapted = Of<LowRank>;
/// The settings it runs with.
type Running = spec::Running<LlamaChoices>;
type Queue = <Backend as Device>::Queue;

const FILE: &str = "train_plain_f32";
const RANK: usize = 2;
const SCALE: f32 = 0.5;
const RATE: f64 = 1e-2;

/// The fixture's weights, named without their prefix.
struct Weights(Safetensors<Vec<u8>>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.0.get(&format!("w.{name}"))
    }
}

/// The same model description and tensors on every backend.
fn source() -> (Config, Weights) {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_plain_f32.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let config: Config = serde_json::from_str(&file.metadata()["config"]).unwrap();
    (config, Weights(file))
}

/// The dense fixture built on the CPU.
fn base() -> (Llama<Backend, Dense>, Running) {
    let (config, weights) = source();
    let resolved = llama::spec(&config).unwrap().resolve().unwrap();
    let model = spec::build(resolved, Arc::new(Backend::new()), &Dense, &weights).unwrap();
    let running = model.config().clone();
    (model, running)
}

/// Every product's address that the fixture gives a term.
fn products() -> Vec<String> {
    let mut all = Vec::new();
    for layer in 0..3 {
        let (attention, feed) = (2 * layer, 2 * layer + 1);
        for name in ["queries", "keys", "values", "output"] {
            all.push(format!("parts.{attention}.keys.{name}"));
        }
        for name in ["gate", "up", "down"] {
            all.push(format!("parts.{feed}.{name}"));
        }
    }
    all.push("ends.head".into());
    all
}

fn key(product: &str) -> ParamKey {
    ParamKey::Term(ProductKey::parse(product).unwrap())
}

/// The model with the fixture's terms, each made by `factors` of the fixture's `a` and `b`.
fn adapted(
    factors: impl Fn(&str, Vec<f32>, Vec<f32>) -> (Vec<f32>, Vec<f32>),
) -> (Adapted, Running) {
    adapted_as::<LowRank>(factors)
}

/// As [`adapted`], of term kind `T`.
fn adapted_as<T>(
    factors: impl Fn(&str, Vec<f32>, Vec<f32>) -> (Vec<f32>, Vec<f32>),
) -> (Of<T>, Running)
where
    T: ExactTerm<Backend, Record = LowRankRecord<Backend>>,
{
    let (model, config) = base();
    let model = model
        .with_term_records(fixture_records::<Backend>(Buffer::from_f32s, factors))
        .unwrap();
    (model, config)
}

/// The fixture's terms, each made by `factors` of the fixture's `a` and `b`.
fn fixture_records<B: Device>(
    upload: impl Fn(&[f32]) -> B::Buffer,
    factors: impl Fn(&str, Vec<f32>, Vec<f32>) -> (Vec<f32>, Vec<f32>),
) -> TermRecords<LowRankRecord<B>> {
    let mut records = BTreeMap::new();
    for product in products() {
        let (a, b) = factors(
            &product,
            fixture(FILE, &format!("{product}.a")),
            fixture(FILE, &format!("{product}.b")),
        );
        let record = LowRankRecord {
            a: upload(&a),
            b: upload(&b),
            rank: RANK,
            scale: SCALE,
        };
        records.insert(
            ProductKey::parse(&product).unwrap(),
            (record, AddAt::Rounded),
        );
    }
    records
}

/// The model with the fixture's terms as they are.
fn fixture_model() -> (Adapted, Running) {
    adapted(|_, a, b| (a, b))
}

/// A trainer of `model` that trains `keys` with Adam at the fixture's rate, by `optimizer`.
fn trainer<A: Architecture<Backend>, P: Optimizer<Backend>>(
    (model, config): (A, A::Config),
    keys: &[String],
    optimizer: P,
) -> Trainer<Backend, A, Queue, CrossEntropy, P> {
    let backend = Arc::new(Backend::new());
    let queue = backend.new_queue().unwrap();
    let keys = keys.iter().map(|k| key(k)).collect();
    Trainer::new(
        (backend, queue),
        (model, config),
        keys,
        (CrossEntropy, optimizer),
    )
}

/// The fixture's base model's version, as runs name it.
fn version() -> Version {
    Version {
        name: "plain_f32".into(),
        revision: "fixture".into(),
    }
}

/// A new run in a folder of its own.
fn new_run() -> (tempfile::TempDir, PathBuf, Run) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run");
    let run = Run::create(&path, "lora", &version()).unwrap();
    (dir, path, run)
}

/// Every term's records, as bits.
fn snapshot<A: Trains<Backend>>(model: &A) -> Vec<Vec<u32>> {
    products()
        .iter()
        .map(|p| bits(&records(model, p)))
        .collect()
}

/// The optimizer's state of every record, as `trainer` would save it into `run`.
fn moments<A, Q, P>(
    trainer: &Trainer<Backend, A, Q, CrossEntropy, P>,
    run: &Run,
) -> BTreeMap<String, Vec<u8>>
where
    A: Trains<Backend> + SavesTerms<Backend>,
    P: SavesState<Backend>,
{
    let [_, (_, state)] = trainer.files(run, 0, "").unwrap();
    state
        .tensors
        .into_iter()
        .map(|(name, (_, bytes))| (name, bytes))
        .collect()
}

fn adam() -> Adam {
    Adam {
        rate: RATE,
        ..Adam::default()
    }
}

/// `sums`' tensors of `product`, joined.
fn joined(sums: &BTreeMap<ParamKey, Vec<Buffer>>, product: &str) -> Vec<f32> {
    sums[&key(product)]
        .iter()
        .flat_map(Buffer::to_f32s)
        .collect()
}

/// The fixture's `A` and `B` of `product` under `suffix`, joined.
fn factors(product: &str, [a, b]: [&str; 2]) -> Vec<f32> {
    let mut all = fixture(FILE, &format!("{product}.{a}"));
    all.extend(fixture(FILE, &format!("{product}.{b}")));
    all
}

/// The model's `A` and `B` of `product`, joined.
fn records<A: Trains<Backend>>(model: &A, product: &str) -> Vec<f32> {
    let params = model.params(&key(product)).unwrap();
    params.into_iter().flat_map(Buffer::to_f32s).collect()
}

#[test]
fn every_terms_gradient_is_autograds_of_the_authors_model() {
    let trainer = trainer(fixture_model(), &products(), adam());
    let gradients = trainer.gradients(&update()).unwrap().unwrap();
    near(&[gradients.loss], &fixture(FILE, "loss"), 1e-5, "loss");
    for product in products() {
        let want = factors(&product, ["da", "db"]);
        near(&joined(&gradients.sums, &product), &want, 1e-5, &product);
    }
}

#[test]
fn one_update_is_torchs_adam_step() {
    let mut trainer = trainer(fixture_model(), &products(), adam());
    let loss = trainer.update(&update()).unwrap().unwrap();
    near(&[loss], &fixture(FILE, "loss"), 1e-5, "loss");
    assert_eq!(trainer.count(), 1);
    for product in products() {
        let want = factors(&product, ["a1", "b1"]);
        near(&records(trainer.model(), &product), &want, 1e-6, &product);
    }
}

/// The derivative of the update's loss along each of `entries` of `product`'s factor `which` (`A` 0, `B` 1), by central differences.
fn numerical_at(examples: &[Example], product: &str, which: usize, entries: &[usize]) -> Vec<f32> {
    let trained = [product.to_owned()];
    let start = fixture(FILE, &format!("{product}.{}", ["a", "b"][which]));
    let loss = |values: &[f32]| -> f64 {
        let moved = adapted(|name, a, b| match (name == product, which) {
            (true, 0) => (values.to_vec(), b),
            (true, _) => (a, values.to_vec()),
            (false, _) => (a, b),
        });
        let loss = trainer(moved, &trained, adam())
            .gradients(examples)
            .unwrap()
            .unwrap()
            .loss;
        f64::from(loss)
    };
    let h = 1e-2_f32;
    (entries.iter())
        .map(|&n| {
            let at = |by: f32| {
                let mut moved = start.clone();
                moved[n] += by;
                loss(&moved)
            };
            #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
            let slope = ((at(h) - at(-h)) / f64::from(2.0 * h)) as f32;
            slope
        })
        .collect()
}

/// The gradient of `examples`' loss by `product`'s `A` (`which` 0) or `B` (1), each sequence in chunks of at most `rows` rows.
fn gradient(product: &str, which: usize, examples: &[Example], rows: usize) -> Vec<f32> {
    let sums = trainer(fixture_model(), &[product.to_owned()], adam())
        .chunks(NonZeroUsize::new(rows).unwrap())
        .gradients(examples)
        .unwrap()
        .unwrap()
        .sums;
    sums[&key(product)][which].to_f32s()
}

/// The numerical gradient of `examples`' loss by every value of `product`'s `A` (`which` 0) or `B` (1).
fn numerical(product: &str, which: usize, examples: &[Example]) -> Vec<f32> {
    let values = fixture(FILE, &format!("{product}.{}", ["a", "b"][which])).len();
    numerical_at(examples, product, which, &(0..values).collect::<Vec<_>>())
}

#[test]
fn gradients_agree_with_numerical_ones_in_one_chunk_and_in_chunks() {
    let examples = update();
    // A deep term's `A` and a late one's `B`, and the head's `A`, whole.
    for (product, which) in [
        ("parts.0.keys.queries", 0),
        ("parts.5.down", 1),
        ("ends.head", 0),
    ] {
        let want = numerical(product, which, &examples);
        // Each sequence in one chunk, and in chunks of three rows.
        for rows in [7, 3] {
            near(
                &gradient(product, which, &examples, rows),
                &want,
                1e-3,
                product,
            );
        }
    }
}

#[test]
fn every_factors_gradient_agrees_with_numerical_ones_at_its_first_middle_and_last_values() {
    let examples = update();
    let gradients = trainer(fixture_model(), &products(), adam())
        .gradients(&examples)
        .unwrap()
        .unwrap();
    for product in products() {
        for which in [0, 1] {
            let got = gradients.sums[&key(&product)][which].to_f32s();
            // The first and last values, and one past the middle: both rank rows of `A`, both rank columns of `B`.
            let entries = [0, got.len() / 2 + 1, got.len() - 1];
            let got: Vec<f32> = entries.iter().map(|&n| got[n]).collect();
            let want = numerical_at(&examples, &product, which, &entries);
            near(
                &got,
                &want,
                1e-3,
                &format!("{product}, {}", ["A", "B"][which]),
            );
        }
    }
}

#[test]
fn b_at_zero_gives_bs_gradient_and_none_of_a() {
    let zero_b = adapted(|_, a, b| (a, vec![0.0; b.len()]));
    let gradients = trainer(zero_b, &products(), adam())
        .gradients(&update())
        .unwrap()
        .unwrap();
    for product in products() {
        let [da, db] = [0, 1].map(|n| gradients.sums[&key(&product)][n].to_f32s());
        assert!(da.iter().all(|&v| v == 0.0), "{product}: dA {da:?}");
        assert!(db.iter().any(|&v| v != 0.0), "{product}: dB is zero");
    }
}

#[test]
fn terms_of_the_last_layer_alone_have_no_backward_below_them() {
    let last = ["parts.4.keys.values", "parts.5.up"].map(str::to_owned);
    let (model, config) = fixture_model();
    let keys: Vec<ParamKey> = last.iter().map(|k| key(k)).collect();
    let rows = update()[0].tokens.len();
    let training = model.uses(&keys, rows).unwrap();
    let backend = Backend::new();
    let mut ctx = PlanCtx::new(&backend).training(training);
    let plan = Adapted::plan(&config, StepShape::Prefill { tokens: rows }, &mut ctx).unwrap();
    let stats = plan
        .stages()
        .iter()
        .find(|s| matches!(s.block, Block::HeadStats { .. }))
        .unwrap();
    let seeds = Seeds {
        values: vec![stats.outputs[0]],
        ..Seeds::default()
    };
    let derived = backward(&plan, &seeds).unwrap();
    let below = derived
        .plan
        .stages()
        .iter()
        .any(|stage| match &stage.block {
            Block::Back(back) => matches!(
                back.of,
                Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } if sublayer < 4
            ),
            _ => false,
        });
    assert!(!below, "a backward below the lowest trained part");
    let gradients = trainer((model, config), &last, adam())
        .gradients(&update())
        .unwrap()
        .unwrap();
    for product in &last {
        near(
            &joined(&gradients.sums, product),
            &factors(product, ["da", "db"]),
            1e-5,
            product,
        );
    }
    // The head's term alone.
    let head = ["ends.head".to_owned()];
    let gradients = trainer(fixture_model(), &head, adam())
        .gradients(&update())
        .unwrap()
        .unwrap();
    near(
        &joined(&gradients.sums, "ends.head"),
        &factors("ends.head", ["da", "db"]),
        1e-5,
        "head",
    );
}

#[test]
fn an_update_with_nothing_to_learn_changes_nothing() {
    let mut trainer = trainer(fixture_model(), &products(), adam());
    let before = records(trainer.model(), "parts.1.gate");
    let masked: Vec<Example> = update()
        .into_iter()
        .map(|mut e| {
            e.mask.fill(false);
            e
        })
        .collect();
    assert_eq!(trainer.update(&masked).unwrap(), None);
    assert_eq!(trainer.count(), 0);
    assert_eq!(
        bits(&records(trainer.model(), "parts.1.gate")),
        bits(&before)
    );
}

/// Adam that fails on the step of its `n`th record, after the ones before were stepped.
struct Failing {
    /// Records to process before failure.
    after: usize,
    /// Records visited.
    visited: Cell<usize>,
    /// When given, surface the failure through the batch completion.
    wait: Option<Completion>,
}

impl Optimizer<Backend> for Failing {
    type State = <Adam as Optimizer<Backend>>::State;

    fn state(&self, backend: &Backend, params: &[&Buffer]) -> Result<Self::State> {
        adam().state(backend, params)
    }

    fn step(
        &self,
        backend: &Backend,
        batch: &mut <Backend as Device>::Batch,
        numbered: (u32, &Self::State),
        params: &[&Buffer],
        gradients: &[&Buffer],
    ) -> Result<(Vec<Buffer>, Self::State)> {
        let at = self.visited.get();
        self.visited.set(at + 1);
        if at == self.after {
            if let Some(done) = &self.wait {
                batch.wait(done);
            } else {
                return Err(io::Error::from(io::ErrorKind::Interrupted).into());
            }
        }
        adam().step(backend, batch, numbered, params, gradients)
    }
}

/// A failed dependency reaches the caller with its fault and source before publication.
#[test]
fn optimizer_completion_preserves_device_loss() {
    let (signal, done) = Signal::new();
    let failure = Arc::new(Error::device_lost(io::Error::from(
        io::ErrorKind::BrokenPipe,
    )));
    signal.resolve(Err(Arc::clone(&failure)));
    let failing = Failing {
        after: 1,
        visited: Cell::new(0),
        wait: Some(done),
    };
    let mut trainer = trainer(fixture_model(), &products(), failing);
    let before = snapshot(trainer.model());

    let error = trainer.update(&update()).unwrap_err();
    assert_matches!(error.fault(), Some(Error::DeviceLost(_)));
    assert!(ptr::eq(error.primary(), Arc::as_ptr(&failure)));
    assert_eq!(cause::<io::Error>(&error).kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(trainer.count(), 0);
    assert_eq!(snapshot(trainer.model()), before);
}

#[test]
fn a_failed_update_leaves_the_model_and_the_count_as_they_were() {
    let all = products();
    let snapshot = |model: &Adapted| -> Vec<Vec<u32>> {
        all.iter().map(|p| bits(&records(model, p))).collect()
    };
    // A failure in the step after a record was stepped.
    let mut failing = trainer(
        fixture_model(),
        &all,
        Failing {
            after: 1,
            visited: Cell::new(0),
            wait: None,
        },
    );
    let before = snapshot(failing.model());
    assert_matches!(failing.update(&update()), Err(Error::Io(source)) if source.kind() == io::ErrorKind::Interrupted);
    assert_eq!(failing.count(), 0);
    assert_eq!(snapshot(failing.model()), before);
    // A failure in the second sequence's step after the first's ran: a token the model has no row of.
    let mut trainer = trainer(fixture_model(), &all, adam());
    let mut broken = update();
    broken[1].tokens[2] = u32::MAX;
    assert_matches!(trainer.update(&broken), Err(_));
    assert_eq!(trainer.count(), 0);
    assert_eq!(snapshot(trainer.model()), before);
    // Then on each, a whole update goes on as if the failure had not been tried: bitwise a clean trainer's.
    let mut clean = self::trainer(fixture_model(), &all, adam());
    clean.update(&update()).unwrap();
    failing.update(&update()).unwrap();
    assert_eq!(
        (failing.count(), snapshot(failing.model())),
        (1, snapshot(clean.model()))
    );
    trainer.update(&update()).unwrap();
    assert_eq!(
        (trainer.count(), snapshot(trainer.model())),
        (1, snapshot(clean.model()))
    );
    near(
        &records(clean.model(), "parts.1.gate"),
        &factors("parts.1.gate", ["a1", "b1"]),
        1e-6,
        "gate",
    );
}

/// A step of two tokens of `model` in a sequence of `state`.
fn run_in(model: &Adapted, state: <Adapted as Architecture<Backend>>::State) -> Result<()> {
    let (backend, config) = (Backend::new(), model.config().clone());
    let plan = Adapted::plan(
        &config,
        StepShape::Prefill { tokens: 2 },
        &mut PlanCtx::new(&backend),
    )?;
    let queue = backend.new_queue()?;
    let mut sequence = Sequence::new(state);
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 2)?;
    let mut values = Bindings::new(&plan);
    let tokens = Buffer::from_bytes([1_u32, 2].iter().flat_map(|t| t.to_le_bytes()).collect());
    values.bind(plan.inputs()[0], Bound::Buffer(tokens))?;
    step.encode(&plan, &Arch(model), &mut values, &[&sequence])
}

#[test]
fn a_sequence_of_the_model_before_an_update_is_refused_after_it() {
    let mut trainer = trainer(fixture_model(), &products(), adam());
    let old = trainer.model().state().unwrap();
    trainer.update(&update()).unwrap();
    let error = run_in(trainer.model(), old).map(drop).unwrap_err();
    assert_matches!(cause::<DecoderError>(&error), DecoderError::Sequence);
}

#[test]
fn a_publication_with_a_record_of_other_sizes_changes_nothing() {
    let (mut model, _) = fixture_model();
    let old = model.state().unwrap();
    let all = products();
    let before: Vec<_> = all.iter().map(|p| bits(&records(&model, p))).collect();
    let (gate, up) = ("parts.1.gate", "parts.1.up");
    // Each product's factors, as the model has them.
    let held: BTreeMap<&str, [Vec<f32>; 2]> = [gate, up]
        .map(|product| {
            let params = model.params(&key(product)).unwrap();
            let factors: Vec<_> = params.into_iter().map(Buffer::to_f32s).collect();
            (product, <[_; 2]>::try_from(factors).unwrap())
        })
        .into();
    let record = |[a, b]: [Vec<f32>; 2], rank| LowRankRecord {
        a: Buffer::from_f32s(&a),
        b: Buffer::from_f32s(&b),
        rank,
        scale: SCALE,
    };
    let factored = |product| held[product].clone();
    // One whose `b` has a value more, and one of the same tensors of rank zero.
    let [a, mut b] = factored(up);
    b.push(0.0);
    for other in [record([a, b], RANK), record(factored(up), 0)] {
        // After a first record that fits.
        let [a, b] = factored(gate);
        let fits = record([a.iter().map(|v| v + 1.0).collect(), b], RANK);
        let published = model.publish(vec![(key(gate), fits), (key(up), other)]);
        assert_matches!(published, Err(Error::Mismatch(_)));
        let after: Vec<_> = all.iter().map(|p| bits(&records(&model, p))).collect();
        assert_eq!(after, before);
    }
    // The model's sequences are still its own.
    run_in(&model, old).unwrap();
}

#[test]
fn a_backward_of_a_stage_without_one_is_refused_before_encoding() {
    // A plan that steps from one part into the next in one stage, which has no backward, seeded at the second part's output.
    let (model, config) = fixture_model();
    let backend = Backend::new();
    let mut ctx = PlanCtx::new(&backend);
    let mut plan = Adapted::plan(&config, StepShape::Prefill { tokens: 3 }, &mut ctx).unwrap();
    let at = (plan.stages().iter())
        .position(|s| matches!(s.block, Block::FeedForward { sublayer: 1, .. }))
        .unwrap();
    let seeds = Seeds {
        values: vec![plan.stages()[at].outputs[0]],
        ..Seeds::default()
    };
    // Part 0 trains too, so the gradient goes back through the step into part 1.
    let attention = (plan.stages().iter())
        .position(|s| matches!(s.block, Block::Attention { sublayer: 0, .. }))
        .unwrap();
    plan.train(attention, [ParamUse::Part(0)]).unwrap();
    plan.train(at, [ParamUse::Part(1)]).unwrap();
    let derived = backward(&plan, &seeds).unwrap();
    let folds: Folds<
        <Adapted as Trains<Backend>>::Grads,
        <Adapted as Trains<Backend>>::Written,
        <Adapted as Trains<Backend>>::KeptGrad,
    > = Folds::new(BTreeMap::new());
    let lowerer = ArchBack(&model, &folds);
    let checked = lower::check(&derived.plan, &lowerer);
    assert_matches!(checked, Err(Error::Capability(_)));
    // The one stage refused is the step's backward.
    let refused: Vec<_> = (derived.plan.stages().iter())
        .filter(|s| !Lower::<Backend, _>::owns(&lowerer, &s.block))
        .map(|s| &s.block)
        .collect();
    assert_matches!(refused[..], [Block::Back(back)] if matches!(back.of, Block::ResidualStep { next: 1 }));
}

#[test]
fn a_model_learns_a_sequence_its_context_decides() {
    // Each token's next is decided by it, so the best loss is zero.
    let tokens: Vec<u32> = [3, 17, 8, 41, 29, 3, 17, 8].to_vec();
    let examples = [Example::next_tokens(tokens)];
    let mut trainer = trainer(fixture_model(), &products(), adam());
    let first = trainer.update(&examples).unwrap().unwrap();
    let mut loss = first;
    for _ in 0..300 {
        loss = trainer.update(&examples).unwrap().unwrap();
        if loss < 1e-2 {
            break;
        }
    }
    assert!(
        loss < 1e-2,
        "loss {loss} after {} updates, from {first}",
        trainer.count()
    );
}

/// Runs `plan` of `model`'s on `tokens` (and `targets`, if it reads them), and gives what its last stage writes.
fn run(
    model: &Adapted,
    plan: &StepPlan<Backend>,
    tokens: &[u32],
    targets: Option<&[u32]>,
) -> Vec<f32> {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, tokens.len()).unwrap();
    let mut values = Bindings::new(plan);
    let ids = |ids: &[u32]| Buffer::from_bytes(ids.iter().flat_map(|t| t.to_le_bytes()).collect());
    values
        .bind(plan.inputs()[0], Bound::Buffer(ids(tokens)))
        .unwrap();
    if let Some(targets) = targets {
        values
            .bind(plan.inputs()[1], Bound::Buffer(ids(targets)))
            .unwrap();
    }
    let last = plan.stages().last().unwrap().outputs[0];
    values.keep(last);
    let lowerers = (Arch(model), ArchStats(model));
    step.encode(plan, &lowerers, &mut values, &[&sequence])
        .unwrap();
    step.submit(&queue).unwrap().discard().unwrap();
    values.buffer(last).unwrap().to_f32s()
}

#[test]
fn a_training_plans_statistics_are_the_plain_plans_scores_statistics() {
    let (model, config) = fixture_model();
    let example = &update()[0];
    let rows = example.tokens.len();
    let backend = Backend::new();
    let shape = StepShape::Prefill { tokens: rows };
    let mut ctx = PlanCtx::new(&backend).training(model.statistics(rows).unwrap());
    let training = Adapted::plan(&config, shape, &mut ctx).unwrap();
    let stats = run(&model, &training, &example.tokens, Some(&example.targets));
    let plain = Adapted::plan(&config, shape, &mut PlanCtx::new(&backend)).unwrap();
    let scores = run(&model, &plain, &example.tokens, None);
    let mut want = Buffer::from_f32s(&vec![0.0; rows * 2]);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let ids = Buffer::from_bytes(
        example
            .targets
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect(),
    );
    let vocab = scores.len() / rows;
    backend
        .token_stats(
            &mut batch,
            DType::F32,
            vocab,
            [&Buffer::from_f32s(&scores), &ids],
            &mut want,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(bits(&stats), bits(&want.to_f32s()));
}
