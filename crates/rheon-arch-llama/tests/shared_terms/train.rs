//! A declaration's terms that train: one record that both runs add to, in backward's order, each run's kept values its own, one
//! update, saved and resumed; beside a term of one run's, which trains apart, and two equal declarations, which stay apart.

use std::{
    num::NonZeroUsize,
    sync::{Mutex, PoisonError},
};

use rheon_core::{
    Backend as Device, CacheRows, Completion as _, DType, ParamUse, Queue as _, Result, TensorDesc,
    ir::Block,
};
use rheon_decoder::PlanError;
use rheon_layers::base::{
    CopyRows as _, ExactTerm, LowRankGradient, LowRankGrads, Stacked, Term, TermAsked, TermBack,
    TermGrads, TermRows, TermUse,
};
use rheon_train::{Gradients, Run};

use super::*;

/// The shared queries: declaration 0's, which parts 0 and 6 run.
const SHARED: &str = "declared.0.keys.queries";

/// The trained terms' records, by address, `A` then `B` joined.
fn params<A: Trains<Backend>>(model: &A, at: &str) -> Vec<f32> {
    let params = model.params(&key(at)).unwrap();
    params.into_iter().flat_map(Buffer::to_f32s).collect()
}

/// The gradient of `at` in `gradients`, `A`'s then `B`'s.
fn joined(gradients: &Gradients<Backend>, at: &str) -> Vec<f32> {
    gradients.sums[&key(at)]
        .iter()
        .flat_map(Buffer::to_f32s)
        .collect()
}

/// The gradients of the fixture's update of `model`, training `keys`.
fn gradients_of<A: Trains<Backend>>(
    model: A,
    config: A::Config,
    keys: &[&str],
) -> Gradients<Backend> {
    trainer((model, config), keys)
        .gradients(&update())
        .unwrap()
        .unwrap()
}

/// [`gradients_of`] the looped model with `terms`.
fn looped_gradients(
    terms: TermRecords<LowRankRecord<Backend>>,
    keys: &[&str],
) -> Gradients<Backend> {
    let model = looped().with_term_records::<LowRank>(terms).unwrap();
    let config = model.config().clone();
    gradients_of(model, config, keys)
}

/// `terms`' records, factor `which` (0 for `A`, 1 for `B`) of the one at `at` replaced by `values`.
fn moved(
    terms: &[(&str, usize, [usize; 2])],
    (at, which): (&str, usize),
    values: &[f32],
) -> TermRecords<LowRankRecord<Backend>> {
    let mut records = records(terms);
    let record = &mut records.get_mut(&ProductKey::parse(at).unwrap()).unwrap().0;
    let factor = if which == 0 {
        &mut record.a
    } else {
        &mut record.b
    };
    *factor = Buffer::from_f32s(values);
    records
}

#[test]
fn gradients_over_both_passes_agree_with_numerical_ones() {
    // The shared queries, and a term on the second pass's last feed alone.
    let terms = [(SHARED, 1, QUERIES), ("parts.11.down", 2, DOWN)];
    let keys = [SHARED, "parts.11.down"];
    let got = looped_gradients(records(&terms), &keys);
    for (at, which, shape) in [
        (SHARED, 0, QUERIES),
        (SHARED, 1, QUERIES),
        ("parts.11.down", 1, DOWN),
    ] {
        let seed = if at == SHARED { 1 } else { 2 };
        let start = record(seed, shape);
        let start = [start.a, start.b][which].to_f32s();
        let h = 1e-2_f32;
        let numerical: Vec<f32> = (0..start.len())
            .map(|n| {
                let at_moved = |by: f32| {
                    let mut values = start.clone();
                    values[n] += by;
                    f64::from(looped_gradients(moved(&terms, (at, which), &values), &keys).loss)
                };
                #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
                let slope = ((at_moved(h) - at_moved(-h)) / f64::from(2.0 * h)) as f32;
                slope
            })
            .collect();
        let sum = &got.sums[&key(at)][which].to_f32s();
        near(sum, &numerical, 1e-3, &format!("{at} {which}"));
    }
}

#[test]
fn each_pass_keeps_its_own_values_for_its_backward() {
    // The shared queries alone, so that every capture is theirs: one a run, two runs a sequence, two sequences.
    let stacked = |keeping: bool| {
        let model =
            looped().with_term_records::<Stacked<LowRank>>(records(&[(SHARED, 1, QUERIES)]));
        let model = model.unwrap();
        let config = model.config().clone();
        let trainer = trainer((model, config), &[SHARED]).keeping(keeping);
        let gradients = trainer.gradients(&update()).unwrap().unwrap();
        (joined(&gradients, SHARED), trainer.captured())
    };
    let (kept, captured) = stacked(true);
    let (remade, none) = stacked(false);
    assert_eq!(captured, [4, 4]);
    assert_eq!(none, [0, 0]);
    assert_eq!(bits(&kept), bits(&remade));

    // Terms one by one give the same bytes.
    let one = looped_gradients(records(&[(SHARED, 1, QUERIES)]), &[SHARED]);
    assert_eq!(bits(&kept), bits(&joined(&one, SHARED)));
}

#[test]
fn each_pass_of_each_chunk_keeps_its_own_values_and_gives_the_whole_sequences_gradient() {
    let terms = || records(&[(SHARED, 1, QUERIES)]);
    let chunked = |keeping: bool| {
        let model = looped().with_term_records::<Stacked<LowRank>>(terms());
        let model = model.unwrap();
        let config = model.config().clone();
        let trainer = trainer((model, config), &[SHARED])
            .keeping(keeping)
            .chunks(NonZeroUsize::new(3).unwrap());
        let gradients = trainer.gradients(&update()).unwrap().unwrap();
        (gradients, trainer.captured())
    };

    // One capture for each of two runs in every chunk.
    let chunks: usize = (update().iter())
        .map(|example| example.tokens.len().div_ceil(3))
        .sum();
    assert!(chunks > update().len());
    let (kept, captured) = chunked(true);
    assert_eq!(captured, [2 * chunks; 2]);

    let (remade, none) = chunked(false);
    assert_eq!(none, [0, 0]);
    assert_eq!(bits(&joined(&kept, SHARED)), bits(&joined(&remade, SHARED)));

    // Against each sequence in one chunk.
    let whole = looped_gradients(terms(), &[SHARED]);
    assert_eq!(kept.loss.to_bits(), whole.loss.to_bits());
    near(
        &joined(&kept, SHARED),
        &joined(&whole, SHARED),
        1e-6,
        SHARED,
    );
}

/// What [`Recording`]'s backward was given, in order: each call's use, rows and output gradient, copied.
static RECORDED: Mutex<Vec<(TermUse, Buffer, Buffer)>> = Mutex::new(Vec::new());

/// [`LowRank`], whose backward records what it is given when asked for its parameters' gradients.
struct Recording;

impl Term<Backend> for Recording {
    type Record = LowRankRecord<Backend>;

    fn fits(record: &Self::Record, shape: [usize; 2]) -> Result<()> {
        LowRank::fits(record, shape)
    }

    fn scratch(record: &Self::Record, usage: TermUse, rows: usize) -> Result<usize> {
        LowRank::scratch(record, usage, rows)
    }

    fn add(
        backend: &Backend,
        batch: &mut <Backend as Device>::Batch,
        usage: TermUse,
        record: &Self::Record,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        LowRank::add(backend, batch, usage, record, x, out)
    }
}

impl ExactTerm<Backend> for Recording {}

impl TermBack<Backend> for Recording {
    type Grads = LowRankGrads<<Backend as rheon_layers::base::LinearGrad>::Fold>;
    type Gradient = LowRankGradient<Backend>;

    fn grads(backend: &Backend, record: &Self::Record) -> Result<Self::Grads> {
        LowRank::grads(backend, record)
    }

    fn scratch_back(
        record: &Self::Record,
        usage: TermUse,
        rows: usize,
        asked: TermAsked,
    ) -> Result<usize> {
        LowRank::scratch_back(record, usage, rows, asked)
    }

    fn back(
        backend: &Backend,
        batch: &mut <Backend as Device>::Batch,
        usage: TermUse,
        record: &Self::Record,
        rows: TermRows<'_, Backend>,
        asked: TermGrads<'_, Backend, Self::Grads>,
    ) -> Result<()> {
        if asked.params.is_some() {
            let count = rows.count(usage)?;
            let copy = |batch: &mut <Backend as Device>::Batch,
                        from: &Buffer,
                        width: usize|
             -> Result<Buffer> {
                let mut out = backend.alloc(&TensorDesc::new(DType::F32, [count, width]))?;
                let all = CacheRows {
                    buffer: from,
                    start: 0,
                    rows: count,
                };
                backend.copy_rows(batch, 4 * width, &[all], &mut out)?;
                Ok(out)
            };
            assert_eq!(usage.dtype, DType::F32);
            let x = copy(batch, rows.x, usage.inputs)?;
            let dy = copy(batch, rows.dy, usage.outputs)?;
            RECORDED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((usage, x, dy));
        }
        LowRank::back(backend, batch, usage, record, rows, asked)
    }

    fn finish(
        backend: &Backend,
        batch: &mut <Backend as Device>::Batch,
        grads: Self::Grads,
    ) -> Result<Self::Gradient> {
        LowRank::finish(backend, batch, grads)
    }

    fn params(record: &Self::Record) -> Vec<&Buffer> {
        LowRank::params(record)
    }

    fn gradients(gradient: &Self::Gradient) -> Vec<&Buffer> {
        <LowRank as TermBack<Backend>>::gradients(gradient)
    }

    fn rebuilt(record: &Self::Record, params: Vec<Buffer>) -> Result<Self::Record> {
        LowRank::rebuilt(record, params)
    }

    fn fits_as(record: &Self::Record, old: &Self::Record) -> Result<()> {
        LowRank::fits_as(record, old)
    }
}

#[test]
fn both_runs_contributions_fold_into_one_record_in_backwards_order() {
    // One sequence, so that its partial is the update's sum.
    let model = looped()
        .with_term_records::<Recording>(records(&[(SHARED, 1, QUERIES)]))
        .unwrap();
    let config = model.config().clone();
    let sequence = &update()[..1];
    let got = trainer((model, config), &[SHARED])
        .gradients(sequence)
        .unwrap()
        .unwrap();
    let got = bits(&joined(&got, SHARED));
    let recorded = std::mem::take(&mut *RECORDED.lock().unwrap_or_else(PoisonError::into_inner));
    assert_eq!(recorded.len(), 2, "one backward a run");

    // `LowRank`'s own fold of the same rows, in the order the backward gave them, and in the other.
    let replay = |calls: &[&(TermUse, Buffer, Buffer)]| -> Vec<u32> {
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        let record = record(1, QUERIES);
        let mut grads = LowRank::grads(&backend, &record).unwrap();
        let mut batch = queue.batch();
        for (usage, x, dy) in calls {
            let rows = TermRows {
                x,
                base: None,
                dy,
                kept: None,
            };
            let asked = TermGrads {
                params: Some(&mut grads),
                dx: None,
                dbase: None,
            };
            LowRank::back(&backend, &mut batch, *usage, &record, rows, asked).unwrap();
        }
        let gradient = LowRank::finish(&backend, &mut batch, grads).unwrap();
        queue.commit(batch).wait_host().unwrap();
        let joined: Vec<f32> = [gradient.a, gradient.b]
            .iter()
            .flat_map(Buffer::to_f32s)
            .collect();
        bits(&joined)
    };
    let backward: Vec<_> = recorded.iter().collect();
    let other: Vec<_> = recorded.iter().rev().collect();
    assert_eq!(got, replay(&backward));
    assert_ne!(got, replay(&other));
}

#[test]
fn one_update_steps_the_shared_record_once_from_both_runs_gradient() {
    let terms = records(&[(SHARED, 1, QUERIES)]);
    let gradient = joined(
        &looped_gradients(records(&[(SHARED, 1, QUERIES)]), &[SHARED]),
        SHARED,
    );
    let model = looped().with_term_records::<LowRank>(terms).unwrap();
    let config = model.config().clone();
    let mut trainer = trainer((model, config), &[SHARED]);
    trainer.update(&update()).unwrap();

    // Adam's first step, as `torch.optim.Adam` takes it, from the gradient.
    let adam = Adam::default();
    let [beta1, beta2] = adam.betas;
    let start = {
        let record = record(1, QUERIES);
        [record.a.to_f32s(), record.b.to_f32s()].concat()
    };
    #[expect(clippy::cast_possible_truncation, reason = "values in f32")]
    let stepped: Vec<f32> = (start.iter().zip(&gradient))
        .map(|(&p, &g)| {
            let (p, g) = (f64::from(p), f64::from(g));
            let (m, v) = ((1.0 - beta1) * g, (1.0 - beta2) * g * g);
            let denom = (v.sqrt() / (1.0 - beta2).sqrt()) + adam.eps;
            (p - adam.rate / (1.0 - beta1) * m / denom) as f32
        })
        .collect();
    near(&params(trainer.model(), SHARED), &stepped, 1e-6, "the step");

    // Its moments: one set, of the key's two factors.
    let (_dir, path) = run_dir();
    let run = Run::create(&path, "shared", &base("1")).unwrap();
    let [_, (_, state)] = trainer.files(&run, 0, "").unwrap();
    let names: Vec<&String> = state.tensors.keys().collect();
    let want: Vec<String> = ["m0", "m1", "v0", "v1"]
        .iter()
        .map(|m| format!("{SHARED}.{m}"))
        .collect();
    assert_eq!(names, want.iter().collect::<Vec<_>>());
    let floats = |name: &str| -> Vec<f32> {
        let bytes = &state.tensors[&format!("{SHARED}.{name}")].1;
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let rank_a = RANK * QUERIES[1];
    #[expect(clippy::cast_possible_truncation, reason = "values in f32")]
    let moment = |scale: f64, square: bool| -> Vec<f32> {
        gradient
            .iter()
            .map(|&g| (scale * f64::from(g) * if square { f64::from(g) } else { 1.0 }) as f32)
            .collect()
    };
    let (m, v) = (moment(1.0 - beta1, false), moment(1.0 - beta2, true));
    near(&[floats("m0"), floats("m1")].concat(), &m, 1e-7, "m");
    near(&[floats("v0"), floats("v1")].concat(), &v, 1e-9, "v");
    assert_eq!(floats("m0").len(), rank_a);

    // And every run reads the stepped record: the copied model with it on both runs gives the same scores.
    let stepped = params(trainer.model(), SHARED);
    let (a, b) = stepped.split_at(rank_a);
    let copy = || LowRankRecord {
        a: Buffer::from_f32s(a),
        b: Buffer::from_f32s(b),
        rank: RANK,
        scale: 0.5,
    };
    let on_both: TermRecords<_> = ["parts.0.keys.queries", "parts.6.keys.queries"]
        .map(|at| (ProductKey::parse(at).unwrap(), (copy(), AddAt::Rounded)))
        .into();
    let copied = copied().with_term_records::<LowRank>(on_both).unwrap();
    assert_eq!(scored(trainer.model()).0, scored(&copied).0);
}

#[test]
fn a_term_of_one_run_trains_apart_from_its_declarations() {
    let terms = [(SHARED, 1, QUERIES), ("parts.6.keys.values", 2, VALUES)];
    let model = looped()
        .with_term_records::<LowRank>(records(&terms))
        .unwrap();
    let config = model.config().clone();
    let mut trainer = trainer((model, config), &["parts.6.keys.values"]);
    let before = (
        params(trainer.model(), SHARED),
        params(trainer.model(), "parts.6.keys.values"),
    );
    trainer.update(&update()).unwrap();
    assert_eq!(bits(&params(trainer.model(), SHARED)), bits(&before.0));
    assert_ne!(
        bits(&params(trainer.model(), "parts.6.keys.values")),
        bits(&before.1)
    );

    // Its gradient is the copied model's, whose queries are each run's own.
    let local = looped_gradients(records(&terms), &["parts.6.keys.values"]);
    let on_each = [
        ("parts.0.keys.queries", 1, QUERIES),
        ("parts.6.keys.queries", 1, QUERIES),
        ("parts.6.keys.values", 2, VALUES),
    ];
    let copied = with(copied(), &on_each);
    let config = copied.config().clone();
    let want = gradients_of(copied, config, &["parts.6.keys.values"]);
    let at = "parts.6.keys.values";
    assert_eq!(bits(&joined(&local, at)), bits(&joined(&want, at)));
}

#[test]
fn two_equal_declarations_stay_apart_and_one_run_twice_takes_both_runs_gradients() {
    let copies = [
        ("parts.0.keys.queries", 1, QUERIES),
        ("parts.6.keys.queries", 1, QUERIES),
    ];
    let keys = ["parts.0.keys.queries", "parts.6.keys.queries"];

    // Training the first copy leaves the second as it was.
    let model = with(copied(), &copies);
    let config = model.config().clone();
    let mut first = trainer((model, config), &keys[..1]);
    let (one, second) = (
        params(first.model(), keys[0]),
        params(first.model(), keys[1]),
    );
    first.update(&update()).unwrap();
    assert_ne!(bits(&params(first.model(), keys[0])), bits(&one));
    assert_eq!(bits(&params(first.model(), keys[1])), bits(&second));

    // The shared record's gradient is both copies' summed, up to how the sums are grouped.
    let model = with(copied(), &copies);
    let config = model.config().clone();
    let each = gradients_of(model, config, &keys);
    let summed: Vec<f32> = (joined(&each, keys[0]).iter().zip(joined(&each, keys[1])))
        .map(|(a, b)| a + b)
        .collect();
    let shared = looped_gradients(records(&[(SHARED, 1, QUERIES)]), &[SHARED]);
    near(&joined(&shared, SHARED), &summed, 1e-5, SHARED);
}

/// A folder for a run, and the run's path in it.
fn run_dir() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run");
    (dir, path)
}

#[test]
fn a_run_of_shared_terms_goes_on_as_if_it_hadnt_stopped() {
    let keys = [SHARED, "parts.11.down"];
    let made = |seeds: [usize; 2]| {
        let terms = [
            (SHARED, seeds[0], QUERIES),
            ("parts.11.down", seeds[1], DOWN),
        ];
        let model = looped()
            .with_term_records::<LowRank>(records(&terms))
            .unwrap();
        let config = model.config().clone();
        trainer((model, config), &keys)
    };
    let (_dir, path) = run_dir();
    let mut run = Run::create(&path, "shared", &base("1")).unwrap();
    let mut first = made([1, 2]);
    first.update(&update()).unwrap();
    first.save(&mut run, "one").unwrap();
    first.update(&update()).unwrap();
    drop(run);

    // From other records of the same shapes, which the run's replace.
    let run = Run::open(&path, &base("1")).unwrap();
    let mut second = made([3, 4]);
    assert_eq!(second.go_on(&run).unwrap(), "one");
    second.update(&update()).unwrap();
    for at in keys {
        assert_eq!(
            bits(&params(second.model(), at)),
            bits(&params(first.model(), at)),
            "{at}"
        );
    }
    let state = |t: &Trainer<Backend, Shared, <Backend as Device>::Queue, CrossEntropy, Adam>| {
        t.files(&run, 0, "").unwrap()[1].1.tensors.clone()
    };
    assert_eq!(state(&second), state(&first));

    // Refused by the copied model, which has no declaration's terms.
    let copied = with(
        copied(),
        &[
            ("parts.0.keys.queries", 1, QUERIES),
            ("parts.11.down", 2, DOWN),
        ],
    );
    let config = copied.config().clone();
    let mut copied = trainer((copied, config), &keys);
    assert!(copied.go_on(&run).is_err());
}

#[test]
fn a_part_trains_its_own_term_and_its_declarations_together() {
    // Part 7's feed runs declaration 1, whose `up` is shared, beside a `gate` of its own.
    let terms = [("declared.1.up", 1, UP), ("parts.7.gate", 2, UP)];
    let keys = ["declared.1.up", "parts.7.gate"];
    let model = looped()
        .with_term_records::<LowRank>(records(&terms))
        .unwrap();

    // Both uses mark part 7's feed; the declaration's alone part 1's.
    let backend = Backend::new();
    let rows = update()[0].tokens.len();
    let training = model.uses(&keys.map(key), rows).unwrap();
    let mut cx = PlanCtx::new(&backend).training(training);
    let plan = Shared::plan(model.config(), StepShape::Prefill { tokens: rows }, &mut cx).unwrap();
    let marks = |part: u16| -> Vec<ParamUse> {
        let feed = (plan.stages().iter()).find(
            |stage| matches!(stage.block, Block::FeedForward { sublayer, .. } if sublayer == part),
        );
        feed.unwrap().params.clone()
    };
    assert_eq!(marks(7), [ParamUse::Part(7), ParamUse::Declared(1)]);
    assert_eq!(marks(1), [ParamUse::Declared(1)]);

    // The gate's gradient is the copied model's; the shared `up`'s, both copies' summed.
    let config = model.config().clone();
    let got = gradients_of(model, config, &keys);
    let on_each = [
        ("parts.1.up", 1, UP),
        ("parts.7.up", 1, UP),
        ("parts.7.gate", 2, UP),
    ];
    let copied = with(copied(), &on_each);
    let config = copied.config().clone();
    let each = gradients_of(
        copied,
        config,
        &["parts.1.up", "parts.7.up", "parts.7.gate"],
    );
    assert_eq!(bits(&joined(&got, keys[1])), bits(&joined(&each, keys[1])));
    let summed: Vec<f32> = (joined(&each, "parts.1.up")
        .iter()
        .zip(joined(&each, "parts.7.up")))
    .map(|(a, b)| a + b)
    .collect();
    near(&joined(&got, keys[0]), &summed, 1e-5, keys[0]);
}

#[test]
fn settings_that_wire_a_declaration_otherwise_than_the_model_are_refused() {
    // The copied model's settings lay out the same parts, and part 6 runs a declaration of its own there.
    let model = looped()
        .with_term_records::<LowRank>(records(&[(SHARED, 1, QUERIES)]))
        .unwrap();
    let rewired = copied().config().clone();
    let trainer = trainer((model, rewired), &[SHARED]);
    assert_matches!(
        cause::<PlanError>(&trainer.gradients(&update()).map(drop).unwrap_err()),
        PlanError::MissingStage {
            part: 6,
            declaration: 0
        }
    );
}
