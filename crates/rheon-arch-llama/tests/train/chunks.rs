//! A sequence in chunks: each chunk's forward a step of its own, then each one's backward, last first, trains as the sequence in one
//! chunk, its statistics bitwise and its gradients near; each chunk's partial folds on its own, last first.

use std::{
    collections::HashMap,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};

use rheon_backend_cpu::{Batch, Completion, Signal};
use rheon_core::{
    Cut, FrozenStep, QueueId, Signal as _,
    ir::{Backward, ValueId, ValueKind, between_chunks, part_cuts},
    lower::{ArchAgain, Captures},
    sequence::StepError,
};
use rheon_train::{Objective as _, Sums};

use super::*;

/// The largest difference between a chunked update's gradients and one chunk's, by the gradient's largest magnitude, measured
/// at most `7.8e-7` over every term at two and three chunks a sequence.
const BOUND: f32 = 2e-6;

/// A trainer of `model` that trains `keys`, each sequence in chunks of at most `rows` rows.
fn chunked(
    model: (Adapted, Running),
    keys: &[String],
    rows: usize,
) -> Trainer<Backend, Adapted, Queue, CrossEntropy, Adam> {
    trainer(model, keys, adam()).chunks(NonZeroUsize::new(rows).unwrap())
}

/// The largest difference between `got` and `want`, finite and as many, by `want`'s largest magnitude.
fn spread(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|v| v.is_finite()));
    let scale = (want.iter()).fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    (got.iter().zip(want)).fold(0.0_f32, |m, (g, w)| m.max((g - w).abs())) / scale
}

#[test]
fn chunks_train_as_one_chunk_their_loss_bitwise_and_their_gradients_near() {
    let all = products();
    let one = trainer(fixture_model(), &all, adam())
        .gradients(&update())
        .unwrap()
        .unwrap();
    // Sequences of seven and five rows: in chunks of four (4 + 3 and 4 + 1), and of three (3 + 3 + 1 and 3 + 2).
    for rows in [4, 3] {
        let got = chunked(fixture_model(), &all, rows)
            .gradients(&update())
            .unwrap()
            .unwrap();
        assert_eq!(
            got.loss.to_bits(),
            one.loss.to_bits(),
            "{rows} rows a chunk"
        );
        // Each row's statistics, `log p` and `log Σ`, bitwise.
        let (model, config) = fixture_model();
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        for example in &update() {
            let n = example.tokens.len();
            let stats = |ranges: &[Range<usize>]| -> Vec<u32> {
                let all = forwards((&model, &config), &queue, example, (ranges, WHOLE));
                bits(&all.into_iter().flat_map(|f| f.stats).collect::<Vec<_>>())
            };
            let ranges: Vec<_> = (0..n).step_by(rows).map(|s| s..(s + rows).min(n)).collect();
            let whole = [Range { start: 0, end: n }];
            assert_eq!(stats(&ranges), stats(&whole), "{rows} rows a chunk");
        }
        for product in &all {
            let worst = spread(&joined(&got.sums, product), &joined(&one.sums, product));
            assert!(worst < BOUND, "{rows} rows, {product}: {worst:e}");
        }
    }
}

/// Where `plan`'s head statistics are, and the targets they read.
fn head(plan: &StepPlan<Backend>) -> (ValueId, ValueId) {
    let stats = (plan.stages().iter())
        .find(|s| matches!(s.block, Block::HeadStats { .. }))
        .unwrap();
    (stats.outputs[0], stats.inputs[1])
}

/// A chunk's forward, as its backward takes it.
struct Forward {
    /// Where its statistics are, and what they are.
    statistics: ValueId,
    stats: Vec<f32>,
    plan: StepPlan<Backend>,
    derived: Backward<Backend>,
    values: Bindings<Backend>,
    captures: Captures<Backend>,
    frozen: FrozenStep<<Adapted as Architecture<Backend>>::State>,
}

/// How a chunk's steps run.
#[derive(Clone, Copy, Debug)]
struct How {
    /// The most segments in memory at once, of steps cut where one part's work ends; none for a step in one.
    segments: Option<usize>,
    /// Whether every value a backward reads is kept, and what a plain residual's exit has no use for too; else a part's input is made
    /// again.
    kept: bool,
}

/// In one segment, a part's input made again.
const WHOLE: How = How {
    segments: None,
    kept: false,
};

impl How {
    /// `step` as it says, and where it is cut, of `plan`, `forward` or its backward.
    fn cut(
        self,
        step: &mut Step<<Adapted as Architecture<Backend>>::State, Backend>,
        (forward, plan): (&StepPlan<Backend>, &StepPlan<Backend>),
    ) -> Vec<Cut> {
        let Some(segments) = self.segments else {
            return Vec::new();
        };
        step.run_ahead(NonZeroUsize::new(segments).unwrap());
        let cuts = part_cuts(forward, plan);
        assert_ne!(cuts, []);
        cuts
    }

    /// `plan` as it says, of what its backward keeps.
    fn declare(self, plan: &mut StepPlan<Backend>) {
        if !self.kept {
            return;
        }
        for at in 0..plan.stages().len() {
            let stage = &plan.stages()[at];
            if matches!(
                stage.block,
                Block::ResidualEnter { .. } | Block::ResidualExit { .. }
            ) {
                let every = stage.block.grads();
                plan.declare(at, every).unwrap();
            }
        }
    }
}

/// The plans of chunks `ranges` of a model training every term, and the states between them.
fn plans(
    (model, config): (&Adapted, &Running),
    ranges: &[Range<usize>],
) -> (Vec<StepPlan<Backend>>, Vec<u16>) {
    let backend = Backend::new();
    let keys: Vec<ParamKey> = products().iter().map(|p| key(p)).collect();
    let plans: Vec<_> = (ranges.iter())
        .map(|range| {
            let mut ctx = PlanCtx::new(&backend).training(model.uses(&keys, range.len()).unwrap());
            let shape = StepShape::Prefill {
                tokens: range.len(),
            };
            Adapted::plan(config, shape, &mut ctx).unwrap()
        })
        .collect();
    let between = between_chunks(&plans.iter().collect::<Vec<_>>()).unwrap();
    (plans, between)
}

/// The forwards of `example` in chunks `ranges`, each a step on `queue`, in order, run as `how` says, of a model training every term.
fn forwards(
    (model, config): (&Adapted, &Running),
    queue: &Queue,
    example: &Example,
    (ranges, how): (&[Range<usize>], How),
) -> Vec<Forward> {
    let keys: Vec<ParamKey> = products().iter().map(|p| key(p)).collect();
    let ids = |ids: &[u32]| Buffer::from_bytes(ids.iter().flat_map(|t| t.to_le_bytes()).collect());
    let (mut plans, between) = plans((model, config), ranges);
    for plan in &mut plans {
        how.declare(plan);
    }
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut forwards = Vec::new();
    let count = ranges.len();
    for (n, (range, plan)) in ranges.iter().zip(plans).enumerate() {
        let (statistics, targets) = head(&plan);
        let order = (n > 0, n + 1 == count);
        let seeding = Seeds::chunk(&plan, vec![statistics], &between, order);
        let derived = backward(&plan, &seeding).unwrap();
        let mut captures = Captures::new(&derived.plan, &keys);
        let mut values = Bindings::new(&plan);
        values
            .bind(
                plan.inputs()[0],
                Bound::Buffer(ids(&example.tokens[range.clone()])),
            )
            .unwrap();
        values
            .bind(targets, Bound::Buffer(ids(&example.targets[range.clone()])))
            .unwrap();
        values.keep(statistics);
        for &(saved, _) in &derived.saved {
            values.keep(saved);
        }
        let mut step = Step::new(queue);
        step.stage(&mut sequence, range.len()).unwrap();
        let lowerers = (Arch(model), ArchStats(model));
        let cuts = how.cut(&mut step, (&plan, &plan));
        step.encode_kept(
            (queue, &cuts),
            (&plan, &lowerers, &mut values),
            (&[&sequence], &mut captures),
        )
        .unwrap();
        let forwarded = (step.submit(queue).unwrap())
            .forwarded(&mut [&mut sequence])
            .unwrap();
        let frozen = forwarded.into_sequences().pop().unwrap();
        let stats = values.buffer(statistics).unwrap().to_f32s();
        forwards.push(Forward {
            statistics,
            stats,
            plan,
            derived,
            values,
            captures,
            frozen,
        });
    }
    forwards
}

/// Each chunk's partials of every term, of `example` in chunks `ranges`, from `seeds`: each chunk's forward a step, in order, then
/// each one's backward a step, last first, run as `how` says, each finishing its own partials, which are
/// read and not folded; in the chunks' order.
fn partials(
    (model, config): (&Adapted, &Running),
    (example, seeds): (&Example, &[f32]),
    (ranges, how): (&[Range<usize>], How),
) -> Vec<BTreeMap<ParamKey, Vec<f32>>> {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let keys: Vec<ParamKey> = products().iter().map(|p| key(p)).collect();
    let forwards = forwards((model, config), &queue, example, (ranges, how));
    let between = plans((model, config), ranges).1;
    let mut kept = model.kept_grads(&between, ranges).unwrap();
    let mut each = Vec::new();
    for (range, forward) in ranges.iter().zip(forwards).rev() {
        let Forward {
            statistics,
            plan,
            derived,
            mut values,
            mut captures,
            frozen,
            ..
        } = forward;
        let (mut places, mut lent) = (HashMap::new(), HashMap::new());
        for (state, grad) in kept.iter_mut().enumerate() {
            let Some(mut grad) = grad.take() else {
                continue;
            };
            let state = u16::try_from(state).unwrap();
            if let Some(written) = Adapted::take_kept(&mut grad, range.clone()) {
                places.insert(state, vec![Some(written)]);
            }
            lent.insert(state, vec![Some(grad)]);
        }
        let grads = (keys.iter())
            .map(|k| (k.clone(), model.grads(k).unwrap()))
            .collect();
        let folds = Folds::new(grads).with(places, lent);
        let seed = (derived.seeds.iter())
            .find(|&&(of, _)| of == statistics)
            .unwrap()
            .1;
        let mut back = Bindings::new(&derived.plan);
        let own = &seeds[2 * range.start..2 * range.end];
        back.bind(seed, Bound::Buffer(Buffer::from_f32s(own)))
            .unwrap();
        for &(saved, input) in &derived.saved {
            back.bind(input, values.take(saved).unwrap()).unwrap();
        }
        let mut sequence = Sequence::new(model.state().unwrap());
        let mut step = Step::new(&queue);
        step.stage_frozen(&mut sequence, frozen).unwrap();
        let lowerers = (ArchBack(model, &folds), Sums(&backend), ArchAgain(model));
        let cuts = how.cut(&mut step, (&plan, &derived.plan));
        step.encode_back(
            (&queue, &cuts),
            (&derived.plan, &lowerers, &mut back),
            (&[&sequence], &mut captures),
        )
        .unwrap();
        for (state, mut given) in folds.take_kept() {
            kept[usize::from(state)] = given.pop().flatten();
        }
        let batch = step.batch_mut().unwrap();
        let mut finished = Vec::new();
        for (key, grads) in folds.into_grads().unwrap() {
            let partial = model.finish(batch, grads).unwrap();
            finished.push((key, Adapted::gradients(partial)));
        }
        step.submit(&queue).unwrap().discard().unwrap();
        let read = (finished.into_iter())
            .map(|(key, partial)| (key, partial.iter().flat_map(Buffer::to_f32s).collect()))
            .collect();
        each.push(read);
    }
    each.reverse();
    each
}

#[test]
fn a_chunks_backward_over_another_chunks_forward_is_refused_before_encoding() {
    let (model, config) = fixture_model();
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    // Two chunks of three rows each, so only which forward froze them tells them apart.
    let mut both = forwards(
        (&model, &config),
        &queue,
        &update()[0],
        (&[0..3, 3..6], WHOLE),
    );
    let first = both.remove(0);
    let mut second = both.remove(0);
    let folds: Folds<
        <Adapted as Trains<Backend>>::Grads,
        <Adapted as Trains<Backend>>::Written,
        <Adapted as Trains<Backend>>::KeptGrad,
    > = Folds::new(BTreeMap::new());
    let lowerers = (ArchBack(&model, &folds), Sums(&backend), ArchAgain(&model));
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut step = Step::new(&queue);
    step.stage_frozen(&mut sequence, first.frozen).unwrap();
    let mut back = Bindings::new(&second.derived.plan);
    let plan = &second.derived.plan;
    let refused = step
        .encode_back(
            (&queue, &[]),
            (plan, &lowerers, &mut back),
            (&[&sequence], &mut second.captures),
        )
        .unwrap_err();
    assert_matches!(cause::<StepError>(&refused), StepError::NotItsForward);
    // Nothing was taken of what the second chunk's forward kept.
    assert_eq!(second.captures.counts()[1], 0);
}

#[test]
fn each_chunks_partial_folds_on_its_own_last_first_and_the_sequences_in_order() {
    let all = products();
    let rows = 3;
    let examples = update();
    let got = chunked(fixture_model(), &all, rows)
        .gradients(&examples)
        .unwrap()
        .unwrap();
    let seeds = CrossEntropy.seeds(&examples).unwrap().unwrap();
    let (model, config) = fixture_model();
    // The first written, each next added: each sequence's chunks last first, the sequences in data order.
    let mut folded: BTreeMap<ParamKey, Vec<f32>> = BTreeMap::new();
    for (example, seeds) in examples.iter().zip(&seeds) {
        let n = example.tokens.len();
        let ranges: Vec<_> = (0..n).step_by(rows).map(|s| s..(s + rows).min(n)).collect();
        for chunk in partials((&model, &config), (example, seeds), (&ranges, WHOLE))
            .into_iter()
            .rev()
        {
            for (key, partial) in chunk {
                match folded.get_mut(&key) {
                    Some(sum) => (sum.iter_mut().zip(partial)).for_each(|(s, p)| *s += p),
                    None => drop(folded.insert(key, partial)),
                }
            }
        }
    }
    for product in &all {
        assert_eq!(
            bits(&joined(&got.sums, product)),
            bits(&folded[&key(product)]),
            "{product}"
        );
    }
}

#[test]
fn a_first_chunk_with_nothing_to_learn_gives_only_what_later_chunks_read_of_it() {
    let rows = 3;
    // The fixture's first sequence, its first chunk's targets masked, and every later one counted.
    let mut example = update().swap_remove(0);
    example.mask = (0..example.tokens.len()).map(|r| r >= rows).collect();
    let examples = [example];
    let seeds = CrossEntropy.seeds(&examples).unwrap().unwrap();
    let (model, config) = fixture_model();
    let n = examples[0].tokens.len();
    let ranges: Vec<_> = (0..n).step_by(rows).map(|s| s..(s + rows).min(n)).collect();
    let first = partials(
        (&model, &config),
        (&examples[0], &seeds[0]),
        (&ranges, WHOLE),
    )
    .swap_remove(0);
    // The last layer's queries reach no row a later chunk reads; a lower layer's keys do.
    let queries = &first[&key("parts.4.keys.queries")];
    assert!(queries.iter().all(|&v| v == 0.0), "{queries:?}");
    let keys = &first[&key("parts.0.keys.keys")];
    assert!(keys.iter().any(|&v| v != 0.0), "{keys:?}");
    // What the first chunk gives, alone of its own rows' loss, is in the update's gradient.
    let (product, which) = ("parts.0.keys.keys", 0);
    let want = numerical(product, which, &examples);
    near(
        &gradient(product, which, &examples, rows),
        &want,
        1e-3,
        product,
    );
}

#[test]
fn an_updates_bytes_are_the_same_however_its_steps_are_cut_and_whatever_is_kept() {
    let (model, config) = fixture_model();
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let examples = update();
    let seeds = CrossEntropy.seeds(&examples).unwrap().unwrap();
    let ways = [false, true].into_iter().flat_map(|kept| {
        let segments = [None, Some(1), Some(2), Some(3)];
        segments.map(|segments| How { segments, kept })
    });
    for rows in [usize::MAX, 3] {
        // Each sequence's chunks' statistics, and their partials.
        let run = |how: How| {
            let of = (&model, &config);
            let mut all = Vec::new();
            for (example, seeds) in examples.iter().zip(&seeds) {
                let n = example.tokens.len();
                let rows = rows.min(n);
                let ranges: Vec<_> = (0..n).step_by(rows).map(|s| s..(s + rows).min(n)).collect();
                for forward in forwards(of, &queue, example, (&ranges, how)) {
                    all.push(bits(&forward.stats));
                }
                for chunk in partials(of, (example, seeds), (&ranges, how)) {
                    all.extend(chunk.values().map(|partial| bits(partial)));
                }
            }
            all
        };
        let want = run(WHOLE);
        for how in ways.clone() {
            assert!(run(how) == want, "{how:?}, at most {rows} rows a chunk");
        }
    }
}

#[test]
fn a_backward_keeps_the_streams_of_each_part_and_the_heads_rows() {
    let (model, config) = fixture_model();
    let whole = 0..update()[0].tokens.len();
    let (mut plans, between) = plans((&model, &config), &[whole]);
    let kept = |plan: &StepPlan<Backend>| {
        let seeds = Seeds::chunk(plan, vec![head(plan).0], &between, (false, true));
        let derived = backward(plan, &seeds).unwrap();
        (derived.saved.iter())
            .filter(|&&(value, _)| plan.kind(value) == Some(ValueKind::Activation))
            .count()
    };
    let parts = (plans[0].stages().iter())
        .filter(|s| matches!(s.block, Block::ResidualEnter { .. }))
        .count();
    assert_eq!(parts, 6);
    // The streams of each part, those the last norm reads, and the rows it gives the head.
    assert_eq!(kept(&plans[0]), parts + 2);

    // Each part's input and output beside them, where all is kept.
    let every = How {
        kept: true,
        ..WHOLE
    };
    every.declare(&mut plans[0]);
    assert_eq!(kept(&plans[0]), 3 * parts + 2);
}

/// A queue whose `failing`th commit, from zero, runs and then fails.
struct FailsCommit {
    inner: Queue,
    failing: usize,
    commits: Arc<AtomicUsize>,
}

impl rheon_core::Queue<Backend> for FailsCommit {
    fn id(&self) -> QueueId {
        self.inner.id()
    }

    fn batch(&self) -> Batch {
        self.inner.batch()
    }

    fn commit(&self, batch: Batch) -> Completion {
        let done = self.inner.commit(batch);
        if self.commits.fetch_add(1, Ordering::Relaxed) != self.failing {
            return done;
        }
        drop(done.wait_host());
        let (signal, failed) = Signal::new();
        signal.complete(Err(Error::backend(io::Error::from(
            io::ErrorKind::BrokenPipe,
        ))));
        failed
    }
}

#[test]
fn a_failure_in_a_later_chunks_forward_or_in_the_reverse_pass_changes_nothing() {
    let all = products();
    let (_dir, _path, run) = new_run();
    let mut clean = chunked(fixture_model(), &all, 3);
    clean.update(&update()).unwrap();
    let want = (1, snapshot(clean.model()), moments(&clean, &run));
    // The first sequence's commits: the segments of its three chunks' forwards, then of their backwards, last first.
    let rows = [0..3, 3..6, 6..update()[0].tokens.len()];
    let (model, config) = fixture_model();
    let (plans, between) = plans((&model, &config), &rows);
    let forwards = plans.iter().map(|plan| part_cuts(plan, plan).len() + 1);
    let backwards = (plans.iter().enumerate()).rev().map(|(n, plan)| {
        let order = (n > 0, n + 1 == plans.len());
        let seeds = Seeds::chunk(plan, vec![head(plan).0], &between, order);
        part_cuts(plan, &backward(plan, &seeds).unwrap().plan).len() + 1
    });
    let steps: Vec<usize> = forwards.chain(backwards).collect();
    let first_of = |step: usize| steps[..step].iter().sum::<usize>();
    // The second chunk's forward, then its backward, after the last chunk's partial has folded: a segment that others follow already,
    // and the step's last.
    let failing = [1, 4].into_iter().flat_map(|step| {
        assert!(steps[step] > 3);
        [(first_of(step) + 1, true), (first_of(step + 1) - 1, false)]
    });
    for (failing, followed) in failing {
        let backend = Arc::new(Backend::new());
        let commits = Arc::new(AtomicUsize::new(0));
        let queue = FailsCommit {
            inner: backend.new_queue().unwrap(),
            failing,
            commits: Arc::clone(&commits),
        };
        let keys = all.iter().map(|k| key(k)).collect();
        let pair = (CrossEntropy, adam());
        let mut trainer = Trainer::new((backend, queue), fixture_model(), keys, pair)
            .chunks(NonZeroUsize::new(3).unwrap());
        let state = |t: &Trainer<_, _, _, _, _>| (t.count(), snapshot(t.model()), moments(t, &run));
        let before = state(&trainer);
        assert_matches!(
            trainer.update(&update()),
            Err(Error::Upstream(_)),
            "{failing}"
        );
        // Those before it, it, and the segment recorded meanwhile, if its step has one.
        let committed = commits.load(Ordering::Relaxed);
        assert_eq!(committed, failing + 1 + usize::from(followed));
        assert_eq!(state(&trainer), before, "commit {failing} failing");
        trainer.update(&update()).unwrap();
        assert_eq!(state(&trainer), want, "after commit {failing} failed");
    }
}

#[test]
fn a_chunk_of_a_model_training_only_its_head_passes_no_state_between_chunks() {
    let (model, config) = fixture_model();
    let backend = Backend::new();
    let plan_of = |trained: &[&str]| {
        let keys: Vec<ParamKey> = trained.iter().map(|p| key(p)).collect();
        let mut ctx = PlanCtx::new(&backend).training(model.uses(&keys, 3).unwrap());
        Adapted::plan(&config, StepShape::Prefill { tokens: 3 }, &mut ctx).unwrap()
    };
    // A middle chunk's backward: after one, before another.
    let head = plan_of(&["ends.head"]);
    assert_eq!(between_chunks(&[&head]).unwrap(), Vec::<u16>::new());
    let seeds = Seeds::chunk(&head, vec![self::head(&head).0], &[], (true, false));
    assert_eq!((seeds.states.len(), seeds.kept.len()), (0, 0));
    let derived = backward(&head, &seeds).unwrap();
    let attends = (derived.plan.stages().iter())
        .filter(
            |s| matches!(&s.block, Block::Back(back) if matches!(back.of, Block::Attention { .. })),
        )
        .count();
    assert_eq!(attends, 0);
    // The first layer's queries: every layer's rows pass.
    let first = plan_of(&["parts.0.keys.queries"]);
    assert_eq!(between_chunks(&[&first]).unwrap().len(), 3);
    // None of what the head-only model keeps gets a gradient.
    let none = model.kept_grads(&[], &[0..3, 3..6]).unwrap();
    assert!(none.iter().all(Option::is_none));
    // Its update in chunks gives the one chunk's gradient.
    let trained = ["ends.head".to_owned()];
    let one = (trainer(fixture_model(), &trained, adam()).gradients(&update()))
        .unwrap()
        .unwrap();
    let got = (chunked(fixture_model(), &trained, 3).gradients(&update()))
        .unwrap()
        .unwrap();
    assert_eq!(got.loss.to_bits(), one.loss.to_bits());
    let worst = spread(
        &joined(&got.sums, "ends.head"),
        &joined(&one.sums, "ends.head"),
    );
    assert!(worst < BOUND, "{worst:e}");
}

#[test]
fn a_backward_over_a_forwards_sequences_in_another_order_is_refused_before_encoding() {
    let (model, config) = fixture_model();
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let keys: Vec<ParamKey> = products().iter().map(|p| key(p)).collect();
    let example = &update()[0];
    // Two sequences of a row each in one forward step.
    let (tokens, targets) = (&example.tokens[..1], &example.targets[..1]);
    let ids = |ids: &[u32]| Buffer::from_bytes(ids.iter().flat_map(|t| t.to_le_bytes()).collect());
    let twice = |of: &[u32]| [of, of].concat();
    let mut ctx = PlanCtx::new(&backend).training(model.uses(&keys, 2).unwrap());
    let plan = Adapted::plan(&config, StepShape::Decode { sequences: 2 }, &mut ctx).unwrap();
    let (statistics, target) = head(&plan);
    let derived = backward(
        &plan,
        &Seeds::chunk(&plan, vec![statistics], &[], (false, true)),
    )
    .unwrap();
    let mut captures = Captures::new(&derived.plan, &keys);
    let mut values = Bindings::new(&plan);
    (values.bind(plan.inputs()[0], Bound::Buffer(ids(&twice(tokens))))).unwrap();
    (values.bind(target, Bound::Buffer(ids(&twice(targets))))).unwrap();
    let (mut a, mut b) = (
        Sequence::new(model.state().unwrap()),
        Sequence::new(model.state().unwrap()),
    );
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    step.stage(&mut b, 1).unwrap();
    let lowerers = (Arch(&model), ArchStats(&model));
    step.encode_kept(
        (&queue, &[]),
        (&plan, &lowerers, &mut values),
        (&[&a, &b], &mut captures),
    )
    .unwrap();
    let forwarded = (step.submit(&queue).unwrap())
        .forwarded(&mut [&mut a, &mut b])
        .unwrap();
    let mut frozen = forwarded.into_sequences();
    let (second, first) = (frozen.pop().unwrap(), frozen.pop().unwrap());
    // Staged second first.
    let folds: Folds<
        <Adapted as Trains<Backend>>::Grads,
        <Adapted as Trains<Backend>>::Written,
        <Adapted as Trains<Backend>>::KeptGrad,
    > = Folds::new(BTreeMap::new());
    let lowerers = (ArchBack(&model, &folds), Sums(&backend), ArchAgain(&model));
    let (mut x, mut y) = (
        Sequence::new(model.state().unwrap()),
        Sequence::new(model.state().unwrap()),
    );
    let mut step = Step::new(&queue);
    step.stage_frozen(&mut x, second).unwrap();
    step.stage_frozen(&mut y, first).unwrap();
    let mut back = Bindings::new(&derived.plan);
    let refused = step
        .encode_back(
            (&queue, &[]),
            (&derived.plan, &lowerers, &mut back),
            (&[&x, &y], &mut captures),
        )
        .unwrap_err();
    assert_matches!(cause::<StepError>(&refused), StepError::NotItsForward);
    assert_eq!(captures.counts()[1], 0);
}
