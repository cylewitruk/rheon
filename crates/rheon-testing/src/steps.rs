//! Steps of any model on any backend, scoring every row, each cut after its routers and landed on the host; and checks of what
//! they score.

use std::{
    sync::{Condvar, Mutex},
    time::Duration,
};

use rheon_core::{
    Backend, Commit, Completion as _, Cut, Draft, Drive, ReadBack, Sequence, Step,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepPlan, StepShape},
    lower::{Arch, Lower},
    pass::{self, Pass, Takes},
};
use rheon_layers::base::load;

use crate::{
    device,
    values::{bits, near_largest},
};

/// The scores of every row of `tokens`, read as one step of `sequence`, and kept; then those of its guess, if the model guesses,
/// from the tokens known after the rows, or decided with `next` after them.
pub fn step<B: ReadBack, A: Drive<B>>(
    backend: &B,
    model: (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    next: Option<u32>,
) -> Vec<f32> {
    step_paced(backend, model, sequence, tokens, (next, None), &|| {})
}

/// As [`step`], its plan rewritten by `passes`, which lower what they insert: a step of experts run over ranks, say. It gives no
/// token after the rows, so a model whose guess is decided after them panics.
pub fn step_passed<B, A, P>(
    backend: &B,
    model: (&A, &A::Config),
    passes: &P,
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
) -> Vec<f32>
where
    B: ReadBack,
    A: Drive<B>,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    step_passed_before(backend, model, passes, sequence, tokens, None)
}

/// As [`step_passed`], a model whose guess is decided after the rows given `next` after them, as [`step`] gives it.
pub fn step_passed_before<B, A, P>(
    backend: &B,
    model: (&A, &A::Config),
    passes: &P,
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    next: Option<u32>,
) -> Vec<f32>
where
    B: ReadBack,
    A: Drive<B>,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    let shape = if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    let ran = (tokens, shape, None);
    run(backend, model, passes, &mut [sequence], ran, next, &|| {})
}

/// As [`step`], or, given how many rows it keeps, a check of the tokens after the first, whose rows are staged checked.
pub fn step_as<B: ReadBack, A: Drive<B>>(
    backend: &B,
    model: (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    next: Option<u32>,
    kept: Option<usize>,
) -> Vec<f32> {
    step_paced(backend, model, sequence, tokens, (next, kept), &|| {})
}

/// As [`step_as`], calling `before_rows` before each landing that binds a part's gathered rows.
pub fn step_paced<B: ReadBack, A: Drive<B>>(
    backend: &B,
    model: (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    (next, kept): (Option<u32>, Option<usize>),
    before_rows: &impl Fn(),
) -> Vec<f32> {
    let shape = match (kept, tokens.len()) {
        (Some(_), n) => StepShape::Verify { draft: n - 1 },
        (None, 1) => StepShape::Decode { sequences: 1 },
        (None, n) => StepShape::Prefill { tokens: n },
    };
    let ran = (tokens, shape, kept);
    run(backend, model, &(), &mut [sequence], ran, next, before_rows)
}

/// The scores of every row of a step of `shape` of `sequences`, as many of `tokens` each, all kept, of a model that doesn't guess.
pub fn step_of_each<B: ReadBack, A: Drive<B>>(
    backend: &B,
    model: (&A, &A::Config),
    sequences: &mut [&mut Sequence<A::State, B>],
    tokens: &[u32],
    shape: StepShape,
) -> Vec<f32> {
    run(
        backend,
        model,
        &(),
        sequences,
        (tokens, shape, None),
        None,
        &|| {},
    )
}

/// A step of `sequences`, as many of `tokens` each, of which each keeps `kept` rows, or all, its plan rewritten by `passes`; a model
/// that guesses, of one sequence.
fn run<B, A, P>(
    backend: &B,
    (model, config): (&A, &A::Config),
    passes: &P,
    sequences: &mut [&mut Sequence<A::State, B>],
    (tokens, shape, kept): (&[u32], StepShape, Option<usize>),
    next: Option<u32>,
    before_rows: &impl Fn(),
) -> Vec<f32>
where
    B: ReadBack,
    A: Drive<B>,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    let mut plan = A::plan(
        config,
        shape,
        &mut PlanCtx::new(backend).scoring(Scored::Every),
    )
    .unwrap();
    passes.run(&mut plan).unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    let rows = tokens.len() / sequences.len();
    for sequence in sequences.iter_mut() {
        if kept.is_some() {
            step.stage_checked(sequence, rows).unwrap();
        } else {
            step.stage(sequence, rows).unwrap();
        }
    }
    let mut values = Bindings::new(&plan);
    values
        .bind(
            plan.inputs()[0],
            Bound::Buffer(load::u32s(backend, tokens).unwrap()),
        )
        .unwrap();
    if let Some(draft) = model.draft(&plan, false) {
        let [sequence] = &*sequences else {
            panic!("a model that guesses steps one sequence")
        };
        let (at, after) = match draft {
            Draft::Known { after } => (after, model.known_after(sequence.state(), tokens)),
            Draft::Decided { after, .. } => {
                let next = next.expect("the token after the rows");
                let decided =
                    model.decided_after(sequence.state(), tokens, kept.unwrap_or(rows), next);
                (after, decided)
            }
        };
        let after = load::u32s(backend, &after.unwrap()).unwrap();
        values.bind(at, Bound::Buffer(after)).unwrap();
    }
    let mut lands = lands.iter().zip(rows_landings(&plan, &cuts));
    let members: Vec<&Sequence<A::State, B>> = sequences.iter().map(|s| &**s).collect();
    let lowerers = (Arch(model), pass::lowerer::<B, A, P>(passes, model));
    step.encode_segmented(
        &queue,
        &plan,
        &lowerers,
        &mut values,
        &members,
        &cuts,
        |at, values| {
            let (landing, rows) = lands.next().unwrap();
            if rows {
                before_rows();
            }
            model.land(at, landing, values)
        },
    )
    .unwrap();
    drop((members, lowerers));
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let accepted = vec![kept.unwrap_or(rows); sequences.len()];
    let commits = done.finish(sequences, &accepted).unwrap();
    assert_eq!(commits, vec![Commit::Truncated; sequences.len()]);
    let (t, _) = model.scores();
    let heads = plan.stages().iter().filter(|s| s.block == Block::Head);
    heads
        .flat_map(|head| device::read(backend, t, values.buffer(head.outputs[0]).unwrap()))
        .collect()
}

/// Whether each landing of `cuts` binds a part's gathered rows: the last landing at a stage that reads them, after any that read ids
/// or routes there.
fn rows_landings<B: Backend>(plan: &StepPlan<B>, cuts: &[Cut]) -> Vec<bool> {
    let lands: Vec<usize> = (cuts.iter())
        .filter_map(|cut| match cut {
            Cut::Land(at) => Some(*at),
            Cut::Submit(_) => None,
        })
        .collect();
    let reads_rows = |at: usize| {
        (plan.stages().get(at)).is_some_and(|stage| matches!(stage.block, Block::TokenRows { .. }))
    };
    (lands.iter().enumerate())
        .map(|(i, &at)| reads_rows(at) && lands.get(i + 1) != Some(&at))
        .collect()
}

/// The scores of `tokens` read in steps of `cuts` tokens, from a state that `start` makes.
pub fn read<B: ReadBack, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &B,
    model: (&A, &A::Config),
    (tokens, cuts): (&[u32], &[usize]),
) -> Vec<f32> {
    read_paced(start, backend, model, (tokens, cuts), &|| {})
}

/// As [`read`], calling `before_rows` before each landing that binds a part's gathered rows.
pub fn read_paced<B: ReadBack, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &B,
    model: (&A, &A::Config),
    (tokens, cuts): (&[u32], &[usize]),
    before_rows: &impl Fn(),
) -> Vec<f32> {
    let mut sequence = Sequence::new(start(model.0));
    let mut all = Vec::new();
    let mut at = 0;
    for &cut in cuts {
        let next = tokens.get(at + cut).copied();
        let piece = &tokens[at..at + cut];
        let ran = step_paced(
            backend,
            model,
            &mut sequence,
            piece,
            (next, None),
            before_rows,
        );
        all.extend(ran);
        at += cut;
    }
    all
}

/// The scores of decoding `tokens[at..at + 2]` after a prompt of `tokens[..at]`, read straight, and after a check of `extra` more
/// tokens that keeps none of them but the first, then a fork: the same bytes.
pub fn after_a_check<B: ReadBack, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &B,
    model: (&A, &A::Config),
    tokens: &[u32],
    (at, extra): (usize, usize),
) {
    let straight = read(&start, backend, model, (tokens, &[at, 1, 1]));
    let mut sequence = Sequence::new(start(model.0));
    let prompt = &tokens[..at - 1];
    step(backend, model, &mut sequence, prompt, Some(tokens[at - 1]));
    // The check reads its first token and guesses after it; only that one is kept.
    let mut guessed = vec![tokens[at - 1]];
    guessed.extend((0..extra).map(|i| tokens[(at + 7 + i) % tokens.len()]));
    step_as(
        backend,
        model,
        &mut sequence,
        &guessed,
        Some(tokens[at]),
        Some(1),
    );
    let fork = sequence.checkpoint();
    let mut other = Sequence::new(start(model.0));
    assert!(other.restore(fork).is_ok(), "a checkpoint of the model");
    let mut after = Vec::new();
    for (i, token) in tokens[at..at + 2].iter().enumerate() {
        let next = tokens.get(at + i + 1).copied();
        after.extend(step(backend, model, &mut other, &[*token], next));
    }
    let vocab = after.len() / 2;
    assert_eq!(bits(&straight[straight.len() - 2 * vocab..]), bits(&after));
}

/// Where two steps meet, each before it binds a part's gathered rows, so that both have started their gathers before either takes
/// one. A step that waits a minute for the other fails.
#[derive(Default)]
pub struct Meet(Mutex<usize>, Condvar);

impl Meet {
    /// Waits for the other step to come here as often.
    pub fn meet(&self) {
        let mut arrived = self.0.lock().unwrap();
        *arrived += 1;
        let round = arrived.div_ceil(2);
        self.1.notify_all();
        let (_arrived, waited) = (self.1)
            .wait_timeout_while(arrived, Duration::from_mins(1), |n| *n < 2 * round)
            .unwrap();
        assert!(!waited.timed_out(), "the other step never came to its rows");
    }

    /// How many times steps have come to it.
    pub fn met(&self) -> usize {
        *self.0.lock().unwrap()
    }
}

/// Picks of each row, `vocab` wide, that are clear: where the best is more than `margin` above the next.
fn clear_picks(scores: &[f32], vocab: usize, margin: f32) -> Vec<Option<usize>> {
    scores
        .chunks_exact(vocab)
        .map(|row| {
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
            (row[order[0]] - row[order[1]] > margin).then_some(order[0])
        })
        .collect()
}

/// Scores, `vocab` to a row, near those wanted, within a sixteenth of the largest, with the same picks where they are clear.
pub fn agree(name: &str, got: &[f32], want: &[f32], vocab: usize) {
    let part = 1.0 / 16.0;
    near_largest(name, got, want, part);
    let most = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let margin = 2.0 * part * most;
    let [g, w] = [got, want].map(|s| clear_picks(s, vocab, margin));
    for (r, (g, w)) in g.iter().zip(&w).enumerate() {
        if let (Some(g), Some(w)) = (g, w) {
            assert_eq!(g, w, "{name}, row {r}");
        }
    }
}
