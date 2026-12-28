//! A sequence, in one chunk or several: each chunk's forward a step of its own, in order, then each one's backward, last first.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    num::NonZeroUsize,
    ops::Range,
    slice,
    sync::atomic::Ordering,
};

use rheon_core::{
    Backend, Cut, Error, FrozenStep, ParamKey, ParamUse, Queue, ReadBack, Result, Sequence, Step,
    capability::Trains,
    ir::{self, Backward, Bindings, Bound, PlanCtx, Seeds, StepPlan, StepShape, ValueId},
    lower::{Arch, ArchAgain, ArchBack, ArchStats, Captures},
};
use rheon_layers::base::{AddGradient, CopyRows, load};

use super::{Trainer, TrainerError, head_stats, read_f32s};
use crate::{Example, Folds, Optimizer, Sums, add_partial};

/// Segments of a step in memory at once: one that runs, and one that is recorded.
const SEGMENTS: NonZeroUsize = NonZeroUsize::new(2).unwrap();

/// One chunk, between its forward and its backward.
struct Chunk<B: Backend, A: Trains<B>> {
    rows: Range<usize>,
    backward: Backward<B>,
    /// Where its backward's segments end.
    cuts: Vec<Cut>,
    /// Its forward's values, the backward's saved ones among them.
    values: Bindings<B>,
    captures: Captures<B>,
    frozen: Option<FrozenStep<A::State>>,
    /// Where its statistics are, and what they are.
    statistics: (ValueId, Vec<f32>),
}

/// `example`'s chunks, with their `seeds`, by `trainer`: each one's forward in order, then each one's backward, last first, its
/// partials added to `sums`; gives its statistics, in its rows' order.
pub fn sequence<B, A, Q, O, P>(
    trainer: &Trainer<B, A, Q, O, P>,
    (example, seeds): (&Example, &[f32]),
    sums: &mut BTreeMap<ParamKey, Option<Vec<B::Buffer>>>,
) -> Result<Vec<f32>>
where
    B: Backend + AddGradient + CopyRows + ReadBack,
    A: Trains<B>,
    Q: Queue<B>,
    P: Optimizer<B>,
{
    let rows = example.tokens.len();
    let chunk = trainer.chunk.map_or(rows, NonZeroUsize::get);
    let ranges: Vec<Range<usize>> = (0..rows)
        .step_by(chunk.max(1))
        .map(|start| start..(start + chunk).min(rows))
        .collect();

    // Every chunk's plan first: which states pass a gradient between chunks is all of theirs.
    let (b, model, this) = (&*trainer.backend, &trainer.model, trainer);
    let mut plans = Vec::with_capacity(ranges.len());
    for range in &ranges {
        let mut ctx = PlanCtx::new(b).training(model.uses(&this.keys, range.len())?);
        let shape = StepShape::Prefill {
            tokens: range.len(),
        };
        plans.push(A::plan(&this.config, shape, &mut ctx)?);
    }
    let between = ir::between_chunks(&plans.iter().collect::<Vec<_>>())?;

    let mut sequence = Sequence::new(model.state()?);
    let mut chunks = Vec::with_capacity(ranges.len());
    for (n, (range, plan)) in ranges.iter().zip(&plans).enumerate() {
        let order = (n > 0, n + 1 == ranges.len());
        let of = (plan, between.as_slice());
        chunks.push(forward(
            trainer,
            &mut sequence,
            (example, range.clone()),
            of,
            order,
        )?);
    }

    // The backwards read what each forward froze, and nothing of the sequence as it is now.
    drop(sequence);

    // Each state's gradient of what the sequence keeps, by the chunks that wrote it: of those whose gradient passes between them, and of
    // every chunk but the last, whose rows no later one reads.
    let earlier = (ranges.split_last()).map_or(&[][..], |(_, earlier)| earlier);
    let passing = if earlier.is_empty() {
        &[][..]
    } else {
        &between
    };
    let mut kept: Vec<Option<A::KeptGrad>> = model.kept_grads(passing, earlier)?;

    for chunk in chunks.iter_mut().rev() {
        let own = &seeds[2 * chunk.rows.start..2 * chunk.rows.end];
        back(trainer, chunk, own, &mut kept, sums)?;
    }

    Ok(chunks.into_iter().flat_map(|c| c.statistics.1).collect())
}

/// The forward of rows `range` of `example`, the next chunk of `sequence`, by `trainer`, of `plan`, published, with what its
/// backward reads; the states `between` chunks, `after` an earlier chunk, and `last` or not.
fn forward<B, A, Q, O, P>(
    trainer: &Trainer<B, A, Q, O, P>,
    sequence: &mut Sequence<A::State, B>,
    (example, range): (&Example, Range<usize>),
    (plan, between): (&StepPlan<B>, &[u16]),
    order: (bool, bool),
) -> Result<Chunk<B, A>>
where
    B: Backend + AddGradient + CopyRows + ReadBack,
    A: Trains<B>,
    Q: Queue<B>,
    P: Optimizer<B>,
{
    let (b, model, this) = (&*trainer.backend, &trainer.model, trainer);
    let rows = range.len();
    let (statistics, targets) = head_stats(plan)?;
    let seeds = Seeds::chunk(plan, vec![statistics], between, order);
    let backward = ir::backward(plan, &seeds)?;

    let kept: &[ParamKey] = if this.kept { &this.keys } else { &[] };
    let mut captures = Captures::new(&backward.plan, kept);
    let mut values = Bindings::new(plan);
    let tokens = load::u32s(b, &example.tokens[range.clone()])?;
    values.bind(plan.inputs()[0], Bound::Buffer(tokens))?;
    let targets_of = load::u32s(b, &example.targets[range.clone()])?;
    values.bind(targets, Bound::Buffer(targets_of))?;
    values.keep(statistics);
    for &(saved, _) in &backward.saved {
        values.keep(saved);
    }

    let mut step = Step::new(&this.queue);
    step.run_ahead(SEGMENTS);
    step.stage(sequence, rows)?;
    let forward = (plan, &(Arch(model), ArchStats(model)), &mut values);
    let cuts = model.forward_cuts(plan);
    step.encode_kept_with(
        (&this.queue, &cuts),
        forward,
        (&[&*sequence], &mut captures),
        |stage, at, values, captures| model.training_land(at, plan, stage, values, captures),
    )?;
    let forwarded = step.submit(&this.queue)?.forwarded(&mut [&mut *sequence])?;
    model.finish_forward(plan, &backward, &mut values, &mut captures)?;

    let frozen = (forwarded.into_sequences().pop())
        .ok_or_else(|| Error::contract(TrainerError::NoForward))?;
    let read = read_f32s(b, values.buffer(statistics)?)?;
    let cuts = ir::part_cuts(plan, &backward.plan);
    Ok(Chunk {
        rows: range,
        backward,
        cuts,
        values,
        captures,
        frozen: Some(frozen),
        statistics: (statistics, read),
    })
}

/// `chunk`'s backward from `seeds`, by `trainer`, over what its forward froze: its writers' places begun with what later chunks gave of
/// its rows in `kept`, to which its readers of kept rows add; its partials added to `sums`.
fn back<B, A, Q, O, P>(
    trainer: &Trainer<B, A, Q, O, P>,
    chunk: &mut Chunk<B, A>,
    seeds: &[f32],
    kept: &mut [Option<A::KeptGrad>],
    sums: &mut BTreeMap<ParamKey, Option<Vec<B::Buffer>>>,
) -> Result<()>
where
    B: Backend + AddGradient + CopyRows + ReadBack,
    A: Trains<B>,
    Q: Queue<B>,
    P: Optimizer<B>,
{
    let (b, model, this) = (&*trainer.backend, &trainer.model, trainer);
    let rows = chunk.rows.len();
    let plan = &chunk.backward.plan;

    // Only records the backward reaches lend their gradients in progress.
    let reached: BTreeSet<ParamUse> = (plan.stages().iter())
        .flat_map(|stage| stage.params.iter().copied())
        .collect();
    let mut grads = BTreeMap::new();
    for key in &this.keys {
        let uses = model.uses(slice::from_ref(key), rows)?.uses;
        if uses.iter().any(|used| reached.contains(used)) {
            grads.insert(key.clone(), model.grads(key)?);
        }
    }

    let frozen = (chunk.frozen.take()).ok_or_else(|| Error::contract(TrainerError::NoForward))?;
    let (mut places, mut lent) = (HashMap::new(), HashMap::new());
    for (state, grad) in kept.iter_mut().enumerate() {
        let state = u16::try_from(state).map_err(Error::mismatch)?;
        let Some(mut grad) = grad.take() else {
            continue;
        };
        if let Some(written) = A::take_kept(&mut grad, chunk.rows.clone()) {
            places.insert(state, vec![Some(written)]);
        }
        lent.insert(state, vec![Some(grad)]);
    }

    let folds = Folds::new(grads).with(places, lent);
    let seed = (chunk.backward.seeds.iter())
        .find(|&&(of, _)| of == chunk.statistics.0)
        .map(|&(_, input)| input)
        .ok_or_else(|| Error::contract(TrainerError::NoSeed))?;

    let mut values = Bindings::new(plan);
    values.bind(seed, Bound::Buffer(load::f32s(b, seeds)?))?;
    for &(saved, input) in &chunk.backward.saved {
        values.bind(input, chunk.values.take(saved)?)?;
    }

    let mut sequence = Sequence::new(model.state()?);
    let mut step = Step::new(&this.queue);
    step.run_ahead(SEGMENTS);
    step.stage_frozen(&mut sequence, frozen)?;
    let lowerers = (ArchBack(model, &folds), Sums(b), ArchAgain(model));
    let encoded = step.encode_back(
        (&this.queue, &chunk.cuts),
        (plan, &lowerers, &mut values),
        (&[&sequence], &mut chunk.captures),
    );

    // The gradients of what is kept go back, whatever encoding gave.
    for (state, mut given) in folds.take_kept() {
        if let Some(grad) = given.pop().flatten() {
            kept[usize::from(state)] = Some(grad);
        }
    }

    encoded?;
    let [puts, takes] = chunk.captures.counts();
    this.captured[0].fetch_add(puts, Ordering::Relaxed);
    this.captured[1].fetch_add(takes, Ordering::Relaxed);

    let batch = step.batch_mut()?;
    for (key, grads) in folds.into_grads()? {
        let partial = model.finish(batch, grads)?;
        let sum = sums.entry(key).or_default();
        add_partial(b, batch, sum, A::gradients(partial))?;
    }

    step.submit(&this.queue)?.discard()
}
