//! Made-up layers that share states, drop rows, and keep one that can't be cut.

use std::{
    assert_matches, cell::RefCell, error::Error as _, mem, num::NonZeroUsize, ops::Range, sync::Arc,
};

use rheon_backend_cpu::{Backend, Batch, Buffer, Queue, Writer};
use rheon_core::{
    Backend as _, CacheRows, Commit, Completion as _, Cut, DType, DeviceBuffer as _, Error,
    Queue as _, Resource, Result, SequenceState, Step, TensorDesc,
    ir::{
        Bindings, Block, Bound, Effect, Lane, Passing, Stage, StateUse, StepPlan, StepShape,
        ValueKind,
    },
    lower::{Lower, LowerCx},
};
use rheon_layers::{
    attn::{Attend, AttendParams, Combine as _, KeyedRows, Softmax, Sources, sources},
    base::{Add as _, CopyRows as _},
};
use rheon_states::{
    Access, Decided, Either, Held, KeptPaired, Or, PairError, Paired, PairedStep, Pairing, Place,
    RowTensor, Rows, RowsParams, State, States, StepBuffer,
};

const T: DType = DType::F32;
const WIDTH: usize = 4;
const BYTES: usize = 4 * WIDTH;

type Kept = Either<Rows, Memory>;
type Model = States<Backend, Kept>;
type Sequence = rheon_core::Sequence<Model, Backend>;

fn rows_of(n: usize) -> TensorDesc {
    TensorDesc::new(T, [n, WIDTH])
}

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Read only.
    #[error("a sum that is only read")]
    ReadOnly,
    /// The fixture was stopped.
    #[error("stopped")]
    Stopped,
    /// The fixture refused further work.
    #[error("more")]
    More,
}

/// The sum of all rows. It can't be cut.
struct Memory;

struct Sums {
    /// After each row.
    sums: Vec<Buffer>,
    rows: Vec<Buffer>,
}

impl State<Backend> for Memory {
    type Params = ();
    type Kept = Arc<Buffer>;
    type Step = Sums;

    fn empty(b: &Backend, (): &()) -> Result<Arc<Buffer>> {
        b.alloc(&rows_of(1)).map(Arc::new)
    }

    fn stage(b: &Backend, (): &(), _: &Arc<Buffer>, at: Place) -> Result<Sums> {
        let one = |_| b.alloc(&rows_of(1));
        Ok(Sums {
            sums: (0..at.rows).map(one).collect::<Result<_>>()?,
            rows: (0..at.rows).map(one).collect::<Result<_>>()?,
        })
    }

    fn buffers(step: &Sums) -> Vec<StepBuffer> {
        step.sums.iter().map(StepBuffer::of).collect()
    }

    fn can_keep((): &(), _: &Sums, at: Place, accepted: usize) -> bool {
        accepted == at.rows
    }

    fn kept(
        _: &Backend,
        (): &(),
        _: Arc<Buffer>,
        mut step: Sums,
        _: Place,
        _: usize,
    ) -> Arc<Buffer> {
        Arc::new(step.sums.pop().unwrap())
    }
}

/// What a layer calculates.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Attention over its state, whose rows are the layer's input.
    Attend(Option<NonZeroUsize>),
    /// The state's sum.
    Sum,
}

#[derive(Clone, Copy, Debug)]
struct Layer {
    kind: Kind,
    used: StateUse,
}

struct Toy {
    states: Arc<[Or<RowsParams, ()>]>,
    layers: Vec<Layer>,
}

/// A row reads what was kept before its step.
struct Before;

impl Sources for Before {
    type Params = usize;

    fn reads(&start: &usize, _: usize, out: &mut Vec<Range<usize>>) {
        out.push(0..start);
    }

    fn window(_: &Self::Params) -> Option<NonZeroUsize> {
        None
    }

    fn read_the_step(_: &Self::Params) -> bool {
        false
    }
}

fn used(state: u16, effect: Effect) -> StateUse {
    StateUse { state, effect }
}

const fn window(rows: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(rows)
}

/// Keys and values.
fn rows(window: Option<NonZeroUsize>) -> Or<RowsParams, ()> {
    let tensor = RowTensor {
        dtype: T,
        width: WIDTH,
    };
    Or::First(RowsParams {
        tensors: vec![tensor; 2],
        window,
    })
}

/// A model with one layer of attention that keeps what `window` says, and reads what `reads` says.
fn one(keeps: Option<NonZeroUsize>, reads: Option<NonZeroUsize>) -> Toy {
    Toy {
        states: [rows(keeps)].into(),
        layers: vec![Layer {
            kind: Kind::Attend(reads),
            used: used(0, Effect::Writes),
        }],
    }
}

impl Toy {
    fn sequence(&self) -> Sequence {
        let backend = Arc::new(Backend::new());
        Sequence::new(Model::new(backend, Arc::clone(&self.states)).unwrap())
    }

    fn plan(&self, shape: StepShape) -> StepPlan<Backend> {
        let mut plan = StepPlan::new(shape);
        let mut x = plan.input(ValueKind::Activation);
        for (at, layer) in self.layers.iter().enumerate() {
            let out = plan.value(ValueKind::Activation);
            let sublayer = u16::try_from(at).unwrap();
            let block = Block::Attention {
                sublayer,
                passing: Passing::NONE,
            };
            plan.push_stateful(block, Lane::Gpu, [x], [out], [layer.used]);
            x = out;
        }
        plan
    }

    fn layer(&self, block: &Block) -> Layer {
        let Block::Attention { sublayer, .. } = block else {
            unreachable!("{block:?}");
        };
        self.layers[usize::from(*sublayer)]
    }
}

fn whole(buffer: &Buffer, rows: usize) -> CacheRows<'_, Backend> {
    CacheRows {
        buffer,
        start: 0,
        rows,
    }
}

fn attend(
    batch: &mut Batch,
    reads: Option<NonZeroUsize>,
    x: &Buffer,
    held: &mut [Held<'_, Backend, Rows>],
    out: &mut Buffer,
) -> Result<()> {
    let b = Backend::new();
    let mut at = 0;
    for own in held.iter_mut() {
        if matches!(own.step, Access::Write(_)) {
            let input = CacheRows {
                buffer: x,
                start: at,
                rows: own.at.rows,
            };
            let mut twice = b.alloc(&rows_of(own.at.rows))?;
            let Ok([keys, values]) = <[_; 2]>::try_from(own.write(&b, batch)?) else {
                unreachable!("keys and values");
            };
            b.copy_rows(batch, BYTES, &[input], keys)?;
            b.copy_rows(
                batch,
                BYTES,
                &[whole(keys, keys.byte_len() / BYTES)],
                &mut twice,
            )?;
            b.add(batch, T, keys, &twice, values)?;
        }
        at += own.at.rows;
    }
    let params = AttendParams {
        dtype: T,
        heads: 1,
        key_heads: 1,
        key: WIDTH,
        value: WIDTH,
        scale: 0.5,
    };
    let sequences = held
        .iter()
        .map(|own| {
            Ok(KeyedRows {
                start: own.at.start,
                rows: own.at.rows,
                first: own.first(),
                keys: own.rows(0)?,
                values: own.rows(1)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let softmax = Softmax::combining(&(), &());
    if held.iter().any(|own| matches!(own.step, Access::None)) {
        let start = held[0].at.start;
        return Attend::<Before>::attend(&b, batch, &params, &start, &softmax, x, &sequences, out);
    }
    match reads {
        None => {
            Attend::<sources::All>::attend(&b, batch, &params, &(), &softmax, x, &sequences, out)
        }
        Some(n) => Attend::<sources::Window>::attend(
            &b,
            batch,
            &params,
            &n.get(),
            &softmax,
            x,
            &sequences,
            out,
        ),
    }
}

fn sum(
    batch: &mut Batch,
    x: &Buffer,
    held: &mut [Held<'_, Backend, Memory>],
    out: &mut Buffer,
) -> Result<()> {
    let b = Backend::new();
    let mut at = 0;
    for own in held.iter_mut() {
        let Access::Write(step) = &mut own.step else {
            return Err(Error::capability(FixtureError::ReadOnly));
        };
        for r in 0..own.at.rows {
            let row = CacheRows {
                buffer: x,
                start: at,
                rows: 1,
            };
            b.copy_rows(batch, BYTES, &[row], &mut step.rows[r])?;
            let (before, after) = step.sums.split_at_mut(r);
            let before = before.last().unwrap_or(&**own.kept);
            b.add(batch, T, before, &step.rows[r], &mut after[0])?;
            at += 1;
        }
    }
    let sums = held.iter().flat_map(|own| &own.step.get().unwrap().sums);
    let all: Vec<_> = sums
        .map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows: 1,
        })
        .collect();
    b.copy_rows(batch, BYTES, &all, out)
}

impl Lower<Backend, Model> for Toy {
    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Attention { .. })
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        vec![self.layer(block).used]
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Model>) -> Result<()> {
        let layer = self.layer(&stage.block);
        let mut out = Backend::new().alloc(&rows_of(cx.sequences.tokens()))?;
        let (mut kept, mut sums) = (Vec::new(), Vec::new());
        for held in cx.sequences.held(layer.used.state)? {
            match held.split() {
                Or::First(own) => kept.push(own),
                Or::Second(own) => sums.push(own),
            }
        }
        let x = cx.values.buffer(stage.inputs[0])?;
        match layer.kind {
            Kind::Attend(reads) => attend(cx.batch, reads, x, &mut kept, &mut out)?,
            Kind::Sum => sum(cx.batch, x, &mut sums, &mut out)?,
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Row `row` of an input, without a pattern.
fn input(row: usize) -> [f32; WIDTH] {
    [5, 11, 23, 31].map(|salt| {
        let v = (row * 37 + salt * 101 + row * row * 7) % 97;
        f32::from(u16::try_from(v).unwrap()) / 29.0 - 1.6
    })
}

fn inputs(rows: impl IntoIterator<Item = usize>) -> Vec<f32> {
    rows.into_iter().flat_map(input).collect()
}

fn queue() -> Queue {
    Backend::new().new_queue().unwrap()
}

fn shape(sequences: &[&mut Sequence], rows: usize, verify: bool) -> StepShape {
    match sequences.len() {
        1 if verify => StepShape::Verify { draft: rows - 1 },
        1 => StepShape::Prefill { tokens: rows },
        sequences => StepShape::Decode { sequences },
    }
}

/// Runs a step whose rows are `x`, `rows` of each sequence. Returns the last layer's output, and how each was kept.
fn step(
    toy: &Toy,
    sequences: &mut [&mut Sequence],
    x: &[f32],
    accepted: &[usize],
) -> (Vec<f32>, Vec<Commit>) {
    let rows = x.len() / WIDTH / sequences.len();
    let verify = accepted != vec![rows; sequences.len()];
    let plan = toy.plan(shape(sequences, rows, verify));
    let queue = queue();
    let mut step = Step::new(&queue);
    for s in sequences.iter_mut() {
        step.stage(s, rows).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let x = Buffer::from_f32s(x);
    values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
    let members: Vec<&Sequence> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, toy, &mut values, &members).unwrap();
    let commits = step.submit(&queue).unwrap().finish(sequences, accepted);
    let last = plan.stages().last().unwrap().outputs[0];
    (values.buffer(last).unwrap().to_f32s(), commits.unwrap())
}

/// Runs `rows` of the one input, all of which are kept.
fn go(toy: &Toy, sequence: &mut Sequence, rows: Range<usize>) -> Vec<f32> {
    assert_eq!(sequence.position(), rows.start);
    let n = rows.len();
    let (out, commits) = step(toy, &mut [sequence], &inputs(rows), &[n]);
    assert_eq!(commits, [Commit::Truncated]);
    out
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// What `toy` makes of rows `0..n`, one at a time.
fn alone(toy: &Toy, n: usize) -> Vec<f32> {
    let mut sequence = toy.sequence();
    (0..n)
        .flat_map(|row| go(toy, &mut sequence, row..row + 1))
        .collect()
}

/// `[parts, rows, first]` of the first state: in how many memories its rows are, how many, and the place of the first.
fn held(sequence: &Sequence) -> [usize; 3] {
    let Some(Or::First(kept)) = sequence.state().kept(0) else {
        unreachable!("it keeps rows");
    };
    [kept.tensor(0).count(), kept.rows(), kept.first()]
}

/// Rows that the memory of the first state's rows has room for.
fn room(sequence: &Sequence) -> usize {
    let Some(Or::First(kept)) = sequence.state().kept(0) else {
        unreachable!("it keeps rows");
    };
    kept.room()
}

/// One state that two layers write and read, another of the same shape beside it, and one that can't be cut.
fn mixed(keeps: Option<NonZeroUsize>) -> Toy {
    let layer = |kind, state, effect| Layer {
        kind,
        used: used(state, effect),
    };
    Toy {
        states: [rows(keeps), Or::Second(()), rows(None)].into(),
        layers: vec![
            layer(Kind::Attend(window(3)), 0, Effect::Writes),
            layer(Kind::Sum, 1, Effect::Writes),
            layer(Kind::Attend(None), 2, Effect::Writes),
            layer(Kind::Attend(window(2)), 0, Effect::ReadsStep),
            layer(Kind::Attend(None), 2, Effect::ReadsStep),
        ],
    }
}

#[test]
fn layers_that_share_states_are_the_same_in_any_pieces() {
    for toy in [mixed(None), mixed(window(3))] {
        let whole = alone(&toy, 24);
        for cuts in [vec![24], vec![1, 2, 21], vec![7, 8, 9], vec![12, 12]] {
            let mut sequence = toy.sequence();
            let mut out = Vec::new();
            for n in cuts {
                let start = sequence.position();
                out.extend(go(&toy, &mut sequence, start..start + n));
            }
            assert_eq!(bits(&out), bits(&whole));
        }
        // Two sequences of unlike lengths, a row each, in a step.
        let (mut a, mut b) = (toy.sequence(), toy.sequence());
        go(&toy, &mut a, 0..9);
        go(&toy, &mut b, 0..2);
        let (out, _) = step(&toy, &mut [&mut a, &mut b], &inputs([9, 2]), &[1, 1]);
        assert_eq!(bits(&out[..WIDTH]), bits(&whole[9 * WIDTH..][..WIDTH]));
        assert_eq!(bits(&out[WIDTH..]), bits(&whole[2 * WIDTH..][..WIDTH]));
    }
}

#[test]
fn a_reader_has_the_steps_rows_and_one_of_the_kept_alone_hasnt() {
    // The second layer asks with what the first one answered.
    let toy = |effect| {
        let mut toy = one(None, None);
        toy.layers.push(Layer {
            kind: Kind::Attend(None),
            used: used(0, effect),
        });
        toy
    };
    // With one row, all there is to read is that row, or nothing.
    let of = |effect| go(&toy(effect), &mut toy(effect).sequence(), 0..1);
    assert_eq!(bits(&of(Effect::ReadsStep)), bits(&input(0).map(|v| v + v)));
    assert_eq!(bits(&of(Effect::ReadsKept)), [0; WIDTH]);
}

#[test]
fn a_window_is_the_same_whatever_is_dropped() {
    for n in [1, 2, 3, 4, 7, 64] {
        // A full cache may serve a layer with a window.
        let whole = alone(&one(None, window(n)), 20);
        let toy = one(window(n), window(n));
        for cuts in [
            vec![1; 20],
            vec![20],
            vec![3, 3, 3, 11],
            vec![6, 1, 1, 12],
            vec![2, 18],
        ] {
            let mut sequence = toy.sequence();
            let mut out = Vec::new();
            for rows in cuts {
                let start = sequence.position();
                out.extend(go(&toy, &mut sequence, start..start + rows));
                let end = start + rows;
                let [parts, kept, first] = held(&sequence);
                // In one memory, which a new one replaces only when it's full.
                assert_eq!(parts, usize::from(kept > 0));
                assert_eq!(room(&sequence), 256);
                assert_eq!((kept, first), (end.min(n - 1), end - end.min(n - 1)));
            }
            assert_eq!(bits(&out), bits(&whole), "{n}");
        }
    }
}

#[test]
fn a_check_of_more_rows_than_the_window_keeps_what_the_next_row_needs() {
    for n in [1, 2, 4, 5] {
        let whole = alone(&one(None, window(n)), 12);
        let toy = one(window(n), window(n));
        for accepted in 0..=9 {
            let mut sequence = toy.sequence();
            go(&toy, &mut sequence, 0..2);
            let (out, commits) = step(&toy, &mut [&mut sequence], &inputs(2..11), &[accepted]);
            assert_eq!(commits, [Commit::Truncated]);
            assert_eq!(bits(&out), bits(&whole[2 * WIDTH..11 * WIDTH]));
            let at = 2 + accepted;
            let next = go(&toy, &mut sequence, at..at + 1);
            assert_eq!(
                bits(&next),
                bits(&whole[at * WIDTH..][..WIDTH]),
                "{n} {accepted}"
            );
        }
    }
}

/// A step of `rows` whose first `accepted` are kept, and that what stays allocated is bounded.
fn checked(toy: &Toy, sequence: &mut Sequence, rows: usize, accepted: usize) {
    let before = held(sequence);
    let at = sequence.position();
    step(toy, &mut [sequence], &inputs(at..at + rows), &[accepted]);
    let after = held(sequence);
    if accepted == 0 {
        assert_eq!(after, before);
    } else {
        assert!(after[0] <= 2 * after[1] + rows, "{before:?} {after:?}");
    }
}

#[test]
fn what_stays_allocated_is_bounded() {
    for keeps in [None, window(2), window(5), window(9)] {
        let toy = one(keeps, keeps);
        // Undone again and again.
        let mut sequence = toy.sequence();
        for _ in 0..30 {
            checked(&toy, &mut sequence, 8, 1);
        }
        let whole = alone(&toy, 31);
        assert_eq!(
            bits(&go(&toy, &mut sequence, 30..31)),
            bits(&whole[30 * WIDTH..])
        );
        // One large cut, then rows that are undone, and one that isn't.
        let mut sequence = toy.sequence();
        checked(&toy, &mut sequence, 100, 1);
        assert_eq!(room(&sequence), 256);
        for _ in 0..3 {
            checked(&toy, &mut sequence, 1, 0);
        }
        checked(&toy, &mut sequence, 1, 1);
        assert_eq!((held(&sequence)[0], room(&sequence)), (1, 256));
        // All kinds of cuts.
        let mut sequence = toy.sequence();
        for (at, rows) in [40, 3, 1, 17, 2, 1, 1, 30, 5].into_iter().enumerate() {
            for accepted in [0, 1, rows / 2, rows] {
                checked(&toy, &mut sequence, rows, accepted.min(rows));
            }
            let start = sequence.position();
            let whole = alone(&toy, start + 1);
            let next = go(&toy, &mut sequence, start..start + 1);
            assert_eq!(bits(&next), bits(&whole[start * WIDTH..]), "{at}");
        }
    }
}

#[test]
fn a_move_that_is_cancelled_or_undone_changes_nothing() {
    let toy = one(window(4), window(4));
    let mut sequence = toy.sequence();
    go(&toy, &mut sequence, 0..50);
    let before = held(&sequence);
    assert_eq!(before, [1, 3, 47]);
    let whole = alone(&toy, 53);
    // Staged and dropped, encoded and dropped, and committed and dropped.
    for how in 0..3 {
        let queue = queue();
        let plan = toy.plan(StepShape::Prefill { tokens: 1 });
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, 1).unwrap();
        let mut values = Bindings::new(&plan);
        let x = Buffer::from_f32s(&inputs(50..51));
        values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
        if how > 0 {
            step.encode(&plan, &toy, &mut values, &[&sequence]).unwrap();
        }
        if how > 1 {
            drop(step.submit(&queue).unwrap());
        } else {
            drop(step);
        }
        while sequence.is_busy() {
            std::thread::yield_now();
        }
        assert_eq!(held(&sequence), before);
    }
    let fork = sequence.checkpoint();
    assert_eq!(
        bits(&go(&toy, &mut sequence, 50..51)),
        bits(&whole[50 * WIDTH..51 * WIDTH])
    );
    assert_eq!(held(&sequence), [1, 3, 48]);
    go(&toy, &mut sequence, 51..53);
    // The fork still has its own, and goes its own way.
    let mut other = toy.sequence();
    other.restore(fork.clone()).unwrap();
    assert_eq!(held(&other), before);
    assert_eq!(
        bits(&go(&toy, &mut other, 50..53)),
        bits(&whole[50 * WIDTH..])
    );
    sequence.restore(fork).unwrap();
    assert_eq!((sequence.position(), held(&sequence)), (50, before));
    assert_eq!(
        bits(&go(&toy, &mut sequence, 50..53)),
        bits(&whole[50 * WIDTH..])
    );
}

#[test]
fn all_states_are_kept_or_none() {
    let toy = mixed(window(3));
    let whole = alone(&toy, 12);
    let mut sequence = toy.sequence();
    go(&toy, &mut sequence, 0..6);
    let before = sequence.checkpoint();
    let kept = held(&sequence);
    for accepted in [0, 1, 3] {
        let (out, commits) = step(&toy, &mut [&mut sequence], &inputs(6..10), &[accepted]);
        assert_eq!(bits(&out), bits(&whole[6 * WIDTH..10 * WIDTH]));
        let commit = if accepted == 0 {
            Commit::Truncated
        } else {
            Commit::Replay
        };
        assert_eq!(commits, [commit]);
        // Neither the one that can't be cut nor those that could be.
        assert_eq!((sequence.position(), held(&sequence)), (6, kept));
    }
    assert_eq!(
        bits(&go(&toy, &mut sequence, 6..12)),
        bits(&whole[6 * WIDTH..])
    );
    sequence.restore(before).unwrap();
    assert_eq!(
        bits(&go(&toy, &mut sequence, 6..7)),
        bits(&whole[6 * WIDTH..7 * WIDTH])
    );
    // A checkpoint of a model that is alike isn't one of this.
    let other = mixed(window(3));
    assert!(other.sequence().restore(sequence.checkpoint()).is_err());
    assert!(!other.sequence().state().belong_to(&toy.states));
}

/// Whether a step of `toy` with `change` of its plan is refused before anything is encoded.
fn refused(toy: &Toy, change: impl FnOnce(&mut StepPlan<Backend>)) -> bool {
    let mut plan = toy.plan(StepShape::Prefill { tokens: 2 });
    change(&mut plan);
    let queue = queue();
    let mut sequence = toy.sequence();
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 2).unwrap();
    let mut values = Bindings::new(&plan);
    let x = Buffer::from_f32s(&inputs(0..2));
    values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
    let outcome = step.encode(&plan, toy, &mut values, &[&sequence]);
    // Nothing was, so a good plan can still be.
    if outcome.is_err() {
        let plan = toy.plan(StepShape::Prefill { tokens: 2 });
        let mut values = Bindings::new(&plan);
        let x = Buffer::from_f32s(&inputs(0..2));
        values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
        step.encode(&plan, toy, &mut values, &[&sequence]).unwrap();
    }
    outcome.is_err()
}

#[test]
fn plans_that_use_other_states_are_refused() {
    let toy = mixed(None);
    assert!(!refused(&toy, |_| {}));
    // Another cache of the same shape, a lost read, one of the kept rows alone, and one that writes, too.
    for states in [
        vec![used(2, Effect::ReadsStep)],
        vec![],
        vec![used(0, Effect::ReadsKept)],
        vec![used(0, Effect::Writes)],
        vec![used(0, Effect::ReadsStep), used(2, Effect::ReadsStep)],
        vec![used(0, Effect::ReadsStep), used(0, Effect::ReadsKept)],
        vec![used(9, Effect::ReadsKept)],
    ] {
        assert!(refused(&toy, |plan| plan.stages_mut()[3].states = states));
    }
    // A writer of another, or of nothing.
    for states in [
        vec![used(2, Effect::Writes)],
        vec![used(0, Effect::ReadsKept)],
        vec![],
    ] {
        assert!(refused(&toy, |plan| plan.stages_mut()[0].states = states));
    }
}

#[test]
fn a_plans_states_are_written_once_and_read_after() {
    let plan = |uses: &[&[StateUse]]| {
        let mut plan = StepPlan::<Backend>::new(StepShape::Prefill { tokens: 1 });
        let x = plan.input(ValueKind::Activation);
        for (at, states) in uses.iter().enumerate() {
            let out = plan.value(ValueKind::Activation);
            let sublayer = u16::try_from(at).unwrap();
            let block = Block::Attention {
                sublayer,
                passing: Passing::NONE,
            };
            // No stage reads another's value, so only states order them.
            plan.push_stateful(block, Lane::Gpu, [x], [out], *states);
        }
        plan
    };
    let [writes, reads, kept] =
        [Effect::Writes, Effect::ReadsStep, Effect::ReadsKept].map(|effect| used(0, effect));
    let good = plan(&[
        &[kept],
        &[writes],
        &[reads],
        &[reads, used(1, Effect::Writes)],
        &[kept],
    ]);
    good.validate().unwrap();
    assert_eq!(
        (good.writer(0), good.writer(1), good.writer(2)),
        (Some(1), Some(3), None)
    );
    assert!(good.depends_on(2, 1) && good.depends_on(3, 1));
    assert!(!good.depends_on(3, 2) && !good.depends_on(0, 1) && !good.depends_on(4, 1));
    let through = plan(&[
        &[writes],
        &[reads, used(1, Effect::Writes)],
        &[used(1, Effect::ReadsStep)],
    ]);
    assert!(through.depends_on(2, 0));
    // A reader before its writer, two writers, one effect on two stages of which one was split, and one stage with two.
    let bad: [&[&[StateUse]]; 4] = [
        &[&[reads], &[writes]],
        &[&[writes], &[writes]],
        &[&[reads]],
        &[&[writes, reads]],
    ];
    for uses in bad {
        assert_matches!(plan(uses).validate(), Err(Error::Contract(_)), "{uses:?}");
    }
}

#[test]
fn a_plan_must_write_every_state() {
    // The model has a state more than its plan writes.
    let mut toy = one(None, None);
    toy.states = [rows(None), rows(None)].into();
    let queue = queue();
    let plan = toy.plan(StepShape::Prefill { tokens: 1 });
    let mut sequence = toy.sequence();
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 1).unwrap();
    let mut values = Bindings::new(&plan);
    let x = Buffer::from_f32s(&input(0));
    values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
    let outcome = step.encode(&plan, &toy, &mut values, &[&sequence]);
    assert_matches!(outcome, Err(Error::Contract(_)));
}

#[test]
fn a_segment_that_fails_between_writer_and_reader_keeps_nothing() {
    let toy = mixed(window(3));
    let whole = alone(&toy, 8);
    let mut sequence = toy.sequence();
    go(&toy, &mut sequence, 0..5);
    let before = held(&sequence);
    let plan = toy.plan(StepShape::Prefill { tokens: 3 });
    for fails in [true, false] {
        let queue = queue();
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, 3).unwrap();
        let mut values = Bindings::new(&plan);
        let x = Buffer::from_f32s(&inputs(5..8));
        values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
        let outcome = step.encode_segmented(
            &queue,
            &plan,
            &toy,
            &mut values,
            &[&sequence],
            &[Cut::Land(1), Cut::Land(3)],
            |_, _| {
                if fails {
                    Err(Error::backend(FixtureError::Stopped))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(outcome.is_err(), fails);
        if fails {
            drop(step);
            while sequence.is_busy() {
                std::thread::yield_now();
            }
            assert_eq!((sequence.position(), held(&sequence)), (5, before));
        } else {
            let submitted = step.submit(&queue).unwrap();
            submitted.finish(&mut [&mut sequence], &[3]).unwrap();
            let last = plan.stages().last().unwrap().outputs[0];
            let out = values.buffer(last).unwrap().to_f32s();
            assert_eq!(bits(&out), bits(&whole[5 * WIDTH..]));
        }
    }
}

/// Of steps of `cuts` rows, each kept whole, which moved the kept rows.
fn moves(params: &RowsParams, cuts: &[usize]) -> Vec<bool> {
    let backend = Backend::new();
    let queue = queue();
    let mut kept = Rows::empty(&backend, params).unwrap();
    let mut moved = Vec::new();
    let mut start = 0;
    for &rows in cuts {
        let at = Place { start, rows };
        let mut step = Rows::stage(&backend, params, &kept, at).unwrap();
        // The step's rows and, if they move, where the kept rows go.
        moved.push(Rows::buffers(&step).len() == 2 * params.tensors.len());
        let mut batch = queue.batch();
        step.record(&kept, &backend, &mut batch).unwrap();
        queue.commit(batch).wait_host().unwrap();
        kept = Rows::kept(&backend, params, kept, step, at, rows);
        start += rows;
    }
    moved
}

#[test]
fn rows_move_only_when_their_memory_is_full_or_far_too_large() {
    let Or::First(params) = rows(window(5)) else {
        unreachable!("rows");
    };
    // Row by row, in a window: the bytes of rows that aren't kept stay until 256 rows have filled the memory.
    let moved = moves(&params, &[1; 300]);
    let at: Vec<usize> = (0..300).filter(|&i| moved[i]).collect();
    assert_eq!(at, [256]);
    // A memory more than twice as large as a new one would be is given up.
    assert_eq!(moves(&params, &[1000, 1, 1]), [false, true, false]);
    assert_eq!(moves(&params, &[400, 1]), [false, false]);
    // What a whole sequence keeps stays where it is, in one memory, read as one part.
    let toy = one(window(5), window(5));
    let mut sequence = toy.sequence();
    for row in 0..12 {
        go(&toy, &mut sequence, row..row + 1);
        let kept = (row + 1).min(4);
        assert_eq!(held(&sequence), [1, kept, row + 1 - kept]);
    }
}

/// How a lowerer may misbehave.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bad {
    /// It keeps a writer of a buffer.
    Writer,
    /// It exchanges the buffers of two sequences, or their whole steps.
    Buffers,
    /// It frees a buffer, and puts a new one in its place.
    Freed,
    Steps,
    /// It asks for more than its stage has.
    More,
}

struct Misbehaving<'a>(&'a Toy, Bad, RefCell<Option<Writer>>);

impl Lower<Backend, Model> for Misbehaving<'_> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Model>) -> Result<()> {
        if self.1 == Bad::More {
            assert!(cx.sequences.held(1).is_err());
            return Err(Error::capability(FixtureError::More));
        }
        self.0.lower(stage, cx)?;
        let mut held: Vec<_> = cx
            .sequences
            .held(0)?
            .into_iter()
            .map(|own| match own.split() {
                Or::First(own) => own,
                Or::Second(_) => unreachable!("it keeps rows"),
            })
            .collect();
        let (a, b) = held.split_at_mut(1);
        let backend = Backend::new();
        if self.1 == Bad::Steps {
            match (&mut a[0].step, &mut b[0].step) {
                (Access::Write(a), Access::Write(b)) => mem::swap(*a, *b),
                _ => unreachable!("a stage that writes"),
            }
            return Ok(());
        }
        let mut own = a[0].write(&backend, cx.batch)?;
        if self.1 == Bad::Writer {
            *self.2.borrow_mut() = Some(own[1].writer());
        } else if self.1 == Bad::Freed {
            *own[1] = backend.alloc(&rows_of(1))?;
        } else {
            mem::swap(&mut *own[1], &mut *b[0].write(&backend, cx.batch)?[1]);
        }
        Ok(())
    }
}

/// Stages a row of two sequences, encodes it as `bad` says, and submits it.
fn misbehaved(bad: Bad) -> (Result<Vec<Commit>>, [usize; 2], Option<Writer>) {
    let toy = one(None, None);
    let (mut a, mut b) = (toy.sequence(), toy.sequence());
    let queue = queue();
    let plan = toy.plan(StepShape::Decode { sequences: 2 });
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    step.stage(&mut b, 1).unwrap();
    let mut values = Bindings::new(&plan);
    let x = Buffer::from_f32s(&inputs([3, 4]));
    values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
    let lowerer = Misbehaving(&toy, bad, RefCell::default());
    let outcome = step
        .encode(&plan, &lowerer, &mut values, &[&a, &b])
        .and_then(|()| step.submit(&queue))
        .and_then(|done| done.finish(&mut [&mut a, &mut b], &[1, 1]));
    let writer = lowerer.2.take();
    (outcome, [a.position(), b.position()], writer)
}

#[test]
fn a_lowerer_that_misbehaves_publishes_nothing() {
    for bad in [Bad::Steps, Bad::Buffers, Bad::Freed, Bad::More] {
        let (outcome, positions, _) = misbehaved(bad);
        let refused = matches!(outcome, Err(Error::Contract(_) | Error::Capability(_)));
        assert!(refused && positions == [0, 0], "{bad:?}");
    }
    let (outcome, positions, writer) = misbehaved(Bad::Writer);
    assert_matches!(outcome, Err(Error::Pinned(Resource::Staged(0))));
    assert_eq!((positions, writer.is_some()), ([0, 0], true));
}

#[test]
fn a_step_that_wrote_no_states_accepts_nothing() {
    let toy = one(window(3), window(3));
    let mut sequence = toy.sequence();
    // Also where a copy is due.
    for rows in [0, 20] {
        if rows > 0 {
            go(&toy, &mut sequence, 0..rows);
        }
        let before = held(&sequence);
        for (accepted, fine) in [(1, false), (0, true)] {
            let queue = queue();
            let mut step = Step::new(&queue);
            step.stage(&mut sequence, 1).unwrap();
            let done = step.submit(&queue).unwrap();
            let outcome = done.finish(&mut [&mut sequence], &[accepted]);
            assert_eq!(outcome.is_ok(), fine, "{accepted}");
            assert_eq!((sequence.position(), held(&sequence)), (rows, before));
        }
    }
}

#[test]
fn a_plan_that_only_reads_advances_nothing() {
    let mut reader = one(None, None);
    let writer = one(None, None);
    reader.states = Arc::clone(&writer.states);
    reader.layers[0].used = used(0, Effect::ReadsKept);
    let mut sequence = writer.sequence();
    go(&writer, &mut sequence, 0..1);
    // Both values of the one kept row are twice its keys.
    let (out, commits) = step(&reader, &mut [&mut sequence], &inputs(1..2), &[0]);
    assert_eq!(commits, [Commit::Truncated]);
    assert_eq!(bits(&out), bits(&input(0).map(|v| v + v)));
    assert_eq!(sequence.position(), 1);
}

#[test]
fn a_state_that_isnt_there_is_noticed_before_anything_is_committed() {
    let mut toy = one(None, None);
    toy.layers.push(Layer {
        kind: Kind::Attend(None),
        used: used(9, Effect::ReadsKept),
    });
    let queue = queue();
    let plan = toy.plan(StepShape::Prefill { tokens: 1 });
    let mut sequence = toy.sequence();
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 1).unwrap();
    let mut values = Bindings::new(&plan);
    let x = Buffer::from_f32s(&input(0));
    values.bind(plan.inputs()[0], Bound::Buffer(x)).unwrap();
    let mut committed = 0;
    let outcome = step.encode_segmented(
        &queue,
        &plan,
        &toy,
        &mut values,
        &[&sequence],
        &[Cut::Land(1)],
        |_, _| {
            committed += 1;
            Ok(())
        },
    );
    assert_matches!(outcome, Err(Error::Contract(_)));
    assert_eq!(committed, 0);
}

#[test]
fn a_steps_buffers_are_all_known() {
    let Or::First(params) = rows(window(4)) else {
        unreachable!("rows");
    };
    let mut states =
        States::<Backend, Rows>::new(Arc::new(Backend::new()), [params].into()).unwrap();
    // The second step's rows go behind the first's, in their memory.
    for (tokens, buffers) in [(50, 2), (1, 2)] {
        let step = states.stage(tokens).unwrap();
        let mut ids = <States<Backend, Rows> as SequenceState>::buffers(&step);
        ids.sort_unstable();
        ids.dedup();
        // Keys and values, and where they are copied to, if that is due.
        assert_eq!(ids.len(), buffers);
        states.publish(step, tokens);
    }
}

#[test]
fn a_window_at_the_last_place_there_is() {
    // Without tensors, rows take no memory.
    let params = RowsParams {
        tensors: Vec::new(),
        window: window(2),
    };
    let mut states =
        States::<Backend, Rows>::new(Arc::new(Backend::new()), [params].into()).unwrap();
    let step = states.stage(usize::MAX).unwrap();
    assert_eq!(states.publish(step, usize::MAX), Commit::Truncated);
    let kept = states.kept(0).unwrap();
    assert_eq!((kept.rows(), kept.first()), (1, usize::MAX - 1));
    assert!(states.stage(1).is_err());
    // More rows than can be counted.
    let params = RowsParams {
        tensors: Vec::new(),
        window: None,
    };
    let mut states =
        States::<Backend, Rows>::new(Arc::new(Backend::new()), [params].into()).unwrap();
    let step = states.stage(2).unwrap();
    states.publish(step, 1);
    let refused = states.stage(usize::MAX).err();
    assert_matches!(refused, Some(Error::Mismatch(_)));
    assert_eq!(states.position(), 1);
}

#[test]
fn a_stage_has_no_more_than_it_declared() {
    let states: Arc<[RowsParams]> = match rows(None) {
        Or::First(params) => [params].into(),
        Or::Second(()) => unreachable!(),
    };
    let mut own = States::<Backend, Rows>::new(Arc::new(Backend::new()), states).unwrap();
    let mut step = own.stage(3).unwrap();
    let (backend, queue) = (Backend::new(), queue());
    let mut batch = queue.batch();
    for (effect, rows, writes) in [
        (Effect::Writes, 3, true),
        (Effect::ReadsStep, 3, false),
        (Effect::ReadsKept, 0, false),
    ] {
        let mut held = own.held(&mut step, used(0, effect)).unwrap();
        let readable: usize = held.rows(1).unwrap().iter().map(|r| r.rows).sum();
        assert_eq!(readable, rows, "{effect:?}");
        assert_eq!(
            held.write(&backend, &mut batch).is_ok(),
            writes,
            "{effect:?}"
        );
        assert!(held.rows(2).is_err());
    }
    assert!(own.held(&mut step, used(1, Effect::ReadsKept)).is_err());
}

#[test]
fn memory_that_is_freed_leaves_its_id() {
    let ids: Vec<_> = (0..50).map(|_| Buffer::from_f32s(&[0.0]).id()).collect();
    let mut distinct = ids.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), ids.len());
}

type Seq = States<Backend, Rows>;

#[test]
fn a_step_whose_move_isnt_recorded_keeps_no_rows_until_it_is() {
    let Or::First(params) = rows(window(5)) else {
        unreachable!("rows");
    };
    let backend = Backend::new();
    let mut own = States::<Backend, Rows>::new(Arc::new(Backend::new()), [params].into()).unwrap();
    let step = own.stage(1000).unwrap();
    own.publish(step, 1000);
    let before = own
        .kept(0)
        .unwrap()
        .tensor(0)
        .map(|r| r.buffer.id())
        .collect::<Vec<_>>();
    // A memory far too large for the rows kept: the next step moves them.
    let mut step = own.stage(1).unwrap();
    assert!(!<Seq as SequenceState>::settled(&step, 1));
    assert!(<Seq as SequenceState>::settled(&step, 0));
    let queue = queue();
    let mut batch = queue.batch();
    let mut held = own.held(&mut step, used(0, Effect::Writes)).unwrap();
    held.write(&backend, &mut batch).unwrap();
    // The step's readers see the kept rows where they moved, behind which the step's go.
    let rows = held.rows(0).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(!before.contains(&rows[0].buffer.id()));
    queue.commit(batch).wait_host().unwrap();
    assert!(<Seq as SequenceState>::settled(&step, 1));
    assert_eq!(own.publish(step, 1), Commit::Truncated);
    assert_eq!(own.kept(0).unwrap().tensor(0).count(), 1);
}

/// A second writer cannot change a decision, even to another prefix that fits.
#[test]
fn a_second_decision_preserves_the_first() {
    let params = Pairing::Waiting(RowTensor { dtype: T, width: 1 });
    let mut step = PairedStep::Waiting {
        row: Buffer::from_f32s(&[0.0]),
        waited: false,
        decided: None,
    };
    let mut held = Held::<Backend, Paired<Rows>> {
        params: &params,
        kept: &KeptPaired::Waiting(None),
        step: Access::Write(&mut step),
        at: Place { start: 0, rows: 2 },
    };

    let first = Decided {
        pairs: 1,
        waits: false,
    };
    let next = Decided {
        pairs: 2,
        waits: false,
    };
    held.decide(first).unwrap();
    let Err(Error::Contract(cause)) = held.decide(next) else {
        panic!("a second decision must fail")
    };

    assert_matches!(cause.source().and_then(|e| e.downcast_ref()),
        Some(PairError::Repeated { first: recorded, decided }) if *recorded == first && *decided == next);
    assert_eq!(held.decided(), Some(first));
}
