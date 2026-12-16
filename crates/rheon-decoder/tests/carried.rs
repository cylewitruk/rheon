//! Hyper-connections whose sublayers mix the streams by the previous sublayer's `pre`, and whose head reads them by the last: the mix of
//! the sublayer before is carried past n-grams between sublayers, and to the merge, also of the last rows alone.

use std::{assert_matches, cell::RefCell, sync::Arc};

use rheon_backend_cpu::{Backend, Batch, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, CacheRows, Commit, Completion as _, Dense, Drive as _, Error,
    Queue as _, RecordArithmetic, Result, Sequence, TensorDesc, WeightArithmetic,
    capability::Stats as _,
    ir::{Block, Effect, Lane, Mix, PlanCtx, Scored, StateUse, StepPlan, StepShape, ValueId},
    lower::{Arch, ArchStats},
};
use rheon_decoder::{
    ConcatJoin, ConcatJoinParams, ConcatJoinWeights, Copied, Decoder, DraftJoin, DraftLayout, Ends,
    Fed, JoinSlots, KeptOf, Layout, Loaded, LoadedDraft, Model, NGrams, NGramsWeights, NoTokens,
    Part, ProductsOf, StreamJoin, StreamJoinParams, StreamJoinWeights, Table, TableParams,
    TableWeights, Tables, Work,
};
use rheon_layers::base::{NoTerm, SlotVisit, Term};
use rheon_layers::residual::{
    HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixReads, MixesFrom,
    NormRounding, Plain, PlainParams, PlainWeights, PreFrom, Residual, ResidualKind, Streams,
    WriteBack,
};
use rheon_mixers::{Either, GatedDelta, Or};
use rheon_states::{RecurrentParams, RowTensor, RowsParams, States};
use rheon_testing::host::HostRows;

use made::{Echo, How, Probe, Ran, T, matrix, ngrams, product, run, shape, values};

mod made;

const HIDDEN: usize = 8;
const STREAMS: usize = 2;
const VOCAB: usize = 12;
const END: u32 = 5;
const PROMPT: [u32; 6] = [3, 1, 4, END, 9, 2];

/// Which mixes the model says its residual reads, which its residual's settings read, and whether it has a layer that guesses (1).
type Config = [u8; 3];

/// Which mixes a residual reads: none, those that sublayers enter by, or those and the one the head reads by.
const NONE: u8 = 0;
const ENTRIES: u8 = 1;
const BOTH: u8 = 2;

/// The state of the layer that guesses' pairs, after the layers' three.
const PAIRS: u16 = 3;

/// Attention, a feed, n-grams, attention and a feed: parts 0, 1, 2, 3 and 4.
struct Carried;

impl Model for Carried {
    type Config = Config;
    type Quant = Dense;
    type Mixer = Either<GatedDelta, Probe>;
    type Feed = Echo;
    type Tokens = NGrams<HostRows>;
    type Shortcut = HyperConnections;
    type Ends = Table<Copied>;
    type Join = Seen;

    fn layout(_: &Config) -> Result<Layout> {
        let writes = |state| StateUse {
            state,
            effect: Effect::Writes,
        };
        Ok(vec![
            Work::Mixer(writes(0).into()),
            Work::Feed(()),
            Work::Tokens(writes(2)),
            Work::Mixer(writes(1).into()),
            Work::Feed(()),
        ])
    }

    fn mix_reads(&[reads, ..]: &Config) -> MixReads {
        hyper(reads).mix_reads()
    }

    /// Qwen4's join's two products with weights of their own in prompt chunks past [`LONG`] rows, which show only in what the join
    /// is given: they are dense.
    fn arithmetic(_: &Config, shape: StepShape, of: ProductsOf) -> RecordArithmetic {
        let long = matches!(shape, StepShape::Prefill { tokens } if tokens > LONG);
        match of {
            ProductsOf::Join if long => JOIN.into(),
            _ => RecordArithmetic::default(),
        }
    }

    /// A probe over pairs.
    fn draft(&[.., guesses]: &Config) -> Result<Option<DraftLayout>> {
        let pairs = StateUse {
            state: PAIRS,
            effect: Effect::Writes,
        };
        Ok((guesses == 1).then(|| DraftLayout {
            parts: vec![Work::Mixer(pairs.into())],
            waiting: PAIRS + 1,
        }))
    }
}

/// Rows of a prompt chunk past which the join's products have weights of their own.
const LONG: usize = 4;

/// Those weights: the embedding's stored, the streams' rounded.
const JOIN: [WeightArithmetic; 2] = [WeightArithmetic::Stored, WeightArithmetic::Rounded];

thread_local! {
    /// The weights each join encoded on this thread was given.
    static JOINED: RefCell<Vec<RecordArithmetic>> = const { RefCell::new(Vec::new()) };
}

/// Qwen4's join, recording the weights it is given in [`JOINED`].
struct Seen;

impl DraftJoin<Backend, Dense> for Seen {
    type Shortcut<Trunk: ResidualKind> = Trunk;
    const FED: Fed = Fed::Streams;
    type Params = StreamJoinParams;
    type Weights = <StreamJoin as DraftJoin<Backend, Dense>>::Weights;
    type Terms<R: Send + Sync> = <StreamJoin as DraftJoin<Backend, Dense>>::Terms<R>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        <StreamJoin as DraftJoin<Backend, Dense>>::borrow(terms)
    }

    fn check_terms<T: Term<Backend>>(
        backend: &Backend,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        <StreamJoin as DraftJoin<Backend, Dense>>::check_terms::<T>(backend, params, weights, terms)
    }

    fn check(
        backend: &Backend,
        params: &Self::Params,
        weights: &Self::Weights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()> {
        <StreamJoin as DraftJoin<Backend, Dense>>::check(backend, params, weights, trunk, own)
    }

    fn copy_rows(
        backend: &Backend,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Backend>],
        out: &mut Buffer,
    ) -> Result<()> {
        <StreamJoin as DraftJoin<Backend, Dense>>::copy_rows(backend, batch, width, from, out)
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        params: &Self::Params,
        join: (&Self::Weights, &Self::Terms<&T::Record>),
        arithmetic: &RecordArithmetic,
        rows: &Buffer,
        embedded: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        JOINED.with_borrow_mut(|joined| joined.push(arithmetic.clone()));
        <StreamJoin as DraftJoin<Backend, Dense>>::encode::<T>(
            backend, batch, params, join, arithmetic, rows, embedded, out,
        )
    }
}

impl JoinSlots<Backend, Dense> for Seen {
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        <StreamJoin as JoinSlots<Backend, Dense>>::slots(weights, terms, visit)
    }
}

type Toy = Decoder<Carried, Backend>;
type Seq = Sequence<States<Backend, KeptOf<Carried, Backend>>, Backend>;

/// DeepSeek-V4.1's arithmetic if it reads `BOTH` mixes; with the mean merge if `ENTRIES`; else each choice's default.
fn hyper(reads: u8) -> HyperParams {
    let deepseek = HyperArithmetic {
        pre: PreFrom::Previous,
        mixes: MixesFrom::Raw,
        norm: NormRounding::Once,
        write_back: WriteBack::Once,
        merge: Merge::ByPre,
    };
    let arithmetic = match reads {
        BOTH => deepseek,
        ENTRIES => HyperArithmetic {
            merge: Merge::Mean,
            ..deepseek
        },
        _ => HyperArithmetic::DEFAULT,
    };
    HyperParams {
        dtype: T,
        hidden: HIDDEN,
        streams: STREAMS,
        norm_eps: 1e-6,
        mix_eps: 1e-6,
        rounds: 4,
        arithmetic,
    }
}

/// Made-up weights of one sublayer, `seed` its own.
fn joins(seed: usize) -> HyperWeights<Backend> {
    let p = hyper(BOTH);
    let small = |n, seed| -> Vec<f32> { values(n, seed).iter().map(|v| v / 4.0).collect() };
    HyperWeights {
        norm: Buffer::from_f32s(
            &values(HIDDEN, seed)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
        ),
        mix: Buffer::from_f32s(&small(p.mixes() * STREAMS * HIDDEN, seed + 1)),
        base: Buffer::from_f32s(&values(p.mixes(), seed + 2)),
        scale: Buffer::from_f32s(&[0.5, 0.75, 0.25]),
    }
}

fn loaded(config: Config) -> Loaded<Carried, Backend> {
    Loaded {
        draft: guessing(config),
        ..trunk(config)
    }
}

/// Carried's trunk, of a model of its choices, without a layer that guesses.
fn trunk<M>(config: Config) -> Loaded<M, Backend>
where
    M: Model<
            Config = Config,
            Quant = Dense,
            Mixer = Either<GatedDelta, Probe>,
            Feed = Echo,
            Tokens = NGrams<HostRows>,
            Shortcut = HyperConnections,
            Ends = Table<Copied>,
        >,
    M::Join: DraftJoin<Backend, Dense>,
{
    let layout = M::layout(&config).unwrap();
    let p = ngrams(STREAMS, HIDDEN, END);
    let parts = layout.iter().enumerate().map(|(at, work)| {
        let shortcut = Some(joins(10 * at));
        match work {
            Work::Mixer(uses) => Part {
                work: Work::Mixer((uses.clone(), Or::Second(0), Or::Second(()))),
                shortcut,
            },
            Work::Tokens(used) => {
                let width = p.widths().unwrap().0;
                let weights = NGramsWeights {
                    tables: Tables::InMemory(matrix(48, p.width, 30)),
                    key: product(STREAMS * HIDDEN, width, 31),
                    value: product(HIDDEN, width, 32),
                    key_norm: Buffer::from_f32s(&values(STREAMS * HIDDEN, 33)),
                    stream_norm: Buffer::from_f32s(&values(STREAMS * HIDDEN, 34)),
                    conv_norm: Buffer::from_f32s(&values(STREAMS * HIDDEN, 35)),
                    conv: Buffer::from_f32s(&values(STREAMS * HIDDEN * p.taps, 36)),
                };
                Part {
                    work: Work::Tokens((*used, p.clone(), weights)),
                    shortcut: None,
                }
            }
            _ => Part {
                work: Work::Feed(((), ())),
                shortcut,
            },
        }
    });
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    Loaded {
        states: vec![rows(), rows(), Or::First(p.state().unwrap())],
        parts: parts.collect(),
        shortcut: hyper(config[1]),
        last: Buffer::from_f32s(
            &values(HIDDEN, 70)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>(),
        ),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: None,
    }
}

/// A probe's state: rows as wide as the streams' each.
fn rows() -> Or<RecurrentParams, RowsParams> {
    Or::Second(RowsParams {
        tensors: vec![RowTensor {
            dtype: T,
            width: HIDDEN,
        }],
        window: None,
    })
}

/// The layer that guesses of `config`, if it has one: a probe over pairs.
fn guessing(config: Config) -> Option<LoadedDraft<Carried, Backend>> {
    let Work::Mixer(uses) = Carried::draft(&config).unwrap()?.parts.remove(0) else {
        unreachable!("a probe");
    };
    let norm = |seed| Buffer::from_f32s(&values(STREAMS * HIDDEN, seed));
    Some(LoadedDraft {
        states: vec![rows()],
        parts: vec![Part {
            work: Work::Mixer((uses, Or::Second(0), Or::Second(()))),
            shortcut: Some(joins(90)),
        }],
        shortcut: hyper(config[1]),
        join: (
            StreamJoinParams {
                dtype: T,
                hidden: HIDDEN,
                streams: STREAMS,
                eps: 1e-6,
            },
            StreamJoinWeights {
                embed_norm: Buffer::from_f32s(&values(HIDDEN, 80)),
                stream_norm: norm(81),
                embed: matrix(HIDDEN, HIDDEN, 82),
                stream: matrix(HIDDEN, HIDDEN, 83),
            },
        ),
        last: Buffer::from_f32s(&values(HIDDEN, 84)),
    })
}

fn made(config: Config) -> Result<Toy> {
    Decoder::new(Arc::new(Backend::new()), config, loaded(config))
}

fn toy() -> Toy {
    made([BOTH, BOTH, 0]).unwrap()
}

fn fresh(toy: &Toy) -> Seq {
    Sequence::new(toy.state().unwrap())
}

/// One step of `tokens`, its prompt's rows scored as `scored` says, every value it writes kept.
fn step(toy: &Toy, sequence: &mut Seq, tokens: &[u32], scored: Scored) -> Ran {
    let shape = shape(1, tokens.len(), false);
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    let plan = Toy::plan(toy.config(), shape, &mut cx).unwrap();
    let pinned = How {
        pinned: true,
        ..How::default()
    };
    run(toy, &Arch(toy), plan, (&mut [sequence], tokens), &pinned)
}

/// The rows the head reads, chained by hand through the residual's own operations from what the step made of the embeddings and of
/// the n-grams: each part gives its input. Part 3 enters with part `entry`'s mix, and the merge reads part `merge`'s.
fn by_hand(toy: &Toy, ran: &Ran, (entry, merge): (usize, usize)) -> Vec<u32> {
    let b = Backend::new();
    let p = &toy.loaded().shortcut;
    let rows = PROMPT.len();
    let joins = |part: usize| toy.loaded().parts[part].shortcut.as_ref().unwrap();
    let n_grams = ran.stage(|block| matches!(block, Block::TokenStreams { .. }));
    let (before_n_grams, after) = (n_grams.inputs[0], n_grams.outputs[0]);
    let after = ran.values.buffer(after).unwrap();
    let embedded = ran.stage(|block| *block == Block::Embed).outputs[0];
    let embedded = ran.values.buffer(embedded).unwrap();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut mixes: Vec<Mix<Backend>> = Vec::new();
    let alloc = |desc| b.alloc(&desc).unwrap();
    // Parts 0 and 1, then out of the streams before the n-grams.
    let mut x0 = alloc(p.rows(rows));
    mixes.push(
        Residual::<HyperConnections>::enter(&b, &mut batch, p, joins(0), embedded, None, &mut x0)
            .unwrap(),
    );
    let (mut s1, mut x1) = (alloc(p.streams(rows)), alloc(p.rows(rows)));
    let mix = Residual::<HyperConnections>::step(
        &b,
        &mut batch,
        p,
        joins(1),
        embedded,
        &x0,
        &mixes[0],
        &mut s1,
        &mut x1,
    );
    mixes.push(mix.unwrap());
    let mut before = alloc(p.streams(rows));
    Residual::<HyperConnections>::exit(&b, &mut batch, p, &s1, &x1, &mixes[1], &mut before)
        .unwrap();
    // Parts 3 and 4 after them.
    let mut x3 = alloc(p.rows(rows));
    let mix = Residual::<HyperConnections>::enter(
        &b,
        &mut batch,
        p,
        joins(3),
        after,
        Some(&mixes[entry]),
        &mut x3,
    );
    mixes.extend([Mix::Unit, mix.unwrap()]);
    let (mut s4, mut x4) = (alloc(p.streams(rows)), alloc(p.rows(rows)));
    let mix = Residual::<HyperConnections>::step(
        &b,
        &mut batch,
        p,
        joins(4),
        after,
        &x3,
        &mixes[3],
        &mut s4,
        &mut x4,
    );
    mixes.push(mix.unwrap());
    let mut last = alloc(p.streams(rows));
    Residual::<HyperConnections>::exit(&b, &mut batch, p, &s4, &x4, &mixes[4], &mut last).unwrap();
    let mut row = alloc(p.rows(rows));
    let weights = &toy.loaded().last;
    Residual::<HyperConnections>::merge(
        &b,
        &mut batch,
        p,
        weights,
        &last,
        Some(&mixes[merge]),
        &mut row,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    // The streams before the n-grams are the step's.
    let bits = |buffer: &Buffer| {
        buffer
            .to_f32s()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&before), ran.bits(before_n_grams));
    bits(&row)
}

fn merged(ran: &Ran) -> Vec<u32> {
    ran.bits(
        ran.stage(|block| matches!(block, Block::ResidualMerge { .. }))
            .outputs[0],
    )
}

#[test]
fn past_n_grams_a_part_enters_by_the_mix_of_the_part_before_and_the_head_reads_by_the_last() {
    let toy = toy();
    let ran = step(&toy, &mut fresh(&toy), &PROMPT, Scored::Every);
    let entry = ran.stage(|block| {
        *block
            == Block::ResidualEnter {
                sublayer: 3,
                previous: true,
            }
    });
    assert_eq!(entry.inputs.len(), 2);
    assert_eq!(merged(&ran), by_hand(&toy, &ran, (1, 4)));
    // The mix of another part, at either, gives other rows.
    assert_ne!(merged(&ran), by_hand(&toy, &ran, (0, 4)));
    assert_ne!(merged(&ran), by_hand(&toy, &ran, (1, 3)));
}

#[test]
fn the_last_rows_alone_are_merged_by_their_rows_of_the_last_mix() {
    let toy = toy();
    let every = step(&toy, &mut fresh(&toy), &PROMPT, Scored::Every);
    let last = step(&toy, &mut fresh(&toy), &PROMPT, Scored::Last);
    let picked = last.stage(|block| matches!(block, Block::LastRows { .. }));
    assert_eq!(picked.block, Block::LastRows { mix: true });
    let row = (PROMPT.len() - 1) * HIDDEN;
    assert_eq!(merged(&last), merged(&every)[row..]);
    assert_eq!(last.scores(), every.scores()[(PROMPT.len() - 1) * VOCAB..]);
}

#[test]
fn a_prompt_in_pieces_is_the_whole() {
    let toy = toy();
    let next = |pieces: &[&[u32]]| {
        let mut sequence = fresh(&toy);
        for piece in pieces {
            step(&toy, &mut sequence, piece, Scored::Every);
        }
        step(&toy, &mut sequence, &[6], Scored::Every).scores()
    };
    assert_eq!(next(&[&PROMPT[..2], &PROMPT[2..]]), next(&[&PROMPT]));
}

#[test]
fn statistics_of_a_prompt_merge_the_rows_the_inference_does() {
    let toy = toy();
    let backend = Backend::new();
    let training = toy.statistics(PROMPT.len()).unwrap();
    let mut cx = PlanCtx::new(&backend).training(training);
    let plan = Toy::plan(toy.config(), shape(1, PROMPT.len(), false), &mut cx).unwrap();
    // Each part that enters after another leaves the streams reads that one's mix.
    let entries = (plan.stages().iter())
        .filter(|stage| matches!(stage.block, Block::ResidualEnter { previous: true, .. }));
    assert_eq!(entries.count(), 3);
    let lowerers = (Arch(&toy), ArchStats(&toy));
    let targets = [1, 4, 1, 5, 9, 2];
    let how = How {
        targets: Some(&targets),
        pinned: true,
        ..How::default()
    };
    let stats = run(
        &toy,
        &lowerers,
        plan,
        (&mut [&mut fresh(&toy)], &PROMPT),
        &how,
    );
    let inferred = step(&toy, &mut fresh(&toy), &PROMPT, Scored::Every);
    assert_eq!(merged(&stats), merged(&inferred));
}

#[test]
fn a_model_whose_settings_and_residual_read_mixes_otherwise_is_refused() {
    assert!(made([NONE, NONE, 0]).is_ok());
    for config in [[BOTH, NONE, 0], [NONE, BOTH, 0], [ENTRIES, BOTH, 0]] {
        assert_matches!(made(config).map(|_| ()), Err(Error::InvalidConfig(_)));
    }
}

#[test]
fn without_carried_mixes_no_entry_or_merge_reads_one() {
    let plan = plan_of([NONE, NONE, 0], Scored::Last, PROMPT.len());
    assert!(plan.stages().iter().all(|stage| !matches!(
        stage.block,
        Block::ResidualEnter { previous: true, .. }
            | Block::ResidualMerge { previous: true, .. }
            | Block::LastRows { mix: true }
    )));
}

/// The plan of a prompt chunk of `tokens` of a model of `config`, its rows scored as `scored` says.
fn plan_of(config: Config, scored: Scored, tokens: usize) -> StepPlan<Backend> {
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    Toy::plan(&config, shape(1, tokens, false), &mut cx).unwrap()
}

#[test]
fn a_plan_of_settings_that_read_mixes_otherwise_is_refused() {
    let [toy, unmixed] = [BOTH, NONE].map(|reads| made([reads, reads, 0]).unwrap());
    for scored in [Scored::Every, Scored::Last] {
        let (own, other) = (
            plan_of([BOTH, BOTH, 0], scored, PROMPT.len()),
            plan_of([NONE, NONE, 0], scored, PROMPT.len()),
        );
        assert!(toy.accepts(&own).is_ok());
        assert_matches!(toy.accepts(&other), Err(Error::InvalidConfig(_)));
        assert!(unmixed.accepts(&other).is_ok());
        assert_matches!(unmixed.accepts(&own), Err(Error::InvalidConfig(_)));
    }
}

#[test]
fn a_plan_that_reads_the_mix_of_another_part_is_refused() {
    let toy = toy();
    for scored in [Scored::Every, Scored::Last] {
        let own = plan_of([BOTH, BOTH, 0], scored, PROMPT.len());
        // The mix that part `part` enters with, or that the step into it makes.
        let mix_of = |part: u16| {
            let stage = own.stages().iter().find(|stage| match stage.block {
                Block::ResidualEnter { sublayer, .. } => sublayer == part,
                Block::ResidualStep { next } => next == part,
                _ => false,
            });
            *stage.unwrap().outputs.last().unwrap()
        };
        // Each reader of a mix, given another part's: part 3's entry, and the merge or the last rows before it.
        let readers = (own.stages().iter().enumerate()).filter(|(_, stage)| {
            matches!(
                stage.block,
                Block::ResidualEnter { previous: true, .. }
                    | Block::ResidualMerge { previous: true, .. }
                    | Block::LastRows { mix: true }
            )
        });
        let readers: Vec<usize> = readers.map(|(at, _)| at).collect();
        assert_eq!(readers.len(), if scored == Scored::Last { 3 } else { 2 });
        for at in readers {
            let mut other = plan_of([BOTH, BOTH, 0], scored, PROMPT.len());
            let wrong = if at == readers_first(&own) {
                mix_of(0)
            } else {
                mix_of(3)
            };
            other.stages_mut()[at].inputs[1] = wrong;
            assert!(toy.accepts(&own).is_ok());
            assert_matches!(toy.accepts(&other), Err(Error::InvalidConfig(_)), "{at}");
        }
        // The merge of the last rows' streams, given the last part's mix of every row.
        if scored == Scored::Last {
            let mut other = plan_of([BOTH, BOTH, 0], scored, PROMPT.len());
            let merge = (other.stages().iter())
                .position(|stage| matches!(stage.block, Block::ResidualMerge { .. }))
                .unwrap();
            other.stages_mut()[merge].inputs[1] = mix_of(4);
            assert_matches!(toy.accepts(&other), Err(Error::InvalidConfig(_)));
        }
    }
}

/// The place of the first stage of `plan` that reads a mix written back already.
fn readers_first(plan: &StepPlan<Backend>) -> usize {
    let entry = |stage: &rheon_core::ir::Stage| {
        matches!(stage.block, Block::ResidualEnter { previous: true, .. })
    };
    plan.stages().iter().position(entry).unwrap()
}

#[test]
fn a_layer_that_guesses_beside_carried_entries_guesses_alike_after_a_prompt_in_pieces() {
    assert_matches!(
        made([BOTH, BOTH, 1]).map(|_| ()),
        Err(Error::Unsupported(_))
    );
    let toy = made([ENTRIES, ENTRIES, 1]).unwrap();
    let backend = Backend::new();
    let plan_for = |shape| Toy::plan(toy.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    let guess = |pieces: &[&[u32]]| {
        let mut sequence = fresh(&toy);
        for piece in pieces {
            let plan = plan_for(shape(1, piece.len(), false));
            toy.accepts(&plan).unwrap();
            let after = toy.known_after(sequence.state(), piece).unwrap();
            let how = How {
                targets: Some(&after),
                ..How::default()
            };
            run(&toy, &Arch(&toy), plan, (&mut [&mut sequence], piece), &how);
        }
        let plan = plan_for(StepShape::Decode { sequences: 1 });
        let first = toy.loaded().parts.len();
        let entry = plan.stages().iter().find(|stage| {
            matches!(stage.block, Block::ResidualEnter { sublayer, .. } if usize::from(sublayer) == first)
        });
        assert_eq!(entry.unwrap().inputs.len(), 1);
        let after = toy.decided_after(sequence.state(), &[6], 1, 2).unwrap();
        let how = How {
            targets: Some(&after),
            ..How::default()
        };
        run(&toy, &Arch(&toy), plan, (&mut [&mut sequence], &[6]), &how).scores()
    };
    assert_eq!(guess(&[&PROMPT[..2], &PROMPT[2..]]), guess(&[&PROMPT]));
}

#[test]
fn the_join_is_given_the_weights_the_model_chooses_by_shape() {
    // A merge that reads no mix, as a layer that guesses needs.
    let toy = made([ENTRIES, ENTRIES, 1]).unwrap();

    // A prompt chunk, which the layer that guesses joins to the tokens after its rows.
    let joined = |tokens: &[u32]| {
        JOINED.take();
        let mut sequence = fresh(&toy);
        let plan = plan_of(*toy.config(), Scored::Every, tokens.len());
        let after = toy.known_after(sequence.state(), tokens).unwrap();
        let how = How {
            targets: Some(&after),
            ..How::default()
        };
        run(
            &toy,
            &Arch(&toy),
            plan,
            (&mut [&mut sequence], tokens),
            &how,
        );
        JOINED.take()
    };

    // A chunk past the limit gives each product its own; one of the limit, the stored ones.
    assert_eq!(joined(&PROMPT), vec![RecordArithmetic::from(JOIN)]);
    assert_eq!(joined(&PROMPT[..LONG]), vec![RecordArithmetic::default()]);
}

/// Carried's trunk and a layer that guesses of its own plain residual, fed each row of the trunk merged: a probe over pairs, then a
/// feed if its settings ask for two parts.
struct Merged;

impl Model for Merged {
    type Config = Config;
    type Quant = Dense;
    type Mixer = Either<GatedDelta, Probe>;
    type Feed = Echo;
    type Tokens = NGrams<HostRows>;
    type Shortcut = HyperConnections;
    type Ends = Table<Copied>;
    type Join = ConcatJoin;

    fn layout(config: &Config) -> Result<Layout> {
        Carried::layout(config)
    }

    fn mix_reads(config: &Config) -> MixReads {
        Carried::mix_reads(config)
    }

    /// Of as many parts as `parts` says, if any.
    fn draft(&[.., parts]: &Config) -> Result<Option<DraftLayout>> {
        let pairs = StateUse {
            state: PAIRS,
            effect: Effect::Writes,
        };
        let all = [Work::Mixer(pairs.into()), Work::Feed(())];
        Ok((parts > 0).then(|| DraftLayout {
            parts: all[..usize::from(parts)].to_vec(),
            waiting: PAIRS + 1,
        }))
    }
}

type Guessing = Decoder<Merged, Backend>;
type GuessingSeq = Sequence<States<Backend, KeptOf<Merged, Backend>>, Backend>;

/// The parts that the trunk of [`Merged`] has.
const TRUNK: u16 = 5;

/// Made-up weights of a norm, `seed` its own, near one.
fn norm(seed: usize) -> Buffer {
    let weights: Vec<_> = values(HIDDEN, seed).iter().map(|v| v + 1.0).collect();
    Buffer::from_f32s(&weights)
}

fn plain() -> PlainParams {
    PlainParams {
        dtype: T,
        hidden: HIDDEN,
        norm_eps: 1e-6,
        rounding: NormRounding::Twice,
    }
}

/// [`Merged`] of `config`, its trunk's residual and its own each with weights of their own.
fn merged_loaded(config: Config) -> Loaded<Merged, Backend> {
    let draft = Merged::draft(&config).unwrap().map(|layout| {
        let parts = (layout.parts.into_iter().enumerate()).map(|(at, work)| Part {
            work: match work {
                Work::Mixer(uses) => Work::Mixer((uses, Or::Second(0), Or::Second(()))),
                _ => Work::Feed(((), ())),
            },
            shortcut: Some(PlainWeights {
                norm: norm(91 + at),
            }),
        });
        LoadedDraft {
            states: vec![rows()],
            parts: parts.collect(),
            shortcut: plain(),
            join: (
                ConcatJoinParams {
                    dtype: T,
                    hidden: HIDDEN,
                    eps: 1e-6,
                },
                ConcatJoinWeights {
                    embed_norm: norm(85),
                    row_norm: norm(86),
                    join: matrix(HIDDEN, 2 * HIDDEN, 87),
                },
            ),
            last: norm(88),
        }
    });
    Loaded {
        draft,
        ..trunk(config)
    }
}

/// [`Merged`] whose trunk reads the mixes it enters by, with a layer that guesses of `parts` parts.
fn guessing_model(parts: u8) -> Guessing {
    let config = [ENTRIES, ENTRIES, parts];
    Decoder::new(Arc::new(Backend::new()), config, merged_loaded(config)).unwrap()
}

fn fresh_guessing(toy: &Guessing) -> GuessingSeq {
    Sequence::new(toy.state().unwrap())
}

/// A step of `shape` of `tokens`, accepted by the model and keeping each value it writes, its rows scored as `scored` says; the host
/// gives the tokens after its rows, of which it keeps `kept` and then reads `next`, or, without `next`, all.
fn guessed(
    toy: &Guessing,
    sequence: &mut GuessingSeq,
    (shape, scored): (StepShape, Scored),
    tokens: &[u32],
    (kept, next): (usize, Option<u32>),
) -> Ran {
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    let plan = Guessing::plan(toy.config(), shape, &mut cx).unwrap();
    toy.accepts(&plan).unwrap();
    let after = match next {
        Some(next) => toy.decided_after(sequence.state(), tokens, kept, next),
        None => toy.known_after(sequence.state(), tokens),
    };
    let how = How {
        checked: matches!(shape, StepShape::Verify { .. }),
        pinned: true,
        accepted: Some(kept),
        targets: Some(&after.unwrap()),
        ..How::default()
    };
    run(toy, &Arch(toy), plan, (&mut [sequence], tokens), &how)
}

/// A prompt chunk of `tokens`, its rows scored as `scored` says.
fn prompted(toy: &Guessing, sequence: &mut GuessingSeq, tokens: &[u32], scored: Scored) -> Ran {
    let step = (shape(1, tokens.len(), false), scored);
    guessed(toy, sequence, step, tokens, (tokens.len(), None))
}

/// A decode of `token`, after which the trunk reads `next`: the layer that guesses scores the token after that.
fn decoded(toy: &Guessing, sequence: &mut GuessingSeq, token: u32, next: u32) -> Ran {
    let step = (StepShape::Decode { sequences: 1 }, Scored::Every);
    guessed(toy, sequence, step, &[token], (1, Some(next)))
}

#[test]
fn a_plain_layer_that_guesses_is_fed_every_row_merged_whatever_the_head_scores() {
    let toy = guessing_model(2);
    let every = prompted(&toy, &mut fresh_guessing(&toy), &PROMPT, Scored::Every);
    let mut guesses = Vec::new();
    for (scored, rows) in [
        (Scored::Nothing, 0),
        (Scored::Last, 1),
        (Scored::Every, PROMPT.len()),
    ] {
        let mut sequence = fresh_guessing(&toy);
        let ran = prompted(&toy, &mut sequence, &PROMPT, scored);

        // One merge of every row, which the layer that guesses is fed.
        let stages = ran.plan.stages();
        let merges: Vec<_> = (stages.iter())
            .filter(|stage| matches!(stage.block, Block::ResidualMerge { .. }))
            .collect();
        assert_eq!(merges.len(), 1, "{scored:?}");
        let fed = ran.stage(|block| *block == Block::DraftInput).inputs[0];
        assert_eq!(fed, merges[0].outputs[0]);
        assert_eq!(ran.bits(fed), merged(&every));

        // The head scores the rows that `scored` says, of those.
        let head = stages.iter().find(|stage| stage.block == Block::Head);
        let scores = head.map_or(0, |head| ran.bits(head.outputs[0]).len());
        assert_eq!(scores, rows * VOCAB, "{scored:?}");

        guesses.push(decoded(&toy, &mut sequence, 6, 2).scores());
    }
    // The guesses after are alike.
    assert!(guesses.iter().all(|guess| *guess == guesses[0]));
}

#[test]
fn a_plain_layer_that_guesses_guesses_alike_after_a_prompt_in_pieces_and_a_check() {
    let toy = guessing_model(2);
    let guesses = |pieces: &[&[u32]]| {
        let mut sequence = fresh_guessing(&toy);
        for piece in pieces {
            prompted(&toy, &mut sequence, piece, Scored::Every);
        }
        let decode = decoded(&toy, &mut sequence, 6, 2).scores();

        // A check of the token read and two guessed, keeping one of them, after which the trunk reads 9.
        let step = (shape(1, 3, true), Scored::Every);
        let check = guessed(&toy, &mut sequence, step, &[2, 7, 8], (2, Some(9)));
        assert_eq!(check.commit, Commit::Truncated);

        let after = decoded(&toy, &mut sequence, 9, 1).scores();
        (decode, check.scores(), after)
    };
    let whole = guesses(&[&PROMPT]);
    // A first chunk of one token has no token after its rows.
    assert_eq!(guesses(&[&PROMPT[..1], &PROMPT[1..]]), whole);
    assert_eq!(guesses(&[&PROMPT[..2], &PROMPT[2..4], &PROMPT[4..]]), whole);
}

#[test]
fn a_decode_joins_the_row_that_waited_and_its_own_to_the_tokens_after_them() {
    let toy = guessing_model(2);
    let mut sequence = fresh_guessing(&toy);
    let prompt = prompted(&toy, &mut sequence, &PROMPT, Scored::Every);
    let ran = decoded(&toy, &mut sequence, 6, 2);

    // The prompt's last row merged, which waited for 6, and the decoded row merged, which the trunk followed by 2.
    let merge = |block: &Block| matches!(block, Block::ResidualMerge { norm: 0, .. });
    let waited = prompt.bits(made_by(&prompt.plan, merge))[(PROMPT.len() - 1) * HIDDEN..].to_vec();
    let rows: Vec<f32> = (waited
        .into_iter()
        .chain(ran.bits(made_by(&ran.plan, merge))))
    .map(f32::from_bits)
    .collect();

    let b = Backend::new();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let desc = TensorDesc::new(T, [2, HIDDEN]);
    let tokens = Buffer::from_bytes([6_u32, 2].iter().flat_map(|t| t.to_le_bytes()).collect());
    let (params, weights) = &toy.loaded().ends;
    let mut embedded = b.alloc(&desc).unwrap();
    <Table<Copied> as Ends<Backend, Dense>>::embed(
        &b,
        &mut batch,
        params,
        weights,
        &tokens,
        &mut embedded,
    )
    .unwrap();
    let ((params, weights), mut joined) = (
        &toy.loaded().draft.as_ref().unwrap().join,
        b.alloc(&desc).unwrap(),
    );
    <ConcatJoin as DraftJoin<Backend, Dense>>::encode::<NoTerm>(
        &b,
        &mut batch,
        params,
        (weights, &None),
        &RecordArithmetic::default(),
        &Buffer::from_f32s(&rows),
        &embedded,
        &mut joined,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();

    let joined: Vec<u32> = joined.to_f32s().iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        ran.bits(made_by(&ran.plan, |block| *block == Block::DraftInput)),
        joined
    );
}

#[test]
fn a_layer_that_guesses_joins_its_own_streams_as_its_own_kind_does() {
    let toy = guessing_model(2);
    let mut sequence = fresh_guessing(&toy);
    prompted(&toy, &mut sequence, &PROMPT, Scored::Every);
    let ran = decoded(&toy, &mut sequence, 6, 2);

    let draft = toy.loaded().draft.as_ref().unwrap();
    let p = &draft.shortcut;
    let joins = |part: usize| draft.parts[part].shortcut.as_ref().unwrap();
    let buffer = |value| ran.values.buffer(value).unwrap();
    let joined = buffer(ran.stage(|block| *block == Block::DraftInput).outputs[0]);
    let mixed = buffer(ran.mixer(TRUNK).outputs[0]);
    let rows = p.stream_rows(joined).unwrap();
    let bits =
        |buffer: &Buffer| -> Vec<u32> { buffer.to_f32s().iter().map(|v| v.to_bits()).collect() };

    // Its first part enters every pair; the last pair goes on, into its second part by `next`'s weights, then to the head.
    let by_hand = |next: usize| {
        let b = Backend::new();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let alloc = |desc| b.alloc(&desc).unwrap();
        let mut entered = alloc(p.rows(rows));
        let mix = Residual::<Plain>::enter(&b, &mut batch, p, joins(0), joined, None, &mut entered);
        assert_matches!(mix, Ok(Mix::Unit));
        let last = |buffer: &Buffer| Buffer::from_f32s(&buffer.to_f32s()[(rows - 1) * HIDDEN..]);
        let (streams, out) = (last(joined), last(mixed));
        let (mut s1, mut x1) = (alloc(p.streams(1)), alloc(p.rows(1)));
        Residual::<Plain>::step(
            &b,
            &mut batch,
            p,
            joins(next),
            &streams,
            &out,
            &Mix::Unit,
            &mut s1,
            &mut x1,
        )
        .unwrap();
        // The feed gives its input.
        let mut s2 = alloc(p.streams(1));
        Residual::<Plain>::exit(&b, &mut batch, p, &s1, &x1, &Mix::Unit, &mut s2).unwrap();
        let mut row = alloc(p.rows(1));
        Residual::<Plain>::merge(&b, &mut batch, p, &draft.last, &s2, None, &mut row).unwrap();
        queue.commit(batch).wait_host().unwrap();
        (bits(&entered), bits(&row))
    };

    let entry = ran.stage(
        |block| matches!(block, Block::ResidualEnter { sublayer, .. } if *sublayer == TRUNK),
    );
    assert_eq!(
        entry.block,
        Block::ResidualEnter {
            sublayer: TRUNK,
            previous: false
        }
    );
    let merge = ran.stage(|block| matches!(block, Block::ResidualMerge { norm: 1, .. }));
    let (entered, row) = by_hand(1);
    assert_eq!(ran.bits(entry.outputs[0]), entered);
    assert_eq!(ran.bits(merge.outputs[0]), row);
    // Its first part's weights in the second's place give another row.
    assert_ne!(ran.bits(merge.outputs[0]), by_hand(0).1);
}

#[test]
fn a_layer_that_guesses_of_one_part_guesses_from_it() {
    let toy = guessing_model(1);
    let mut sequence = fresh_guessing(&toy);
    prompted(&toy, &mut sequence, &PROMPT, Scored::Last);
    let ran = decoded(&toy, &mut sequence, 6, 2);
    let merge = ran.stage(|block| matches!(block, Block::ResidualMerge { norm: 1, .. }));
    assert_eq!(
        merge.inputs[0],
        ran.stage(|block| *block == Block::ResidualExit { sublayer: TRUNK })
            .outputs[0]
    );
    assert_eq!(ran.scores().len(), VOCAB);
}

/// `plan`, its layer that guesses fed the value that `fed` picks of it instead.
fn refed<B: rheon_core::Backend>(
    mut plan: StepPlan<B>,
    fed: impl Fn(&mut StepPlan<B>) -> ValueId,
) -> StepPlan<B> {
    let value = fed(&mut plan);
    let input = (plan.stages().iter()).position(|stage| stage.block == Block::DraftInput);
    plan.stages_mut()[input.unwrap()].inputs[0] = value;
    plan
}

/// The first output of `plan`'s first stage of `block`.
fn made_by<B: rheon_core::Backend>(plan: &StepPlan<B>, block: impl Fn(&Block) -> bool) -> ValueId {
    let stage = plan.stages().iter().find(|stage| block(&stage.block));
    stage.unwrap().outputs[0]
}

/// `block` on `inputs`, its outputs new, put into `plan` before its layer that guesses' input.
fn before_draft<B: rheon_core::Backend>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
) -> Vec<ValueId> {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    plan.push_stateful(block, Lane::Gpu, inputs, outputs.as_slice(), []);
    let stages = plan.stages_mut();
    let input = stages
        .iter()
        .position(|stage| stage.block == Block::DraftInput)
        .unwrap();
    stages[input..].rotate_right(1);
    outputs
}

/// Fails unless `plan` is a valid plan that `toy` refuses.
fn refused<B: rheon_core::Backend, A: rheon_core::Architecture<B>>(toy: &A, plan: &StepPlan<B>) {
    plan.validate().unwrap();
    assert_matches!(toy.accepts(plan), Err(Error::InvalidConfig(_)));
}

#[test]
fn a_layer_that_guesses_fed_other_than_every_row_as_its_join_says_is_refused() {
    let backend = Backend::new();
    let exit = |part| move |block: &Block| *block == Block::ResidualExit { sublayer: part };
    let merge = |block: &Block| matches!(block, Block::ResidualMerge { norm: 0, .. });

    // Where its join is fed the trunk's rows merged: fed their streams, or a merge of earlier streams, or of the last rows alone.
    let toy = guessing_model(2);
    let plan = || {
        let shape = shape(1, PROMPT.len(), false);
        let mut cx = PlanCtx::new(&backend).scoring(Scored::Every);
        Guessing::plan(toy.config(), shape, &mut cx).unwrap()
    };
    assert!(toy.accepts(&plan()).is_ok());
    refused(&toy, &refed(plan(), |plan| made_by(plan, exit(TRUNK - 1))));
    let mut earlier = plan();
    let rows = made_by(&earlier, exit(1));
    let at = (earlier.stages().iter()).position(|stage| merge(&stage.block));
    earlier.stages_mut()[at.unwrap()].inputs[0] = rows;
    refused(&toy, &earlier);
    let last = refed(plan(), |plan| {
        let streams = made_by(plan, exit(TRUNK - 1));
        let [rows] = before_draft(plan, Block::LastRows { mix: false }, &[streams])[..] else {
            unreachable!("one output");
        };
        let block = Block::ResidualMerge {
            norm: 0,
            previous: false,
        };
        before_draft(plan, block, &[rows])[0]
    });
    refused(&toy, &last);

    // Where its join is fed the trunk's streams: fed them merged, or streams an earlier part left, or the embedding.
    let toy = made([ENTRIES, ENTRIES, 1]).unwrap();
    let plan = || plan_of(*toy.config(), Scored::Every, PROMPT.len());
    assert!(toy.accepts(&plan()).is_ok());
    refused(&toy, &refed(plan(), |plan| made_by(plan, merge)));
    refused(&toy, &refed(plan(), |plan| made_by(plan, exit(1))));
    refused(
        &toy,
        &refed(plan(), |plan| made_by(plan, |block| *block == Block::Embed)),
    );

    // Moved before the trunk's last exit, and fed the streams before its last part.
    let mut skipped = plan();
    let stages = skipped.stages_mut();
    let at = |block: &dyn Fn(&Block) -> bool| {
        stages.iter().position(|stage| block(&stage.block)).unwrap()
    };
    let (last, input) = (
        at(&exit(TRUNK - 1)),
        at(&|block| *block == Block::DraftInput),
    );
    let before = at(&|block| *block == Block::ResidualStep { next: TRUNK - 1 });
    stages[input].inputs[0] = stages[before].outputs[0];
    stages[last..=input].rotate_right(1);
    refused(&toy, &skipped);
}

#[test]
fn a_layer_that_guesses_of_other_rows_or_another_join_is_refused() {
    let config = [ENTRIES, ENTRIES, 2];
    let refused = |change: fn(&mut LoadedDraft<Merged, Backend>)| {
        let mut loaded = merged_loaded(config);
        change(loaded.draft.as_mut().unwrap());
        Decoder::new(Arc::new(Backend::new()), config, loaded).map(|_| ())
    };
    assert!(refused(|_| {}).is_ok());

    // Its streams' rows, or its join's, of another width than the trunk's.
    assert_matches!(
        refused(|draft| draft.shortcut.hidden *= 2),
        Err(Error::InvalidConfig(_))
    );
    assert_matches!(
        refused(|draft| draft.join.0.hidden *= 2),
        Err(Error::InvalidConfig(_))
    );
    // Its join's matrix of as many values in another shape.
    assert_matches!(
        refused(|draft| draft.join.1.join = matrix(2 * HIDDEN, HIDDEN, 87)),
        Err(Error::Shape(_))
    );

    // Its own merge reading its last mix.
    let config = [ENTRIES, ENTRIES, 1];
    let mut loaded = loaded(config);
    loaded.draft.as_mut().unwrap().shortcut = hyper(BOTH);
    let refused = Decoder::new(Arc::new(Backend::new()), config, loaded).map(|_| ());
    assert_matches!(refused, Err(Error::Unsupported(_)));
}

/// Feeds alone, as many as its settings say, and a probe over pairs after them that guesses if they ask for it.
struct Long;

impl Model for Long {
    type Config = (usize, bool);
    type Quant = Dense;
    type Mixer = Probe;
    type Feed = Echo;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = ConcatJoin;

    fn layout(&(parts, _): &(usize, bool)) -> Result<Layout> {
        Ok(vec![Work::Feed(()); parts])
    }

    fn draft(&(_, guesses): &(usize, bool)) -> Result<Option<DraftLayout>> {
        let pairs = StateUse {
            state: 0,
            effect: Effect::Writes,
        };
        Ok(guesses.then(|| DraftLayout {
            parts: vec![Work::Mixer(pairs.into())],
            waiting: 1,
        }))
    }
}

#[test]
fn a_trunk_of_more_parts_than_a_layer_that_guesses_can_follow_plans_without_one() {
    let backend = Backend::new();
    let plan = |config| {
        let shape = StepShape::Decode { sequences: 1 };
        Decoder::<Long, Backend>::plan(&config, shape, &mut PlanCtx::new(&backend)).map(|_| ())
    };
    let most = usize::from(u16::MAX) + 1;
    assert!(plan((most, false)).is_ok());
    assert_matches!(plan((most, true)), Err(Error::InvalidConfig(_)));
    assert!(plan((most - 1, true)).is_ok());
}
