//! Experiment: a looped model, as Ouro's: one set of layer weights run in several passes, each pass with states of its own. Pass `p`'s
//! layer `l` writes state `p · layers + l`. Its parts' weights are shared through wrappers of the public traits ([`Shared`],
//! [`Looping`], [`Looped`]); a plain model whose later layers have copies of the earlier ones' weights is the reference.

use std::{assert_matches, marker::PhantomData, sync::Arc};

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, CacheRows, Completion as _, Dense, DenseMatrix, DeviceBuffer as _, Error,
    QuantFormat, Queue as _, Result, Sequence, TensorDesc, TensorView,
    ir::{Block, Effect, Mix, Passing, PlanCtx, Scored, StateUse, StepPlan},
};
use rheon_decoder::{
    Decoder, Feed, Gated, GatedWeights, KeptOf, Layout, Loaded, Model, NoTokens, Part, Table,
    TableParams, TableWeights, Work,
};
use rheon_layers::{
    attn::AttendParams,
    base::{CopyRows, Keep, Linear, Product, Term},
    ffn::{SwigluArithmetic, SwigluParams, SwigluWeights},
    residual::{
        NormRounding, Plain, PlainParams, PlainWeights, Residual, ResidualKind, Streams as _,
    },
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, Mixer, MixerLayer,
    Passed, UsedStates,
};
use rheon_states::{State, States};

use made::{How, Ran, T, run, shape, values};

mod made;

const HIDDEN: usize = 16;
const INNER: usize = 24;
const VOCAB: usize = 11;
const LAYERS: u16 = 2;

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 2,
    key: 8,
    value: 8,
    scale: 0.353_553_4,
};

// ---------------------------------------------------------------------------------------------------------------------------------
// Wrappers that share one set of weights between parts.

/// Mixer `X`, its weights behind an `Arc`, so that several parts hold one copy.
struct Shared<X>(PhantomData<fn() -> X>);

impl<B: rheon_core::Backend, Q: QuantFormat, X: Mixer<B, Q>> Mixer<B, Q> for Shared<X> {
    type Params = X::Params;
    type State = X::State;
    type Weights = Arc<X::Weights>;
    type Terms<R: Send + Sync> = X::Terms<R>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        X::borrow(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effects: &[Effect],
    ) -> Result<()> {
        X::check_terms::<T>(backend, (params, weights), terms, effects)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        states: &[(&<Self::State as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        X::check(params, weights, states, passing)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: rheon_core::ir::StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        passed: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let layer = (&**weights, terms, keep);
        X::encode::<T>(backend, batch, params, layer, shape, x, states, passed, out)
    }
}

/// A [`Gated`] feed whose weights are shared, or, without weights, one that gives its input: the part between passes.
struct Looping;

impl<B, Q> Feed<B, Q> for Looping
where
    B: rheon_core::Backend + CopyRows,
    Q: QuantFormat,
    Gated: Feed<B, Q>,
{
    type Params = Option<<Gated as Feed<B, Q>>::Params>;
    type Weights = Option<Arc<<Gated as Feed<B, Q>>::Weights>>;
    type Terms<R: Send + Sync> = <Gated as Feed<B, Q>>::Terms<R>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        Gated::borrow(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        match (params, weights) {
            (Some(params), Some(weights)) => {
                Gated::check_terms::<T>(backend, params, weights, terms)
            }
            _ => Ok(()),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &rheon_core::RecordArithmetic,
        x: &B::Buffer,
        out: (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        if let (Some(params), Some(weights)) = (params, weights) {
            return Gated::encode::<T>(backend, batch, params, weights, terms, arithmetic, x, out);
        }
        let all = CacheRows {
            buffer: x,
            start: 0,
            rows: x.byte_len() / 4,
        };
        backend.copy_rows(batch, 4, &[all], out.0)
    }
}

/// A plain residual whose norms are shared, and whose part between passes replaces the streams by its output instead of adding it.
struct Looped;

struct LoopedWeights<B: rheon_core::Backend> {
    norm: Arc<B::Buffer>,
    replaces: bool,
}

impl ResidualKind for Looped {
    type Params = PlainParams;
    type Weights<B: rheon_core::Backend> = LoopedWeights<B>;
    type Last<B: rheon_core::Backend> = Arc<B::Buffer>;
}

/// `exit` isn't given the part's weights: a part that replaces says so in its mix, as one of no buffers.
impl Residual<Looped> for Backend {
    fn start(&self, batch: &mut Batch, p: &PlainParams, x: &Buffer, s: &mut Buffer) -> Result<()> {
        Residual::<Plain>::start(self, batch, p, x, s)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        weights: &LoopedWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        Residual::<Plain>::merge(self, batch, params, &weights.norm, streams, None, input)?;
        Ok(if weights.replaces {
            Mix::Buffers(Vec::new())
        } else {
            Mix::Unit
        })
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        match mix {
            Mix::Unit => Residual::<Plain>::exit(self, batch, params, streams, output, mix, next),
            Mix::Buffers(_) => {
                let all = CacheRows {
                    buffer: output,
                    start: 0,
                    rows: output.byte_len() / 4,
                };
                self.copy_rows(batch, 4, &[all], next)
            }
        }
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        last: &Arc<Buffer>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        Residual::<Plain>::merge(self, batch, params, last, streams, None, out)
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The models.

/// A dense model of attention over all rows and a gated feed, plain residuals: `layers` layers, their own weights each.
struct Plain4;

impl Model for Plain4 {
    type Config = u16;
    type Quant = Dense;
    type Mixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout(&layers: &u16) -> Result<Layout> {
        Ok((0..layers)
            .flat_map(|state| [Work::Mixer(writes(state).into()), Work::Feed(())])
            .collect())
    }
}

/// How a looped model is laid out: how many passes; whether each pass but the last ends in a part that replaces the streams by their
/// norm, of the last norm's weights (Ouro's); and whether every pass writes the first pass's states, instead of its own.
type Loops = (u16, bool, bool);

/// The same layers, run [`Loops::passes`] times.
struct Loop;

impl Model for Loop {
    type Config = Loops;
    type Quant = Dense;
    type Mixer = Shared<Attention>;
    type Feed = Looping;
    type Tokens = NoTokens;
    type Shortcut = Looped;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout(&(passes, between, one_state): &Loops) -> Result<Layout> {
        let mut layout = Layout::new();
        for pass in 0..passes {
            for layer in 0..LAYERS {
                let state = if one_state {
                    layer
                } else {
                    pass * LAYERS + layer
                };
                layout.push(Work::Mixer(writes(state).into()));
                layout.push(Work::Feed(()));
            }
            if between && pass + 1 < passes {
                layout.push(Work::Feed(()));
            }
        }
        Ok(layout)
    }
}

const fn writes(state: u16) -> StateUse {
    StateUse {
        state,
        effect: Effect::Writes,
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Made-up weights. Layer `l`'s are always the same, whoever makes them; `made` counts the matrices made.

fn matrix(rows: usize, cols: usize, seed: usize, made: &mut usize) -> Matrix {
    *made += 1;
    let bytes: Vec<u8> = (values(rows * cols, seed).iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

fn product(rows: usize, cols: usize, seed: usize, made: &mut usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(rows, cols, seed, made),
        bias: None,
    }
}

fn table() -> Arc<Buffer> {
    let frequencies = rheon_layers::attn::Frequencies {
        dim: ATTEND.key,
        theta: 100.0,
        scaling: rheon_layers::attn::Scaling::None,
    };
    Arc::new(Buffer::from_f32s(&frequencies.table()))
}

type AttnWeights = <Attention as Mixer<Backend, Dense>>::Weights;

fn attention(layer: usize, table: &Arc<Buffer>, made: &mut usize) -> AttnWeights {
    let seed = 10 * layer;
    let width = ATTEND.heads * ATTEND.key;
    AttentionWeights {
        keys: GroupedWeights {
            queries: product(width, HIDDEN, seed + 1, made),
            keyed: Some([
                product(width, HIDDEN, seed + 2, made),
                product(width, HIDDEN, seed + 3, made),
            ]),
            output: product(HIDDEN, width, seed + 4, made),
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: Arc::clone(table),
    }
}

fn attention_params() -> AttentionParams<(), (), (), ()> {
    AttentionParams {
        hidden: HIDDEN,
        attend: ATTEND,
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
        shift: 0,
    }
}

const FEED: SwigluParams = SwigluParams {
    dtype: T,
    hidden: HIDDEN,
    intermediate: INNER,
    clamp: None,
    stacked: false,
    arithmetic: SwigluArithmetic::DEFAULT,
};

fn feed(layer: usize, made: &mut usize) -> GatedWeights<Matrix, Backend> {
    let seed = 10 * layer;
    GatedWeights::Plain(SwigluWeights {
        gate: matrix(INNER, HIDDEN, seed + 5, made),
        up: matrix(INNER, HIDDEN, seed + 6, made),
        down: matrix(HIDDEN, INNER, seed + 7, made),
    })
}

/// The norm before part `part` of a layer (0 its attention, 1 its feed), or the last (`layer` [`LAYERS`]).
fn norm(layer: usize, part: usize) -> Vec<f32> {
    values(HIDDEN, 200 + 2 * layer + part)
        .iter()
        .map(|v| v + 1.0)
        .collect()
}

const PARAMS: PlainParams = PlainParams {
    dtype: T,
    hidden: HIDDEN,
    norm_eps: 1e-6,
    rounding: NormRounding::Twice,
};

fn ends(made: &mut usize) -> (TableParams, TableWeights<Matrix>) {
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7, made));
    let params = TableParams {
        dtype: T,
        vocab: VOCAB,
        logits: None,
    };
    let weights = TableWeights {
        head: Arc::clone(&embedding),
        embedding,
    };
    (params, weights)
}

fn states(count: u16) -> Vec<rheon_states::RowsParams> {
    vec![Grouped::state(&ATTEND, None).unwrap(); usize::from(count)]
}

type PlainToy = Decoder<Plain4, Backend>;
type LoopToy = Decoder<Loop, Backend>;

/// A plain model of `layers` layers, layer `l` with layer `l % 2`'s weights, each made anew.
fn copies(layers: u16) -> (PlainToy, usize) {
    let (table, mut made) = (table(), 0);
    let mut parts = Vec::new();
    for layer in 0..usize::from(layers) {
        let own = layer % usize::from(LAYERS);
        let joins = |part| {
            Some(PlainWeights {
                norm: Buffer::from_f32s(&norm(own, part)),
            })
        };
        let attention = attention(own, &table, &mut made);
        let used = writes(u16::try_from(layer).unwrap()).into();
        parts.push(Part {
            work: Work::Mixer((used, attention_params(), attention)),
            shortcut: joins(0),
        });
        parts.push(Part {
            work: Work::Feed((FEED, feed(own, &mut made))),
            shortcut: joins(1),
        });
    }
    let loaded = Loaded {
        states: states(layers),
        parts,
        shortcut: PARAMS,
        last: Buffer::from_f32s(&norm(usize::from(LAYERS), 0)),
        ends: ends(&mut made),
        draft: None,
    };
    let toy = Decoder::new(Arc::new(Backend::new()), layers, loaded).unwrap();
    (toy, made)
}

/// A looped model of `loops`: each layer's weights made once, held by every pass.
fn looped(loops: Loops) -> Result<(LoopToy, usize)> {
    let (passes, between, one_state) = loops;
    let (table, mut made) = (table(), 0);
    let last = Arc::new(Buffer::from_f32s(&norm(usize::from(LAYERS), 0)));
    // One layer's weights: its attention, its feed and its two norms.
    let layers: Vec<_> = (0..usize::from(LAYERS))
        .map(|layer| {
            let attention = Arc::new(attention(layer, &table, &mut made));
            let feed = Arc::new(feed(layer, &mut made));
            let norms = [0, 1].map(|part| Arc::new(Buffer::from_f32s(&norm(layer, part))));
            (attention, feed, norms)
        })
        .collect();
    let joins = |norm: &Arc<Buffer>, replaces| {
        Some(LoopedWeights {
            norm: Arc::clone(norm),
            replaces,
        })
    };
    let mut parts = Vec::new();
    let layout = Loop::layout(&loops)?;
    let mut works = layout.iter();
    for pass in 0..passes {
        for (attention, feed, norms) in &layers {
            let Some(Work::Mixer(uses)) = works.next() else {
                unreachable!("a mixer");
            };
            parts.push(Part {
                work: Work::Mixer((uses.clone(), attention_params(), Arc::clone(attention))),
                shortcut: joins(&norms[0], false),
            });
            works.next();
            parts.push(Part {
                work: Work::Feed((Some(FEED), Some(Arc::clone(feed)))),
                shortcut: joins(&norms[1], false),
            });
        }
        if between && pass + 1 < passes {
            works.next();
            parts.push(Part {
                work: Work::Feed((None, None)),
                shortcut: joins(&last, true),
            });
        }
    }
    let count = if one_state { LAYERS } else { passes * LAYERS };
    let loaded = Loaded {
        states: states(count),
        parts,
        shortcut: PARAMS,
        last,
        ends: ends(&mut made),
        draft: None,
    };
    let toy = Decoder::new(Arc::new(Backend::new()), loops, loaded)?;
    Ok((toy, made))
}

const TWICE: Loops = (2, false, false);
const OURO: Loops = (2, true, false);

// ---------------------------------------------------------------------------------------------------------------------------------
// Running.

type Seq<M> = Sequence<States<Backend, KeptOf<M, Backend>>, Backend>;

fn plan_of<A: rheon_core::Architecture<Backend>>(
    config: &A::Config,
    sequences: usize,
    tokens: usize,
) -> StepPlan<Backend> {
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(Scored::Every);
    A::plan(config, shape(sequences, tokens, false), &mut cx).unwrap()
}

fn step_plain(toy: &PlainToy, sequence: &mut Seq<Plain4>, tokens: &[u32]) -> Ran {
    let plan = plan_of::<PlainToy>(toy.config(), 1, tokens.len());
    run(
        toy,
        &rheon_core::lower::Arch(toy),
        plan,
        (&mut [sequence], tokens),
        &How::default(),
    )
}

fn step_loop(toy: &LoopToy, sequence: &mut Seq<Loop>, tokens: &[u32], how: &How<'_>) -> Ran {
    let plan = plan_of::<LoopToy>(toy.config(), 1, tokens.len());
    run(
        toy,
        &rheon_core::lower::Arch(toy),
        plan,
        (&mut [sequence], tokens),
        how,
    )
}

const PROMPT: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];
const DECODED: [u32; 3] = [6, 5, 3];

/// The scores of [`PROMPT`] in two chunks, then of each of [`DECODED`] alone.
fn scores<S>(mut step: impl FnMut(&mut S, &[u32]) -> Ran, sequence: &mut S) -> Vec<Vec<u32>> {
    let (first, second) = PROMPT.split_at(4);
    let mut all = vec![
        step(sequence, first).scores(),
        step(sequence, second).scores(),
    ];
    for token in DECODED {
        all.push(step(sequence, &[token]).scores());
    }
    all
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The checks.

/// Check 1: one copy of each layer's weights, held by both passes.
#[test]
fn passes_hold_one_copy_of_their_layers_weights() {
    let (toy, made) = looped(TWICE).unwrap();
    let (_, copied) = copies(4);
    // Two layers of 4 + 3 matrices, and the embedding, made once; the copies make them twice.
    assert_eq!(made, 2 * 7 + 1);
    assert_eq!(copied, 4 * 7 + 1);
    let parts = &toy.loaded().parts;
    assert_eq!(parts.len(), 8);
    for at in 0..4 {
        let (first, second) = (&parts[at], &parts[at + 4]);
        match (&first.work, &second.work) {
            (Work::Mixer((_, _, a)), Work::Mixer((_, _, b))) => {
                assert!(Arc::ptr_eq(a, b), "{at}");
                assert_eq!(Arc::strong_count(a), 2);
            }
            (Work::Feed((_, Some(a))), Work::Feed((_, Some(b)))) => {
                assert!(Arc::ptr_eq(a, b), "{at}");
                assert_eq!(Arc::strong_count(a), 2);
            }
            _ => panic!("parts {at} and {} differ in kind", at + 4),
        }
        let norms = (
            first.shortcut.as_ref().unwrap(),
            second.shortcut.as_ref().unwrap(),
        );
        assert!(Arc::ptr_eq(&norms.0.norm, &norms.1.norm), "{at}");
    }
}

/// Check 2: each pass's layers write states of their own, four in all; a pass that writes the first pass's states is refused.
#[test]
fn each_pass_has_states_of_its_own() {
    let (toy, _) = looped(TWICE).unwrap();
    let plan = plan_of::<LoopToy>(toy.config(), 1, PROMPT.len());
    let used: Vec<_> = (plan.stages().iter())
        .filter(|stage| matches!(stage.block, Block::Attention { .. }))
        .map(|stage| stage.states.clone())
        .collect();
    let want: Vec<_> = (0..4).map(|state| vec![writes(state)]).collect();
    assert_eq!(used, want);
    let mut sequence = Sequence::new(toy.state().unwrap());
    step_loop(&toy, &mut sequence, &PROMPT, &How::default());
    assert_eq!(sequence.position(), PROMPT.len());

    let refused = looped((2, false, true)).map(|_| ());
    assert_matches!(refused, Err(Error::InvalidConfig(_)), "{refused:?}");
}

/// Check 4: the looped model's scores are those of a plain model of four layers whose last two have copies of the first two's weights,
/// for a prompt in two chunks and tokens decoded after it.
#[test]
fn a_looped_model_scores_as_one_of_copied_layers() {
    let (looped, _) = looped(TWICE).unwrap();
    let (plain, _) = copies(4);
    let mut a = Sequence::new(looped.state().unwrap());
    let mut b = Sequence::new(plain.state().unwrap());
    let ours = scores(|s, t| step_loop(&looped, s, t, &How::default()), &mut a);
    let theirs = scores(|s, t| step_plain(&plain, s, t), &mut b);
    assert_eq!(ours.len(), 5);
    assert_eq!(ours, theirs);
    // And not a model of two layers.
    let (two, _) = copies(2);
    let mut c = Sequence::new(two.state().unwrap());
    assert_ne!(ours, scores(|s, t| step_plain(&two, s, t), &mut c));
}

/// Check 3: a branch from a checkpoint after the prompt and the trunk each continue as replays of their own tokens, every pass's
/// states restored.
#[test]
fn branches_restore_every_pass() {
    for loops in [TWICE, OURO] {
        let (toy, _) = looped(loops).unwrap();
        let fresh = || Sequence::new(toy.state().unwrap());
        let step = |s: &mut Seq<Loop>, t: &[u32]| step_loop(&toy, s, t, &How::default());
        let mut trunk = fresh();
        step(&mut trunk, &PROMPT);
        let mut branch = fresh();
        branch.restore(trunk.checkpoint()).ok().unwrap();
        let continued = |s: &mut Seq<Loop>, tokens: &[u32]| {
            tokens
                .iter()
                .map(|&t| step(s, &[t]).scores())
                .collect::<Vec<_>>()
        };
        let replay = |tokens: &[u32]| {
            let mut sequence = fresh();
            step(&mut sequence, &PROMPT);
            continued(&mut sequence, tokens)
        };
        let (on_trunk, on_branch) = (
            continued(&mut trunk, &[6, 5]),
            continued(&mut branch, &[8, 0]),
        );
        assert_eq!(on_trunk, replay(&[6, 5]), "{loops:?}");
        assert_eq!(on_branch, replay(&[8, 0]), "{loops:?}");
        assert_ne!(on_trunk, on_branch);
    }
}

/// Check 5: Ouro's norm between passes. The part after the first pass gives the streams' norm, of the last norm's weights, and the
/// second pass reads it instead of the streams; the head reads the last pass's norm.
#[test]
fn the_norm_between_passes_replaces_the_streams() {
    let (toy, _) = looped(OURO).unwrap();
    assert_eq!(toy.loaded().parts.len(), 9);
    let replacing = &toy.loaded().parts[4];
    let shared = replacing.shortcut.as_ref().unwrap();
    assert!(shared.replaces && Arc::ptr_eq(&shared.norm, &toy.loaded().last));

    let mut sequence = Sequence::new(toy.state().unwrap());
    let how = How {
        pinned: true,
        ..How::default()
    };
    let ran = step_loop(&toy, &mut sequence, &PROMPT, &how);
    let step_into = |part: u16| ran.stage(|block| *block == Block::ResidualStep { next: part });
    // The streams after the first pass, and after the part between.
    let (before, after) = (step_into(4).outputs[0], step_into(5).outputs[0]);
    let before = ran.values.buffer(before).unwrap();
    let backend = Backend::new();
    let mut normed = backend.alloc(&PARAMS.rows(PROMPT.len())).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let last = Buffer::from_f32s(&norm(usize::from(LAYERS), 0));
    Residual::<Plain>::merge(
        &backend,
        &mut batch,
        &PARAMS,
        &last,
        before,
        None,
        &mut normed,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bits = |buffer: &Buffer| {
        buffer
            .to_f32s()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(ran.bits(after), bits(&normed));
    assert_ne!(bits(before), bits(&normed));

    // In pieces, as at once.
    let mut whole = Sequence::new(toy.state().unwrap());
    let mut pieces = Sequence::new(toy.state().unwrap());
    let at_once: Vec<_> = {
        let mut all = vec![step_loop(&toy, &mut whole, &PROMPT, &How::default()).scores()];
        for token in DECODED {
            all.push(step_loop(&toy, &mut whole, &[token], &How::default()).scores());
        }
        all
    };
    let chunked = scores(|s, t| step_loop(&toy, s, t, &How::default()), &mut pieces);
    let rows = |all: &[Vec<u32>]| all.concat();
    assert_eq!(rows(&at_once), rows(&chunked));
    // Not the model without the norm.
    let (twice, _) = looped(TWICE).unwrap();
    let mut other = Sequence::new(twice.state().unwrap());
    let without = scores(|s, t| step_loop(&twice, s, t, &How::default()), &mut other);
    assert_ne!(rows(&without), rows(&chunked));
}
