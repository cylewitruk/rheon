//! A made-up model of attention that reads the rows an index picks: prompts in pieces, decoding, checks kept in part around a block's
//! end, branches, and sequences of other places in one step.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as _, Commit, Completion as _, DType, Dense, DenseMatrix, Result,
    Sequence, Step, TensorDesc, TensorView,
    ir::{Bindings, Bound, Effect, PlanCtx, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, Gated, KeptOf, Layout, Loaded, Model, NoTokens, Part, Table, TableParams,
    TableWeights, Work,
};
use rheon_layers::{
    attn::{AttendParams, PooledIndex, Softmax},
    base::{Linear, Product},
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, Indexed, IndexedParams,
    IndexedWeights, NoNorms, NoRotation,
};
use rheon_states::{PooledParams, States};

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 12;

/// Layers of attention that reads what an index picks.
struct Picked;

type Layer = Attention<Grouped, Indexed, Softmax, NoNorms, NoRotation>;

impl Model for Picked {
    type Config = u16;
    type Quant = Dense;
    type TokenMixer = Layer;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout(layers: &u16) -> Result<Layout> {
        let used = |state| StateUse {
            state,
            effect: Effect::Writes,
        };
        Ok((0..*layers)
            .map(|l| Work::TokenMixer(used(l).into()))
            .collect())
    }
}

type Toy = Decoder<Picked, Backend>;
type Seq = Sequence<States<Backend, KeptOf<Picked, Backend>>, Backend>;

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 1,
    key: 4,
    value: 4,
    scale: 0.5,
};

/// Two blocks of two rows a row, besides its unfinished block's.
const INDEX: IndexedParams = IndexedParams {
    index: PooledIndex {
        heads: 2,
        dim: 4,
        topk: 4,
        block: 2,
        tail: true,
    },
    rotated: 2,
    eps: 1e-6,
};

/// Made-up values. A matrix called `seed` is always the same.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + seed * 101 + i * i * 7) % 97;
            f32::from(u16::try_from(v).unwrap()) / 97.0 - 0.45
        })
        .collect()
}

fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    let bytes: Vec<u8> = values(rows * cols, seed)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

fn product(rows: usize, seed: usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(rows, HIDDEN, seed),
        bias: None,
    }
}

fn toy(layers: u16) -> Toy {
    toy_reading(layers, INDEX.index.topk)
}

/// The same, each row reading `topk` rows of blocks at most.
fn toy_reading(layers: u16, topk: usize) -> Toy {
    let index = PooledIndex {
        topk,
        ..INDEX.index
    };
    let state = Indexed::state(T, &INDEX).unwrap();
    toy_with(layers, index, &state).unwrap()
}

/// The same, with index `index` and a state of `state` beside the keys'.
fn toy_with(layers: u16, index: PooledIndex, state: &PooledParams) -> Result<Toy> {
    let ones = || Buffer::from_f32s(&[1.0; HIDDEN]);
    let i = &INDEX.index;
    let work = |l: u16| {
        let used = StateUse {
            state: l,
            effect: Effect::Writes,
        };
        let seed = 10 * usize::from(l);
        let params = AttentionParams {
            hidden: HIDDEN,
            attend: ATTEND,
            reading: IndexedParams { index, ..INDEX },
            combine: (),
            norms: (),
            rotation: (),
            shift: 0,
        };
        let weights = AttentionWeights {
            keys: GroupedWeights {
                queries: product(8, seed),
                keyed: Some([product(4, seed + 1), product(4, seed + 2)]),
                output: Product {
                    matrix: matrix(HIDDEN, 8, seed + 3),
                    bias: None,
                },
            },
            reading: IndexedWeights {
                queries: product(i.heads * i.dim, seed + 4),
                key: product(i.dim, seed + 5),
                q_norm: Buffer::from_f32s(&values(i.dim, seed + 6)),
                k_norm: Buffer::from_f32s(&values(i.dim, seed + 7)),
                frequencies: Arc::new(Buffer::from_f32s(&[0.7])),
            },
            combine: (),
            norms: (),
            rotation: (),
        };
        (used.into(), params, weights)
    };
    let parts = (0..layers).map(|l| {
        let (uses, params, weights) = work(l);
        Part::token_mixer(uses, params, weights, PlainWeights { norm: ones() })
    });
    let state = |_| (Grouped::state(&ATTEND, None).unwrap(), state.clone());
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    let model = Loaded {
        states: (0..layers).map(state).collect(),
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: ones(),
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
    };
    Decoder::new(Arc::new(Backend::new()), layers, model)
}

/// Runs `tokens` of `sequences` as one step: a token each if there are several, else checked or not; keeps `accepted` of each, and
/// returns their scores' bits and how the first was kept.
fn step(
    toy: &Toy,
    sequences: &mut [&mut Seq],
    tokens: &[u32],
    checked: bool,
    accepted: usize,
) -> (Vec<u32>, Commit) {
    let shape = match (sequences.len(), checked) {
        (1, true) => StepShape::Verify {
            draft: tokens.len() - 1,
        },
        (1, false) => StepShape::Prefill {
            tokens: tokens.len(),
        },
        (n, _) => StepShape::Decode { sequences: n },
    };
    let plan = Toy::plan(toy.config(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    let each = tokens.len() / sequences.len();
    for sequence in sequences.iter_mut() {
        if checked {
            step.stage_checked(sequence, each).unwrap();
        } else {
            step.stage(sequence, each).unwrap();
        }
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let held: Vec<_> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, &Arch(toy), &mut values, &held).unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let kept = vec![accepted; sequences.len()];
    let commit = done.finish(sequences, &kept).unwrap()[0];
    let last = plan.stages().last().unwrap().outputs[0];
    let scores = values.buffer(last).unwrap().to_f32s();
    (scores.iter().map(|v| v.to_bits()).collect(), commit)
}

fn fresh(toy: &Toy) -> Seq {
    Sequence::new(toy.state().unwrap())
}

/// Long enough that rows see more blocks than they read.
const PROMPT: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const GUESSES: [u32; 4] = [8, 9, 7, 9];
const NEXT: u32 = 10;

/// The scores of every row of `tokens`, read as one step.
fn whole(toy: &Toy, tokens: &[u32]) -> Vec<u32> {
    let mut sequence = fresh(toy);
    step(toy, &mut [&mut sequence], tokens, false, tokens.len()).0
}

/// The scores of `NEXT` after `tokens`, read as one step.
fn after(toy: &Toy, tokens: &[u32]) -> Vec<u32> {
    let mut sequence = fresh(toy);
    step(toy, &mut [&mut sequence], tokens, false, tokens.len());
    step(toy, &mut [&mut sequence], &[NEXT], false, 1).0
}

#[test]
fn a_prompt_in_pieces_or_a_row_at_a_time_is_the_whole() {
    let toy = toy(2);
    let all = whole(&toy, &PROMPT);
    // Cuts inside blocks and at their ends.
    let each: Vec<usize> = (1..PROMPT.len()).collect();
    for cuts in [&[3, 8][..], &[1, 2, 7], &[4, 5, 6, 9, 10], &each] {
        let mut sequence = fresh(&toy);
        let ends = cuts.iter().copied().chain([PROMPT.len()]);
        let starts = [0].into_iter().chain(cuts.iter().copied());
        let pieces: Vec<u32> = (starts.zip(ends))
            .flat_map(|(from, to)| {
                let tokens = &PROMPT[from..to];
                step(&toy, &mut [&mut sequence], tokens, false, tokens.len()).0
            })
            .collect();
        assert_eq!(pieces, all, "{cuts:?}");
    }
}

#[test]
fn a_check_keeps_any_first_part_of_its_rows_around_a_blocks_end() {
    let toy = toy(2);
    // The check begins in a block, and at one.
    for prompt in [&PROMPT[..], &PROMPT[..10]] {
        for kept in 1..=GUESSES.len() {
            let mut sequence = fresh(&toy);
            step(&toy, &mut [&mut sequence], prompt, false, prompt.len());
            let commit = step(&toy, &mut [&mut sequence], &GUESSES, true, kept).1;
            assert_eq!(commit, Commit::Truncated);
            assert_eq!(sequence.position(), prompt.len() + kept);
            let next = step(&toy, &mut [&mut sequence], &[NEXT], false, 1).0;
            let want = after(&toy, &[prompt, &GUESSES[..kept]].concat());
            assert_eq!(next, want, "{} {kept}", prompt.len());
        }
    }
}

#[test]
fn a_branch_from_a_check_kept_in_part_stays_after_a_check_of_nothing() {
    let toy = toy(2);
    let mut sequence = fresh(&toy);
    step(&toy, &mut [&mut sequence], &PROMPT, false, PROMPT.len());
    // The check completes a block that its first row's does not.
    step(&toy, &mut [&mut sequence], &GUESSES, true, 1);
    let mut branch = fresh(&toy);
    branch.restore(sequence.checkpoint()).ok().unwrap();
    step(&toy, &mut [&mut branch], &GUESSES[1..], true, 0);
    assert_eq!(branch.position(), PROMPT.len() + 1);
    let want = after(&toy, &[&PROMPT[..], &GUESSES[..1]].concat());
    assert_eq!(step(&toy, &mut [&mut branch], &[NEXT], false, 1).0, want);
    assert_eq!(step(&toy, &mut [&mut sequence], &[NEXT], false, 1).0, want);
}

#[test]
fn sequences_at_other_places_in_a_block_read_as_alone() {
    let toy = toy(2);
    // Both complete a block in the first step; or only the first does, and the second, which doesn't, is passed over.
    for second in [9, 8] {
        let (mut a, mut b) = (fresh(&toy), fresh(&toy));
        step(&toy, &mut [&mut a], &PROMPT, false, PROMPT.len());
        step(&toy, &mut [&mut b], &PROMPT[..second], false, second);
        let mut together = Vec::new();
        for (x, y) in GUESSES.iter().zip(GUESSES.iter().rev()) {
            together.extend(step(&toy, &mut [&mut a, &mut b], &[*x, *y], false, 1).0);
        }
        let alone = |prompt: &[u32], tokens: &mut dyn Iterator<Item = u32>| {
            let mut sequence = fresh(&toy);
            step(&toy, &mut [&mut sequence], prompt, false, prompt.len());
            let rows: Vec<Vec<u32>> = tokens
                .map(|t| step(&toy, &mut [&mut sequence], &[t], false, 1).0)
                .collect();
            rows
        };
        let a = alone(&PROMPT, &mut GUESSES.iter().copied());
        let b = alone(&PROMPT[..second], &mut GUESSES.iter().rev().copied());
        let want: Vec<u32> = a
            .iter()
            .zip(&b)
            .flat_map(|(a, b)| [&a[..], b].concat())
            .collect();
        assert_eq!(together, want, "{second}");
    }
}

#[test]
fn rows_that_see_more_blocks_than_they_read_read_fewer() {
    let (picked, all) = (whole(&toy(2), &PROMPT), whole(&toy_reading(2, 16), &PROMPT));
    // Rows through place 4 see at most two complete blocks, which they read either way.
    let early = 5 * VOCAB;
    assert_eq!(picked[..early], all[..early]);
    assert_ne!(picked[early..], all[early..]);
}

#[test]
fn an_index_whose_sizes_or_state_dont_fit_is_refused() {
    let state = Indexed::state(T, &INDEX).unwrap();
    // A row of picks too long to count, beside a state of its blocks.
    let threes = PooledIndex {
        topk: 3,
        block: 3,
        ..INDEX.index
    };
    let of_threes = Indexed::state(
        T,
        &IndexedParams {
            index: threes,
            ..INDEX
        },
    )
    .unwrap();
    let long = PooledIndex {
        topk: usize::MAX,
        ..threes
    };
    assert!(toy_with(1, threes, &of_threes).is_ok());
    assert!(toy_with(1, long, &of_threes).is_err());
    // Rows that read nothing; without a budget, a row may still read its unfinished block.
    let none = PooledIndex {
        topk: 0,
        tail: false,
        ..INDEX.index
    };
    assert!(toy_with(1, none, &state).is_err());
    let tail = PooledIndex { tail: true, ..none };
    assert!(toy_with(1, tail, &state).is_ok());
    // A state of keys of another width.
    let other = IndexedParams {
        index: PooledIndex {
            dim: 2,
            ..INDEX.index
        },
        ..INDEX
    };
    let wide = Indexed::state(T, &other).unwrap();
    assert!(toy_with(1, INDEX.index, &wide).is_err());
    assert!(toy_with(1, INDEX.index, &state).is_ok());
}
