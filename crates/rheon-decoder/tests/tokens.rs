//! A made-up model with parts that add to the streams from tokens (n-gram embeddings) first, between parts, one after another and
//! last: prompts in pieces, checks kept in part across end tokens, branches, and sequences decoding together.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as _, Commit, Completion as _, DType, Dense, DenseMatrix, Result,
    Sequence, Step, TensorDesc, TensorView,
    ir::{Bindings, Bound, Effect, PlanCtx, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, Gated, KeptOf, Layout, Loaded, Model, NGrams, NGramsParams, NGramsWeights, Part,
    Table, TableParams, TableWeights, Tables, Work,
};
use rheon_layers_attn::{AttendParams, Softmax, sources::All};
use rheon_layers_base::{Linear, Product};
use rheon_layers_embed::NGramHash;
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, Grouped, GroupedWeights,
    NoNorms, NoRotation, Or,
};
use rheon_states::States;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 12;
const END: u32 = 5;

/// Attention, and n-grams, whose states are of the kinds of [`Either`].
struct Lexical;

type Full = Attention<Grouped, All, Softmax, NoNorms, NoRotation>;

/// Which parts are n-grams, each with a state of its own.
const KINDS: [bool; 6] = [true, false, true, true, false, true];

impl Model for Lexical {
    type Config = ();
    type Quant = Dense;
    type Mixer = Either<GatedDelta, Full>;
    type Feed = Gated;
    type Tokens = NGrams;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout((): &()) -> Result<Layout> {
        let used = |state| StateUse {
            state,
            effect: Effect::Writes,
        };
        let work = |(at, &tokens): (usize, &bool)| {
            let used = used(u16::try_from(at).unwrap());
            if tokens {
                Work::Tokens(used)
            } else {
                Work::Mixer(used)
            }
        };
        Ok(KINDS.iter().enumerate().map(work).collect())
    }
}

type Toy = Decoder<Lexical, Backend>;
type Seq = Sequence<States<Backend, KeptOf<Lexical, Backend>>, Backend>;

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 2,
    key: 4,
    value: 4,
    scale: 0.5,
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
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap()).unwrap()
}

fn product(rows: usize, cols: usize, seed: usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(rows, cols, seed),
        bias: None,
    }
}

/// Two tables of each n-gram length, of 7, 11, 13 and 17 rows.
fn ngrams() -> NGramsParams {
    NGramsParams {
        hash: NGramHash {
            n: 3,
            tables: 2,
            multipliers: vec![3, 1_000_003, 12_345_679],
            sizes: vec![7, 11, 13, 17],
            offsets: vec![0, 7, 18, 31],
            end: END,
        },
        dtype: T,
        streams: 1,
        hidden: HIDDEN,
        width: 2,
        taps: 4,
        dilation: 3,
        eps: 1e-6,
    }
}

fn toy() -> Toy {
    Decoder::new(Arc::new(Backend::new()), (), loaded()).unwrap()
}

/// The model's parts and ends.
fn loaded() -> Loaded<Lexical, Backend> {
    let p = ngrams();
    let work = |(at, &tokens): (usize, &bool)| {
        let used = StateUse {
            state: u16::try_from(at).unwrap(),
            effect: Effect::Writes,
        };
        let seed = 10 * at;
        if tokens {
            let weights = NGramsWeights {
                tables: Tables::InMemory(matrix(48, p.width, seed)),
                key: product(HIDDEN, p.widths().unwrap().0, seed + 1),
                value: product(HIDDEN, p.widths().unwrap().0, seed + 2),
                key_norm: Buffer::from_f32s(&values(HIDDEN, seed + 3)),
                stream_norm: Buffer::from_f32s(&values(HIDDEN, seed + 4)),
                conv_norm: Buffer::from_f32s(&values(HIDDEN, seed + 5)),
                conv: Buffer::from_f32s(&values(HIDDEN * p.taps, seed + 6)),
            };
            return Part {
                work: Work::Tokens((used, p.clone(), weights)),
                shortcut: None,
            };
        }
        let params = AttentionParams {
            hidden: HIDDEN,
            attend: ATTEND,
            reading: (),
            combine: (),
            norms: (),
            rotation: (),
            shift: 0,
        };
        let weights = AttentionWeights {
            keys: GroupedWeights {
                queries: product(HIDDEN, HIDDEN, seed),
                keyed: Some([
                    product(HIDDEN, HIDDEN, seed + 1),
                    product(HIDDEN, HIDDEN, seed + 2),
                ]),
                output: product(HIDDEN, HIDDEN, seed + 3),
            },
            reading: (),
            combine: (),
            norms: (),
            rotation: (),
        };
        Part {
            work: Work::Mixer((used, Or::Second(params), Or::Second(weights))),
            shortcut: Some(PlainWeights {
                norm: Buffer::from_f32s(&[1.0; HIDDEN]),
            }),
        }
    };
    let state = |&tokens: &bool| {
        if tokens {
            Or::First(p.state().unwrap())
        } else {
            Or::Second(Grouped::state(&ATTEND, None).unwrap())
        }
    };
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    Loaded {
        states: KINDS.iter().map(state).collect(),
        parts: KINDS.iter().enumerate().map(work).collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: Buffer::from_f32s(&[1.0; HIDDEN]),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: None,
    }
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

/// End tokens inside, two in a row once.
const PROMPT: [u32; 13] = [3, 1, 4, END, 1, 9, 2, END, END, 6, 3, 1, 8];
const GUESSES: [u32; 4] = [2, END, 7, 4];
const NEXT: u32 = 10;

fn after(toy: &Toy, tokens: &[u32]) -> Vec<u32> {
    let mut sequence = fresh(toy);
    step(toy, &mut [&mut sequence], tokens, false, tokens.len());
    step(toy, &mut [&mut sequence], &[NEXT], false, 1).0
}

#[test]
fn a_prompt_in_pieces_or_a_row_at_a_time_is_the_whole() {
    let toy = toy();
    let mut whole = fresh(&toy);
    let all = step(&toy, &mut [&mut whole], &PROMPT, false, PROMPT.len()).0;
    let each: Vec<usize> = (1..PROMPT.len()).collect();
    for cuts in [&[3, 4, 8][..], &[7, 9], &[2, 11], &each] {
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
fn a_check_keeps_any_first_part_of_its_rows_across_an_end_token() {
    let toy = toy();
    for kept in 1..=GUESSES.len() {
        let mut sequence = fresh(&toy);
        step(&toy, &mut [&mut sequence], &PROMPT, false, PROMPT.len());
        let commit = step(&toy, &mut [&mut sequence], &GUESSES, true, kept).1;
        assert_eq!(commit, Commit::Truncated);
        let next = step(&toy, &mut [&mut sequence], &[NEXT], false, 1).0;
        let want = after(&toy, &[&PROMPT[..], &GUESSES[..kept]].concat());
        assert_eq!(next, want, "{kept}");
    }
}

#[test]
fn a_branch_from_a_check_kept_in_part_stays_after_a_check_of_nothing() {
    let toy = toy();
    let mut sequence = fresh(&toy);
    step(&toy, &mut [&mut sequence], &PROMPT, false, PROMPT.len());
    step(&toy, &mut [&mut sequence], &GUESSES, true, 2);
    let mut branch = fresh(&toy);
    branch.restore(sequence.checkpoint()).ok().unwrap();
    step(&toy, &mut [&mut branch], &GUESSES[1..], true, 0);
    let want = after(&toy, &[&PROMPT[..], &GUESSES[..2]].concat());
    assert_eq!(step(&toy, &mut [&mut branch], &[NEXT], false, 1).0, want);
    assert_eq!(step(&toy, &mut [&mut sequence], &[NEXT], false, 1).0, want);
}

#[test]
fn sequences_of_other_histories_read_as_alone() {
    let toy = toy();
    let (mut a, mut b) = (fresh(&toy), fresh(&toy));
    step(&toy, &mut [&mut a], &PROMPT, false, PROMPT.len());
    step(&toy, &mut [&mut b], &PROMPT[..8], false, 8);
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
    let b = alone(&PROMPT[..8], &mut GUESSES.iter().rev().copied());
    let want: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(a, b)| [&a[..], b].concat())
        .collect();
    assert_eq!(together, want);
}

#[test]
fn parts_join_the_streams_with_weights_unless_they_are_of_tokens() {
    let ones = || PlainWeights {
        norm: Buffer::from_f32s(&[1.0; HIDDEN]),
    };
    let mut tokens = loaded();
    tokens.parts[0].shortcut = Some(ones());
    assert!(Decoder::new(Arc::new(Backend::new()), (), tokens).is_err());
    let mut mixer = loaded();
    mixer.parts[1].shortcut = None;
    assert!(Decoder::new(Arc::new(Backend::new()), (), mixer).is_err());
}
