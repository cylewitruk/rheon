//! A made-up model of gated delta attention, whose state is recurrent, and attention: prompts in pieces, checks kept in part, and
//! branches.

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
use rheon_layers_attn::{AttendParams, Softmax, sources::All};
use rheon_layers_base::{Linear, Product};
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_layers_ssm::{GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedDeltaLayer, Grouped,
    GroupedWeights, NoNorms, NoRotation, Or,
};
use rheon_states::States;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 12;

/// Layers of gated delta attention, and every second one of attention, each with its own state.
struct Deltas;

type Full = Attention<Grouped, All, Softmax, NoNorms, NoRotation>;

impl Model for Deltas {
    type Config = u16;
    type Quant = Dense;
    type Mixer = Either<GatedDelta, Full>;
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
        Ok((0..*layers).map(|l| Work::Mixer(used(l).into())).collect())
    }
}

type Toy = Decoder<Deltas, Backend>;
type Seq = Sequence<States<Backend, KeptOf<Deltas, Backend>>, Backend>;

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 2,
    key: 4,
    value: 4,
    scale: 0.5,
};

const LAYER: GatedDeltaLayer = GatedDeltaLayer {
    params: GatedDeltaParams {
        dtype: T,
        hidden: HIDDEN,
        key_heads: 1,
        value_heads: 2,
        key_dim: 4,
        value_dim: 4,
        taps: 3,
        norm_eps: 1e-6,
        gate: OutputGate::Silu,
    },
    arithmetic: GatedDeltaArithmetic {
        profile: rheon_core::Profile::Native,
        qkv: rheon_core::WeightArithmetic::Stored,
        z: rheon_core::WeightArithmetic::Stored,
        b: rheon_core::WeightArithmetic::Stored,
        a: rheon_core::WeightArithmetic::Stored,
        o: rheon_core::WeightArithmetic::Stored,
    },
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

fn delta(seed: usize) -> GatedDeltaWeights<Matrix, Backend> {
    let p = &LAYER.params;
    let floats = |n, seed| Buffer::from_f32s(&values(n, seed));
    GatedDeltaWeights {
        qkv: matrix(p.channels(), HIDDEN, seed),
        z: matrix(p.values(), HIDDEN, seed + 1),
        b: matrix(p.value_heads, HIDDEN, seed + 2),
        a: matrix(p.value_heads, HIDDEN, seed + 3),
        o: matrix(HIDDEN, p.values(), seed + 4),
        conv: floats(p.taps * p.channels(), seed + 5),
        decay: floats(p.value_heads, seed + 6),
        bias: floats(p.value_heads, seed + 7),
        norm: Buffer::from_f32s(&[1.0; 4]),
    }
}

fn product(seed: usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(HIDDEN, HIDDEN, seed),
        bias: None,
    }
}

fn toy(layers: u16) -> Toy {
    let ones = || Buffer::from_f32s(&[1.0; HIDDEN]);
    let work = |l: u16| {
        let (used, seed) = (
            StateUse {
                state: l,
                effect: Effect::Writes,
            },
            10 * usize::from(l),
        );
        if l.is_multiple_of(2) {
            return Work::Mixer((used.into(), Or::First(LAYER), Or::First(delta(seed))));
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
                queries: product(seed),
                keyed: Some([product(seed + 1), product(seed + 2)]),
                output: product(seed + 3),
            },
            reading: (),
            combine: (),
            norms: (),
            rotation: (),
        };
        Work::Mixer((used.into(), Or::Second(params), Or::Second(weights)))
    };
    let parts = (0..layers).map(|l| Part {
        work: work(l),
        shortcut: Some(PlainWeights { norm: ones() }),
    });
    let state = |l: u16| {
        if l.is_multiple_of(2) {
            Or::First(LAYER.state().unwrap())
        } else {
            Or::Second(Grouped::state(&ATTEND, None).unwrap())
        }
    };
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
    Decoder::new(Arc::new(Backend::new()), layers, model).unwrap()
}

/// Runs `tokens` as one step, checked or not, keeps `accepted` of them, and returns their scores' bits and how they were kept.
fn step(
    toy: &Toy,
    sequence: &mut Seq,
    tokens: &[u32],
    checked: bool,
    accepted: usize,
) -> (Vec<u32>, Commit) {
    let shape = if checked {
        StepShape::Verify {
            draft: tokens.len() - 1,
        }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    let plan = Toy::plan(toy.config(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    if checked {
        step.stage_checked(sequence, tokens.len()).unwrap();
    } else {
        step.stage(sequence, tokens.len()).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    step.encode(&plan, &Arch(toy), &mut values, &[&*sequence])
        .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let commit = done.finish(&mut [sequence], &[accepted]).unwrap()[0];
    let last = plan.stages().last().unwrap().outputs[0];
    let scores = values.buffer(last).unwrap().to_f32s();
    (scores.iter().map(|v| v.to_bits()).collect(), commit)
}

fn fresh(toy: &Toy) -> Seq {
    Sequence::new(toy.state().unwrap())
}

const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];
const GUESSES: [u32; 4] = [9, 2, 6, 5];
const NEXT: u32 = 8;

/// The scores of `NEXT` after `tokens`, read as one step.
fn after(toy: &Toy, tokens: &[u32]) -> Vec<u32> {
    let mut sequence = fresh(toy);
    step(toy, &mut sequence, tokens, false, tokens.len());
    step(toy, &mut sequence, &[NEXT], false, 1).0
}

#[test]
fn a_prompt_in_pieces_is_the_whole() {
    let toy = toy(3);
    let all = [&PROMPT[..], &GUESSES].concat();
    let mut whole = fresh(&toy);
    let (scores, _) = step(&toy, &mut whole, &all, false, all.len());
    let mut pieces = fresh(&toy);
    let (first, _) = step(&toy, &mut pieces, &all[..3], false, 3);
    let (rest, _) = step(&toy, &mut pieces, &all[3..], false, all.len() - 3);
    assert_eq!([first, rest].concat(), scores);
}

#[test]
fn a_check_keeps_any_first_part_of_its_rows() {
    let toy = toy(3);
    for kept in 1..=GUESSES.len() {
        let mut sequence = fresh(&toy);
        step(&toy, &mut sequence, &PROMPT, false, PROMPT.len());
        let commit = step(&toy, &mut sequence, &GUESSES, true, kept).1;
        assert_eq!(commit, Commit::Truncated);
        assert_eq!(sequence.position(), PROMPT.len() + kept);
        let next = step(&toy, &mut sequence, &[NEXT], false, 1).0;
        assert_eq!(
            next,
            after(&toy, &[&PROMPT[..], &GUESSES[..kept]].concat()),
            "{kept}"
        );
    }
}

#[test]
fn a_branch_from_a_check_kept_in_part_stays_after_a_check_of_nothing() {
    let toy = toy(3);
    let mut sequence = fresh(&toy);
    step(&toy, &mut sequence, &PROMPT, false, PROMPT.len());
    // Its states are now in slot 1 of the check's.
    step(&toy, &mut sequence, &GUESSES, true, 2);
    let mut branch = fresh(&toy);
    branch.restore(sequence.checkpoint()).ok().unwrap();
    step(&toy, &mut branch, &GUESSES[1..], true, 0);
    assert_eq!(branch.position(), PROMPT.len() + 2);
    let want = after(&toy, &[&PROMPT[..], &GUESSES[..2]].concat());
    assert_eq!(step(&toy, &mut branch, &[NEXT], false, 1).0, want);
    assert_eq!(step(&toy, &mut sequence, &[NEXT], false, 1).0, want);
}

#[test]
fn a_step_that_isnt_checked_is_kept_whole_or_asked_for_again() {
    let toy = toy(1);
    let mut sequence = fresh(&toy);
    step(&toy, &mut sequence, &PROMPT, false, PROMPT.len());
    let commit = step(&toy, &mut sequence, &GUESSES, false, 2).1;
    assert_eq!(commit, Commit::Replay);
    assert_eq!(sequence.position(), PROMPT.len());
    let next = step(&toy, &mut sequence, &[NEXT], false, 1).0;
    assert_eq!(next, after(&toy, &PROMPT));
}
