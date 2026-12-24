//! The crate's mixer: alone, against its arithmetic in plain `f32`; and in a model composed of it, exact as its claim says, whose rows
//! and what it keeps don't depend on how its steps are cut or which sequences share them.

use composed::{Shift, ShiftParams, ShiftSpec};
use rheon::{
    Architecture, Backend as _, DType, Dense, Sequence, TensorDesc,
    capability::ExactOn,
    cpu::{Backend, Buffer},
    decoder::spec::{Composed, GatedSpec},
    ir::StepShape,
    layers::{base::NoTerm, ffn::SwigluArithmetic},
    mixers::{Passed, TokenMixer},
    states::{Access, Held, KeptPaired, KeptRows, Place, Rows, State},
};
use rheon_testing::{
    device,
    steps::{step, step_of_each},
    values::bits,
};

#[macro_use]
mod made;

use made::{FEED, HIDDEN, LAYERS, Model};

/// Shifts, each with a gated feed.
type Shifted = Composed<Shift>;

/// What a sequence of a model of shifts keeps.
type KeptStates = <Model<Shifted> as Architecture<Backend>>::State;

/// The values `n` rows of `seed` hold: eighths in `[−0.5, 0.5]`, so that the products and sums here are exact in any order.
fn rows(n: usize, seed: usize) -> Vec<f32> {
    let eighth = |i: usize| f32::from(u8::try_from((i * 7 + seed * 3) % 9).unwrap()) / 8.0 - 0.5;
    (0..n * HIDDEN).map(eighth).collect()
}

/// The values of the shift's matrix, `[HIDDEN, 2·HIDDEN]`: quarters in `[−0.75, 0.75]`.
fn projection() -> Vec<f32> {
    let quarter = |i: usize| f32::from(u8::try_from((i * 5 + i / 3) % 7).unwrap()) / 4.0 - 0.75;
    (0..2 * HIDDEN * HIDDEN).map(quarter).collect()
}

/// A sequence that the shift alone reads: what it keeps, and its rows so far.
#[derive(Default)]
struct Alone {
    kept: Option<KeptRows<Backend>>,
    rows: Vec<f32>,
}

impl Alone {
    /// What `x`, rows read after this sequence's, give: `W · [x_t, x_{t−1}]` of each, by hand, the row before the first zero.
    fn want(&self, matrix: &[f32], x: &[f32]) -> Vec<f32> {
        let mut before = self
            .rows
            .rchunks(HIDDEN)
            .next()
            .map_or(vec![0.0; HIDDEN], <[f32]>::to_vec);
        let mut want = Vec::new();
        for row in x.chunks(HIDDEN) {
            let joined: Vec<f32> = row.iter().chain(&before).copied().collect();
            for weights in matrix.chunks(2 * HIDDEN) {
                want.push(weights.iter().zip(&joined).map(|(w, v)| w * v).sum());
            }
            before = row.to_vec();
        }
        want
    }
}

/// Runs one step of the shift alone over `sequences`, each reading its rows of `x`, and checks each sequence's output rows against
/// its arithmetic by hand, and that it keeps its last row. Gives the bits of its output.
fn shift(sequences: &mut [&mut Alone], x: &[Vec<f32>]) -> Vec<u32> {
    let b = Backend::new();
    let params = ShiftParams {
        dtype: DType::F32,
        hidden: HIDDEN,
    };
    let state = params.state();
    let weights = projection();
    let matrix = device::matrix(&b, DType::F32, [HIDDEN, 2 * HIDDEN], &weights);

    let mut staged = Vec::new();
    for (sequence, rows) in sequences.iter_mut().zip(x) {
        let kept = match sequence.kept.take() {
            Some(kept) => kept,
            None => Rows::empty(&b, &state).unwrap(),
        };
        let at = Place {
            start: sequence.rows.len() / HIDDEN,
            rows: rows.len() / HIDDEN,
        };
        let step = Rows::stage(&b, &state, &kept, at).unwrap();
        staged.push((kept, step, at));
    }

    // The step, of every sequence's rows, in order. The shift reads no step's shape.
    let all = x.concat();
    let rows = all.len() / HIDDEN;
    let (all, mut out) = (
        Buffer::from_f32s(&all),
        b.alloc(&TensorDesc::new(DType::F32, [rows, HIDDEN]))
            .unwrap(),
    );
    device::run(&b, |batch| {
        let held = (staged.iter_mut())
            .map(|(kept, step, at)| Held {
                params: &state,
                kept,
                step: Access::Write(step),
                at: *at,
            })
            .collect();
        let layer = (&matrix, &(), None);
        <Shift as TokenMixer<Backend, Dense>>::encode::<NoTerm>(
            &b,
            batch,
            &params,
            layer,
            StepShape::Prefill { tokens: rows },
            &all,
            &mut [held],
            &mut Passed::none(),
            &mut out,
        )
    })
    .unwrap();

    // Each sequence's rows by hand, and its last row kept.
    let got = out.to_f32s();
    let mut at = 0;
    for ((sequence, rows), (kept, step, place)) in sequences.iter_mut().zip(x).zip(staged) {
        let want = sequence.want(&weights, rows);
        assert_eq!(bits(&got[at..at + want.len()]), bits(&want));
        at += want.len();

        sequence.rows.extend(rows);
        let kept = Rows::kept(&b, &state, kept, step, place, place.rows);
        let last = &sequence.rows[sequence.rows.len() - HIDDEN..];
        assert_eq!(bits(&kept_rows(&kept)), bits(last));
        sequence.kept = Some(kept);
    }
    bits(&got)
}

/// The values of the rows `kept` keeps, in order.
fn kept_rows(kept: &KeptRows<Backend>) -> Vec<f32> {
    (kept.tensor(0))
        .flat_map(|rows| {
            let values = rows.buffer.to_f32s();
            values[rows.start * HIDDEN..(rows.start + rows.rows) * HIDDEN].to_vec()
        })
        .collect()
}

#[test]
fn a_shift_is_its_product_over_each_row_and_the_one_before_in_its_sequence() {
    let (mut a, mut b) = (Alone::default(), Alone::default());

    // Each sequence's first rows, the row before them zero; then more of one, after the row it kept.
    shift(&mut [&mut a], &[rows(3, 1)]);
    shift(&mut [&mut b], &[rows(2, 2)]);
    shift(&mut [&mut a], &[rows(2, 3)]);

    // A row of each in one step, each after its own last row; then two of one and one of the other.
    shift(&mut [&mut a, &mut b], &[rows(1, 4), rows(1, 5)]);
    shift(&mut [&mut b, &mut a], &[rows(2, 6), rows(1, 7)]);
}

#[test]
fn a_fresh_sequence_and_a_continuing_one_in_one_step_each_give_what_they_give_alone() {
    // A sequence that has read rows, twice over, and two that have read none.
    let (mut going, mut going_alone) = (Alone::default(), Alone::default());
    let (mut fresh, mut fresh_alone) = (Alone::default(), Alone::default());
    shift(&mut [&mut going], &[rows(3, 1)]);
    shift(&mut [&mut going_alone], &[rows(3, 1)]);

    // Together: one after its kept row, the other after zero; each as by hand, and as alone.
    let together = shift(&mut [&mut going, &mut fresh], &[rows(2, 2), rows(2, 3)]);
    let mut alone = shift(&mut [&mut going_alone], &[rows(2, 2)]);
    alone.extend(shift(&mut [&mut fresh_alone], &[rows(2, 3)]));
    assert_eq!(together, alone);

    // Another fresh one, first in the step.
    let (mut later, mut later_alone) = (Alone::default(), Alone::default());
    let together = shift(&mut [&mut later, &mut going], &[rows(1, 4), rows(1, 5)]);
    let mut alone = shift(&mut [&mut later_alone], &[rows(1, 4)]);
    alone.extend(shift(&mut [&mut going_alone], &[rows(1, 5)]));
    assert_eq!(together, alone);
}

// ---- a model of shifts ----

/// Two layers of a shift and a gated feed, under the names a Llama's checkpoints give them.
fn spec() -> rheon::decoder::spec::Spec<Shifted> {
    let feed = GatedSpec::new(made::INNER, SwigluArithmetic::DEFAULT);
    made::bare().layers(LAYERS, |layer| {
        layer
            .token_mixer(ShiftSpec::default(), "shift")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up weights of [`spec`]'s model.
fn weights() -> rheon::TensorFile {
    let mut parts = vec![("shift.mix", [HIDDEN, 2 * HIDDEN])];
    parts.extend(FEED);
    made::weights(&parts)
}

/// What a sequence keeps of each layer's shift: the place of its first row, and its rows' bits.
type Kept = Vec<(usize, Vec<u32>)>;

/// What `sequence` keeps of each layer's shift.
fn kept(sequence: &Sequence<KeptStates, Backend>) -> Kept {
    (0..LAYERS)
        .map(|state| {
            let Some(KeptPaired::Plain(rows)) = sequence.state().kept(state) else {
                unreachable!("a shift's rows")
            };
            (rows.first(), bits(&kept_rows(rows)))
        })
        .collect()
}

/// The bits of every row's scores of `tokens` read by `model` in steps of `cuts` tokens, and what the sequence keeps after them.
fn read(model: &Model<Shifted>, tokens: &[u32], cuts: &[usize]) -> (Vec<u32>, Kept) {
    let b = Backend::new();
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut scores = Vec::new();
    let mut at = 0;
    for &cut in cuts {
        let piece = &tokens[at..at + cut];
        scores.extend(step(
            &b,
            (model, model.config()),
            &mut sequence,
            piece,
            None,
        ));
        at += cut;
    }
    (bits(&scores), kept(&sequence))
}

/// A prompt, then tokens decoded after it.
const TOKENS: [u32; 10] = [1, 7, 3, 20, 8, 34, 6, 1, 12, 30];

#[test]
fn a_model_of_shifts_gives_the_same_bytes_however_its_steps_are_cut() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let file = weights();
    let mut ready = built!(spec(), &file);
    let model = ready.engine().model();
    exact(model);

    // The prompt whole, in pieces or a token a step, then decodes: the same scores of every row, and the same rows kept at the end.
    let (whole, kept) = read(model, &TOKENS, &[8, 1, 1]);
    for cuts in [&[3, 5, 1, 1][..], &[1, 4, 3, 1, 1], &[1; 10]] {
        let (pieces, kept_then) = read(model, &TOKENS, cuts);
        assert_eq!(pieces, whole, "{cuts:?}");
        assert_eq!(kept_then, kept, "{cuts:?}");
    }

    // Each layer keeps one row, the last read's, at its place.
    for (first, rows) in kept {
        assert_eq!((first, rows.len()), (TOKENS.len() - 1, HIDDEN));
    }
}

#[test]
fn sequences_of_a_step_read_their_own_rows_alone() {
    let file = weights();
    let mut ready = built!(spec(), &file);
    let model = ready.engine().model();
    let b = Backend::new();
    let prompted = |prompt: &[u32]| {
        let mut sequence = Sequence::new(model.state().unwrap());
        step(&b, (model, model.config()), &mut sequence, prompt, None);
        sequence
    };
    let (a, z) = (&TOKENS[..5], &TOKENS[5..8]);

    // Two sequences of other histories decode in one step.
    let (mut first, mut second) = (prompted(a), prompted(z));
    let decode = StepShape::Decode { sequences: 2 };
    let together = step_of_each(
        &b,
        (model, model.config()),
        &mut [&mut first, &mut second],
        &[9, 9],
        decode,
    );

    // Each gives what it gives alone, and keeps what it keeps alone.
    let (mut alone_first, mut alone_second) = (prompted(a), prompted(z));
    let mut alone = step(&b, (model, model.config()), &mut alone_first, &[9], None);
    alone.extend(step(
        &b,
        (model, model.config()),
        &mut alone_second,
        &[9],
        None,
    ));
    assert_eq!(bits(&together), bits(&alone));
    assert_ne!(
        together[..made::VOCAB],
        together[made::VOCAB..],
        "other histories"
    );
    assert_eq!(kept(&first), kept(&alone_first));
    assert_eq!(kept(&second), kept(&alone_second));
}
