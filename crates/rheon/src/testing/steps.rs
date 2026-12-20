//! Steps taken by hand through a model's passes on any backend that reads its buffers back, and what they leave: the bits of every
//! row's logits and the bytes of every row a sequence keeps, for comparing ranks with one rank byte for byte.

use rheon_core::{
    Drive, ReadBack, Sequence,
    lower::Lower,
    pass::{Pass, Takes},
};
use rheon_states::{KeptPaired, Paired, Rows, States};
use rheon_testing::steps::step_passed;

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
pub type Kept = Vec<(usize, usize, Vec<u8>)>;

/// The bits of the logits of every row, and what the sequence keeps, after each step.
pub type Stepped = Vec<(Vec<u32>, Kept)>;

/// What the sequence of `state` keeps of each layer, read back from `backend`: attention's keys and values.
///
/// # Panics
///
/// If a layer keeps something else, or a buffer can't be read back.
pub fn kept<B: ReadBack>(backend: &B, state: &States<B, Paired<Rows>>) -> Kept {
    let mut kept = Vec::new();
    for layer in 0.. {
        let rows = match state.kept(layer) {
            Some(KeptPaired::Plain(rows)) => rows,
            Some(_) => unreachable!("layer {layer}'s rows"),
            None => return kept,
        };
        for tensor in 0..2 {
            let cached = rows.tensor(tensor).map(|cached| {
                let bytes = backend
                    .read_back(cached.buffer)
                    .expect("kept rows read back");
                (cached.start, cached.rows, bytes)
            });
            kept.extend(cached);
        }
    }
    kept
}

/// Each of `steps` taken by `model`, of `config`, on `backend`, through `passes` on a sequence that begins at `state`, as one rank or
/// several run it: what each leaves.
pub fn stepped<B, A, P>(
    backend: &B,
    (model, config): (&A, &A::Config),
    state: A::State,
    passes: &P,
    steps: &[&[u32]],
) -> Stepped
where
    B: ReadBack,
    A: Drive<B, State = States<B, Paired<Rows>>>,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    let mut sequence = Sequence::new(state);
    let stepped = steps.iter().map(|tokens| {
        let scores = step_passed(backend, (model, config), passes, &mut sequence, tokens);
        let bits = scores.into_iter().map(f32::to_bits).collect();
        (bits, kept(backend, sequence.state()))
    });
    stepped.collect()
}
