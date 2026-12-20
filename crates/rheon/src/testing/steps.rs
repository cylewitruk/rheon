//! Steps taken by hand through a model's passes on the CPU, and what they leave: the bits of every row's logits and the bytes of every
//! row a sequence keeps, for comparing ranks with one rank byte for byte.

use rheon_backend_cpu::Backend;
use rheon_core::{
    Drive, Sequence,
    lower::Lower,
    pass::{Pass, Takes},
};
use rheon_states::{KeptPaired, Paired, Rows, States};
use rheon_testing::steps::step_passed;

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
pub type Kept = Vec<(usize, usize, Vec<u8>)>;

/// The bits of the logits of every row, and what the sequence keeps, after each step.
pub type Stepped = Vec<(Vec<u32>, Kept)>;

/// What the sequence of `state` keeps of each layer: attention's keys and values.
///
/// # Panics
///
/// If a layer keeps something else.
pub fn kept(state: &States<Backend, Paired<Rows>>) -> Kept {
    let mut kept = Vec::new();
    for layer in 0.. {
        let rows = match state.kept(layer) {
            Some(KeptPaired::Plain(rows)) => rows,
            Some(_) => unreachable!("layer {layer}'s rows"),
            None => return kept,
        };
        for tensor in 0..2 {
            let cached = rows.tensor(tensor);
            kept.extend(cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())));
        }
    }
    kept
}

/// Each of `steps` taken by `model`, of `config`, through `passes` on a sequence that begins at `state`, as one rank or several run it:
/// what each leaves.
pub fn stepped<A, P>(
    (model, config): (&A, &A::Config),
    state: A::State,
    passes: &P,
    steps: &[&[u32]],
) -> Stepped
where
    A: Drive<Backend, State = States<Backend, Paired<Rows>>>,
    P: Pass<Backend>,
    for<'a> P::Lower<'a, A::Experts>: Lower<Backend, A::State> + Takes<A::Experts>,
{
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    let stepped = steps.iter().map(|tokens| {
        let scores = step_passed(&backend, (model, config), passes, &mut sequence, tokens);
        let bits = scores.into_iter().map(f32::to_bits).collect();
        (bits, kept(sequence.state()))
    });
    stepped.collect()
}
