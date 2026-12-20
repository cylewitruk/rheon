//! A model's bytes after each step, named by what makes them, as a safetensors file: each step's scores, and what each state keeps
//! under the name of the part that writes it. One way of loading a model records them ([`recorded`](crate::recorded)); the others
//! are held to them.

use std::collections::BTreeMap;

use rheon_core::{CacheRows, DType, Drive, ReadBack, Sequence, TensorDesc, TensorView};
use rheon_states::{
    Both, Either, KeptPaired, Or, Paired, Pairing, Pooled, Recurrent, RowTensor, Rows, State,
    States,
};
use rheon_weights_safetensors::write;

use crate::steps;

#[cfg(feature = "baselines")]
mod writers;

#[cfg(feature = "baselines")]
pub use writers::{Writer, writers};

/// Named bytes, as they are recorded.
pub type Named = Vec<(String, Vec<u8>)>;

/// A kind of state whose kept bytes are read back, each tensor's under a name of its own.
pub trait KeptBytes<B: ReadBack>: State<B> {
    /// What `kept`, of `params`, keeps: rows of each tensor as `rows.{i}`, a pooled state's raw rows and pooled rows as `raw.{i}` and
    /// `pooled.{i}`, a recurrent state's tensors as `recurrent.{i}`, each oldest first.
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named;
}

/// The bytes of `rows` of one tensor of `tensor`'s width, oldest first.
fn rows<'a, B: ReadBack + 'a>(
    backend: &B,
    tensor: RowTensor,
    rows: impl Iterator<Item = CacheRows<'a, B>>,
) -> Vec<u8> {
    let width = tensor.width * tensor.dtype.size_bytes();
    rows.flat_map(
        |CacheRows {
             buffer,
             start,
             rows,
         }| {
            backend.read_back(buffer).unwrap()[start * width..(start + rows) * width].to_vec()
        },
    )
    .collect()
}

impl<B: ReadBack> KeptBytes<B> for Rows {
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named {
        (params.tensors.iter().enumerate())
            .map(|(at, &t)| (format!("rows.{at}"), rows(backend, t, kept.tensor(at))))
            .collect()
    }
}

impl<B: ReadBack> KeptBytes<B> for Pooled {
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named {
        let raw = (params.raw().iter().enumerate())
            .map(|(at, &t)| (format!("raw.{at}"), rows(backend, t, kept.raw_of(at))));
        let pooled = (params.pooled().iter().enumerate())
            .map(|(at, &t)| (format!("pooled.{at}"), rows(backend, t, kept.pooled_of(at))));
        raw.chain(pooled).collect()
    }
}

impl<B: ReadBack> KeptBytes<B> for Recurrent {
    /// Each tensor's slot of the sequence.
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named {
        (params.tensors.iter().zip(&*kept.tensors).enumerate())
            .map(|(at, (desc, buffer))| {
                let len = desc.byte_len();
                let slot = &backend.read_back(buffer).unwrap()[kept.slot * len..][..len];
                (format!("recurrent.{at}"), slot.to_vec())
            })
            .collect()
    }
}

impl<B: ReadBack, S: KeptBytes<B>, T: KeptBytes<B>> KeptBytes<B> for Either<S, T> {
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named {
        match (params, kept) {
            (Or::First(params), Or::First(kept)) => S::kept_bytes(backend, params, kept),
            (Or::Second(params), Or::Second(kept)) => T::kept_bytes(backend, params, kept),
            _ => panic!("a state kept as another kind"),
        }
    }
}

impl<B: ReadBack> KeptBytes<B> for Both<Rows, Pooled> {
    /// The rows' tensors, then the pooled state's: their names apart.
    fn kept_bytes(backend: &B, (rows, pooled): &Self::Params, kept: &Self::Kept) -> Named {
        let mut named = Rows::kept_bytes(backend, rows, &kept.0);
        named.extend(Pooled::kept_bytes(backend, pooled, &kept.1));
        named
    }
}

impl<B: ReadBack, S: KeptBytes<B>> KeptBytes<B> for Paired<S> {
    /// A trunk's state as `S`'s; one over pairs as `S`'s and its pairs, `pairs` (`u64`); the row that waits, if one does, as `row`.
    fn kept_bytes(backend: &B, params: &Self::Params, kept: &Self::Kept) -> Named {
        match (params, kept) {
            (Pairing::Plain(params), KeptPaired::Plain(kept)) => {
                S::kept_bytes(backend, params, kept)
            }
            (Pairing::Pairs(params), KeptPaired::Pairs { inner, pairs }) => {
                let mut named = S::kept_bytes(backend, params, inner);
                let pairs = u64::try_from(*pairs).unwrap().to_le_bytes().to_vec();
                named.push(("pairs".into(), pairs));
                named
            }
            (Pairing::Waiting(row), KeptPaired::Waiting(waiting)) => (waiting.iter())
                .map(|buffer| {
                    let width = row.width * row.dtype.size_bytes();
                    let bytes = backend.read_back(buffer).unwrap()[..width].to_vec();
                    ("row".into(), bytes)
                })
                .collect(),
            _ => panic!("a state kept as another kind"),
        }
    }
}

/// A state's bytes apart: each tensor's of its rows (kept rows, pooled rows, a recurrent state's), and each of a pooled state's raw
/// rows.
pub type StateBytes = (Vec<Vec<u8>>, Vec<Vec<u8>>);

/// What `kept`, of `params`, keeps, as [`KeptBytes`] reads it, its raw rows apart.
pub fn state_bytes<B: ReadBack, S: KeptBytes<B>>(
    backend: &B,
    params: &S::Params,
    kept: &S::Kept,
) -> StateBytes {
    let (raw, rows): (Named, Named) = (S::kept_bytes(backend, params, kept).into_iter())
        .partition(|(name, _)| name.starts_with("raw."));
    let bytes = |named: Named| named.into_iter().map(|(_, bytes)| bytes).collect();
    (bytes(rows), bytes(raw))
}

/// What each state of `states` keeps, under the name `writers` gives the part that writes it.
pub fn kept<B: ReadBack, S: KeptBytes<B>>(
    backend: &B,
    states: &States<B, S>,
    writers: &BTreeMap<u16, String>,
) -> Named {
    let mut named = Vec::new();
    for (at, params) in states.params().iter().enumerate() {
        let writer = &writers[&u16::try_from(at).unwrap()];
        let kept = states.kept(at).unwrap();
        let own = S::kept_bytes(backend, params, kept).into_iter();
        named.extend(own.map(|(name, bytes)| (format!("{writer}.{name}"), bytes)));
    }
    named
}

/// A step of a sequence: tokens read, the token after them if the model guesses, and, for a check, how many of its rows it keeps.
#[derive(Clone, Copy, Debug)]
pub struct Read<'a> {
    /// The tokens read.
    pub tokens: &'a [u32],
    /// The token after them, for a model that guesses.
    pub next: Option<u32>,
    /// How many rows a check keeps; `None` for a step that isn't one.
    pub kept: Option<usize>,
}

impl<'a> Read<'a> {
    /// A step that reads `tokens` and keeps them all, of a model that doesn't guess.
    pub const fn of(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            next: None,
            kept: None,
        }
    }
}

/// What a baseline names each step's scores, `steps.{n}.{scores}`, and each state, `steps.{n}.{writer}.{tensor}`, by its number.
#[derive(Clone, Debug)]
pub struct Naming {
    /// The name of a step's scores.
    pub scores: &'static str,
    /// Each state's writer's name, by the state's number.
    pub writers: BTreeMap<u16, String>,
}

/// The bytes of `model` after each of `reads` of one sequence that starts `empty`, every row scored: each step's scores and what
/// each state keeps, named as `naming` says.
pub fn baseline<B, A, S>(
    backend: &B,
    model: (&A, &A::Config),
    empty: States<B, S>,
    reads: &[Read<'_>],
    naming: &Naming,
) -> Named
where
    B: ReadBack,
    S: KeptBytes<B>,
    A: Drive<B, State = States<B, S>>,
{
    let mut sequence = Sequence::new(empty);
    steps_of(backend, model, &mut sequence, reads, naming, 0)
}

/// The bytes of `model` after each of `reads` of `sequence`, as [`baseline`] names them, its steps numbered from `first`: for a
/// sequence a test has led somewhere first, as a fork of another.
pub fn steps_of<B, A, S>(
    backend: &B,
    model: (&A, &A::Config),
    sequence: &mut Sequence<States<B, S>, B>,
    reads: &[Read<'_>],
    naming: &Naming,
    first: usize,
) -> Named
where
    B: ReadBack,
    S: KeptBytes<B>,
    A: Drive<B, State = States<B, S>>,
{
    let mut named = Vec::new();
    for (at, read) in (first..).zip(reads) {
        let scores = steps::step_as(backend, model, sequence, read.tokens, read.next, read.kept);
        let scores: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
        named.push((format!("steps.{at}.{}", naming.scores), scores));

        let states = kept(backend, sequence.state(), &naming.writers);
        named.extend(
            states
                .into_iter()
                .map(|(name, bytes)| (format!("steps.{at}.{name}"), bytes)),
        );
    }
    named
}

/// `named` as a safetensors file, each as bytes.
pub fn file(named: &Named) -> Vec<u8> {
    let views = named.iter().map(|(name, bytes)| {
        let view = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes).unwrap();
        (name.as_str(), view)
    });
    write(views, &BTreeMap::new()).unwrap()
}
