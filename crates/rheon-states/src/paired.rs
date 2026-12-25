use std::{fmt, marker::PhantomData, sync::Arc};

use rheon_core::{Backend, CacheRows, Error, Result, TensorDesc, lower::LowerCx};
use rheon_layers::base::CopyRows;

use crate::{Access, Freeze, Held, Place, RowTensor, State, States, StepBuffer};

/// Failures aligning the rows of a paired state with accepted tokens.
#[derive(Debug, thiserror::Error)]
pub enum PairError {
    /// The retained pairs leave more than one waiting row.
    #[error("{pairs} pairs kept of {rows} rows")]
    History {
        /// Pairs.
        pairs: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The requested pairs have no step.
    #[error("pairs of no step")]
    MissingStep,
    /// The requested state is a waiting row.
    #[error("a waiting row as a layer's state")]
    Waiting,
    /// The decision does not fit the pending step.
    #[error("{decided:?} of a step of {rows} rows after {waited} that waited")]
    Decision {
        /// Proposed pairs and waiting row.
        decided: Decided,
        /// Number of rows.
        rows: usize,
        /// Rows that waited before this step.
        waited: usize,
    },
    /// Only the writer can decide the pairs.
    #[error("pairs decided by a stage that doesn't write them")]
    ReadOnly,
    /// The writer already decided how many pairs to keep.
    #[error("pairs already decided as {first:?}, cannot change to {decided:?}")]
    Repeated {
        /// Decision already recorded.
        first: Decided,
        /// Proposed replacement.
        decided: Decided,
    },
    /// The prefix must be nonempty and fit the supplied tokens.
    #[error("{kept} of {tokens} tokens kept")]
    Kept {
        /// Prefix length.
        kept: usize,
        /// Tokens in the step.
        tokens: usize,
    },
    /// The writer has not decided the pairs.
    #[error("pairs of state {state} that no stage decided")]
    Undecided {
        /// State identifier.
        state: u16,
    },
    /// The requested waiting row is a layer state.
    #[error("a layer's state as a waiting row")]
    NotWaiting,
}

/// States `S` of a model with a layer that guesses: a pair of a row and the token after it is its row.
///
/// A trunk's state is `S` as it is ([`Pairing::Plain`]). The layer that guesses has two more: the trunk's row that waits for the
/// token after it ([`Pairing::Waiting`]), and its own `S` over the pairs ([`Pairing::Pairs`]), a row behind the trunk while one waits.
/// A step's pairs are the row that waited, if one did, and its own rows; how many are kept is decided while it runs ([`Decided`]).
pub struct Paired<S>(PhantomData<S>);

/// Which state of a [`Paired`] model it is, and its settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pairing<P> {
    /// A trunk's: `S` at the trunk's rows.
    Plain(P),
    /// The row that waits: one row of this tensor.
    Waiting(RowTensor),
    /// `S` at the pairs.
    Pairs(P),
}

/// What a step gives a layer over pairs, decided while it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decided {
    /// Pairs of a row and the token after it: the row that waited, if one did, then the step's.
    pub pairs: usize,
    /// Whether the step's last kept row waits for its token.
    pub waits: bool,
}

impl Decided {
    /// Whether it keeps `accepted` rows, at least one, of a step after which `waited` rows waited.
    pub const fn keeps(self, waited: bool, accepted: usize) -> bool {
        self.pairs + self.waits as usize == waited as usize + accepted
    }
}

/// What a [`Paired`] state keeps.
pub enum KeptPaired<B: Backend, K> {
    /// A trunk's.
    Plain(K),
    /// The row that waits, if one does.
    Waiting(Option<Arc<B::Buffer>>),
    /// `S`'s, of `pairs` pairs.
    Pairs {
        /// What `S` keeps.
        inner: K,
        /// Pairs kept.
        pairs: usize,
    },
}

impl<B: Backend, K: Clone> Clone for KeptPaired<B, K> {
    fn clone(&self) -> Self {
        match self {
            Self::Plain(kept) => Self::Plain(kept.clone()),
            Self::Waiting(row) => Self::Waiting(row.clone()),
            Self::Pairs { inner, pairs } => Self::Pairs {
                inner: inner.clone(),
                pairs: *pairs,
            },
        }
    }
}

/// What a step makes of a [`Paired`] state.
pub enum PairedStep<B: Backend, St> {
    /// A trunk's.
    Plain(St),
    /// The step's row that waits after it, if one does.
    Waiting {
        /// Room for it.
        row: B::Buffer,
        /// Whether a row waited before the step.
        waited: bool,
        /// Its pairs, once decided.
        decided: Option<Decided>,
    },
    /// `S`'s, at the pairs.
    Pairs {
        /// `S`'s step.
        inner: St,
        /// Where the pairs are: from the row that waited, if one did.
        span: Place,
        /// Its pairs, once decided.
        decided: Option<Decided>,
    },
}

impl<B: Backend, St: fmt::Debug> fmt::Debug for PairedStep<B, St> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plain(step) => f.debug_tuple("Plain").field(step).finish(),
            Self::Waiting {
                waited, decided, ..
            } => f
                .debug_struct("Waiting")
                .field("waited", waited)
                .field("decided", decided)
                .finish_non_exhaustive(),
            Self::Pairs {
                inner,
                span,
                decided,
            } => f
                .debug_struct("Pairs")
                .field("inner", inner)
                .field("span", span)
                .field("decided", decided)
                .finish(),
        }
    }
}

/// A state's params, what is kept and its step are always of the same kind, as [`State::empty`] and [`State::stage`] make them so.
const MIXED: &str = "a state is of one kind";

/// Where the pairs of a step at `at` are, of `pairs` kept: from the row that waits, if one does.
fn span(at: Place, pairs: usize) -> Result<Place> {
    let waited = at.start.checked_sub(pairs).filter(|&w| w <= 1);
    let waited = waited.ok_or_else(|| {
        Error::mismatch(PairError::History {
            pairs,
            rows: at.start,
        })
    })?;
    Ok(Place {
        start: pairs,
        rows: at.rows + waited,
    })
}

/// Room for a step of a [`Paired`] state, `S`'s made by `stage`.
fn staged<B: Backend, S: State<B>>(
    backend: &B,
    params: &Pairing<S::Params>,
    kept: &KeptPaired<B, S::Kept>,
    at: Place,
    stage: impl Fn(&B, &S::Params, &S::Kept, Place) -> Result<S::Step>,
) -> Result<PairedStep<B, S::Step>> {
    match (params, kept) {
        (Pairing::Plain(p), KeptPaired::Plain(kept)) => {
            stage(backend, p, kept, at).map(PairedStep::Plain)
        }
        (Pairing::Waiting(row), KeptPaired::Waiting(kept)) => Ok(PairedStep::Waiting {
            row: backend.alloc_unset(&TensorDesc::new(row.dtype, [1, row.width]))?,
            waited: kept.is_some(),
            decided: None,
        }),
        (Pairing::Pairs(p), KeptPaired::Pairs { inner, pairs }) => {
            let span = span(at, *pairs)?;
            Ok(PairedStep::Pairs {
                inner: stage(backend, p, inner, span)?,
                span,
                decided: None,
            })
        }
        _ => unreachable!("{MIXED}"),
    }
}

/// `S`'s, of a trunk's state or of the pairs; the row that waits, copied.
impl<B: CopyRows, S: Freeze<B>> Freeze<B> for Paired<S> {
    fn freeze(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        kept: &Self::Kept,
        step: &Self::Step,
    ) -> Result<Self::Step> {
        match (params, kept, step) {
            (Pairing::Plain(p), KeptPaired::Plain(kept), PairedStep::Plain(step)) => {
                S::freeze(backend, batch, p, kept, step).map(PairedStep::Plain)
            }
            (
                Pairing::Pairs(p),
                KeptPaired::Pairs { inner: kept, .. },
                PairedStep::Pairs {
                    inner,
                    span,
                    decided,
                },
            ) => Ok(PairedStep::Pairs {
                inner: S::freeze(backend, batch, p, kept, inner)?,
                span: *span,
                decided: *decided,
            }),
            (
                Pairing::Waiting(tensor),
                _,
                PairedStep::Waiting {
                    row,
                    waited,
                    decided,
                },
            ) => {
                let desc = TensorDesc::new(tensor.dtype, [1, tensor.width]);
                let mut copy = backend.alloc_unset(&desc)?;
                let from = [CacheRows {
                    buffer: row,
                    start: 0,
                    rows: 1,
                }];
                let width = tensor.width * tensor.dtype.size_bytes();
                backend.copy_rows(batch, width, &from, &mut copy)?;
                Ok(PairedStep::Waiting {
                    row: copy,
                    waited: *waited,
                    decided: *decided,
                })
            }
            _ => unreachable!("{MIXED}"),
        }
    }
}

impl<B: Backend, S: State<B>> State<B> for Paired<S> {
    type Params = Pairing<S::Params>;
    type Kept = KeptPaired<B, S::Kept>;
    type Step = PairedStep<B, S::Step>;

    fn empty(backend: &B, params: &Self::Params) -> Result<Self::Kept> {
        Ok(match params {
            Pairing::Plain(p) => KeptPaired::Plain(S::empty(backend, p)?),
            Pairing::Waiting(_) => KeptPaired::Waiting(None),
            Pairing::Pairs(p) => KeptPaired::Pairs {
                inner: S::empty(backend, p)?,
                pairs: 0,
            },
        })
    }

    fn stage(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        staged::<B, S>(backend, params, kept, at, S::stage)
    }

    fn stage_checked(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        staged::<B, S>(backend, params, kept, at, S::stage_checked)
    }

    fn buffers(step: &Self::Step) -> Vec<StepBuffer> {
        match step {
            PairedStep::Plain(step) | PairedStep::Pairs { inner: step, .. } => S::buffers(step),
            PairedStep::Waiting { row, .. } => vec![StepBuffer::of(row)],
        }
    }

    fn accepts(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Pairing::Plain(p), PairedStep::Plain(step)) => S::accepts(p, step, at, accepted),
            (
                Pairing::Waiting(_),
                PairedStep::Waiting {
                    waited, decided, ..
                },
            ) => accepted == 0 || decided.is_some_and(|d| d.keeps(*waited, accepted)),
            (
                Pairing::Pairs(p),
                PairedStep::Pairs {
                    inner,
                    span,
                    decided,
                },
            ) => {
                let waited = span.start < at.start;
                // And `S` keeps those pairs, if there are any.
                let keeps = |d: &Decided| d.pairs == 0 || S::accepts(p, inner, *span, d.pairs);
                accepted == 0 || decided.is_some_and(|d| d.keeps(waited, accepted) && keeps(&d))
            }
            _ => unreachable!("{MIXED}"),
        }
    }

    fn recorded(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Pairing::Plain(p), PairedStep::Plain(step)) => S::recorded(p, step, at, accepted),
            (Pairing::Waiting(_), PairedStep::Waiting { .. }) => true,
            (
                Pairing::Pairs(p),
                PairedStep::Pairs {
                    inner,
                    span,
                    decided,
                },
            ) => S::recorded(p, inner, *span, decided.map_or(0, |d| d.pairs)),
            _ => unreachable!("{MIXED}"),
        }
    }

    fn can_keep(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        match (params, step) {
            (Pairing::Plain(p), PairedStep::Plain(step)) => S::can_keep(p, step, at, accepted),
            (Pairing::Waiting(_), PairedStep::Waiting { .. }) => true,
            (
                Pairing::Pairs(p),
                PairedStep::Pairs {
                    inner,
                    span,
                    decided,
                },
            ) => match decided.map(|d| d.pairs) {
                Some(0) => true,
                Some(pairs) => S::can_keep(p, inner, *span, pairs),
                None => false,
            },
            _ => unreachable!("{MIXED}"),
        }
    }

    fn kept(
        backend: &B,
        params: &Self::Params,
        kept: Self::Kept,
        step: Self::Step,
        at: Place,
        accepted: usize,
    ) -> Self::Kept {
        match (params, kept, step) {
            (Pairing::Plain(p), KeptPaired::Plain(kept), PairedStep::Plain(step)) => {
                KeptPaired::Plain(S::kept(backend, p, kept, step, at, accepted))
            }
            (
                Pairing::Waiting(_),
                KeptPaired::Waiting(_),
                PairedStep::Waiting { row, decided, .. },
            ) => KeptPaired::Waiting(decided.filter(|d| d.waits).map(|_| Arc::new(row))),
            (
                Pairing::Pairs(p),
                KeptPaired::Pairs { inner, pairs },
                PairedStep::Pairs {
                    inner: step,
                    span,
                    decided,
                },
            ) => match decided.map_or(0, |d| d.pairs) {
                0 => KeptPaired::Pairs { inner, pairs },
                more => KeptPaired::Pairs {
                    inner: S::kept(backend, p, inner, step, span, more),
                    pairs: pairs + more,
                },
            },
            _ => unreachable!("{MIXED}"),
        }
    }
}

impl<'a, B: Backend, S: State<B>> Held<'a, B, Paired<S>> {
    /// `S`, at the rows it is of: the trunk's, or the pairs'.
    pub fn inner(self) -> Result<Held<'a, B, S>> {
        let at = self.at;
        let (params, kept, span) = match (self.params, self.kept, &self.step) {
            (Pairing::Plain(p), KeptPaired::Plain(kept), _) => (p, kept, at),
            (Pairing::Pairs(p), KeptPaired::Pairs { inner, .. }, step) => {
                let span = match step.get() {
                    Some(PairedStep::Pairs { span, .. }) => *span,
                    _ => return Err(Error::contract(PairError::MissingStep)),
                };
                (p, inner, span)
            }
            _ => {
                return Err(Error::contract(PairError::Waiting));
            }
        };
        let step = match self.step {
            Access::None => Access::None,
            Access::Read(PairedStep::Plain(step) | PairedStep::Pairs { inner: step, .. }) => {
                Access::Read(step)
            }
            Access::Write(PairedStep::Plain(step) | PairedStep::Pairs { inner: step, .. }) => {
                Access::Write(step)
            }
            _ => unreachable!("{MIXED}"),
        };
        Ok(Held {
            params,
            kept,
            step,
            at: span,
        })
    }

    /// The row that waited before the step, if one did.
    pub fn waiting(&self) -> Result<Option<&'a B::Buffer>> {
        match self.kept {
            KeptPaired::Waiting(row) => Ok(row.as_deref()),
            _ => Err(not_waiting()),
        }
    }

    /// Where the step's pairs are.
    pub fn span(&self) -> Result<Place> {
        match self.step.get() {
            Some(PairedStep::Pairs { span, .. }) => Ok(*span),
            Some(PairedStep::Waiting { waited, .. }) => Ok(Place {
                start: self.at.start - usize::from(*waited),
                rows: self.at.rows + usize::from(*waited),
            }),
            _ => Err(Error::contract(PairError::MissingStep)),
        }
    }

    /// The step's pairs, if they are decided.
    pub fn decided(&self) -> Option<Decided> {
        match self.step.get() {
            Some(PairedStep::Waiting { decided, .. } | PairedStep::Pairs { decided, .. }) => {
                *decided
            }
            _ => None,
        }
    }

    /// Records the step's pairs, once, and gives the room for its row that waits, if it is the waiting row's state. Fails if they
    /// don't fit the room, or keep none of the step's rows, or more than it has.
    pub fn decide(&mut self, decided: Decided) -> Result<Option<&mut B::Buffer>> {
        let room = self.span()?.rows;
        // The pairs are the row that waited, if one did, then the step's kept rows; the last kept row may wait instead.
        let waited = room - self.at.rows;
        let kept = (decided.pairs.checked_add(usize::from(decided.waits)))
            .and_then(|all| all.checked_sub(waited));
        if !kept.is_some_and(|kept| (1..=self.at.rows).contains(&kept)) {
            return Err(Error::mismatch(PairError::Decision {
                decided,
                rows: self.at.rows,
                waited,
            }));
        }
        let Access::Write(step) = &mut self.step else {
            return Err(Error::contract(PairError::ReadOnly));
        };
        let (own, row) = match step {
            PairedStep::Waiting { row, decided, .. } => (decided, Some(row)),
            PairedStep::Pairs { decided, .. } => (decided, None),
            PairedStep::Plain(_) => return Err(not_waiting()),
        };
        if let Some(first) = *own {
            return Err(Error::contract(PairError::Repeated { first, decided }));
        }
        *own = Some(decided);
        Ok(row)
    }
}

impl<B: Backend, S: State<B>> States<B, Paired<S>> {
    /// Whether a row waits for the token after it, as state `waiting`, the waiting row's, says.
    pub fn waits(&self, waiting: usize) -> Result<bool> {
        match self.kept(waiting) {
            Some(KeptPaired::Waiting(row)) => Ok(row.is_some()),
            _ => Err(not_waiting()),
        }
    }
}

/// The tokens after the pairs' rows of a step of `tokens` that keeps its first `kept`, after which `next` is read; without `next`, its
/// last kept row waits. Fails unless it keeps at least one, and at most all.
pub fn successors(
    waited: bool,
    tokens: &[u32],
    kept: usize,
    next: Option<u32>,
) -> Result<Vec<u32>> {
    if kept == 0 || kept > tokens.len() {
        return Err(Error::mismatch(PairError::Kept {
            kept,
            tokens: tokens.len(),
        }));
    }
    // A row that waited takes the step's first token; the step's first row takes its second.
    let from = usize::from(!waited);
    Ok(tokens[from..kept].iter().copied().chain(next).collect())
}

/// Records each sequence's pairs, as the step decided them in the waiting row's state `waiting`, in the first part's state `pairs`.
pub fn pair<B: Backend, S: State<B>>(
    cx: &mut LowerCx<'_, B, States<B, Paired<S>>>,
    waiting: u16,
    pairs: u16,
) -> Result<()> {
    let decided = cx.sequences.held(waiting)?;
    let decided = (decided.iter())
        .map(|held| {
            held.decided()
                .ok_or_else(|| Error::contract(PairError::Undecided { state: waiting }))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut held = cx.sequences.held(pairs)?;
    for (held, decided) in held.iter_mut().zip(decided) {
        held.decide(decided)?;
    }
    Ok(())
}

fn not_waiting() -> Error {
    Error::contract(PairError::NotWaiting)
}
