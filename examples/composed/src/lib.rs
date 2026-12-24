//! A mixer that rheon doesn't have, [`Shift`], which a model composed in code runs as it runs rheon's own. Nothing of rheon is
//! changed for it: it describes itself ([`Describe`], [`Named`]), loads itself ([`LoadTokenMixer`]) and runs ([`TokenMixer`]) with ops that
//! backends have, is compared with another rank's ([`Compared`]) when a model of it runs over ranks, and claims exact mode
//! ([`ExactPiece`]) where the backend's products give each row alone.
//! [`Interleaved`] replaces one piece of rheon's attention so: its rotation.
//!
//! # A piece the backend lacks
//!
//! A mixer runs on the backends that have the ops its [`TokenMixer`] implementation asks for. `Rotated` is [`Shift`] again, described and
//! loaded as it is, but it asks for an op of its crate's own, `RotateRows`, which no backend has; a model of it isn't built on the CPU:
//!
//! ```compile_fail,E0277
#![doc = include_str!("rotated.txt")]
//! fn built(spec: Spec<Composed<Rotated>>, file: &TensorFile) {
//!     let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
//!     let ready = Engine::composed(spec)
//!         .with_tensors(Tensors::of(file).stored_as::<Dense>())
//!         .on(&cores)
//!         .build();
//! }
//! ```
//!
//! Once the CPU has the op, it is:
//!
//! ```
#![doc = include_str!("rotated.txt")]
//! impl RotateRows for cpu::Backend {}
//!
//! fn built(spec: Spec<Composed<Rotated>>, file: &TensorFile) {
//!     let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
//!     let ready = Engine::composed(spec)
//!         .with_tensors(Tensors::of(file).stored_as::<Dense>())
//!         .on(&cores)
//!         .build();
//! }
//! ```

#![forbid(unsafe_code)]

mod interleaved;

pub use interleaved::{Interleaved, InterleavedSpec};

use std::num::NonZeroUsize;

use rheon::{
    Backend, CacheRows, DType, Error, QuantFormat, Result, TensorDesc, TensorSource,
    WeightArithmetic,
    decoder::{
        ExactPiece,
        spec::{Compared, Describe, LoadCx, LoadTokenMixer, Named, Value},
    },
    ir::{Effect, Passing, StateUse, StepShape},
    layers::base::{CopyRows, ExactLinear, Linear, Term},
    mixers::{self, Passed, TokenMixer, TokenMixerLayer, UsedStates},
    states::{RowTensor, Rows, RowsParams},
};

/// The shift state or its access does not match the operation.
#[derive(Debug, thiserror::Error)]
pub enum ShiftError {
    /// Expected one writable state.
    #[error("a shift requires one state, received {count}")]
    States {
        /// Number of entries.
        count: usize,
    },
    /// The state has the wrong layout or access mode.
    #[error("the shift requires its own state with write access")]
    Access,
    /// No row tensor in the state.
    #[error("a shift's state of no tensor")]
    Missing,
    /// The last row was not retained.
    #[error("a sequence that kept no row")]
    Empty,
    /// The shift must write its own state.
    #[error("a shift that writes a state of its own, run using {uses:?}")]
    Uses {
        /// Declared state uses.
        uses: Vec<StateUse>,
    },
}

/// Token shift in its general form: each row's output is one product over the row and the one before it in its sequence,
/// `out = W · [x_t, x_{t−1}]`, of a `[hidden, 2·hidden]` matrix, the row before a sequence's first being zero. RWKV's time mix starts
/// so, `Wo · (μ ⊙ x_t + (1 − μ) ⊙ x_{t−1})`, which is `W = [Wo·diag(μ), Wo·diag(1 − μ)]`. It keeps a sequence's last row.
#[derive(Debug)]
pub struct Shift;

/// [`Shift`]'s description: the name of its matrix under the piece's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShiftSpec {
    /// Its matrix's name.
    pub projection: String,
}

impl Default for ShiftSpec {
    /// `mix`.
    fn default() -> Self {
        Self {
            projection: "mix".into(),
        }
    }
}

/// [`Shift`]'s settings: its rows' type and width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftParams {
    /// The rows' type.
    pub dtype: DType,
    /// The rows' width.
    pub hidden: usize,
}

impl ShiftParams {
    /// What a sequence keeps: its last row, the one before its next.
    pub fn state(&self) -> RowsParams {
        RowsParams {
            tensors: vec![RowTensor {
                dtype: self.dtype,
                width: self.hidden,
            }],
            window: NonZeroUsize::new(2),
        }
    }
}

impl Describe for Shift {
    type Description = ShiftSpec;
}

/// Each row's output is a product over its own row and the one before it in its sequence, which its state keeps.
impl<B: ExactLinear<Q>, Q: QuantFormat> ExactPiece<B, Q> for Shift {}

/// Compared with another rank's by its name alone: it has no setting but its matrix's name.
impl Compared for Shift {
    const PIECE: &'static str = "shift";

    fn compared(_: &ShiftSpec) -> Value {
        Value::Null
    }
}

impl Named for ShiftSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let name = match under {
            Some(under) => format!("{under}.{}", self.projection),
            None => self.projection.clone(),
        };
        vec![name]
    }
}

impl<B: Linear<Q> + CopyRows, Q: QuantFormat> TokenMixer<B, Q> for Shift {
    type Params = ShiftParams;
    type State = Rows;
    type Weights = B::Matrix;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&ShiftParams, &B::Matrix),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    /// One state, its own, which it writes; no values of the step.
    fn check(
        params: &ShiftParams,
        _: &B::Matrix,
        states: &[(&RowsParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        mixers::passes_nothing(passing)?;
        match states {
            [(state, Effect::Writes)] if **state == params.state() => Ok(()),
            [_] => Err(Error::contract(ShiftError::Access)),
            _ => Err(Error::contract(ShiftError::States {
                count: states.len(),
            })),
        }
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &ShiftParams,
        (matrix, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Rows>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (dtype, hidden) = (params.dtype, params.hidden);
        let width = hidden * dtype.size_bytes();
        let row = |buffer, start| CacheRows {
            buffer,
            start,
            rows: 1,
        };
        let states = mixers::one_use_mut(states)?;

        // A zero row, if a sequence has kept none: one at its first row.
        let zero = if states.iter().any(|held| held.kept.rows() == 0) {
            Some(backend.alloc(&TensorDesc::new(dtype, [1, hidden]))?)
        } else {
            None
        };

        // Each sequence's rows, in order, each followed by the one before it; and each sequence's rows written to its state.
        let total: usize = states.iter().map(|held| held.at.rows).sum();
        let mut pairs = Vec::with_capacity(2 * total);
        let mut start = 0;
        for held in states {
            let rows = held.at.rows;
            let mut written = held.reborrow().into_written(backend, batch)?;
            let (kept, next) = written
                .pop()
                .ok_or_else(|| Error::contract(ShiftError::Missing))?;
            let step = CacheRows {
                buffer: x,
                start,
                rows,
            };
            backend.copy_rows(batch, width, &[step], next)?;

            // Before the step's first row: the last row the sequence kept, or zero before its first of all.
            let last = kept.into_iter().rev().find(|kept| kept.rows > 0);
            let before = (last.map(|kept| (kept.buffer, kept.start + kept.rows - 1)))
                .or_else(|| zero.as_ref().map(|zero| (zero, 0)));
            let (before, place) = before.ok_or_else(|| Error::contract(ShiftError::Empty))?;
            for at in start..start + rows {
                pairs.push(row(x, at));
                pairs.push(if at == start {
                    row(before, place)
                } else {
                    row(x, at - 1)
                });
            }
            start += rows;
        }

        // One product over the pairs, as `[rows, 2·hidden]`.
        let mut joined = backend.alloc_unset(&TensorDesc::new(dtype, [start, 2 * hidden]))?;
        backend.copy_rows(batch, width, &pairs, &mut joined)?;
        backend.matmul(batch, dtype, WeightArithmetic::Stored, matrix, &joined, out)
    }
}

impl<B: Linear<Q> + CopyRows, Q: QuantFormat> LoadTokenMixer<B, Q, Shift> for ShiftSpec {
    /// Its own, if its run writes one; it reads no other's.
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<RowsParams>> {
        match uses {
            [one] if one.effect == Effect::Writes => Ok(vec![params(cx).state()]),
            _ => Err(Error::contract(ShiftError::Uses {
                uses: uses.to_vec(),
            })),
        }
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(ShiftParams, B::Matrix)> {
        let params = params(cx);
        let [projection] = <[String; 1]>::try_from(self.names(Some(name))).expect("one name");
        let matrix = cx
            .loader
            .matrix(&projection, params.hidden, 2 * params.hidden)?;
        Ok((params, matrix))
    }
}

/// A shift's settings, of the rows the model loads.
fn params<B: Backend, Q, T>(cx: &LoadCx<'_, B, Q, T>) -> ShiftParams {
    ShiftParams {
        dtype: cx.dtype,
        hidden: cx.hidden,
    }
}
