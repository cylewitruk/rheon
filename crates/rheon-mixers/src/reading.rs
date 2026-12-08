//! Which rows each row reads, and how.

use std::{fmt, num::NonZeroUsize};

use rheon_core::{Backend, QuantFormat, Result, ir::Effect};
use rheon_layers_attn::{Attend, AttendParams, Combining, Sources};
use rheon_layers_base::{SlotVisit, Term};
use rheon_states::{Held, State};

use crate::{Keys, KeysCx};

/// Which rows each row of [`Attention`](crate::Attention) reads: by [`Sources`], fixed by place, or by an index.
pub trait Reading<B: Backend, Q: QuantFormat>: 'static {
    /// Settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer keeps.
    type Weights: Send + Sync;
    /// What is kept, with the keys' state `K`.
    type State<K: State<B>>: State<B>;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in a layer of `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Rows that a row reads at most, through itself; all, if there is none.
    fn window(params: &Self::Params) -> Option<NonZeroUsize>;

    /// Whether a row reads rows of its own step.
    fn read_the_step(params: &Self::Params) -> bool;

    /// The keys' settings, of the state's.
    fn keys_state<K: State<B>>(state: &<Self::State<K> as State<B>>::Params) -> &K::Params;

    /// Whether a layer of heads `attend` fits a state with settings `state`, which it uses as `effect` says, besides what the keys
    /// check.
    fn check<K: State<B>>(
        attend: &AttendParams,
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<Self::State<K> as State<B>>::Params,
        effect: Effect,
    ) -> Result<()>;

    /// Encodes what the heads read, into `out`, of the rows of `x`, with weights and terms `layer`. `make` makes the queries, and
    /// what the output needs of them, of the keys' states.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn read<K: Keys<B, Q>, T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        params: &Self::Params,
        layer: (&Self::Weights, &Self::Terms<&T::Record>),
        combining: &Combining<'_, B>,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State<K::State>>],
        make: impl FnOnce(
            &mut B::Batch,
            &mut [Held<'_, B, K::State>],
        ) -> Result<(B::Buffer, K::Carried)>,
        out: &mut B::Buffer,
    ) -> Result<K::Carried>;
}

/// Rows fixed by place. The state is the keys' own.
impl<B, Q, S> Reading<B, Q> for S
where
    B: Attend<S>,
    Q: QuantFormat,
    S: Sources,
{
    type Params = S::Params;
    type Weights = ();
    type State<K: State<B>> = K;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, (): &(), (): &()) -> Result<()> {
        Ok(())
    }

    fn window(params: &S::Params) -> Option<NonZeroUsize> {
        S::window(params)
    }

    fn read_the_step(params: &S::Params) -> bool {
        S::read_the_step(params)
    }

    fn keys_state<K: State<B>>(state: &K::Params) -> &K::Params {
        state
    }

    fn check<K: State<B>>(
        _: &AttendParams,
        _: &S::Params,
        (): &(),
        _: &K::Params,
        _: Effect,
    ) -> Result<()> {
        Ok(())
    }

    fn read<K: Keys<B, Q>, T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        params: &S::Params,
        _: (&(), &()),
        combining: &Combining<'_, B>,
        _: &B::Buffer,
        states: &mut [Held<'_, B, K::State>],
        make: impl FnOnce(
            &mut B::Batch,
            &mut [Held<'_, B, K::State>],
        ) -> Result<(B::Buffer, K::Carried)>,
        out: &mut B::Buffer,
    ) -> Result<K::Carried> {
        let (queries, carried) = make(batch, states)?;
        let keyed = K::keyed(states)?;
        let backend = cx.backend;
        backend.attend(batch, cx.params, params, combining, &queries, &keyed, out)?;
        Ok(carried)
    }
}

/// A [`Reading`] that names its terms' slots, for term files.
pub trait ReadingSlots<B: Backend, Q: QuantFormat>: Reading<B, Q> {
    /// Visits each of `terms`' slots that a layer of `weights` has, by name.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

/// None.
impl<B, Q, S> ReadingSlots<B, Q> for S
where
    B: Attend<S>,
    Q: QuantFormat,
    S: Sources,
{
    fn slots<R: Send + Sync>((): &(), (): &mut (), _: &mut impl SlotVisit<R>) -> Result<()> {
        Ok(())
    }
}
