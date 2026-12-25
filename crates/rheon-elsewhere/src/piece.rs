//! A piece that runs on another device.

mod ends;
mod feed;
mod join;
mod mixer;
mod tokens;

use std::{array, fmt, marker::PhantomData, sync::Arc};

use rheon_core::{Backend, Error, QuantFormat, ReadBack, Result};
use rheon_decoder::ExactPiece;
use rheon_devices::Opens;
use rheon_layers::base::CopyRows;
use rheon_topology::{DeviceId, DeviceRef};

use crate::{Carry, Crossing, Sent, StateParams, There, ThroughHost};

/// A part that can't run where it is said to.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ElsewhereError {
    /// It uses a state that another device keeps.
    #[error("a part on device {here} uses a state that device {there} keeps")]
    State {
        /// Where the part runs.
        here: String,
        /// Where the state is.
        there: String,
    },
    /// Its device has been ended.
    #[error("device {0} has ended, and what it keeps can't be gone on from")]
    Ended(String),
}

/// Piece `P` of a model on the device that `D` drives, beside the one that the model runs on: its weights are there, and its states if it
/// keeps any. What it reads crosses to it, and what it makes crosses back, as `H` carries them, while the model's batch waits. It runs with
/// no terms, and has no backward.
///
/// | Piece | Goes there | Comes back |
/// | ---- | ---- | ---- |
/// | [`TokenMixer`](rheon_mixers::TokenMixer) | Rows, and the values of the step that it reads | Rows, and the values that it writes |
/// | [`Feed`](rheon_decoder::Feed) | Rows | Rows |
/// | [`TokenPart`](rheon_decoder::TokenPart) | Streams, tokens, and rows that the host gathered | Streams |
/// | Its [`ids`](rheon_decoder::TokenPart::ids) | Tokens | Ids |
/// | [`Embeds`](rheon_decoder::Embeds) | Tokens | Rows |
/// | [`Scores`](rheon_decoder::Scores) | The rows to score | Scores |
/// | [`Ends`](rheon_decoder::Ends) | As both of those | |
/// | [`DraftJoin`](rheon_decoder::DraftJoin) | What it is fed of the trunk's rows, and the next tokens' embeddings | The layer that guesses' streams |
///
/// Two layers that share a state are on one device. In some layers only, it is an arm of [`Either`](rheon_mixers::Either).
///
/// A model of it doesn't train:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
/// use rheon_mixers::{Attention, TokenMixerBack};
///
/// fn trains<M: TokenMixerBack<Backend, Dense>>() {}
///
/// fn attention<D: Opens<Backend = Backend>>() {
///     trains::<Attention>();
///     trains::<Elsewhere<D, Attention>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{FeedBack, Gated};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
///
/// fn trains<F: FeedBack<Backend, Dense>>() {}
///
/// fn feed<D: Opens<Backend = Backend>>() {
///     trains::<Gated>();
///     trains::<Elsewhere<D, Gated>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{EndsStats, Table};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
///
/// fn trains<E: EndsStats<Backend, Dense>>() {}
///
/// fn ends<D: Opens<Backend = Backend>>() {
///     trains::<Table>();
///     trains::<Elsewhere<D, Table>>();
/// }
/// ```
///
/// Nor does it name slots for terms, so no term file is read for it, nor for the parts beside it:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{NGrams, TokenSlots};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
/// use rheon_mixers::Either;
///
/// fn slots<T: TokenSlots<Backend, Dense>>() {}
///
/// fn tokens<D: Opens<Backend = Backend>>() {
///     slots::<Either<NGrams, NGrams>>();
///     slots::<Either<NGrams, Elsewhere<D, NGrams>>>();
/// }
/// ```
///
/// A device doesn't run a piece whose ops its backend lacks:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ReadBack};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
/// use rheon_mixers::{Attention, TokenMixer};
///
/// fn runs<M: TokenMixer<Backend, Dense>>() {}
///
/// fn unable<D: Opens<Backend: ReadBack>>() {
///     runs::<Elsewhere<D, Attention>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ReadBack};
/// use rheon_decoder::{Feed, Gated};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
///
/// fn runs<F: Feed<Backend, Dense>>() {}
///
/// fn unable<D: Opens<Backend: ReadBack>>() {
///     runs::<Elsewhere<D, Gated>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ReadBack};
/// use rheon_decoder::{NGrams, TokenPart};
/// use rheon_devices::Opens;
/// use rheon_elsewhere::Elsewhere;
///
/// fn runs<T: TokenPart<Backend, Dense>>() {}
///
/// fn unable<D: Opens<Backend: ReadBack>>() {
///     runs::<Elsewhere<D, NGrams>>();
/// }
/// ```
pub struct Elsewhere<D, P, H = ThroughHost>(PhantomData<Kinds<D, P, H>>);

/// [`Elsewhere`]'s, as a type.
type Kinds<D, P, H> = fn() -> (D, P, H);

/// Settings of [`Elsewhere`]: those of its piece, `P`, the device, and the way there. Two are alike if they say the same of one device.
pub struct ElsewhereParams<B: Backend, C: Backend, H, P> {
    device: DeviceId,
    crossing: Arc<Crossing<B, C, H>>,
    /// The piece's.
    pub inner: P,
}

impl<B: Backend, C: Backend, H, P> ElsewhereParams<B, C, H, P> {
    /// Of a piece with settings `inner` on `device`, to which `crossing` leads.
    pub fn new<D: Opens<Backend = C>>(
        device: &DeviceRef<D>,
        crossing: Arc<Crossing<B, C, H>>,
        inner: P,
    ) -> Self {
        Self {
            device: device.id().clone(),
            crossing,
            inner,
        }
    }

    /// The settings of `state` as its device has them, which has to be the piece's.
    fn state<'s, S>(&self, state: &'s StateParams<C, S>) -> Result<&'s S> {
        if *state.device() == self.device {
            return Ok(&state.inner);
        }
        Err(Error::request(ElsewhereError::State {
            here: self.device.name(),
            there: state.device().name(),
        }))
    }
}

impl<B, C, H, P> ElsewhereParams<B, C, H, P>
where
    B: ReadBack + CopyRows,
    C: ReadBack,
    H: Carry<B, C> + Carry<C, B>,
{
    /// Records in `batch` that all of each of `sends` crosses, that what `record` records there runs on them, and that what it writes
    /// comes back into `out`.
    fn run<const N: usize>(
        &self,
        batch: &mut B::Batch,
        sends: [&B::Buffer; N],
        out: &mut B::Buffer,
        record: impl FnOnce(&C, &mut C::Batch, [&C::Buffer; N], &mut C::Buffer) -> Result<()>,
    ) -> Result<()> {
        let there = |there: There<'_, C>| {
            let [out] = there.out else {
                unreachable!("one buffer comes back");
            };
            let sent = array::from_fn(|at| &there.sent[at]);
            record(there.backend, there.batch, sent, out)?;
            Ok(Vec::new())
        };
        let sends = sends.map(Sent::whole);
        (self.crossing).cross(batch, &sends, &mut [out], there, |_| Ok(()))?;
        Ok(())
    }
}

impl<B: Backend, C: Backend, H, P: Clone> Clone for ElsewhereParams<B, C, H, P> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            crossing: Arc::clone(&self.crossing),
            inner: self.inner.clone(),
        }
    }
}

impl<B: Backend, C: Backend, H, P: PartialEq> PartialEq for ElsewhereParams<B, C, H, P> {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device && self.inner == other.inner
    }
}

impl<B: Backend, C: Backend, H, P: fmt::Debug> fmt::Debug for ElsewhereParams<B, C, H, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElsewhereParams")
            .field("device", &self.device)
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

/// Its piece's, on its device.
impl<B, Q, D, P, H> ExactPiece<B, Q> for Elsewhere<D, P, H>
where
    B: Backend,
    Q: QuantFormat,
    D: Opens,
    P: ExactPiece<D::Backend, Q>,
    H: 'static,
{
}
