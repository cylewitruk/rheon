//! A piece on another device, described.

use std::{fmt, sync::Arc};

use rheon_core::{
    Backend, DType, QuantFormat, ReadBack, RecordArithmetic, Result, TableRows, TensorSource,
    ir::StateUse,
};
use rheon_decoder::{
    DraftJoin, Embeds, Ends, Feed, Halves, JoinKind, Scores, TokenPart,
    spec::{
        Compared, Desc, Describe, DescribesEnds, FeedChoice, JoinChoice, LoadCx, LoadEmbeds,
        LoadEnds, LoadFeed, LoadJoin, LoadJoinShortcut, LoadScores, LoadShortcut, LoadTokenMixer,
        LoadTokens, Named, NamedJoin, NamedShortcut, OpenTables, StateParamsOf, TokensChoice,
        Value, WhichEnds, tree,
    },
};
use rheon_devices::{Opens, VisitDevices};
use rheon_layers::{base::CopyRows, residual::ResidualKind};
use rheon_mixers::TokenMixer;
use rheon_states::State;
use rheon_topology::{Device, DeviceRef, InMemory};

use crate::{Carry, Crossing, Elsewhere, ElsewhereParams, StateParams};

/// The piece that `piece` describes, on `device`.
#[derive(Clone)]
pub struct OnDevice<D, P> {
    /// The device.
    pub device: DeviceRef<D>,
    /// The piece's description.
    pub piece: P,
}

impl<D, P: PartialEq> PartialEq for OnDevice<D, P> {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device && self.piece == other.piece
    }
}

impl<D, P: fmt::Debug> fmt::Debug for OnDevice<D, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnDevice")
            .field("device", &self.device)
            .field("piece", &self.piece)
            .finish()
    }
}

/// Says on which device a piece runs.
pub trait Beside: Named + Sized {
    /// It, on `device` of the model's host: the model's own, or another beside it.
    ///
    /// One whose driver only names it isn't one:
    ///
    /// ```compile_fail,E0277
    /// use rheon_elsewhere::Beside;
    /// use rheon_topology::{Device, Driver, InMemory};
    ///
    /// #[derive(Clone)]
    /// struct Named;
    ///
    /// impl Driver for Named {
    ///     const NAME: &'static str = "named";
    /// }
    ///
    /// fn there(npu: &Device<Named, InMemory>) {
    ///     ().on(npu);
    /// }
    /// ```
    fn on<D: Opens>(self, device: &Device<D, InMemory>) -> OnDevice<D, Self> {
        OnDevice {
            device: device.reference(),
            piece: self,
        }
    }
}

impl<P: Named> Beside for P {}

impl<D: Opens, P: Describe, H: 'static> Describe for Elsewhere<D, P, H> {
    type Description = OnDevice<D, Desc<P>>;
}

/// Its feed's.
impl<D: Opens, F: FeedChoice, H: 'static> FeedChoice for Elsewhere<D, F, H> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        F::arithmetic(&desc.piece)
    }
}

/// Its part's, whichever that is of the rows that the host gathers, on the same device.
impl<D: Opens, P: TokensChoice, H: 'static> TokensChoice for Elsewhere<D, P, H> {
    const TABLES: bool = P::TABLES;
    type Part<R: TableRows> = Elsewhere<D, P::Part<R>, H>;
}

/// Its piece's, and its device, before those that its piece names.
impl<D: Opens, P: Named> Named for OnDevice<D, P> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.piece.names(under)
    }

    fn tables(&self, under: Option<&str>) -> Vec<String> {
        self.piece.tables(under)
    }

    fn devices(&self, visit: &mut impl VisitDevices) -> Result<()> {
        visit.device(&self.device)?;
        self.piece.devices(visit)
    }
}

/// Its join's.
impl<D: Opens, J: JoinChoice, H: 'static> JoinChoice for Elsewhere<D, J, H> {
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic {
        J::arithmetic(&desc.piece)
    }
}

/// Its join's: the residual of the layer that guesses is on the model's device.
impl<D: Opens, P: NamedJoin> NamedJoin for OnDevice<D, P> {
    fn entry_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        self.piece.entry_names(trunk, under)
    }

    fn last_names<S: NamedShortcut>(&self, trunk: &S, under: Option<&str>) -> Vec<String> {
        self.piece.last_names(trunk, under)
    }
}

/// Its ends', or its half's.
impl<D: Opens, P: DescribesEnds> DescribesEnds for OnDevice<D, P> {
    fn vocab(&self) -> usize {
        self.piece.vocab()
    }

    fn check(&self, which: WhichEnds, dtype: DType) -> Result<()> {
        self.piece.check(which, dtype)
    }

    fn names_of(&self, which: WhichEnds, under: Option<&str>) -> Vec<String> {
        self.piece.names_of(which, under)
    }

    fn stored_rows<Q: QuantFormat>(
        &self,
        which: WhichEnds,
        format: &Q,
        source: &impl TensorSource,
        prefix: Option<&str>,
        hidden: usize,
    ) -> Result<Option<DType>> {
        self.piece
            .stored_rows(which, format, source, prefix, hidden)
    }
}

impl<D: Opens, P: DescribesEnds> OnDevice<D, P> {
    /// It, making the rows of tokens alone, and the head that `head` describes beside it, for [`Apart`](rheon_decoder::Apart).
    pub const fn with_head<S>(self, head: S) -> Halves<Self, S> {
        Halves {
            embedding: self,
            head,
        }
    }
}

/// As its piece: where that runs is each rank's own.
impl<D: Opens, P: Compared, H: 'static> Compared for Elsewhere<D, P, H> {
    const PIECE: &'static str = P::PIECE;

    fn compared(desc: &OnDevice<D, Desc<P>>) -> Value {
        P::compared(&desc.piece)
    }

    fn tree(desc: &OnDevice<D, Desc<P>>) -> Value {
        tree::<P>(&desc.piece)
    }
}

/// A piece's settings `S` and weights `W`, loaded on another device.
type Loaded<B, C, H, S, W> = (ElsewhereParams<B, C, H, S>, W);

impl<D: Opens, P> OnDevice<D, P> {
    /// What `load` loads of the piece on its device: its weights, and its settings with the way there. One way leads there for all of the
    /// parts that are there.
    fn loaded<B, Q, T, H, S, W>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        load: impl FnOnce(&P, &mut LoadCx<'_, D::Backend, Q, T>) -> Result<(S, W)>,
    ) -> Result<Loaded<B, D::Backend, H, S, W>>
    where
        B: ReadBack + CopyRows,
        D: Opens<Backend: ReadBack>,
        H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    {
        let crossing = cx.way(&self.device, |here, there| {
            Crossing::<B, D::Backend, H>::new(Arc::clone(here), there)
        })?;
        let (inner, weights) = cx.on(&self.device, |there| load(&self.piece, there))?;
        Ok((ElsewhereParams::new(&self.device, crossing, inner), weights))
    }
}

/// Its mixer's, loaded on its device.
impl<B, Q, D, M, H, P> LoadTokenMixer<B, Q, Elsewhere<D, M, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    M: TokenMixer<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadTokenMixer<D::Backend, Q, M>,
{
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
        uses: &[StateUse],
    ) -> Result<Vec<StateParamsOf<Elsewhere<D, M, H>, B, Q>>> {
        let backend = cx.backend(&self.device)?;
        let states = cx.on(&self.device, |there| self.piece.states(there, uses))?;
        let on_device = |inner| StateParams::new(&self.device, &backend, inner);
        Ok(states.into_iter().map(on_device).collect())
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, M::Params>, M::Weights)> {
        self.loaded(cx, |mixer, there| mixer.load(there, name))
    }
}

/// Its feed's, loaded on its device.
impl<B, Q, D, F, H, P> LoadFeed<B, Q, Elsewhere<D, F, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    F: Feed<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadFeed<D::Backend, Q, F>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, F::Params>, F::Weights)> {
        self.loaded(cx, |feed, there| feed.load(there, name))
    }
}

/// Its part's, loaded on its device. The host gathers its tables' rows as it does for a part on the model's.
impl<B, Q, D, U, H, R, P> LoadTokens<B, Q, Elsewhere<D, U, H>, R> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    U: TokenPart<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    R: TableRows,
    P: LoadTokens<D::Backend, Q, U, R>,
{
    fn state<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, B, Q, T>,
    ) -> Result<StateParams<D::Backend, <U::State as State<D::Backend>>::Params>> {
        let backend = cx.backend(&self.device)?;
        let inner = cx.on(&self.device, |there| self.piece.state(there))?;
        Ok(StateParams::new(&self.device, &backend, inner))
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
        open: &impl OpenTables<Rows = R>,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, U::Params>, U::Weights)> {
        self.loaded(cx, |part, there| part.load(there, name, open))
    }
}

/// Its ends', loaded on its device.
impl<B, Q, D, E, H, P> LoadEnds<B, Q, Elsewhere<D, E, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    E: Ends<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadEnds<D::Backend, Q, E>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, E::Params>, E::Weights)> {
        self.loaded(cx, |ends, there| ends.load(there, prefix))
    }
}

/// Its embedding, alone.
impl<B, Q, D, E, H, P> LoadEmbeds<B, Q, Elsewhere<D, E, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    E: Embeds<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadEmbeds<D::Backend, Q, E>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, E::Params>, E::Weights)> {
        self.loaded(cx, |embedding, there| embedding.load(there, prefix))
    }
}

/// Its head, alone.
impl<B, Q, D, S, H, P> LoadScores<B, Q, Elsewhere<D, S, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    S: Scores<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadScores<D::Backend, Q, S>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        prefix: Option<&str>,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, S::Params>, S::Weights)> {
        self.loaded(cx, |head, there| head.load(there, prefix))
    }
}

/// Its join's, loaded on its device.
impl<B, Q, D, J, H, P> LoadJoin<B, Q, Elsewhere<D, J, H>> for OnDevice<D, P>
where
    B: ReadBack + CopyRows,
    Q: QuantFormat,
    D: Opens<Backend: ReadBack>,
    J: DraftJoin<D::Backend, Q>,
    H: Carry<B, D::Backend> + Carry<D::Backend, B>,
    P: LoadJoin<D::Backend, Q, J>,
{
    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<(ElsewhereParams<B, D::Backend, H, J::Params>, J::Weights)> {
        self.loaded(cx, |join, there| join.load(there, name))
    }
}

/// Its join's, on the model's device.
impl<B, Q, D, J, H, K, P> LoadJoinShortcut<B, Q, Elsewhere<D, J, H>, K> for OnDevice<D, P>
where
    B: Backend,
    Q: QuantFormat,
    D: Opens,
    J: JoinKind,
    H: 'static,
    K: ResidualKind,
    P: LoadJoinShortcut<B, Q, J, K>,
{
    fn params<S: LoadShortcut<B, Q, K>>(
        &self,
        trunk: &S,
        dtype: DType,
        hidden: usize,
    ) -> <J::Shortcut<K> as ResidualKind>::Params {
        self.piece.params(trunk, dtype, hidden)
    }

    fn entry<S: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &S,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<<J::Shortcut<K> as ResidualKind>::Weights<B>> {
        self.piece.entry(trunk, cx, name)
    }

    fn last<S: LoadShortcut<B, Q, K>, T: TensorSource>(
        &self,
        trunk: &S,
        cx: &mut LoadCx<'_, B, Q, T>,
        name: &str,
    ) -> Result<<J::Shortcut<K> as ResidualKind>::Last<B>> {
        self.piece.last(trunk, cx, name)
    }
}
