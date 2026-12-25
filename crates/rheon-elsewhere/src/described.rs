//! A piece on another device, described.

use std::{fmt, sync::Arc};

use rheon_core::{QuantFormat, ReadBack, Result, TensorSource, ir::StateUse};
use rheon_decoder::spec::{
    Compared, Desc, Describe, LoadCx, LoadTokenMixer, Named, StateParamsOf, Value, tree,
};
use rheon_devices::{Opens, VisitDevices};
use rheon_layers::base::CopyRows;
use rheon_mixers::TokenMixer;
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

impl<D: Opens, M: Describe, H: 'static> Describe for Elsewhere<D, M, H> {
    type Description = OnDevice<D, Desc<M>>;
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

/// As its mixer: where that runs is each rank's own.
impl<D: Opens, M: Compared, H: 'static> Compared for Elsewhere<D, M, H> {
    const PIECE: &'static str = M::PIECE;

    fn compared(desc: &OnDevice<D, Desc<M>>) -> Value {
        M::compared(&desc.piece)
    }

    fn tree(desc: &OnDevice<D, Desc<M>>) -> Value {
        tree::<M>(&desc.piece)
    }
}

/// Its mixer's, loaded on its device. One way leads there for all of the layers that are there.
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
        let crossing = cx.way(&self.device, |here, there| {
            Crossing::<B, D::Backend, H>::new(Arc::clone(here), there)
        })?;
        let (inner, weights) = cx.on(&self.device, |there| self.piece.load(there, name))?;
        Ok((ElsewhereParams::new(&self.device, crossing, inner), weights))
    }
}
