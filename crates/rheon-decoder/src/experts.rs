use std::{collections::BTreeMap, fmt, sync::Arc};

mod back;
pub use back::ExpertPartBack;

use crate::DecoderError;
use rheon_core::{
    Activations, Backend, Error, Expert as _, ExpertCatalog, ExpertStore, Experts, NoExpert,
    QuantFormat, Queue, Result, SequenceState, Set, TensorDesc,
    ir::{Bindings, Block, Bound, Stage, StepPlan},
    lower::LowerCx,
    sequence::{Boundary, Cut},
};
use rheon_layers::{
    base::Add,
    moe::{MoeCombine, OnHost, RouteBoundary, RoutedParts, Routes, RunsExperts, RunsRouted},
};

/// Expert catalog and routing requirements of the decoder.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// A routed backward is missing a saved operand or landing.
    #[error("missing {0} for routed backward")]
    Backward(&'static str),
    /// This decoder has no experts.
    #[error("a decoder without experts")]
    NoExperts,
    /// The layer has no router.
    #[error("layer {layer} has no router")]
    Router {
        /// Layer index.
        layer: u16,
    },
    /// The experts expect different activation rows.
    #[error("layer {layer}'s experts take rows of {own:?}, not {rows:?}")]
    Activations {
        /// Layer index.
        layer: u16,
        /// Local settings.
        own: Activations,
        /// Row width and element type.
        rows: Activations,
    },
    /// The router expects different rows.
    #[error("a router of rows of {read:?}, not {rows:?}")]
    RouterRows {
        /// Router input layout.
        read: Activations,
        /// Row width and element type.
        rows: Activations,
    },
    /// The declared router input disagrees with its weights.
    #[error("layer {layer}'s router reads rows of {read:?}, not the {declared:?} its model says")]
    Declared {
        /// Layer index.
        layer: u16,
        /// Router input layout.
        read: Activations,
        /// Model declaration.
        declared: Option<Activations>,
    },
}

/// The routed experts of a [`Decoder`](crate::Decoder), whose matrices are in format `Q`: [`NoExperts`], or [`Routed`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` aren't experts of a decoder on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `ExpertPart<{B}, {Q}>`"
)]
pub trait ExpertPart<B: Backend, Q: QuantFormat>: Send + Sync + 'static {
    /// The experts.
    type Set: Experts;
    /// Whether their routers read the rows' tokens.
    const TOKENS: bool;

    /// Their catalog, if there are any.
    fn catalog(&self) -> Option<&ExpertCatalog<Self::Set>>;

    /// Whether it has the router and experts of layer `layer`, for `rows`. Asked when a model is made.
    fn check(&self, layer: u16, rows: Activations) -> Result<()>;

    /// Whether it lowers `block`: a router, a block of experts, or the sum of theirs and a feed's beside them.
    fn owns(&self, block: &Block) -> bool;

    /// Encodes `stage`, which it [owns](Self::owns), whose output is `rows`.
    fn lower<T: SequenceState>(
        &self,
        backend: &B,
        rows: &TensorDesc,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()>;

    /// Where `plan` is cut after its routers, and the routes that land on the host there, in order.
    fn cuts(&self, backend: &B, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>);

    /// Lands the route of `boundary` on the host.
    fn land<U: Queue<B>>(
        &self,
        backend: &B,
        at: &mut Boundary<'_, B, U>,
        boundary: &RouteBoundary,
        values: &mut Bindings<B>,
    ) -> Result<()>;
}

/// A decoder without routed experts.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoExperts;

fn none() -> Error {
    Error::request(ExpertError::NoExperts)
}

impl<B: Backend, Q: QuantFormat> ExpertPart<B, Q> for NoExperts {
    type Set = Set<NoExpert, Q, ()>;
    const TOKENS: bool = false;

    fn catalog(&self) -> Option<&ExpertCatalog<Self::Set>> {
        None
    }

    fn check(&self, _: u16, _: Activations) -> Result<()> {
        Err(none())
    }

    fn owns(&self, _: &Block) -> bool {
        false
    }

    fn lower<T: SequenceState>(
        &self,
        _: &B,
        _: &TensorDesc,
        _: &Stage,
        _: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        Err(none())
    }

    fn cuts(&self, _: &B, _: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>) {
        (Vec::new(), Vec::new())
    }

    fn land<U: Queue<B>>(
        &self,
        _: &B,
        at: &mut Boundary<'_, B, U>,
        _: &RouteBoundary,
        _: &mut Bindings<B>,
    ) -> Result<()> {
        at.wait()
    }
}

/// Routed experts `X` in a catalog, loaded from store `S`, routed by `R` with a router for each layer that has experts, and run as `X`
/// says, or by `D` from routes that stay on the device.
pub struct Routed<B: Backend, X: Experts, R: Routes<B>, S, D = OnHost> {
    /// Where each expert's matrices are.
    pub catalog: Arc<ExpertCatalog<X>>,
    /// Where they are loaded from.
    pub store: S,
    /// Settings of the routing.
    pub route: R::Params,
    /// Each layer's router.
    pub routers: BTreeMap<u16, R::Weights>,
    /// How experts run from a route on the device.
    pub routed: D,
}

impl<B: Backend, X: Experts, R: Routes<B>, S, D> fmt::Debug for Routed<B, X, R, S, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Routed")
            .field("catalog", &self.catalog)
            .field("route", &self.route)
            .field("routers", &self.routers.keys())
            .finish_non_exhaustive()
    }
}

impl<B: Backend, X: Experts, R: Routes<B>, S, D> Routed<B, X, R, S, D> {
    fn parts<'a>(&'a self, backend: &'a B) -> RoutedParts<'a, B, X, R, S, D> {
        RoutedParts {
            backend,
            catalog: &self.catalog,
            store: &self.store,
            route: &self.route,
            routed: &self.routed,
        }
    }

    fn router_of(&self, layer: u16) -> Result<&R::Weights> {
        (self.routers.get(&layer)).ok_or_else(|| Error::request(ExpertError::Router { layer }))
    }
}

impl<B, Q, X, R, S, D> ExpertPart<B, Q> for Routed<B, X, R, S, D>
where
    B: MoeCombine + Add,
    Q: QuantFormat,
    X: Experts<By: RunsExperts<B, X>>,
    R: Routes<B, Params: Send + Sync, Weights: Send + Sync>,
    S: ExpertStore<B> + Send + Sync + 'static,
    D: RunsRouted<B, X, R>,
{
    type Set = X;
    const TOKENS: bool = R::TOKENS;

    fn catalog(&self) -> Option<&ExpertCatalog<X>> {
        Some(&self.catalog)
    }

    fn check(&self, layer: u16, rows: Activations) -> Result<()> {
        let own = X::Kind::activations(self.catalog.layer(layer)?.params());
        if own != rows {
            return Err(Error::mismatch(ExpertError::Activations {
                layer,
                own,
                rows,
            }));
        }
        let read = R::rows(&self.route);
        if read != rows {
            return Err(Error::mismatch(ExpertError::RouterRows { read, rows }));
        }
        self.router_of(layer).map(|_| ())
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Router { .. } | Block::Moe { .. } | Block::Add)
    }

    fn lower<T: SequenceState>(
        &self,
        backend: &B,
        rows: &TensorDesc,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let parts = self.parts(backend);
        match &stage.block {
            Block::Router {
                layer,
                rows: declared,
                ..
            } => {
                // What its model says the router reads, as a guesser is told, is what it reads: by type, not bytes alone.
                let read = R::rows(&self.route);
                if declared.is_some_and(|declared| declared != read) {
                    return Err(Error::contract(ExpertError::Declared {
                        layer: *layer,
                        read,
                        declared: *declared,
                    }));
                }
                let count = rows.shape.first().copied().unwrap_or(0);
                parts.router(self.router_of(*layer)?, count, stage, cx)
            }
            Block::Moe {
                layer, arithmetic, ..
            } => {
                let out = backend.alloc(rows)?;
                parts.moe::<X::By, T>((*layer, arithmetic), out, stage, cx)
            }
            Block::Add => {
                let mut out = backend.alloc_unset(rows)?;
                let v = &*cx.values;
                let (x, y) = (v.buffer(stage.inputs[0])?, v.buffer(stage.inputs[1])?);
                backend.add(cx.batch, rows.dtype, x, y, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            block => Err(Error::capability(DecoderError::Block {
                block: block.name(),
            })),
        }
    }

    fn cuts(&self, backend: &B, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>) {
        self.parts(backend).cuts(plan)
    }

    fn land<U: Queue<B>>(
        &self,
        backend: &B,
        at: &mut Boundary<'_, B, U>,
        boundary: &RouteBoundary,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let weights = self.router_of(boundary.layer)?;
        self.parts(backend).land(at, boundary, weights, values)
    }
}
