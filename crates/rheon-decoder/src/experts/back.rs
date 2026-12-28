//! Frozen resident experts during an adapter update.

use rheon_core::{
    Backend, Boundary, DType, Error, Experts, Picks, Priority, QuantFormat, Queue, Result,
    SequenceState, TensorDesc,
    capability::ResidentStore,
    ir::{Back, Backward, Bindings, Block, Bound, StepPlan, ValueId, Wiring},
    lower::{Captures, LowerCx},
};
use rheon_layers::{
    base::{Add, CopyRows, copy_gradient},
    moe::{
        ExpertBackward, MoeCombine, RouterBackward, RoutesBack, RunsExpertsBack, RunsRouted,
        boundary_at, moe_block_back, request,
    },
};

use super::{ExpertError, ExpertPart, NoExperts, Routed, none};

/// The backward of a decoder's routed part. An inference-only part is insufficient.
///
/// ```compile_fail,E0277
/// use rheon_core::{Backend, QuantFormat};
/// use rheon_decoder::{ExpertPart, ExpertPartBack};
///
/// fn train<B: Backend, Q: QuantFormat, E: ExpertPartBack<B, Q>>() {}
/// fn infer<B: Backend, Q: QuantFormat, E: ExpertPart<B, Q>>() {
///     train::<B, Q, E>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot walk a backward through experts on `{B}`",
    label = "training needs `ExpertPartBack<{B}, {Q}>`"
)]
pub trait ExpertPartBack<B: Backend, Q: QuantFormat>: ExpertPart<B, Q> {
    /// Whether this part lowers a backward of the forward block.
    fn owns_back(&self, block: &Block) -> bool;

    /// Captures a route the forward lands on its host.
    fn training_land<C: Queue<B>>(
        &self,
        backend: &B,
        at: &mut Boundary<'_, B, C>,
        cut: (&StepPlan<B>, usize),
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()>;

    /// Captures routes that ran on the device and are needed in the backward.
    fn finish_forward(
        &self,
        backend: &B,
        plan: &StepPlan<B>,
        backward: &Backward<B>,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()>;

    /// Encodes one router or expert backward.
    fn lower_back<T: SequenceState>(
        &self,
        backend: &B,
        back: &Back,
        wiring: &Wiring,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()>;
}

impl<B: Backend, Q: QuantFormat> ExpertPartBack<B, Q> for NoExperts {
    fn owns_back(&self, _: &Block) -> bool {
        false
    }

    fn training_land<C: Queue<B>>(
        &self,
        _: &B,
        at: &mut Boundary<'_, B, C>,
        _: (&StepPlan<B>, usize),
        _: &mut Bindings<B>,
        _: &mut Captures<B>,
    ) -> Result<()> {
        at.wait()
    }

    fn finish_forward(
        &self,
        _: &B,
        _: &StepPlan<B>,
        _: &Backward<B>,
        _: &mut Bindings<B>,
        _: &mut Captures<B>,
    ) -> Result<()> {
        Ok(())
    }

    fn lower_back<T: SequenceState>(
        &self,
        _: &B,
        _: &Back,
        _: &Wiring,
        _: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        Err(none())
    }
}

impl<B, Q, X, R, S, D> ExpertPartBack<B, Q> for Routed<B, X, R, S, D>
where
    B: MoeCombine + Add + CopyRows,
    Q: QuantFormat,
    X: Experts<By: RunsExpertsBack<B, X>>,
    R: RoutesBack<B, Params: Send + Sync, Weights: Send + Sync>,
    S: ResidentStore<B> + 'static,
    D: RunsRouted<B, X, R>,
{
    fn owns_back(&self, block: &Block) -> bool {
        matches!(block, Block::Router { .. } | Block::Moe { .. })
    }

    fn training_land<C: Queue<B>>(
        &self,
        backend: &B,
        at: &mut Boundary<'_, B, C>,
        (plan, stage): (&StepPlan<B>, usize),
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        if let Some(forward) = stage.checked_sub(1)
            && let Some(boundary) = boundary_at(plan, forward)
        {
            let weights = self.router_of(boundary.layer)?;
            return self
                .parts(backend)
                .land_with(at, &boundary, values, |route, tokens| {
                    if !captures.reads_stage(forward) {
                        return R::land(backend, &self.route, weights, route, tokens);
                    }
                    let (landed, tape) =
                        R::land_training(backend, &self.route, weights, route, tokens)?;
                    if let Some(tape) = tape {
                        captures.put_route(forward, tape)?;
                    }
                    Ok(landed)
                });
        }
        at.wait()
    }

    fn finish_forward(
        &self,
        backend: &B,
        plan: &StepPlan<B>,
        backward: &Backward<B>,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        for &(value, _) in &backward.saved {
            let Some(forward) = plan.producer(value) else {
                continue;
            };
            let Block::Router { layer, .. } = plan.stages()[forward].block else {
                continue;
            };
            if values.route(value).is_ok() {
                continue;
            }
            let route = values.device_route(value)?;
            let weights = self.router_of(layer)?;
            // A route that stays on the device contains the completed picks.
            let (landed, tape) = R::land_training(backend, &self.route, weights, route, None)?;
            if let Some(tape) = tape {
                captures.put_route(forward, tape)?;
            }
            values.bind(value, Bound::Route(landed))?;
        }
        Ok(())
    }

    fn lower_back<T: SequenceState>(
        &self,
        backend: &B,
        back: &Back,
        wiring: &Wiring,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let dy = cx.values.buffer(operand(wiring.gradients[0], "seed")?)?;
        let x = cx.values.buffer(operand(wiring.inputs[0], "input")?)?;
        match &back.of {
            Block::Router { layer, .. } => {
                let forward = back.forward.ok_or_else(|| missing("forward router"))?;
                let Some(output) = wiring.contributions[0] else {
                    return Ok(());
                };
                let route = cx.values.route(operand(wiring.outputs[0], "picks")?)?;
                let tape = cx
                    .captures
                    .as_mut()
                    .and_then(|kept| kept.take_route(forward));
                let a = R::rows(&self.route);
                let mut dx = backend
                    .alloc_unset(&TensorDesc::new(DType::F32, [route.rows.len(), a.width]))?;
                let gradient = RouterBackward {
                    route,
                    x,
                    dy,
                    dx: &mut dx,
                    tape: tape.as_ref(),
                };
                R::backward(
                    backend,
                    cx.batch,
                    &self.route,
                    self.router_of(*layer)?,
                    gradient,
                )?;
                cx.values.bind(output, Bound::Buffer(dx))
            }
            Block::Moe {
                layer,
                arithmetic,
                shared,
            } => {
                let route = cx.values.route(operand(wiring.inputs[1], "picks")?)?;
                let records = self.catalog.layer(*layer)?;
                let a = <X::Kind as rheon_core::Expert>::activations(records.params());
                let alloc = |id: Option<ValueId>, desc| {
                    id.map(|id| backend.alloc_unset(&desc).map(|buf| (id, buf)))
                        .transpose()
                };
                let mut dx = alloc(
                    wiring.contributions[0],
                    TensorDesc::new(DType::F32, [route.rows.len(), a.width]),
                )?;
                let picks = route.rows.iter().map(|row| row.ids.len()).sum::<usize>();
                let mut dw = alloc(
                    wiring.contributions[1],
                    TensorDesc::new(DType::F32, [picks]),
                )?;
                if dx.is_some() || dw.is_some() {
                    route.validate()?;
                    let experts =
                        request(&self.store, *layer, &Picks::all(route), Priority::Demand)?;
                    let outputs = ExpertBackward {
                        listed: back
                            .forward
                            .is_some_and(|forward| {
                                cx.captures.as_ref().is_some_and(|c| c.was_listed(forward))
                            })
                            .then_some(route),
                        x,
                        dy,
                        inputs: dx.as_mut().map(|(_, buf)| buf),
                        weights: dw.as_mut().map(|(_, buf)| buf),
                    };
                    moe_block_back::<B, X>(
                        backend,
                        cx.batch,
                        records.params(),
                        records,
                        arithmetic,
                        route,
                        experts,
                        outputs,
                    )?;
                }
                let branch = if *shared {
                    wiring.contributions[2]
                        .map(|id| copy_gradient(backend, cx.batch, dy).map(|buf| (id, buf)))
                        .transpose()?
                } else {
                    None
                };
                for (id, buffer) in [dx, dw, branch].into_iter().flatten() {
                    cx.values.bind(id, Bound::Buffer(buffer))?;
                }
                Ok(())
            }
            _ => Err(missing("expert block")),
        }
    }
}

fn missing(operand: &'static str) -> Error {
    Error::contract(ExpertError::Backward(operand))
}

fn operand(value: Option<ValueId>, name: &'static str) -> Result<ValueId> {
    value.ok_or_else(|| missing(name))
}
