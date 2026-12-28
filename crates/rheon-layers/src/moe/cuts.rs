//! Where a step is cut after a router, how its route lands on the host there, and the lowering of a router and its block of experts.

use rheon_core::{
    Backend, Completion as _, DeviceBuffer as _, Error, Expert as _, ExpertCatalog, ExpertStore,
    Experts, Lease, Picks, Priority, Queue, RecordArithmetic, Result, Routing, SequenceState,
    TensorDesc,
    ir::{Bindings, Block, Bound, Early, Stage, StepPlan, ValueId},
    lower::LowerCx,
    sequence::{Boundary, Cut},
};

use crate::moe::{MoeCombine, Routes, RunsExperts, RunsRouted, Sum, experts_then_combine, request};

/// Constraints on routed expert boundaries.
#[derive(Debug, thiserror::Error)]
pub enum CutError {
    /// The shared expert cannot be included at this boundary.
    #[error("a shared expert in the sum of experts started early or routed on the device")]
    EarlyShared,
}

/// A plan stage after which a segment ends: unless the route stays on the device, the stages that follow need it on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteBoundary {
    /// Index of the first stage after the router.
    pub stage: usize,
    /// The router's layer.
    pub layer: u16,
    /// The tokens that the router reads, if it does.
    pub tokens: Option<ValueId>,
    /// The route.
    pub route: ValueId,
    /// The block of experts that reads it, if nothing else does.
    pub block: Option<RoutedBlock>,
}

/// A block of experts that is the only reader of a route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedBlock {
    /// Its experts' layer.
    pub layer: u16,
    /// Its inputs.
    pub input: ValueId,
    /// What it writes.
    pub output: ValueId,
    /// Whether they're there when the route is.
    pub is_next: bool,
    /// Which weights its products use.
    pub arithmetic: RecordArithmetic,
}

/// Where to end segments of `plan`, as passes left it, as [`encode_segmented`](rheon_core::Step::encode_segmented) takes them: right
/// after each router.
pub fn boundaries<B: Backend>(plan: &StepPlan<B>) -> Vec<RouteBoundary> {
    (0..plan.stages().len())
        .filter_map(|at| boundary_at(plan, at))
        .collect()
}

/// The boundary of the router at stage `at`, if the stage is a router.
pub fn boundary_at<B: Backend>(plan: &StepPlan<B>, at: usize) -> Option<RouteBoundary> {
    let stage = plan.stages().get(at)?;
    let Block::Router { layer, .. } = stage.block else {
        return None;
    };
    Some(RouteBoundary {
        stage: at + 1,
        layer,
        tokens: stage.inputs.get(1).copied(),
        route: stage.outputs[0],
        block: only_reader(plan, at, stage.outputs[0]),
    })
}

/// The block of experts that reads `route`, which stage `router` writes, if nothing else does.
fn only_reader<B: Backend>(
    plan: &StepPlan<B>,
    router: usize,
    route: ValueId,
) -> Option<RoutedBlock> {
    let readers = plan.stages().iter();
    let mut readers = readers.filter(|stage| stage.inputs.contains(&route));
    let (Some(stage), None) = (readers.next(), readers.next()) else {
        return None;
    };
    // A shared expert in the sum takes the block's last input: only the block itself sums it.
    let Block::Moe {
        layer,
        arithmetic,
        shared: false,
    } = &stage.block
    else {
        return None;
    };
    let input = stage.inputs[0];
    let made = plan.producer(input);
    Some(RoutedBlock {
        layer: *layer,
        input,
        is_next: made.is_none_or(|made| made <= router),
        output: stage.outputs[0],
        arithmetic: arithmetic.clone(),
    })
}

/// A model's routed experts on backend `B`, borrowed: experts `X` in their catalog and store `S`, routed by `R`, and run by `D` from routes
/// that stay on the device.
#[derive(Debug)]
pub struct RoutedParts<'a, B: Backend, X: Experts, R: Routes<B>, S, D> {
    /// The backend.
    pub backend: &'a B,
    /// Where each expert's matrices are.
    pub catalog: &'a ExpertCatalog<X>,
    /// Where they are loaded from.
    pub store: &'a S,
    /// Settings of the routing.
    pub route: &'a R::Params,
    /// How experts run from a route on the device.
    pub routed: &'a D,
}

impl<B: Backend, X: Experts, R: Routes<B>, S, D> RoutedParts<'_, B, X, R, S, D> {
    /// Encodes a `Router` stage, of a router with `weights`, on `rows` rows: binds its route on the device.
    pub fn router<T: SequenceState>(
        &self,
        weights: &R::Weights,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let x = cx.values.buffer(stage.inputs[0])?;
        let tokens = stage.inputs.get(1);
        let tokens = tokens.map(|&t| cx.values.buffer(t)).transpose()?;
        let mut route = self.backend.alloc(&R::route(self.route, rows))?;
        R::encode(
            self.backend,
            cx.batch,
            self.route,
            weights,
            x,
            tokens,
            &mut route,
        )?;
        cx.values.bind(stage.outputs[0], Bound::DeviceRoute(route))
    }
}

impl<B, X, R, S, D> RoutedParts<'_, B, X, R, S, D>
where
    B: Backend,
    X: Experts,
    R: Routes<B>,
    S: ExpertStore<B>,
    D: RunsRouted<B, X, R>,
{
    /// Where [`encode_segmented`](rheon_core::Step::encode_segmented) has to cut `plan`: after each router. Only the routes that are
    /// returned [land](Self::land), in this order. The others stay on the device.
    pub fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>) {
        let stays = |boundary: &RouteBoundary| {
            let takes = |block: &RoutedBlock| {
                (self.routed).takes(self.backend, block.layer, &block.arithmetic)
            };
            boundary.block.as_ref().is_some_and(takes)
        };
        let mut lands = Vec::new();
        let cuts = boundaries(plan).into_iter().map(|boundary| {
            let stage = boundary.stage;
            if stays(&boundary) {
                Cut::Submit(stage)
            } else {
                lands.push(boundary);
                Cut::Land(stage)
            }
        });
        (cuts.collect(), lands)
    }

    /// Starts the layer early, if it can. Then waits for the segment that wrote the route of `boundary`, whose router has `weights`, and
    /// binds the route on the host in place of the one on the device.
    pub fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        boundary: &RouteBoundary,
        weights: &R::Weights,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        if let Some(block) = boundary.block.as_ref().filter(|block| block.is_next) {
            self.start(at, boundary, block, values)?;
        }
        self.land_with(at, boundary, values, |route, tokens| {
            R::land(self.backend, self.route, weights, route, tokens)
        })
    }

    /// Lands the route with a reader that may keep values of the forward route.
    pub fn land_with<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        boundary: &RouteBoundary,
        values: &mut Bindings<B>,
        read: impl FnOnce(&B::Buffer, Option<&B::Buffer>) -> Result<Routing>,
    ) -> Result<()> {
        at.wait()?;
        let tokens = boundary.tokens.map(|t| values.buffer(t)).transpose()?;
        let route = values.device_route(boundary.route)?;
        let landed = read(route, tokens)?;
        values.bind(boundary.route, Bound::Route(landed))
    }

    /// Commits what can be of a block before its route is on the host.
    fn start<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        boundary: &RouteBoundary,
        block: &RoutedBlock,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let (b, layer) = (self.backend, block.layer);
        let records = self.catalog.layer(layer)?;
        let picks = values.device_route(boundary.route)?;
        let x = values.buffer(block.input)?;
        let input = X::Kind::activations(records.params());
        let rows = TensorDesc::count_rows(input.dtype, input.width, x.byte_len())?;
        let arithmetic = &block.arithmetic;
        let start =
            (self.routed).start(b, self.store, layer, records, arithmetic, self.route, rows)?;
        let Some(start) = start else { return Ok(()) };
        let mut started = None;
        let done = at.early(|batch| {
            let params = records.params();
            let early =
                (self.routed).early(start, b, batch, params, arithmetic, self.route, picks, x)?;
            started = Some(early);
            Ok(())
        })?;
        let Some(started) = started else {
            return Ok(());
        };
        let early = Early {
            outputs: started.outputs,
            listed: started.listed,
            pins: started.pins,
            done,
        };
        values.bind(block.output, Bound::Early(early))
    }

    /// Encodes a `Moe` stage of layer `layer` into `out`, which it binds: from a route on the device, the rest of what started early, or
    /// all from a route on the host, by `E`.
    pub fn moe<E: RunsExperts<B, X>, T: SequenceState>(
        &self,
        (layer, arithmetic): (u16, &RecordArithmetic),
        mut out: B::Buffer,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()>
    where
        B: MoeCombine,
    {
        let (b, output) = (self.backend, stage.outputs[0]);
        let records = self.catalog.layer(layer)?;
        let mut early = cx.values.take_early(output);
        let x = cx.values.buffer(stage.inputs[0])?;
        // A shared expert's outputs in the sum: the experts' rows, then the combine with them.
        if let Some(&shared) = stage.inputs.get(2) {
            if early.is_some() || cx.values.device_route(stage.inputs[1]).is_ok() {
                return Err(Error::capability(CutError::EarlyShared));
            }
            let (params, v) = (records.params(), &*cx.values);
            let route = v.route(stage.inputs[1])?;
            let experts = request(self.store, layer, &Picks::all(route), Priority::Demand)?;
            let sum = Sum::of::<X::Kind>(params).with(Some(v.buffer(shared)?))?;
            let activations = X::Kind::activations(params);
            experts_then_combine(
                b,
                cx.batch,
                &activations,
                x,
                (route, sum),
                experts,
                &mut out,
                |batch, experts, rows| {
                    E::experts(b, batch, params, records, arithmetic, x, experts, rows)
                },
            )?;
            return cx.values.bind(output, Bound::Buffer(out));
        }
        if let Ok(picks) = cx.values.device_route(stage.inputs[1]) {
            let (params, route) = (records.params(), self.route);
            (self.routed).block(
                b, cx.batch, layer, params, arithmetic, route, picks, x, &mut out,
            )?;
            if let Some(captures) = cx.captures.as_mut() {
                captures.note_listed(cx.at);
            }
            return cx.values.bind(output, Bound::Buffer(out));
        }
        let route = cx.values.route(stage.inputs[1])?;
        let picks = Picks::all(route);
        let ask = || request(self.store, layer, &picks, Priority::Demand);
        let mut experts = ask();
        if let (Err(Error::Pinned(_)), Some(early)) = (&experts, &mut early) {
            // What started early gives its pins back, but for those that were picked, which would only be loaded again.
            let picked =
                |lease: &Lease<B>| picks.picks.iter().any(|(_, id)| *id == lease.key().expert);
            early.pins.retain(picked);
            early.done.wait_host()?;
            experts = ask();
        }
        let mut experts = experts?;
        if let Some(early) = early {
            experts.retain(|rows| {
                let listed = early.listed.get(usize::from(rows.lease.key().expert));
                listed != Some(&true)
            });
            let outputs = &early.outputs;
            (self.routed).rest(
                b, cx.batch, records, arithmetic, x, route, outputs, experts, &mut out,
            )?;
        } else {
            let params = records.params();
            E::block(
                b, cx.batch, params, records, arithmetic, x, route, experts, &mut out,
            )?;
        }
        cx.values.bind(output, Bound::Buffer(out))
    }
}
