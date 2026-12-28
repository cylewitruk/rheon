//! The pass that splits layers of experts between ranks, and its lowering on the rank that routes.

use std::{
    collections::BTreeMap,
    marker::PhantomData,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use rheon_core::{
    Activations, Backend, DType, DeviceBuffer as _, Error, Expert as _, ExpertCatalog, ExpertKey,
    ExpertStore, Experts, Guesses, LayerExperts, Need, ParamUse, PickId, Picks, ReadBack,
    RecordArithmetic, Result, SequenceState, TensorDesc,
    ir::{
        Back, Block, Bound, Fragment, FragmentInput, FragmentOutput, FragmentStage, Lane, Observed,
        Operands, Signature, Stage, StepPlan, ValueId, ValueKind,
    },
    lower::{Lower, LowerCx},
    observed_by,
    pass::{Pass, Takes},
};
use rheon_layers::moe::{MoeCombine, PickRows, Sum};

use crate::{
    Acknowledged, BackwardId, Marks, Placement, of_rank,
    provider::{Placed as _, Provides, Share, Underway as _},
    request::{counted, needed},
};

mod back;
mod work;

pub use back::BackwardLowerer;
pub use work::{ExpertCall, ExpertForward, ExpertPlan, ExpertWork};

/// A serving rank cannot observe the inputs its guesser requires.
#[derive(Debug, thiserror::Error)]
pub enum ObservationError {
    /// Peers have already been installed.
    #[error("the other ranks' guessers, told twice")]
    Repeated,
    /// The peer requires the complete route.
    #[error(
        "rank {peer}'s guesser needs each layer's whole route, which a rank that serves isn't sent"
    )]
    Whole {
        /// Remote rank.
        peer: u16,
    },
    /// The peer needs router inputs.
    #[error(
        "rank {peer}'s guesser needs layer {layer}'s router rows, which its requests don't carry"
    )]
    Rows {
        /// Remote rank.
        peer: u16,
        /// Layer index.
        layer: u16,
    },
    /// Expert and router rows differ.
    #[error("layer {layer}'s router reads rows of {rows:?}, which aren't its experts' {experts:?}")]
    Layout {
        /// Layer index.
        layer: u16,
        /// Router input layout.
        rows: Activations,
        /// Expert input layout, if declared.
        experts: Option<Activations>,
    },
    /// The peer cannot score the rows.
    #[error(
        "rank {peer}'s guesser can't score layer {layer}'s router rows, {width} wide, of {dtype:?}"
    )]
    Score {
        /// Remote rank.
        peer: u16,
        /// Layer index.
        layer: u16,
        /// Row width.
        width: usize,
        /// Element type.
        dtype: DType,
    },
    /// No router describes the input.
    #[error(
        "layer {layer}'s route comes from no router whose model says what rows it reads, which its guesser must be shown"
    )]
    Undescribed {
        /// Layer index.
        layer: u16,
    },
}

/// The expert block is incompatible with the requested split.
#[derive(Debug, thiserror::Error)]
pub enum SplitError {
    /// Too many ranks to address.
    #[error("too many ranks")]
    Ranks,
    /// An expert block was required.
    #[error("a block of experts")]
    Block,
    /// Training a split stateful block is unsupported.
    #[error("training a block of experts that uses a state, split over ranks")]
    State,
    /// Dispatch or combine is missing.
    #[error("a split block of experts without its dispatch or combine")]
    Incomplete,
    /// No part consumes the pick set.
    #[error("a pick set no part of a split block runs")]
    Unused,
    /// The model has no experts.
    #[error("a model without experts")]
    Empty,
    /// The split belongs to a different placement.
    #[error("a split of another placement")]
    Placement,
    /// A local expert block was expected.
    #[error("a rank's own experts")]
    Local,
    /// An exchange block was expected.
    #[error("an exchange")]
    Exchange,
    /// The sum has no inputs.
    #[error("a sum of experts")]
    Sum,
    /// No provider runs what was given to a target.
    #[error("nothing runs the experts given to target {target}")]
    Target {
        /// The target.
        target: u16,
    },
    /// A provider landed a second share of a layer.
    #[error(
        "target {target}'s rows of layer {layer} land beside another's: one share a layer does"
    )]
    Landed {
        /// Layer index.
        layer: u16,
        /// The target.
        target: u16,
    },
    /// A target's rows aren't as many as its picks.
    #[error("{got} bytes of rows of layer {layer} where its picks make {expected}")]
    Rows {
        /// Layer index.
        layer: u16,
        /// Bytes that the provider left.
        got: usize,
        /// Bytes that its picks make.
        expected: usize,
    },
    /// What a provider has for this host didn't run before the combine.
    #[error("layer {layer} is combined before target {target}'s work here has run")]
    Early {
        /// Layer index.
        layer: u16,
        /// The target.
        target: u16,
    },
    /// Split expert backward only crosses frozen expert records.
    #[error("training expert parameters on their owners")]
    Trainable,
    /// The backward fragment's operands do not match a split expert block.
    #[error("invalid operands of a split expert backward")]
    Backward,
    /// The block belongs to another rank.
    #[error("a block of somebody else's")]
    Foreign,
}

/// An expert exchange could not be performed.
#[derive(Debug, thiserror::Error)]
pub enum ExchangeError {
    /// The backward reply does not match the request's identity or roles.
    #[error("unexpected expert backward reply identity or kind")]
    Identity,
    /// The same exchange was claimed twice.
    #[error("a second claim")]
    Claim,
    /// The reply has the wrong size.
    #[error("a reply of {got} bytes for {len}")]
    Reply {
        /// Observed value.
        got: usize,
        /// Requested length.
        len: usize,
    },
    /// The peer has no link.
    #[error("no link to rank {peer}")]
    Link {
        /// Remote rank.
        peer: u16,
    },
    /// The request exceeds the message format.
    #[error("a request too large to send")]
    Length,
    /// The request does not fit the reserved buffer.
    #[error("a request that doesn't fit its bytes")]
    Packing,
}

/// Splits each layer of experts by `placement`: this rank runs its own with `store`, and `P` has the others run by the targets that they
/// are given to ([`Provides`]). A layer whose experts are all here stays one block.
///
/// A layer's stages are lowered in the order that the pass puts them in: every share is sent, then this rank's own part runs, and with it
/// what a provider has for this host, then the rows are combined.
pub struct ExpertParallel<B: Backend, X: Experts, P: Provides<B>, S, G = (), W = ()> {
    backend: Arc<B>,
    placement: Placement,
    provider: Arc<P>,
    store: S,
    work: W,
    marks: Arc<Marks>,
    /// Steps lowered so far.
    steps: AtomicU64,
    guesses: G,
    /// What the targets acknowledged of their guessers, once they are told the placement.
    peers: OnceLock<Peers>,
    experts: PhantomData<fn() -> X>,
}

/// What the ranks that serve acknowledged of their guessers, by rank, and the rows each layer's experts read, by layer: what a plan's
/// layers are checked against.
#[derive(Clone, Debug, Default)]
pub struct Peers {
    /// Each rank's acknowledgement.
    pub acknowledged: BTreeMap<u16, Acknowledged>,
    /// The rows each layer's experts read.
    pub rows: BTreeMap<u16, Activations>,
}

impl<B: Backend, X: Experts, P: Provides<B>, S> ExpertParallel<B, X, P, S> {
    /// The pass on the rank that routes, which runs its own experts from `store`, the others by `provider`.
    pub fn new(backend: Arc<B>, placement: Placement, provider: Arc<P>, store: S) -> Self {
        Self {
            backend,
            placement,
            provider,
            store,
            work: (),
            marks: Arc::default(),
            steps: AtomicU64::new(0),
            guesses: (),
            peers: OnceLock::new(),
            experts: PhantomData,
        }
    }
}

impl<B: Backend, X: Experts, P: Provides<B>, S, G, W> ExpertParallel<B, X, P, S, G, W> {
    /// The same, telling `guesses` what each layer asked for and what its router saw: every layer is split, so that each is told.
    pub fn guessing<H: Guesses>(self, guesses: H) -> ExpertParallel<B, X, P, S, H, W> {
        ExpertParallel {
            backend: self.backend,
            placement: self.placement,
            provider: self.provider,
            store: self.store,
            work: self.work,
            marks: self.marks,
            steps: self.steps,
            guesses,
            peers: self.peers,
            experts: PhantomData,
        }
    }

    /// Installs the routing rank's expert execution and its owner's attempt policy.
    #[must_use]
    pub fn working<F>(self, work: F) -> ExpertParallel<B, X, P, S, G, F> {
        let Self {
            backend,
            placement,
            provider,
            store,
            marks,
            steps,
            guesses,
            peers,
            experts,
            work: _,
        } = self;
        ExpertParallel {
            backend,
            placement,
            provider,
            store,
            work,
            marks,
            steps,
            guesses,
            peers,
            experts,
        }
    }

    /// Keeps what the targets acknowledged of their guessers, and what each layer's experts read: each plan's layers are checked
    /// against them from now on. Before, no other guesser is checked. Only once.
    pub fn told(&self, peers: Peers) -> Result<()> {
        (self.peers.set(peers)).map_err(|_| Error::contract(ObservationError::Repeated))
    }

    /// Where its exchanges spent their time, as they go on.
    pub fn marks(&self) -> Arc<Marks> {
        Arc::clone(&self.marks)
    }

    /// What runs the experts that aren't this rank's own.
    pub fn provider(&self) -> &P {
        &self.provider
    }
}

impl<B, X, P, S, G, W> Pass<B> for ExpertParallel<B, X, P, S, G, W>
where
    B: Backend,
    X: Experts,
    P: Provides<B>,
    G: Guesses,
    W: ExpertPlan,
{
    type Lower<'a, Y: Experts>
        = Lowerer<'a, B, X, Y, P, S, G, W>
    where
        Self: 'a;

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        // Decided before any block is taken out: a plan whose experts alone train still trains.
        let trains = plan.trains();
        let mut at = 0;
        while at < plan.stages().len() {
            let Block::Moe {
                layer,
                arithmetic,
                shared: in_sum,
            } = plan.stages()[at].block.clone()
            else {
                at += 1;
                continue;
            };
            let peers = self.placement.peers(layer);
            // A layer whose experts are all here stays one block, unless a guesser is to be told of it.
            let owner_trains = self.work.trains(layer);
            if peers.is_empty() && !self.guesses.on() && !owner_trains {
                at += 1;
                continue;
            }
            let (x, route, term) = operands(&plan.stages()[at], in_sum, trains)?;
            let (observed, apart) = self.observed(plan, (at, layer), (x, route))?;
            let mut moe = plan.stages_mut().remove(at);
            if trains && owner_trains && !moe.params.contains(&ParamUse::Experts(layer)) {
                moe.params.push(ParamUse::Experts(layer));
            }
            let parts = 1 + peers.len();
            let picks: Vec<_> = (0..parts).map(|_| plan.value(ValueKind::Picks)).collect();
            let outs: Vec<_> = (0..parts).map(|_| plan.value(ValueKind::Partial)).collect();
            // Every stage put in the block's place takes its place in the plan before passes.
            let origin = moe.origin;
            let stage = |block, lane, inputs: Vec<ValueId>, outputs: Vec<ValueId>| {
                let mut stage = Stage::new(block, lane, inputs, outputs, Vec::new(), origin);
                stage.params.clone_from(&moe.params);
                stage
            };
            let count = u16::try_from(parts).map_err(|_| Error::request(SplitError::Ranks))?;
            let mut stages = vec![stage(
                Block::Dispatch {
                    layer,
                    parts: count,
                },
                Lane::Gpu,
                vec![route],
                picks.clone(),
            )];
            for (i, &target) in peers.iter().enumerate() {
                let exchange = Block::Exchange {
                    layer,
                    target,
                    arithmetic: arithmetic.clone(),
                };
                stages.push(stage(
                    exchange,
                    Lane::Nic,
                    vec![x, picks[i + 1]],
                    vec![outs[i + 1]],
                ));
            }
            // The shared expert goes before this rank's own, which may have to be loaded; one in the sum went before already.
            let shared = !in_sum
                && plan.stages().get(at).is_some_and(|next| {
                    matches!(next.block, Block::FeedForward { .. }) && next.inputs[..] == [x]
                });
            if shared {
                stages.push(plan.stages_mut().remove(at));
            }
            let local = [x, picks[0]].into_iter().chain(apart).collect();
            stages.push(stage(
                Block::MoeLocal {
                    layer,
                    arithmetic,
                    observed,
                },
                Lane::Gpu,
                local,
                vec![outs[0]],
            ));
            let mut inputs = vec![route];
            for (picks, out) in picks.iter().zip(&outs) {
                inputs.extend([*picks, *out]);
            }
            inputs.extend(term);
            stages.push(stage(
                Block::Combine {
                    layer,
                    parts: count,
                    shared: in_sum,
                },
                Lane::Gpu,
                inputs,
                moe.outputs.clone(),
            ));
            if let Some(fragment) = carry(&moe, &mut stages, trains)? {
                plan.add_fragment(fragment);
            }
            let added = stages.len();
            plan.stages_mut().splice(at..at, stages);
            at += added;
        }
        Ok(())
    }

    fn lowerer<'a, Y: Experts>(
        &'a self,
        experts: Option<&'a ExpertCatalog<Y>>,
    ) -> Lowerer<'a, B, X, Y, P, S, G, W> {
        Lowerer {
            pass: self,
            step: 1 + self.steps.fetch_add(1, Ordering::Relaxed),
            experts,
            flights: Mutex::default(),
        }
    }
}

impl<B, X, P, S, G, W> ExpertParallel<B, X, P, S, G, W>
where
    B: Backend,
    X: Experts,
    P: Provides<B>,
    G: Guesses,
{
    /// The local execution policy of this pass.
    pub fn work(&self) -> &W {
        &self.work
    }

    /// What this rank's experts of `layer`, the block at `at` in `plan`, which read `x` and are routed by `route`, show its guesser of
    /// the router's rows, and those rows where they aren't `x`; failing unless every guesser that is to be shown them can be, and can
    /// score them. Of each guesser, whether it can be shown them is checked first, then whether its gates fit them; of the other
    /// ranks', only those that the placement gives the layer and that observe anything, as they acknowledged.
    fn observed(
        &self,
        plan: &StepPlan<B>,
        (at, layer): (usize, u16),
        (x, route): (ValueId, ValueId),
    ) -> Result<(Observed, Option<ValueId>)> {
        let own = observed_by(&self.guesses);
        let others = || {
            let peers = self.peers.get().into_iter();
            peers.flat_map(move |peers| {
                self.placement.peers(layer).iter().filter_map(move |peer| {
                    let acknowledged = peers.acknowledged.get(peer)?;
                    acknowledged
                        .observing
                        .any()
                        .then_some((*peer, acknowledged, peers))
                })
            })
        };

        // Whole routes, which only the rank that routes has.
        if let Some((peer, ..)) = others().find(|(_, a, _)| a.observing.picks == Need::Required) {
            return Err(Error::request(ObservationError::Whole { peer }));
        }

        // The router's rows, looked for only where a guesser needs them.
        let reading = |(_, a, _): &(u16, &Acknowledged, &Peers)| a.observing.router_input;
        if !own.router_input && !others().any(|other| reading(&other)) {
            return Ok((Observed::No, None));
        }
        let router = router_rows(plan, at, route);
        let observed = match router {
            Some((input, rows)) if input == x => Observed::X(rows),
            Some((_, rows)) => Observed::Apart(rows),
            None => Observed::No,
        };

        // This rank's guesser.
        let shown = if own.router_input {
            let rows = observed.rows().ok_or_else(|| undescribed(layer))?;
            self.guesses.accepts(layer, rows)?;
            observed
        } else {
            Observed::No
        };

        // The others': their requests carry the experts' rows, the router's only where they are the same.
        for (peer, acknowledged, peers) in others().filter(reading) {
            let Observed::X(rows) = observed else {
                return Err(Error::request(ObservationError::Rows { peer, layer }));
            };
            if peers.rows.get(&layer) != Some(&rows) {
                return Err(Error::request(ObservationError::Layout {
                    layer,
                    rows,
                    experts: peers.rows.get(&layer).copied(),
                }));
            }
            if acknowledged.refused.contains(&layer) {
                return Err(Error::request(ObservationError::Score {
                    peer,
                    layer,
                    width: rows.width,
                    dtype: rows.dtype,
                }));
            }
        }

        let apart = match shown {
            Observed::Apart(_) => router.map(|(input, _)| input),
            Observed::No | Observed::X(_) => None,
        };
        Ok((shown, apart))
    }
}

/// The rows that the router of `route` reads, of the stages of `plan` before `at`, and their type, where a router of described rows
/// makes it: the nearest before, as a router mostly is.
fn router_rows<B: Backend>(
    plan: &StepPlan<B>,
    at: usize,
    route: ValueId,
) -> Option<(ValueId, Activations)> {
    let before = plan.stages().get(..at)?;
    let router = before
        .iter()
        .rev()
        .find(|stage| stage.outputs.contains(&route))?;
    match router.block {
        Block::Router {
            rows: Some(rows), ..
        } => Some((router.inputs[0], rows)),
        _ => None,
    }
}

/// Why a guesser can't be shown `layer`'s router rows: no router that says what it reads routes it.
fn undescribed(layer: u16) -> Error {
    Error::request(ObservationError::Undescribed { layer })
}

/// The rows, the route, and the shared expert's outputs if they are a term of the sum (`in_sum`), of block of experts `moe`. Refuses,
/// before the block is changed, what a split block can't train.
fn operands(
    moe: &Stage,
    in_sum: bool,
    trains: bool,
) -> Result<(ValueId, ValueId, Option<ValueId>)> {
    let operands = match moe.inputs[..] {
        [x, route] if !in_sum => (x, route, None),
        [x, route, term] if in_sum => (x, route, Some(term)),
        _ => return Err(Error::contract(SplitError::Block)),
    };
    if trains && !moe.states.is_empty() {
        return Err(Error::capability(SplitError::State));
    }
    Ok(operands)
}

/// Carries what block of experts `moe` declares of its gradients onto the `stages` put in its place: the rows' through each part,
/// the route's through the combine. For a plan that `trains`, also returns their backward.
fn carry(moe: &Stage, stages: &mut [Stage], trains: bool) -> Result<Option<Fragment>> {
    let ([x, route, shared @ ..], [into_x, into_route, into_shared @ ..]) =
        (&moe.inputs[..], &moe.grads.differentiable[..])
    else {
        return Err(Error::contract(SplitError::Block));
    };
    for stage in &mut *stages {
        match stage.block {
            Block::MoeLocal { .. } | Block::Exchange { .. } => {
                stage.grads.differentiable[0] = *into_x;
            }
            Block::Combine { shared, .. } => {
                stage.grads.differentiable[0] = *into_route;
                if shared && let Some(last) = stage.grads.differentiable.last_mut() {
                    *last = into_shared.first().copied().unwrap_or_default();
                }
            }
            _ => {}
        }
    }
    // Only a plan that trains needs the backward; inference builds none.
    if !trains {
        return Ok(None);
    }
    let into = Contributes {
        x: into_x.then_some(*x),
        route: into_route.then_some(*route),
        shared: shared
            .first()
            .copied()
            .filter(|_| into_shared.first() == Some(&true)),
    };
    fragment(moe.origin, &moe.params, stages, *x, *route, into).map(Some)
}

/// What a split block of experts' backward contributes to: the rows' gradient, the route's, each if the block declared it.
#[derive(Clone, Copy)]
struct Contributes {
    x: Option<ValueId>,
    route: Option<ValueId>,
    shared: Option<ValueId>,
}

/// The backward of a block of experts split over ranks: each part, local or a peer's, gives its picks' input gradient and weight
/// gradient (each only if `into` has it) from the rows' output gradient, and a gather in [`Block::Dispatch`]'s place adds them, in
/// route-combine order, into one contribution to the rows' gradient and one to the route's. A stage's signature says which it
/// gives.
#[expect(
    clippy::too_many_lines,
    reason = "the declarations of a single backward fragment"
)]
fn fragment(
    origin: u32,
    params: &[ParamUse],
    stages: &[Stage],
    x: ValueId,
    route: ValueId,
    into: Contributes,
) -> Result<Fragment> {
    use ValueKind::{Activation, Partial, Picks, Route, Weights};
    let declared = |of: &Block, inputs, outputs| {
        Block::Back(Box::new(Back {
            of: of.clone(),
            operands: Operands::Declared(Signature { inputs, outputs }),
            states: Vec::new(),
            reads: Vec::new(),
            forward: None,
        }))
    };
    let combine = stages
        .iter()
        .find(|s| matches!(s.block, Block::Combine { .. }));
    let dispatch = stages
        .iter()
        .find(|s| matches!(s.block, Block::Dispatch { .. }));
    let (Some(combine), Some(dispatch)) = (combine, dispatch) else {
        return Err(Error::contract(SplitError::Incomplete));
    };
    let gradient = FragmentInput::Gradient(combine.outputs[0]);
    let mut local = None;
    let mut parts = Vec::new();
    let mut gather = vec![FragmentInput::Saved(route)];
    let mut gather_kinds = vec![Route];
    // What each part gives: its picks' input gradient for the rows', its weights' for the route's.
    let gives: Vec<_> = [(into.x, Partial), (into.route, Weights)]
        .into_iter()
        .filter_map(|(value, kind)| value.map(|_| kind))
        .collect();
    for (n, &picks) in dispatch.outputs.iter().enumerate() {
        let part = stages
            .iter()
            .find(|s| {
                matches!(s.block, Block::MoeLocal { .. } | Block::Exchange { .. })
                    && s.inputs[1] == picks
            })
            .ok_or_else(|| Error::contract(SplitError::Unused))?;
        let mut kinds = Vec::new();
        let mut outputs = Vec::new();
        gather_kinds.push(Picks);
        gather.push(FragmentInput::Saved(picks));
        for (k, kind) in gives.iter().enumerate() {
            let local = u32::try_from(2 * n + k).map_err(|_| Error::request(SplitError::Ranks))?;
            kinds.push(*kind);
            outputs.push(FragmentOutput::Local(local));
            gather_kinds.push(*kind);
            gather.push(FragmentInput::Local(local));
        }
        let backwards = FragmentStage {
            block: declared(
                &part.block,
                vec![Activation, Activation, Route, Picks],
                kinds,
            ),
            lane: part.lane,
            inputs: vec![
                gradient,
                FragmentInput::Saved(x),
                FragmentInput::Saved(route),
                FragmentInput::Saved(picks),
            ],
            outputs,
            params: params.to_vec(),
        };
        if matches!(part.block, Block::Exchange { .. }) {
            parts.push(backwards);
        } else {
            local = Some(backwards);
        }
    }
    // Record local work first so the submitted batch runs it before the peer waits. Requests are sent while recording.
    parts.splice(0..0, local);
    if let Some(shared) = into.shared {
        parts.push(FragmentStage {
            block: declared(&combine.block, vec![Activation], vec![Activation]),
            lane: combine.lane,
            inputs: vec![gradient],
            outputs: vec![FragmentOutput::Contribution(shared)],
            params: Vec::new(),
        });
    }
    let contributions: Vec<_> = [into.x, into.route].into_iter().flatten().collect();
    // With neither to contribute to, the parts give only their parameters' gradients.
    if !contributions.is_empty() {
        let kinds: Vec<_> = [(into.x, Activation), (into.route, Weights)]
            .into_iter()
            .filter_map(|(value, kind)| value.map(|_| kind))
            .collect();
        parts.push(FragmentStage {
            block: declared(&dispatch.block, gather_kinds, kinds),
            lane: dispatch.lane,
            inputs: gather,
            outputs: contributions
                .into_iter()
                .map(FragmentOutput::Contribution)
                .collect(),
            params: Vec::new(),
        });
    }
    // Each stage put in the block's place is named by what it writes; the shared expert moved beside them isn't one.
    let covered = stages.iter().filter(|s| s.origin == origin);
    Ok(Fragment {
        covers: covered.map(|s| s.outputs[0]).collect(),
        origin,
        stages: parts,
    })
}

/// The fixed forward identity carried by a training share and its backward.
fn work_id<B: Backend, T: SequenceState>(
    cx: &LowerCx<'_, B, T>,
    layer: u16,
    origin: u32,
) -> Option<BackwardId> {
    let (forward, _) = cx.captures.as_ref()?.forward()?;
    Some(BackwardId {
        step: forward.get(),
        occurrence: origin,
        layer,
    })
}

/// A target's share of a layer that was sent, from its exchange to the combine. Its rows are the exchange's output.
struct Flying<U> {
    layer: u16,
    target: u16,
    /// The share's picks, as the plan has them.
    picks: ValueId,
    /// Its rows' bytes.
    bytes: usize,
    begun: Instant,
    underway: U,
    /// Whether what of it is for this host has run.
    ran: bool,
}

/// Rows of a layer that land where the device reads them. Their exchange's output, `out`, is only a name.
struct Landing<R> {
    target: u16,
    out: ValueId,
    rows: R,
}

/// The shares of a step that are under way. Whatever a failed step leaves of them is dropped with it, which finishes it.
struct Flights<'a, B: Backend, P: Provides<B>> {
    /// Those sent, by the value that each one's exchange makes.
    sent: BTreeMap<ValueId, Flying<P::Underway<'a>>>,
    /// Those that land, one a layer.
    landing: BTreeMap<u16, Landing<P::Landed>>,
}

impl<B: Backend, P: Provides<B>> Default for Flights<'_, B, P> {
    fn default() -> Self {
        Self {
            sent: BTreeMap::new(),
            landing: BTreeMap::new(),
        }
    }
}

/// Lowers the blocks that [`ExpertParallel`] puts in a plan, for a model's experts `Y`, which have to be `X`.
pub struct Lowerer<'a, B: Backend, X: Experts, Y: Experts, P: Provides<B>, S, G = (), W = ()> {
    pass: &'a ExpertParallel<B, X, P, S, G, W>,
    /// Which step it lowers, for its marks.
    step: u64,
    experts: Option<&'a ExpertCatalog<Y>>,
    flights: Mutex<Flights<'a, B, P>>,
}

impl<B: Backend, E: Experts, P: Provides<B>, S, G, W> Takes<E>
    for Lowerer<'_, B, E, E, P, S, G, W>
{
}

impl<'a, B, X, Y, P, S, G, W> Lowerer<'a, B, X, Y, P, S, G, W>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    P: Provides<B>,
    S: ExpertStore<B>,
    G: Guesses,
    W: ExpertForward<B, Y>,
{
    fn flights(&self) -> MutexGuard<'_, Flights<'a, B, P>> {
        self.flights.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn layer(&self, layer: u16) -> Result<&LayerExperts<Y>> {
        let experts = self.experts.ok_or(Error::capability(SplitError::Empty))?;
        experts.layer(layer)
    }

    fn dispatch<T: SequenceState>(
        &self,
        layer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let route = cx.values.route(stage.inputs[0])?;
        route.validate()?;
        let guesses = &self.pass.guesses;
        if observed_by(guesses).picks != Need::No {
            guesses.picked(layer, route);
        }
        let picked = route.rows.iter().flat_map(|row| row.ids.iter().copied());
        self.pass.marks.picked(layer, picked);
        let placement = &self.pass.placement;
        let peers = placement.peers(layer);
        if 1 + peers.len() != stage.outputs.len() {
            return Err(Error::request(SplitError::Placement));
        }
        // This rank's picks first, then each peer's, each in expert order.
        let mut sets = vec![Vec::new(); stage.outputs.len()];
        for (row, picked) in route.rows.iter().enumerate() {
            for (position, &expert) in picked.ids.iter().enumerate() {
                let owner = placement.owner(ExpertKey { layer, expert });
                let part = peers
                    .iter()
                    .position(|&peer| peer == owner)
                    .map_or(0, |at| at + 1);
                sets[part].push(((PickId { row, position }, expert), picked.weights[position]));
            }
        }
        let rows = route.rows.len();
        for (mut set, &out) in sets.into_iter().zip(&stage.outputs) {
            set.sort_by_key(|&((_, expert), _)| expert);
            let (picks, weights) = set.into_iter().unzip();
            let picks = Picks {
                rows,
                picks,
                weights,
            };
            cx.values.bind(out, Bound::Picks(picks))?;
        }
        Ok(())
    }

    fn local<T: SequenceState>(
        &self,
        (layer, observed): (u16, Observed),
        arithmetic: &RecordArithmetic,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let (x, picks, apart) = match (&stage.inputs[..], observed) {
            (&[x, picks], Observed::No | Observed::X(_)) => (x, picks, None),
            (&[x, picks, apart], Observed::Apart(rows)) => (x, picks, Some((apart, rows))),
            _ => return Err(Error::contract(SplitError::Local)),
        };
        let records = self.layer(layer)?;
        let params = records.params();
        let picks = cx.values.picks(picks)?;
        let activations = Y::Kind::activations(params);
        let x = cx.values.buffer(x)?;
        // One row a row of the route, as the block it replaces checks.
        activations.rows(picks.rows).check_bytes(x.byte_len())?;
        // The rows the router read, which its guesser is shown: the experts' own, of the type the router said, or rows apart, as
        // many.
        let shown = match (observed, apart) {
            (Observed::X(rows), _) if rows != activations => {
                return Err(Error::request(ObservationError::Layout {
                    layer,
                    rows,
                    experts: Some(activations),
                }));
            }
            (Observed::X(rows), _) => Some((x, rows)),
            (_, Some((apart, rows))) => {
                let apart = cx.values.buffer(apart)?;
                rows.rows(picks.rows).check_bytes(apart.byte_len())?;
                Some((apart, rows))
            }
            (Observed::No | Observed::Apart(_), None) => None,
        };
        let mut rows = self
            .pass
            .backend
            .alloc_unset(&activations.rows(picks.picks.len()))?;
        let guesses = &self.pass.guesses;
        let asked = (!picks.picks.is_empty())
            .then(|| needed(&self.pass.store, guesses, layer, picks))
            .transpose()?;
        if let Some(experts) = &asked {
            (self.pass.marks).experts(layer, picks.rows, || counted(experts, guesses));
        }
        // What is needed is asked for first; then the guesser hears of it, and of the rows the router read, which are done: the
        // route landed.
        if guesses.on() {
            guesses.asked(layer);
            if let Some((shown, rows)) = shown {
                let saw = |x: &[u8]| guesses.saw(layer, x, rows.dtype, picks.rows);
                self.pass.backend.read_with(shown, saw)?;
            }
        }
        if let Some(experts) = asked {
            let id = work_id(cx, layer, stage.origin);
            self.pass.work.forward(
                &self.pass.backend,
                cx.batch,
                ExpertCall {
                    id,
                    records,
                    arithmetic,
                    experts,
                },
                x,
                &mut rows,
            )?;
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(rows))?;
        self.run_here((layer, stage.inputs[0]), arithmetic, cx)
    }

    /// The share of `layer` that `target` is given: `picks`, of the rows `x`.
    fn share<'s>(
        &'s self,
        (layer, target): (u16, u16),
        arithmetic: &'s RecordArithmetic,
        (picks, x): (&'s Picks, &'s B::Buffer),
        (begun, id): (Instant, Option<BackwardId>),
    ) -> Result<Share<'s, B>> {
        Ok(Share {
            backend: &self.pass.backend,
            step: self.step,
            id,
            layer,
            target,
            placed: target,
            arithmetic,
            picks,
            x,
            activations: Y::Kind::activations(self.layer(layer)?.params()),
            marks: &self.pass.marks,
            begun,
        })
    }

    /// Sends `target` its share of `layer`.
    fn exchange<T: SequenceState>(
        &self,
        (layer, target): (u16, u16),
        arithmetic: &RecordArithmetic,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let [x, set] = stage.inputs[..] else {
            return Err(Error::contract(SplitError::Exchange));
        };
        let (picks, x) = (cx.values.picks(set)?, cx.values.buffer(x)?);
        let activations = Y::Kind::activations(self.layer(layer)?.params());
        activations.rows(picks.rows).check_bytes(x.byte_len())?;
        let desc = activations.rows(picks.picks.len());

        // Nothing to ask for.
        let out = stage.outputs[0];
        if picks.picks.is_empty() {
            let rows = self.pass.backend.alloc_unset(&desc)?;
            return cx.values.bind(out, Bound::Buffer(rows));
        }

        // The route is on the host, so the rows it was made from are done.
        let share = self.share(
            (layer, target),
            arithmetic,
            (picks, x),
            (Instant::now(), work_id(cx, layer, stage.origin)),
        )?;
        let provider = &self.pass.provider;
        let failed = |error| of_rank(usize::from(target), "send its experts' share", error);

        // One share's rows land a layer.
        let mut flights = self.flights();
        let first = !flights.landing.contains_key(&layer);
        if let Some(rows) = provider.land(&share, first).map_err(failed)? {
            if !first {
                return Err(failed(Error::contract(SplitError::Landed {
                    layer,
                    target,
                })));
            }
            let landing = Landing { target, out, rows };
            flights.landing.insert(layer, landing);
            let name = TensorDesc::new(DType::U32, [1]);
            let name = self.pass.backend.alloc_unset(&name)?;
            return cx.values.bind(out, Bound::Buffer(name));
        }

        let mut rows = self.pass.backend.alloc_unset(&desc)?;
        let flying = Flying {
            layer,
            target,
            picks: set,
            bytes: desc.byte_len(),
            begun: share.begun,
            underway: provider.send(&share, &mut rows).map_err(failed)?,
            ran: false,
        };
        flights.sent.insert(out, flying);
        cx.values.bind(out, Bound::Buffer(rows))
    }

    /// Runs what of the shares of `layer`, which reads `x`, is for this host.
    fn run_here<T: SequenceState>(
        &self,
        (layer, x): (u16, ValueId),
        arithmetic: &RecordArithmetic,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let mut flights = self.flights();
        let of_layer = (flights.sent.iter_mut()).filter(|(_, flying)| flying.layer == layer);
        for (&out, flying) in of_layer {
            let target = flying.target;
            let mut rows = cx.values.take_buffer(out)?;
            let given = (cx.values.picks(flying.picks)?, cx.values.buffer(x)?);
            let share = self.share((layer, target), arithmetic, given, (flying.begun, None))?;
            (flying.underway.run_here(&share, cx.batch, &mut rows)).map_err(|error| {
                of_rank(usize::from(target), "run its experts' share here", error)
            })?;
            flying.ran = true;
            cx.values.bind(out, Bound::Buffer(rows))?;
        }
        Ok(())
    }

    fn combine<T: SequenceState>(
        &self,
        layer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let (&route, sets) = stage
            .inputs
            .split_first()
            .ok_or_else(|| Error::contract(SplitError::Sum))?;
        // A shared expert's outputs in the sum come last.
        let shared = match stage.block {
            Block::Combine { shared: true, .. } => Some(
                *stage
                    .inputs
                    .last()
                    .ok_or_else(|| Error::contract(SplitError::Sum))?,
            ),
            _ => None,
        };
        let sets = &sets[..sets.len() - usize::from(shared.is_some())];
        let (sets, _) = sets.as_chunks::<2>();

        // What was sent comes into its rows, but for the set whose rows land, if one's do.
        let landing = self.flights().landing.remove(&layer);
        for &[_, out] in sets {
            let Some(flying) = self.flights().sent.remove(&out) else {
                continue;
            };
            let target = flying.target;
            if !flying.ran {
                return Err(Error::contract(SplitError::Early { layer, target }));
            }

            let failed = |error| of_rank(usize::from(target), "receive its experts' rows", error);
            let mut rows = cx.values.take_buffer(out)?;
            (flying.underway)
                .receive(&self.pass.backend, cx.batch, &mut rows)
                .map_err(failed)?;
            let (got, expected) = (rows.byte_len(), flying.bytes);
            if got != expected {
                return Err(failed(Error::mismatch(SplitError::Rows {
                    layer,
                    got,
                    expected,
                })));
            }
            cx.values.bind(out, Bound::Buffer(rows))?;
        }

        let v = &*cx.values;
        let route = v.route(route)?;
        let answered: Vec<(Vec<PickId>, &B::Buffer)> = (sets.iter())
            .filter(|&&[_, rows]| landing.as_ref().is_none_or(|landing| landing.out != rows))
            .map(|&[picks, rows]| {
                let picks = v.picks(picks)?.picks.iter().map(|&(pick, _)| pick);
                Ok((picks.collect(), v.buffer(rows)?))
            })
            .collect::<Result<_>>()?;
        let parts: Vec<_> = (answered.iter())
            .filter(|(picks, _)| !picks.is_empty())
            .map(|(picks, rows)| PickRows { picks, rows: *rows })
            .collect();
        let params = self.layer(layer)?.params();
        let shared = shared.map(|shared| v.buffer(shared)).transpose()?;
        let activations = Y::Kind::activations(params);
        let sum = Sum::of::<Y::Kind>(params).with(shared)?;
        let mut out = self
            .pass
            .backend
            .alloc_unset(&activations.rows(route.rows.len()))?;
        match landing {
            Some(Landing {
                target,
                out: name,
                rows: landed,
            }) => {
                let landing = sets.iter().find(|[_, rows]| *rows == name);
                let &[picks, _] = landing.ok_or_else(|| Error::contract(SplitError::Sum))?;
                let picks = v.picks(picks)?.picks.iter().map(|&(pick, _)| pick);
                let picks: Vec<_> = picks.collect();
                let backend = &*self.pass.backend;
                // The batch keeps the reply where it landed until it has read it.
                let combined = landed.combine(
                    backend,
                    cx.batch,
                    &activations,
                    route,
                    &parts,
                    &picks,
                    sum,
                    &mut out,
                );
                combined.map_err(|error| {
                    of_rank(usize::from(target), "combine its experts' rows", error)
                })?;
            }
            None => {
                self.pass.backend.moe_combine(
                    cx.batch,
                    &activations,
                    route,
                    &parts,
                    sum,
                    &mut out,
                )?;
            }
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

impl<B, X, Y, P, S, G, W, T> Lower<B, T> for Lowerer<'_, B, X, Y, P, S, G, W>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    P: Provides<B>,
    S: ExpertStore<B>,
    G: Guesses,
    W: ExpertForward<B, Y>,
    T: SequenceState,
{
    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Dispatch { .. }
                | Block::MoeLocal { .. }
                | Block::Exchange { .. }
                | Block::Combine { .. }
        )
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, T>) -> Result<()> {
        match &stage.block {
            Block::Dispatch { layer, .. } => self.dispatch(*layer, stage, cx),
            Block::MoeLocal {
                layer,
                arithmetic,
                observed,
            } => self.local((*layer, *observed), arithmetic, stage, cx),
            Block::Exchange {
                layer,
                target,
                arithmetic,
            } => self.exchange((*layer, *target), arithmetic, stage, cx),
            Block::Combine { layer, .. } => self.combine(*layer, stage, cx),
            _ => Err(Error::capability(SplitError::Foreign)),
        }
    }
}
