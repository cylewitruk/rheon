//! The pass that splits layers of experts between ranks, and its lowering on the rank that routes.

use std::{
    collections::{BTreeMap, HashMap},
    marker::PhantomData,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Activations, Backend, Batch as _, BufferWriter as _, DType, DeviceBuffer as _, Error,
    Expert as _, ExpertCatalog, ExpertKey, ExpertStore, Experts, Guesses, LayerExperts, Need,
    ParamUse, PickId, Picks, ReadBack, Result, SequenceState, Signal as _, TensorDesc,
    ir::{
        Back, Block, Bound, Fragment, FragmentInput, FragmentOutput, FragmentStage, Lane, Observed,
        Operands, Signature, Stage, StepPlan, ValueId, ValueKind,
    },
    lower::{Lower, LowerCx},
    observed_by,
    pass::{Pass, Takes},
};
use rheon_layers::moe::{MoeCombine, PickRows, RunsExperts, Sum};
use rheon_transport::{Lengths, Requests};

use crate::{
    Acknowledged, Mark, Marks, Placement, Sent,
    landing::{Copied, Exchange},
    of_rank,
    request::{counted, needed, pack, pack_into, packed_len},
};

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
    /// Training a split sum with a shared expert is unsupported.
    #[error("training a block of experts with a shared expert in their sum, split over ranks")]
    Shared,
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
    /// The block belongs to another rank.
    #[error("a block of somebody else's")]
    Foreign,
}

/// An expert exchange could not be performed.
#[derive(Debug, thiserror::Error)]
pub enum ExchangeError {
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

/// How long a rank waits for another's reply.
const PATIENCE: Duration = Duration::from_secs(60);

/// A reply to wait for until when, where to write it, and what to tell then.
struct Copy<B: Backend, L: Requests> {
    ticket: L::Ticket,
    sent: Sent,
    until: Instant,
    writer: <B::Buffer as rheon_core::DeviceBuffer>::Writer,
    len: usize,
    signal: B::Signal,
}

/// Where a link's thread hears of the replies to wait for.
type Replies<B, L, M> = Mutex<mpsc::Sender<Job<B, L, M>>>;

/// Of an exchange whose reply lands: its layer, the peer, and where the reply lands.
type Placed<P> = (u16, u16, P);

/// A reply to wait for: copied, or landing where the device reads it.
enum Job<B: Backend, L: Requests, M: Exchange<B, L>> {
    Copied(Copy<B, L>),
    Landed {
        landing: M::Landing,
        sent: Sent,
        /// The reply's bytes.
        reply: usize,
        until: Instant,
    },
}

/// Splits each layer of experts by `placement`: this rank runs its own with `store`, and asks each other rank that runs any of them
/// over its link. A layer whose experts are all here stays one block. `M` says how replies come back: copied ([`Copied`]), or landing
/// where the device reads them ([`Landing`](crate::Landing)).
pub struct ExpertParallel<
    B: Backend,
    X: Experts,
    L: Requests,
    S,
    G = (),
    M: Exchange<B, L> = Copied,
> {
    backend: Arc<B>,
    placement: Placement,
    links: Arc<BTreeMap<u16, L>>,
    store: S,
    /// To each link's thread, which waits for its replies.
    replies: BTreeMap<u16, Replies<B, L, M>>,
    marks: Arc<Marks>,
    /// Steps lowered so far.
    steps: AtomicU64,
    guesses: G,
    /// Exchanges that could have landed, but were copied as another peer's reply of the layer landed.
    policy: AtomicU64,
    /// What the other ranks acknowledged of their guessers, once they are told the placement.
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

impl<B, X, L, S> ExpertParallel<B, X, L, S>
where
    B: Backend,
    X: Experts,
    L: Requests + 'static,
{
    /// The pass on the rank that routes: `links` to the other ranks by their number, and this rank's `store`.
    pub fn new(backend: Arc<B>, placement: Placement, links: BTreeMap<u16, L>, store: S) -> Self {
        Self::exchanging(backend, placement, links, store)
    }
}

impl<B, X, L, S, M> ExpertParallel<B, X, L, S, (), M>
where
    B: Backend,
    X: Experts,
    L: Requests + 'static,
    M: Exchange<B, L>,
{
    /// As [`new`](ExpertParallel::new), its replies coming back as `M` says.
    pub fn exchanging(
        backend: Arc<B>,
        placement: Placement,
        links: BTreeMap<u16, L>,
        store: S,
    ) -> Self {
        let links = Arc::new(links);
        let marks = Arc::new(Marks::default());
        let replies = links.keys().map(|&peer| {
            let (replies, waiting) = mpsc::channel::<Job<B, L, M>>();
            let (links, marks) = (Arc::clone(&links), Arc::clone(&marks));
            // Takes each reply of `peer`, writes it where the step reads it (or lets it land), and lets the step go on. Every
            // reply is claimed, also one whose step went away.
            thread::spawn(move || {
                for job in waiting {
                    let job = match job {
                        Job::Copied(job) => job,
                        Job::Landed {
                            landing,
                            sent,
                            reply,
                            until,
                        } => {
                            // The combine waits for the reply to land, which is marked first; a failure fails it.
                            let landed = || marks.answered(sent, reply, true);
                            drop(M::wait(&links[&peer], landing, Some(until), landed));
                            continue;
                        }
                    };
                    let (link, mut ticket) = (&links[&peer], Some(job.ticket));
                    // Straight into the rows the step reads.
                    let outcome = job.writer.write_with(0, job.len, |into| {
                        let ticket = ticket.take().ok_or(Error::contract(ExchangeError::Claim))?;
                        let got = link.wait(ticket, into, Some(job.until))?;
                        if got == into.len() {
                            Ok(())
                        } else {
                            let len = into.len();
                            Err(Error::mismatch(ExchangeError::Reply { got, len }))
                        }
                    });
                    // Every ticket is claimed, even one whose rows couldn't be written.
                    if let Some(ticket) = ticket {
                        drop(link.wait(ticket, &mut vec![0; job.len], Some(job.until)));
                    }
                    // Marked before the step goes on, so that a step that ended has all its answers.
                    let whole = outcome.is_ok();
                    if whole {
                        marks.answered(job.sent, job.len, false);
                    }

                    let signalling = Instant::now();
                    job.signal.complete(outcome);
                    if whole {
                        marks.add(Mark::Signal, job.sent.rows, signalling);
                    }
                }
            });
            (peer, Mutex::new(replies))
        });
        Self {
            backend,
            placement,
            replies: replies.collect(),
            links,
            store,
            marks,
            steps: AtomicU64::new(0),
            guesses: (),
            policy: AtomicU64::new(0),
            peers: OnceLock::new(),
            experts: PhantomData,
        }
    }
}

impl<B, X, L, S, G, M> ExpertParallel<B, X, L, S, G, M>
where
    B: Backend,
    X: Experts,
    L: Requests,
    M: Exchange<B, L>,
{
    /// The same, telling `guesses` what each layer asked for and what its router saw: every layer is split, so that each is told.
    pub fn guessing<H: Guesses>(self, guesses: H) -> ExpertParallel<B, X, L, S, H, M> {
        ExpertParallel {
            backend: self.backend,
            placement: self.placement,
            links: self.links,
            store: self.store,
            replies: self.replies,
            marks: self.marks,
            steps: self.steps,
            guesses,
            policy: self.policy,
            peers: self.peers,
            experts: PhantomData,
        }
    }

    /// Keeps what the other ranks acknowledged of their guessers, and what each layer's experts read: each plan's layers are checked
    /// against them from now on. Before, no other rank's guesser is checked. Only once.
    pub fn told(&self, peers: Peers) -> Result<()> {
        (self.peers.set(peers)).map_err(|_| Error::contract(ObservationError::Repeated))
    }

    /// Exchanges that could have landed, but were copied as another peer's reply of the same layer landed: one lands a combine.
    pub fn copied_by_policy(&self) -> u64 {
        self.policy.load(Ordering::Relaxed)
    }

    /// Where its exchanges spent their time, as they go on.
    pub fn marks(&self) -> Arc<Marks> {
        Arc::clone(&self.marks)
    }

    /// Tells every other rank that no more requests come, by `until` if given. Every link is told; the first failure is returned.
    pub fn stop(&self, until: Option<Instant>) -> Result<()> {
        let stopped = self.links.values().map(|link| link.stop(until));
        stopped.fold(Ok(()), Result::and)
    }
}

impl<B, X, L, S, G, M> Pass<B> for ExpertParallel<B, X, L, S, G, M>
where
    B: Backend,
    X: Experts,
    L: Requests,
    G: Guesses,
    M: Exchange<B, L>,
{
    type Lower<'a, Y: Experts>
        = Lowerer<'a, B, X, Y, L, S, G, M>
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
            if peers.is_empty() && !self.guesses.on() {
                at += 1;
                continue;
            }
            let (x, route, term) = operands(&plan.stages()[at], in_sum, trains)?;
            let (observed, apart) = self.observed(plan, (at, layer), (x, route))?;
            let moe = plan.stages_mut().remove(at);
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
            for (i, &peer) in peers.iter().enumerate() {
                let exchange = Block::Exchange {
                    layer,
                    peer,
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
    ) -> Lowerer<'a, B, X, Y, L, S, G, M> {
        Lowerer {
            pass: self,
            step: 1 + self.steps.fetch_add(1, Ordering::Relaxed),
            experts,
            waits: Mutex::default(),
            landed: Mutex::default(),
        }
    }
}

impl<B, X, L, S, G, M> ExpertParallel<B, X, L, S, G, M>
where
    B: Backend,
    X: Experts,
    L: Requests,
    G: Guesses,
    M: Exchange<B, L>,
{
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
    if trains && in_sum {
        return Err(Error::capability(SplitError::Shared));
    }
    Ok(operands)
}

/// Carries what block of experts `moe` declares of its gradients onto the `stages` put in its place: the rows' through each part,
/// the route's through the combine. For a plan that `trains`, also returns their backward.
fn carry(moe: &Stage, stages: &mut [Stage], trains: bool) -> Result<Option<Fragment>> {
    let (&[x, route, ..], &[into_x, into_route, ..]) =
        (&moe.inputs[..], &moe.grads.differentiable[..])
    else {
        return Err(Error::contract(SplitError::Block));
    };
    for stage in &mut *stages {
        match stage.block {
            Block::MoeLocal { .. } | Block::Exchange { .. } => {
                stage.grads.differentiable[0] = into_x;
            }
            Block::Combine { .. } => stage.grads.differentiable[0] = into_route,
            _ => {}
        }
    }
    // Only a plan that trains needs the backward; inference builds none.
    if !trains {
        return Ok(None);
    }
    let into = Contributes {
        x: into_x.then_some(x),
        route: into_route.then_some(route),
    };
    fragment(moe.origin, &moe.params, stages, x, route, into).map(Some)
}

/// What a split block of experts' backward contributes to: the rows' gradient, the route's, each if the block declared it.
#[derive(Clone, Copy)]
struct Contributes {
    x: Option<ValueId>,
    route: Option<ValueId>,
}

/// The backward of a block of experts split over ranks: each part, local or a peer's, gives its picks' input gradient and weight
/// gradient (each only if `into` has it) from the rows' output gradient, and a gather in [`Block::Dispatch`]'s place adds them, in
/// route-combine order, into one contribution to the rows' gradient and one to the route's. A stage's signature says which it
/// gives.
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
        parts.push(FragmentStage {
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

/// Lowers the blocks that [`ExpertParallel`] puts in a plan, for a model's experts `Y`, which have to be `X`.
pub struct Lowerer<
    'a,
    B: Backend,
    X: Experts,
    Y: Experts,
    L: Requests,
    S,
    G = (),
    M: Exchange<B, L> = Copied,
> {
    pass: &'a ExpertParallel<B, X, L, S, G, M>,
    /// Which step it lowers, for its marks.
    step: u64,
    experts: Option<&'a ExpertCatalog<Y>>,
    /// The completion of each exchange's reply, by the value it is bound to.
    waits: Mutex<HashMap<ValueId, B::Completion>>,
    /// Of each exchange whose reply lands, by the value its output is bound to: its layer, the peer, and where the reply lands, for
    /// the combine to read.
    landed: Mutex<HashMap<ValueId, Placed<M::Landed>>>,
}

impl<B: Backend, E: Experts, L: Requests, S, G, M: Exchange<B, L>> Takes<E>
    for Lowerer<'_, B, E, E, L, S, G, M>
{
}

impl<B, X, Y, L, S, G, M> Lowerer<'_, B, X, Y, L, S, G, M>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    L: Requests,
    S: ExpertStore<B>,
    G: Guesses,
    M: Exchange<B, L>,
    Y::By: RunsExperts<B, Y>,
{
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
        arithmetic: &rheon_core::RecordArithmetic,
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
            Y::By::experts(
                &*self.pass.backend,
                cx.batch,
                params,
                records,
                arithmetic,
                x,
                experts,
                &mut rows,
            )?;
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
    }

    fn exchange<T: SequenceState>(
        &self,
        (layer, peer): (u16, u16),
        arithmetic: &rheon_core::RecordArithmetic,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let [x, picks] = stage.inputs[..] else {
            return Err(Error::contract(SplitError::Exchange));
        };
        let picks = cx.values.picks(picks)?;
        let activations = Y::Kind::activations(self.layer(layer)?.params());
        activations
            .rows(picks.rows)
            .check_bytes(cx.values.buffer(x)?.byte_len())?;
        let desc = activations.rows(picks.picks.len());
        // Nothing to ask for.
        if picks.picks.is_empty() {
            let rows = self.pass.backend.alloc_unset(&desc)?;
            return cx.values.bind(stage.outputs[0], Bound::Buffer(rows));
        }
        let (Some(link), Some(replies)) =
            (self.pass.links.get(&peer), self.pass.replies.get(&peer))
        else {
            return Err(Error::contract(ExchangeError::Link { peer }));
        };
        let begun = Instant::now();
        if M::LANDS {
            let to = (layer, peer, stage.outputs[0]);
            let x = cx.values.buffer(x)?;
            if let Some(place) = self.land(to, arithmetic, (picks, x), (link, replies), begun)? {
                return cx.values.bind(stage.outputs[0], Bound::Buffer(place));
            }
        }
        let mut rows = self.pass.backend.alloc_unset(&desc)?;
        // The route is on the host, so the rows it was made from are done.
        let pack = |x: &[u8]| pack(layer, arithmetic, picks, x);
        let asked = (self.pass.backend.read_with(cx.values.buffer(x)?, pack)?)
            .ok_or_else(|| Error::mismatch(ExchangeError::Length))?;
        let (signal, completion) = self.pass.backend.host_completion()?;
        let writer = rows.writer();
        let until = Instant::now() + PATIENCE;
        let ticket = link.submit(u64::from(layer), &asked, desc.byte_len(), Some(until))?;
        let at = self.pass.marks.add(Mark::Pack, picks.rows, begun);
        let sent = Sent {
            step: self.step,
            layer,
            peer,
            rows: picks.rows,
            request: asked.len(),
            at,
        };
        let job = Copy {
            ticket,
            sent,
            until,
            writer,
            len: desc.byte_len(),
            signal,
        };
        (replies.lock().unwrap_or_else(PoisonError::into_inner))
            .send(Job::Copied(job))
            .map_err(|_| {
                of_rank(
                    usize::from(peer),
                    "receive expert replies",
                    Error::WorkerLost,
                )
            })?;
        (self.waits.lock().unwrap_or_else(PoisonError::into_inner))
            .insert(stage.outputs[0], completion);
        cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
    }

    /// Sends the request for `picks` of `x` so that its reply lands where the device reads it, if it can, for the exchange whose output
    /// is `out`: returns the place to bind there, whose word says where the reply is once it is in. `None` to copy instead: it can't
    /// land, or another peer's reply of the layer lands already (one lands a combine).
    fn land(
        &self,
        (layer, peer, out): (u16, u16, ValueId),
        arithmetic: &rheon_core::RecordArithmetic,
        (picks, x): (&Picks, &B::Buffer),
        (link, replies): (&L, &Replies<B, L, M>),
        begun: Instant,
    ) -> Result<Option<B::Buffer>> {
        let activations = Y::Kind::activations(self.layer(layer)?.params());
        let request = packed_len(arithmetic, picks.picks.len(), x.byte_len())
            .ok_or_else(|| Error::mismatch(ExchangeError::Length))?;
        let lengths = Lengths {
            request,
            reply: activations.rows(picks.picks.len()).byte_len(),
            value: activations.dtype.size_bytes(),
        };
        let mut landed = self.landed.lock().unwrap_or_else(PoisonError::into_inner);
        if landed.values().any(|&(at, _, _)| at == layer) {
            if M::fits(link, lengths) {
                self.pass.policy.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(None);
        }
        let until = Instant::now() + PATIENCE;
        // The route is on the host, so the rows it was made from are done.
        let submitted = self.pass.backend.read_with(x, |x| {
            let pack = |into: &mut [u8]| {
                pack_into(into, layer, arithmetic, picks, x)
                    .ok_or_else(|| Error::contract(ExchangeError::Packing))
            };
            M::submit(link, u64::from(layer), lengths, pack, Some(until))
        })??;
        let Some((landing, placed)) = submitted else {
            return Ok(None);
        };
        let at = self.pass.marks.add(Mark::Pack, picks.rows, begun);
        let sent = Sent {
            step: self.step,
            layer,
            peer,
            rows: picks.rows,
            request: lengths.request,
            at,
        };
        let job = Job::Landed {
            landing,
            sent,
            reply: lengths.reply,
            until,
        };
        (replies.lock().unwrap_or_else(PoisonError::into_inner))
            .send(job)
            .map_err(|_| {
                of_rank(
                    usize::from(peer),
                    "receive expert replies",
                    Error::WorkerLost,
                )
            })?;
        landed.insert(out, (layer, peer, placed));
        // The exchange's output is only a name here: the combine reads what landed.
        Ok(Some(
            self.pass
                .backend
                .alloc_unset(&TensorDesc::new(DType::U32, [1]))?,
        ))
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
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        for [_, rows] in sets {
            if let Some(wait) = waits.remove(rows) {
                cx.batch.wait(&wait);
            }
        }
        drop(waits);
        // The set whose reply landed, if one did.
        let placed = {
            let mut landed = self.landed.lock().unwrap_or_else(PoisonError::into_inner);
            sets.iter()
                .find_map(|&[picks, rows]| Some((picks, rows, landed.remove(&rows)?)))
        };
        let v = &*cx.values;
        let route = v.route(route)?;
        let answered: Vec<(Vec<PickId>, &B::Buffer)> = (sets.iter())
            .filter(|&&[_, rows]| placed.as_ref().is_none_or(|&(_, at, _)| at != rows))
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
        match placed {
            Some((picks, _, (_, _, landed))) => {
                let picks: Vec<_> = v
                    .picks(picks)?
                    .picks
                    .iter()
                    .map(|&(pick, _)| pick)
                    .collect();
                let backend = &*self.pass.backend;
                // The batch keeps the reply where it landed until it has read it.
                M::combine(
                    backend,
                    cx.batch,
                    &activations,
                    route,
                    &parts,
                    &picks,
                    &landed,
                    sum,
                    &mut out,
                )?;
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

impl<B, X, Y, L, S, G, M, T> Lower<B, T> for Lowerer<'_, B, X, Y, L, S, G, M>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    L: Requests,
    S: ExpertStore<B>,
    G: Guesses,
    M: Exchange<B, L>,
    Y::By: RunsExperts<B, Y>,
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
                peer,
                arithmetic,
            } => self.exchange((*layer, *peer), arithmetic, stage, cx),
            Block::Combine { layer, .. } => self.combine(*layer, stage, cx),
            _ => Err(Error::capability(SplitError::Foreign)),
        }
    }
}
