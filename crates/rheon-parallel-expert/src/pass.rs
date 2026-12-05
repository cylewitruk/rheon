//! The pass that splits layers of experts between ranks, and its lowering on the rank that routes.

use std::{
    collections::{BTreeMap, HashMap},
    marker::PhantomData,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Batch as _, BufferWriter as _, DeviceBuffer as _, Error, Expert as _, ExpertCatalog,
    ExpertKey, ExpertStore, Experts, Guesses, LayerExperts, PickId, Picks, ReadBack, Result,
    SequenceState, Signal as _,
    ir::{Block, Bound, Lane, Stage, StepPlan, ValueId, ValueKind},
    lower::{Lower, LowerCx},
};
use rheon_layers_moe::{MoeCombine, PickRows, RunsExperts};
use rheon_plan::{Pass, Takes};
use rheon_transport::Requests;

use crate::{
    Mark, Marks, Placement,
    request::{counted, needed, pack},
};

/// How long a rank waits for another's reply.
const PATIENCE: Duration = Duration::from_secs(60);

/// A reply to wait for until when, where to write it, and what to tell then.
struct Job<B: Backend, L: Requests> {
    ticket: L::Ticket,
    rows: usize,
    sent: Instant,
    until: Instant,
    writer: <B::Buffer as rheon_core::DeviceBuffer>::Writer,
    len: usize,
    signal: B::Signal,
}

/// Splits each layer of experts by `placement`: this rank runs its own with `store`, and asks each other rank that runs any of them
/// over its link. A layer whose experts are all here stays one block.
pub struct ExpertParallel<B: Backend, X: Experts, L: Requests, S, G = ()> {
    backend: Arc<B>,
    placement: Placement,
    links: Arc<BTreeMap<u16, L>>,
    store: S,
    /// To each link's thread, which waits for its replies.
    replies: BTreeMap<u16, Mutex<mpsc::Sender<Job<B, L>>>>,
    marks: Arc<Marks>,
    guesses: G,
    experts: PhantomData<fn() -> X>,
}

impl<B, X, L, S> ExpertParallel<B, X, L, S>
where
    B: Backend,
    X: Experts,
    L: Requests + 'static,
{
    /// The pass on the rank that routes: `links` to the other ranks by their number, and this rank's `store`.
    pub fn new(backend: Arc<B>, placement: Placement, links: BTreeMap<u16, L>, store: S) -> Self {
        let links = Arc::new(links);
        let marks = Arc::new(Marks::default());
        let replies = links.keys().map(|&peer| {
            let (replies, waiting) = mpsc::channel::<Job<B, L>>();
            let (links, marks) = (Arc::clone(&links), Arc::clone(&marks));
            // Takes each reply of `peer`, writes it where the step reads it, and lets the step go on.
            thread::spawn(move || {
                for job in waiting {
                    let (link, mut ticket) = (&links[&peer], Some(job.ticket));
                    let mut claimed = None;
                    // Straight into the rows the step reads.
                    let outcome = job.writer.write_with(0, job.len, |into| {
                        let ticket = ticket.take().ok_or(Error::Unsupported("a second claim"))?;
                        let got = link.wait(ticket, into, Some(job.until))?;
                        claimed = Some(marks.add(Mark::Answer, job.rows, job.sent));
                        if got == into.len() {
                            Ok(())
                        } else {
                            let len = into.len();
                            Err(Error::Shape(format!("a reply of {got} bytes for {len}")))
                        }
                    });
                    // Every ticket is claimed, even one whose rows couldn't be written.
                    if let Some(ticket) = ticket {
                        drop(link.wait(ticket, &mut vec![0; job.len], Some(job.until)));
                    }
                    job.signal.complete(outcome);
                    if let Some(claimed) = claimed {
                        marks.add(Mark::Signal, job.rows, claimed);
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
            guesses: (),
            experts: PhantomData,
        }
    }
}

impl<B, X, L, S, G> ExpertParallel<B, X, L, S, G>
where
    B: Backend,
    X: Experts,
    L: Requests,
{
    /// The same, telling `guesses` what each layer asked for and what its router saw: every layer is split, so that each is told.
    pub fn guessing<H: Guesses>(self, guesses: H) -> ExpertParallel<B, X, L, S, H> {
        ExpertParallel {
            backend: self.backend,
            placement: self.placement,
            links: self.links,
            store: self.store,
            replies: self.replies,
            marks: self.marks,
            guesses,
            experts: PhantomData,
        }
    }

    /// Where its exchanges spent their time, as they go on.
    pub fn marks(&self) -> Arc<Marks> {
        Arc::clone(&self.marks)
    }

    /// Tells every other rank that no more requests come. Every link is told; the first failure is returned.
    pub fn stop(&self) -> Result<()> {
        let stopped = self.links.values().map(Requests::stop);
        stopped.fold(Ok(()), Result::and)
    }
}

impl<B, X, L, S, G> Pass<B> for ExpertParallel<B, X, L, S, G>
where
    B: Backend,
    X: Experts,
    L: Requests,
    G: Guesses,
{
    type Lower<'a, Y: Experts>
        = Lowerer<'a, B, X, Y, L, S, G>
    where
        Self: 'a;

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        let mut at = 0;
        while at < plan.stages().len() {
            let Block::Moe { layer, arithmetic } = plan.stages()[at].block.clone() else {
                at += 1;
                continue;
            };
            let peers = self.placement.peers(layer);
            // A layer whose experts are all here stays one block, unless a guesser is to be told of it.
            if peers.is_empty() && !self.guesses.on() {
                at += 1;
                continue;
            }
            let moe = plan.stages_mut().remove(at);
            let [x, route] = moe.inputs[..] else {
                return Err(Error::InvalidConfig("a block of experts".into()));
            };
            let parts = 1 + peers.len();
            let picks: Vec<_> = (0..parts).map(|_| plan.value(ValueKind::Picks)).collect();
            let outs: Vec<_> = (0..parts).map(|_| plan.value(ValueKind::Partial)).collect();
            let stage = |block, lane, inputs: Vec<ValueId>, outputs: Vec<ValueId>| Stage {
                block,
                lane,
                inputs,
                outputs,
                states: Vec::new(),
            };
            let count =
                u16::try_from(parts).map_err(|_| Error::InvalidConfig("too many ranks".into()))?;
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
            // The shared expert goes before this rank's own, which may have to be loaded.
            let shared = plan.stages().get(at).is_some_and(|next| {
                matches!(next.block, Block::FeedForward { .. }) && next.inputs[..] == [x]
            });
            if shared {
                stages.push(plan.stages_mut().remove(at));
            }
            stages.push(stage(
                Block::MoeLocal { layer, arithmetic },
                Lane::Gpu,
                vec![x, picks[0]],
                vec![outs[0]],
            ));
            let mut inputs = vec![route];
            for (picks, out) in picks.iter().zip(&outs) {
                inputs.extend([*picks, *out]);
            }
            stages.push(stage(
                Block::Combine {
                    layer,
                    parts: count,
                },
                Lane::Gpu,
                inputs,
                moe.outputs,
            ));
            let added = stages.len();
            plan.stages_mut().splice(at..at, stages);
            at += added;
        }
        Ok(())
    }

    fn lowerer<'a, Y: Experts>(
        &'a self,
        experts: Option<&'a ExpertCatalog<Y>>,
    ) -> Lowerer<'a, B, X, Y, L, S, G> {
        Lowerer {
            pass: self,
            experts,
            waits: Mutex::default(),
        }
    }
}

/// Lowers the blocks that [`ExpertParallel`] puts in a plan, for a model's experts `Y`, which have to be `X`.
pub struct Lowerer<'a, B: Backend, X: Experts, Y: Experts, L: Requests, S, G = ()> {
    pass: &'a ExpertParallel<B, X, L, S, G>,
    experts: Option<&'a ExpertCatalog<Y>>,
    /// The completion of each exchange's reply, by the value it is bound to.
    waits: Mutex<HashMap<ValueId, B::Completion>>,
}

impl<B: Backend, E: Experts, L: Requests, S, G> Takes<E> for Lowerer<'_, B, E, E, L, S, G> {}

impl<B, X, Y, L, S, G> Lowerer<'_, B, X, Y, L, S, G>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    L: Requests,
    S: ExpertStore<B>,
    G: Guesses,
    Y::By: RunsExperts<B, Y>,
{
    fn layer(&self, layer: u16) -> Result<&LayerExperts<Y>> {
        let experts = self
            .experts
            .ok_or(Error::Unsupported("a model without experts"))?;
        experts.layer(layer)
    }

    fn dispatch<T: SequenceState>(
        &self,
        layer: u16,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let route = cx.values.route(stage.inputs[0])?;
        self.pass.guesses.picked(layer, route);
        let placement = &self.pass.placement;
        let peers = placement.peers(layer);
        if 1 + peers.len() != stage.outputs.len() {
            return Err(Error::InvalidConfig("a split of another placement".into()));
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
                sets[part].push((PickId { row, position }, expert));
            }
        }
        let rows = route.rows.len();
        for (mut picks, &out) in sets.into_iter().zip(&stage.outputs) {
            picks.sort_by_key(|&(_, expert)| expert);
            cx.values.bind(out, Bound::Picks(Picks { rows, picks }))?;
        }
        Ok(())
    }

    fn local<T: SequenceState>(
        &self,
        layer: u16,
        arithmetic: &rheon_core::RecordArithmetic,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let [x, picks] = stage.inputs[..] else {
            return Err(Error::InvalidConfig("a rank's own experts".into()));
        };
        let records = self.layer(layer)?;
        let params = records.params();
        let picks = cx.values.picks(picks)?;
        let activations = Y::Kind::activations(params);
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
        let x = cx.values.buffer(x)?;
        // What is needed is asked for first; then the guesser hears of it, and of what the router saw, which is done: the route
        // landed.
        if guesses.on() {
            guesses.asked(layer);
            let saw = |x: &[u8]| guesses.saw(layer, x, activations.dtype, picks.rows);
            self.pass.backend.read_with(x, saw)?;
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
            return Err(Error::InvalidConfig("an exchange".into()));
        };
        let picks = cx.values.picks(picks)?;
        let activations = Y::Kind::activations(self.layer(layer)?.params());
        let desc = activations.rows(picks.picks.len());
        let mut rows = self.pass.backend.alloc_unset(&desc)?;
        // Nothing to ask for.
        if picks.picks.is_empty() {
            return cx.values.bind(stage.outputs[0], Bound::Buffer(rows));
        }
        let (Some(link), Some(replies)) =
            (self.pass.links.get(&peer), self.pass.replies.get(&peer))
        else {
            return Err(Error::InvalidConfig(format!("no link to rank {peer}")));
        };
        let begun = Instant::now();
        // The route is on the host, so the rows it was made from are done.
        let pack = |x: &[u8]| pack(layer, arithmetic, picks.rows, &picks.picks, x);
        let asked = (self.pass.backend.read_with(cx.values.buffer(x)?, pack)?)
            .ok_or_else(|| Error::Shape("a request too large to send".into()))?;
        let (signal, completion) = self.pass.backend.host_completion()?;
        let writer = rows.writer();
        let until = Instant::now() + PATIENCE;
        let ticket = link.submit(u64::from(layer), &asked, desc.byte_len(), Some(until))?;
        let sent = self.pass.marks.add(Mark::Pack, picks.rows, begun);
        let job = Job {
            ticket,
            rows: picks.rows,
            sent,
            until,
            writer,
            len: desc.byte_len(),
            signal,
        };
        (replies.lock().unwrap_or_else(PoisonError::into_inner))
            .send(job)
            .map_err(|_| {
                Error::InvalidConfig(format!("the thread of rank {peer}'s replies has ended"))
            })?;
        (self.waits.lock().unwrap_or_else(PoisonError::into_inner))
            .insert(stage.outputs[0], completion);
        cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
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
            .ok_or_else(|| Error::InvalidConfig("a sum of experts".into()))?;
        let (sets, _) = sets.as_chunks::<2>();
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        for [_, rows] in sets {
            if let Some(wait) = waits.remove(rows) {
                cx.batch.wait(&wait);
            }
        }
        drop(waits);
        let v = &*cx.values;
        let route = v.route(route)?;
        let answered: Vec<(Vec<PickId>, &B::Buffer)> = (sets.iter())
            .map(|&[picks, rows]| {
                let picks = v.picks(picks)?.picks.iter().map(|&(pick, _)| pick);
                Ok((picks.collect(), v.buffer(rows)?))
            })
            .collect::<Result<_>>()?;
        let parts: Vec<_> = (answered.iter())
            .filter(|(picks, _)| !picks.is_empty())
            .map(|(picks, rows)| PickRows { picks, rows: *rows })
            .collect();
        let activations = Y::Kind::activations(self.layer(layer)?.params());
        let mut out = self
            .pass
            .backend
            .alloc_unset(&activations.rows(route.rows.len()))?;
        self.pass
            .backend
            .moe_combine(cx.batch, &activations, route, &parts, &mut out)?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

impl<B, X, Y, L, S, G, T> Lower<B, T> for Lowerer<'_, B, X, Y, L, S, G>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    Y: Experts,
    L: Requests,
    S: ExpertStore<B>,
    G: Guesses,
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
            Block::MoeLocal { layer, arithmetic } => self.local(*layer, arithmetic, stage, cx),
            Block::Exchange {
                layer,
                peer,
                arithmetic,
            } => self.exchange((*layer, *peer), arithmetic, stage, cx),
            Block::Combine { layer, .. } => self.combine(*layer, stage, cx),
            _ => Err(Error::Unsupported("a block of somebody else's")),
        }
    }
}
