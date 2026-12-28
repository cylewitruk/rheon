//! Lowers the frozen backward of the expert parallelism fragment.

use rheon_core::{
    Activations, Backend, Batch as _, BatchId, CacheRows, Cut, DType, DeviceBuffer as _, Error,
    Expert as _, ExpertCatalog, Experts, Guesses, LayerExperts, ParamUse, ReadBack,
    RecordArithmetic, Result, SequenceState, TensorDesc,
    capability::ResidentStore,
    ir::{Back, Bindings, Block, Bound, Operands, Signature, Stage, StepPlan, ValueId, ValueKind},
    lower::{Lower, LowerCx},
    pass::{ParameterOwner, Takes, TrainAttempt, TrainsPass},
};
use rheon_layers::{
    base::{CopyRows, copy_gradient},
    moe::{ExpertBackward, MoeCombine, PickRows, Sum},
};
use std::sync::{Mutex, PoisonError};

use super::{ExpertCall, ExpertParallel, ExpertPlan, ExpertWork, SplitError, work_id};
use crate::{
    BackwardId, BackwardShare, PickGradients, Provides, ProvidesBackward, of_rank, request::experts,
};

impl<B, X, P, S, G, W> TrainsPass<B> for ExpertParallel<B, X, P, S, G, W>
where
    B: Backend,
    X: Experts,
    P: ProvidesBackward<B>,
    S: ResidentStore<B>,
    G: Guesses,
    W: ExpertPlan,
{
    type LowerBack<'a, Y: Experts>
        = BackwardLowerer<'a, B, X, Y, P, S, G, W>
    where
        Self: 'a;

    fn training_uses(&self, uses: &mut Vec<ParamUse>) {
        self.work.training_uses(uses);
    }

    fn parameter_owners(&self, names: &mut Vec<ParameterOwner>) {
        self.work.parameter_owners(names);
    }
    fn resume_owners(&self, versions: &[(String, u64)], count: u32) {
        self.work.resume(versions, count);
    }

    fn begin_attempt(&self, attempt: TrainAttempt) -> Result<()> {
        self.work.begin(attempt)
    }
    fn prepare_attempt(&self, attempt: TrainAttempt) -> Result<()> {
        self.work.prepare(attempt)
    }
    fn publish_attempt(&self, attempt: TrainAttempt) {
        self.work.publish(attempt);
    }
    fn discard_attempt(&self, attempt: TrainAttempt) {
        self.work.discard(attempt);
    }

    fn backward_cuts(&self, plan: &StepPlan<B>, cuts: &mut Vec<Cut>) {
        distributed_cuts(plan, cuts);
    }

    fn back_lowerer<'a, Y: Experts>(
        &'a self,
        catalog: Option<&'a ExpertCatalog<Y>>,
    ) -> Self::LowerBack<'a, Y> {
        BackwardLowerer {
            pass: self,
            catalog,
            host: Mutex::default(),
        }
    }
}

/// Finishes both operands before the first local or remote stage of an exchange group.
fn distributed_cuts<B: Backend>(plan: &StepPlan<B>, cuts: &mut Vec<Cut>) {
    let rows = |stage: &Stage| match (&stage.block, stage.inputs.as_slice()) {
        (Block::Back(back), [dy, x, ..])
            if matches!(back.of, Block::MoeLocal { .. } | Block::Exchange { .. }) =>
        {
            Some([*x, *dy])
        }
        _ => None,
    };
    let mut start = 0;
    for group in plan
        .stages()
        .chunk_by(|a, b| rows(a).is_some() && rows(a) == rows(b))
    {
        if let Some(ids) = rows(&group[0])
            && group.iter().any(|stage| matches!(&stage.block, Block::Back(back) if matches!(back.of, Block::Exchange { .. })))
            && ids.into_iter().any(|id| plan.producer(id).is_some_and(|at| at < start))
        {
            cuts.push(Cut::Land(start));
        }
        start += group.len();
    }
}

/// Lowers a pass's backward fragment for a chunk, keeping at most one pair of operands on the host.
pub struct BackwardLowerer<'a, B: Backend, X: Experts, Y: Experts, P: Provides<B>, S, G, W = ()> {
    pass: &'a ExpertParallel<B, X, P, S, G, W>,
    catalog: Option<&'a ExpertCatalog<Y>>,
    host: Mutex<Option<HostRows>>,
}

/// The shared readback for the consecutive owner exchanges of one block.
struct HostRows {
    step: BatchId,
    ids: [ValueId; 2],
    x: Vec<u8>,
    dy: Vec<u8>,
}

impl HostRows {
    /// Shares the finished readback across the peers of this block and capture.
    fn read<'a, B: ReadBack>(
        cache: &'a mut Option<Self>,
        (step, ids): (BatchId, [ValueId; 2]),
        backend: &B,
        (x, dy): (&B::Buffer, &B::Buffer),
    ) -> Result<(&'a [u8], &'a [u8])> {
        if cache
            .as_ref()
            .is_none_or(|rows| rows.step != step || rows.ids != ids)
        {
            *cache = Some(Self {
                step,
                ids,
                x: backend.read_back(x)?,
                dy: backend.read_back(dy)?,
            });
        }
        let rows = cache
            .as_ref()
            .ok_or_else(|| Error::contract(SplitError::Backward))?;
        Ok((&rows.x, &rows.dy))
    }
}

impl<B: Backend, E: Experts, P: Provides<B>, S, G, W> Takes<E>
    for BackwardLowerer<'_, B, E, E, P, S, G, W>
{
}

/// The two outputs as private step bindings until their producer is ready.
type Outputs<B> = PickGradients<(ValueId, <B as Backend>::Buffer)>;

impl<B, X, Y, P, S, G, W> BackwardLowerer<'_, B, X, Y, P, S, G, W>
where
    B: MoeCombine + CopyRows + ReadBack,
    X: Experts,
    Y: Experts,
    W: ExpertWork<B, Y>,
    P: ProvidesBackward<B>,
    S: ResidentStore<B>,
{
    /// The model's layer metadata, including layouts of remote records.
    fn layer(&self, layer: u16) -> Result<&LayerExperts<Y>> {
        self.catalog
            .ok_or(Error::capability(SplitError::Empty))?
            .layer(layer)
    }

    /// Allocates exactly the cotangents the fragment asks the part to produce.
    fn outputs(
        &self,
        (stage, signature, values): (&Stage, &Signature, &Bindings<B>),
        rows: Activations,
        picks: usize,
    ) -> Result<Outputs<B>> {
        let output = |kind, desc| {
            stage
                .outputs
                .iter()
                .copied()
                .zip(&signature.outputs)
                .find_map(|(id, &of)| (of == kind && values.needs(id)).then_some(id))
                .map(|id| {
                    self.pass
                        .backend
                        .alloc_unset(&desc)
                        .map(|buffer| (id, buffer))
                })
                .transpose()
        };
        Ok(PickGradients {
            inputs: output(ValueKind::Partial, rows.rows(picks))?,
            weights: output(ValueKind::Weights, TensorDesc::new(DType::F32, [picks]))?,
        })
    }

    /// Runs a local or remote part of this backward from its saved picks.
    fn part<T: SequenceState>(
        &self,
        (layer, peer, arithmetic): (u16, Option<u16>, &RecordArithmetic),
        (stage, signature): (&Stage, &Signature),
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let [dy, x, _, picks] = stage.inputs[..] else {
            return Err(Error::contract(SplitError::Backward));
        };
        let id = work_id(cx, layer, stage.origin);
        let values = &mut *cx.values;
        let picks = values.picks(picks)?;
        let records = self.layer(layer)?;
        let params = records.params();
        let activations = Y::Kind::activations(params);
        let gradient = Activations {
            dtype: DType::F32,
            width: activations.width,
        };
        let mut out = self.outputs((stage, signature, values), gradient, picks.picks.len())?;
        let mut host = self.host.lock().unwrap_or_else(PoisonError::into_inner);
        if peer.is_none() {
            // The previous exchange group has finished packing its requests.
            *host = None;
        }
        let work = out.inputs.is_some() || out.weights.is_some() || !stage.params.is_empty();
        if !picks.picks.is_empty() && work {
            let backend = &*self.pass.backend;
            let src = values.buffer(x)?;
            let seed = values.buffer(dy)?;
            activations.rows(picks.rows).check_bytes(src.byte_len())?;
            gradient.rows(picks.rows).check_bytes(seed.byte_len())?;
            let inputs = out.inputs.as_mut().map(|(_, buffer)| buffer);
            let weights = out.weights.as_mut().map(|(_, buffer)| buffer);
            if let Some(target) = peer {
                let (step, _) = cx
                    .captures
                    .as_ref()
                    .and_then(|captures| captures.forward())
                    .ok_or_else(|| Error::contract(SplitError::Backward))?;
                let share = BackwardShare {
                    target,
                    placed: target,
                    id: BackwardId {
                        step: step.get(),
                        layer,
                        occurrence: stage.origin,
                    },
                    arithmetic,
                    picks,
                    activations,
                    x: src,
                    dy: seed,
                };
                let ids = [x, dy];
                let cache = &mut *host;
                let read = move || {
                    let cache = cache;
                    HostRows::read(cache, (step, ids), backend, (src, seed))
                };
                let sent = self.pass.provider.send_backward(
                    backend,
                    &share,
                    read,
                    PickGradients { inputs, weights },
                );
                if sent.is_err() {
                    *host = None;
                }
                let done = sent.map_err(|error| {
                    of_rank(usize::from(target), "send its experts' backward", error)
                })?;
                cx.batch.wait(&done);
            } else {
                let leases = experts(&self.pass.store, layer, picks)?;
                self.pass.work.backward(
                    backend,
                    cx.batch,
                    ExpertCall {
                        id,
                        records,
                        arithmetic,
                        experts: leases,
                    },
                    ExpertBackward {
                        listed: None,
                        x: src,
                        dy: seed,
                        inputs,
                        weights,
                    },
                )?;
            }
        }
        if peer.is_some() && self.pass.placement.peers(layer).last().copied() == peer {
            *host = None;
        }
        for (id, buffer) in [out.inputs, out.weights].into_iter().flatten() {
            values.bind(id, Bound::Buffer(buffer))?;
        }
        Ok(())
    }

    /// Gathers inputs and weights in their route orders, independent of reply order.
    fn gather<T: SequenceState>(
        &self,
        layer: u16,
        parts: u16,
        (stage, signature): (&Stage, &Signature),
        cx: &mut LowerCx<'_, B, T>,
    ) -> Result<()> {
        let backend = &*self.pass.backend;
        let records = self.layer(layer)?;
        let activations = Activations {
            dtype: DType::F32,
            width: Y::Kind::activations(records.params()).width,
        };
        let output = |kind| {
            stage
                .outputs
                .iter()
                .copied()
                .zip(&signature.outputs)
                .find_map(|(id, &of)| (of == kind).then_some(id))
        };
        let (dx, dw) = (output(ValueKind::Activation), output(ValueKind::Weights));
        let (&route, shares) = stage
            .inputs
            .split_first()
            .ok_or_else(|| Error::contract(SplitError::Backward))?;
        let stride = 1 + usize::from(dx.is_some()) + usize::from(dw.is_some());
        if shares.len() != usize::from(parts) * stride {
            return Err(Error::contract(SplitError::Backward));
        }
        let route = cx.values.route(route)?;
        let mut rows = Vec::with_capacity(usize::from(parts));
        for share in shares.chunks_exact(stride) {
            let picks = cx.values.picks(share[0])?;
            let order = picks
                .picks
                .iter()
                .map(|&(place, _)| place)
                .collect::<Vec<_>>();
            let inputs = dx.map(|_| cx.values.buffer(share[1])).transpose()?;
            let weights = dw
                .map(|_| cx.values.buffer(share[stride - 1]))
                .transpose()?;
            if let Some(weights) = weights {
                TensorDesc::new(DType::F32, [order.len()]).check_bytes(weights.byte_len())?;
            }
            rows.push((order, inputs, weights));
        }

        let input = dx
            .map(|id| {
                let parts: Vec<_> = rows
                    .iter()
                    .filter(|(picks, _, _)| !picks.is_empty())
                    .filter_map(|(picks, inputs, _)| inputs.map(|rows| PickRows { picks, rows }))
                    .collect();
                let mut out = backend.alloc_unset(&activations.rows(route.rows.len()))?;
                backend.moe_combine(
                    cx.batch,
                    &activations,
                    route,
                    &parts,
                    Sum::Added { shared: None },
                    &mut out,
                )?;
                Ok::<_, Error>((id, out))
            })
            .transpose()?;
        let weight = dw
            .map(|id| {
                let order = rows.iter().flat_map(|(picks, _, _)| picks.iter().copied());
                let places: Vec<_> = route.locate(order)?.into_iter().flatten().collect();
                let desc = TensorDesc::new(DType::F32, [places.len()]);
                let mut out = backend.alloc_unset(&desc)?;
                if !places.is_empty() {
                    let sources: Vec<_> = rows
                        .iter()
                        .filter_map(|(picks, _, buffer)| {
                            Some(CacheRows {
                                buffer: (*buffer)?,
                                start: 0,
                                rows: picks.len(),
                            })
                        })
                        .filter(|rows| rows.rows != 0)
                        .collect();
                    let scalar = size_of::<f32>();
                    let mut joined;
                    let source = if let [only] = sources.as_slice() {
                        only.buffer
                    } else {
                        joined = backend.alloc_unset(&desc)?;
                        backend.copy_rows(cx.batch, scalar, &sources, &mut joined)?;
                        &joined
                    };
                    backend.copy_indexed(cx.batch, scalar, source, &places, &mut out)?;
                }
                Ok::<_, Error>((id, out))
            })
            .transpose()?;
        for (id, buffer) in [input, weight].into_iter().flatten() {
            cx.values.bind(id, Bound::Buffer(buffer))?;
        }
        Ok(())
    }
}

impl<B, X, Y, P, S, G, W, T> Lower<B, T> for BackwardLowerer<'_, B, X, Y, P, S, G, W>
where
    B: MoeCombine + CopyRows + ReadBack,
    X: Experts,
    Y: Experts,
    W: ExpertWork<B, Y>,
    P: ProvidesBackward<B>,
    S: ResidentStore<B>,
    T: SequenceState,
{
    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Back(back) if matches!(
                back.of,
                Block::MoeLocal { .. }
                    | Block::Exchange { .. }
                    | Block::Dispatch { .. }
                    | Block::Combine { shared: true, .. }
            )
        )
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        for stage in plan.stages() {
            if Lower::<B, T>::owns(self, &stage.block)
                && stage.params.iter().any(|used| {
                    !matches!(used,
                    rheon_core::ParamUse::Experts(layer) if self.pass.work.trains(*layer))
                })
            {
                return Err(Error::capability(SplitError::Trainable));
            }
        }
        Ok(())
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, T>) -> Result<()> {
        let Block::Back(back) = &stage.block else {
            return Err(Error::contract(SplitError::Foreign));
        };
        let Back {
            of,
            operands: Operands::Declared(signature),
            ..
        } = &**back
        else {
            return Err(Error::contract(SplitError::Backward));
        };
        match of {
            Block::MoeLocal {
                layer, arithmetic, ..
            } => self.part((*layer, None, arithmetic), (stage, signature), cx),
            Block::Exchange {
                layer,
                target,
                arithmetic,
            } => self.part((*layer, Some(*target), arithmetic), (stage, signature), cx),
            Block::Dispatch { layer, parts } => self.gather(*layer, *parts, (stage, signature), cx),
            Block::Combine { shared: true, .. } => {
                let ([seed], [out]) = (&stage.inputs[..], &stage.outputs[..]) else {
                    return Err(Error::contract(SplitError::Backward));
                };
                let gradient =
                    copy_gradient(&*self.pass.backend, cx.batch, cx.values.buffer(*seed)?)?;
                cx.values.bind(*out, Bound::Buffer(gradient))
            }
            _ => Err(Error::contract(SplitError::Foreign)),
        }
    }
}

#[cfg(test)]
mod tests {
    use rheon_backend_cpu::Backend;
    use rheon_core::ir::{Lane, Observed, StepShape};

    use super::*;

    #[test]
    fn both_remote_operands_are_ready_before_the_groups_work() {
        for (made_x, made_dy) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut plan = StepPlan::<Backend>::new(StepShape::Prefill { tokens: 1 });
            let mut operand = |made: bool| {
                let host = plan.input(ValueKind::Activation);
                if !made {
                    return host;
                }
                let value = plan.value(ValueKind::Activation);
                plan.push(Block::Add, Lane::Gpu, [host, host], [value]);
                value
            };
            let x = operand(made_x);
            let dy = operand(made_dy);
            let begin = plan.stages().len();
            let arithmetic = RecordArithmetic::default;
            for of in [
                Block::MoeLocal {
                    layer: 2,
                    arithmetic: arithmetic(),
                    observed: Observed::No,
                },
                Block::Exchange {
                    layer: 2,
                    target: 1,
                    arithmetic: arithmetic(),
                },
                Block::Exchange {
                    layer: 2,
                    target: 3,
                    arithmetic: arithmetic(),
                },
            ] {
                let back = Block::Back(Box::new(Back {
                    of,
                    operands: Operands::Declared(Signature {
                        inputs: vec![ValueKind::Activation; 2],
                        outputs: vec![ValueKind::Partial],
                    }),
                    states: Vec::new(),
                    reads: Vec::new(),
                    forward: None,
                }));
                let out = plan.value(ValueKind::Partial);
                plan.push(back, Lane::Gpu, [dy, x], [out]);
            }

            let mut cuts = Vec::new();
            distributed_cuts(&plan, &mut cuts);
            if made_x || made_dy {
                assert_eq!(cuts, [Cut::Land(begin)]);
            } else {
                assert_eq!(cuts, [] as [Cut; 0]);
            }
        }
    }
}
