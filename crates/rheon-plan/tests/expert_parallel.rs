//! Prototype two-rank expert-parallel rewrite and lowering. The IR expresses dispatch, local experts in
//! parallel with the peer exchange, and an ordered combine. Lowered on the CPU backend, the rewritten plan
//! matches the single-rank plan bit for bit. The real pass lives in `rheon-parallel-expert` (Phase 2b); the
//! peer is simulated in-process here.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer, ResidentStore};
use rheon_core::{
    Architecture, Backend as _, DeviceBuffer as _, Error, ExpertKey, ExpertStore as _,
    MoeBlock as _, MoeCombine as _, MoeExperts as _, PickRows, Picks, Priority, Result, Routing,
    Sequence, SequenceState, Step,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
};
use rheon_plan::Pass;

const HIDDEN: usize = 4;
const INTER: usize = 2;

fn weights(expert: u16) -> Vec<f32> {
    (0..3 * INTER * HIDDEN)
        .map(|i| {
            let v = u16::try_from((usize::from(expert) * 31 + i * 7) % 13).unwrap();
            f32::from(v) / 8.0 - 0.7
        })
        .collect()
}

fn store(ids: impl Iterator<Item = u16>) -> ResidentStore {
    ResidentStore::new(
        8,
        ids.map(|e| {
            (
                ExpertKey {
                    layer: 0,
                    expert: e,
                },
                weights(e),
            )
        }),
    )
    .unwrap()
}

fn zeroed(bytes: usize) -> Buffer {
    Buffer::from_bytes(vec![0; bytes])
}

/// A one-layer MoE model: x, route → y.
struct Model {
    experts: ResidentStore,
}

impl Architecture<Backend> for Model {
    type Config = ();
    type State = ();

    fn plan(&(): &(), shape: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        let mut plan = StepPlan::new(shape);
        let x = plan.input(ValueKind::Activation);
        let route = plan.input(ValueKind::Route);
        let y = plan.value(ValueKind::Activation);
        plan.push(Block::Moe { layer: 0 }, Lane::Gpu, [x, route], [y]);
        Ok(plan)
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Moe { .. })
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        let Block::Moe { layer } = stage.block else {
            unreachable!("owns only Moe");
        };
        let [x, route] = stage.inputs[..] else {
            unreachable!("validated");
        };
        let route = cx.values.route(route)?;
        let leases = self.experts.request(layer, &route.ids, Priority::Demand)?;
        let x = cx.values.buffer(x)?;
        let mut out = zeroed(x.byte_len());
        Backend.moe_block(cx.batch, x, route, leases, &mut out)?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Rewrites each `Moe` stage into dispatch → local experts ∥ exchange with `peer` → combine, and lowers
/// those blocks. Even expert ids are local; odd ones belong to the peer.
struct ExpertParallel {
    peer: u16,
    local: ResidentStore,
    remote: ResidentStore,
}

impl<B: rheon_core::Backend> Pass<B> for ExpertParallel {
    type Lower<'a> = &'a Self;

    fn lowerer(&self) -> Self::Lower<'_> {
        self
    }

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        let mut at = 0;
        while at < plan.stages().len() {
            let Block::Moe { layer } = plan.stages()[at].block else {
                at += 1;
                continue;
            };
            let moe = plan.stages_mut().remove(at);
            let [x, route] = moe.inputs[..] else {
                return Err(Error::InvalidConfig("Moe stage needs (x, route)".into()));
            };
            let [local, remote] = [ValueKind::Picks; 2].map(|k| plan.value(k));
            let [local_out, remote_out] = [ValueKind::Partial; 2].map(|k| plan.value(k));
            let stage = |block, lane, inputs: &[_], outputs: &[_]| Stage {
                block,
                lane,
                inputs: inputs.to_vec(),
                outputs: outputs.to_vec(),
            };
            let exchange = Block::Exchange {
                layer,
                peer: self.peer,
            };
            let rewritten = [
                stage(
                    Block::Dispatch { layer, parts: 2 },
                    Lane::Gpu,
                    &[route],
                    &[local, remote],
                ),
                stage(
                    Block::MoeLocal { layer },
                    Lane::Gpu,
                    &[x, local],
                    &[local_out],
                ),
                stage(exchange, Lane::Nic, &[x, remote], &[remote_out]),
                stage(
                    Block::Combine { layer, parts: 2 },
                    Lane::Gpu,
                    &[route, local, local_out, remote, remote_out],
                    &moe.outputs,
                ),
            ];
            plan.stages_mut().splice(at..at, rewritten);
            at += 4;
        }
        Ok(())
    }
}

/// Runs `store`'s experts on `x` for a pick set, binding their per-pick rows to the stage's output.
fn run_experts<S: SequenceState>(
    store: &ResidentStore,
    layer: u16,
    stage: &Stage,
    cx: &mut LowerCx<'_, Backend, S>,
) -> Result<()> {
    let [x, picks] = stage.inputs[..] else {
        unreachable!("validated");
    };
    let leases = store.request(layer, &cx.values.picks(picks)?.ids, Priority::Demand)?;
    let x = cx.values.buffer(x)?;
    let mut rows = zeroed(leases.len() * x.byte_len());
    Backend.moe_experts(cx.batch, x, leases, &mut rows)?;
    cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
}

impl<S: SequenceState> Lower<Backend, S> for ExpertParallel {
    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Dispatch { .. }
                | Block::MoeLocal { .. }
                | Block::Exchange { .. }
                | Block::Combine { .. }
        )
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, S>) -> Result<()> {
        match stage.block {
            Block::Dispatch { .. } => {
                let route = cx.values.route(stage.inputs[0])?;
                let local = Picks::select(route, |id| id % 2 == 0);
                let remote = Picks::select(route, |id| id % 2 == 1);
                cx.values.bind(stage.outputs[0], Bound::Picks(local))?;
                cx.values.bind(stage.outputs[1], Bound::Picks(remote))?;
            }
            Block::MoeLocal { layer } => run_experts(&self.local, layer, stage, cx)?,
            Block::Exchange { layer, .. } => run_experts(&self.remote, layer, stage, cx)?,
            Block::Combine { .. } => {
                let [route, local, local_rows, remote, remote_rows] = stage.inputs[..] else {
                    unreachable!("validated");
                };
                let v = &*cx.values;
                let route = v.route(route)?;
                let parts: [PickRows<'_, Backend>; 2] = [
                    PickRows {
                        positions: &v.picks(local)?.positions,
                        rows: v.buffer(local_rows)?,
                    },
                    PickRows {
                        positions: &v.picks(remote)?.positions,
                        rows: v.buffer(remote_rows)?,
                    },
                ];
                let row_bytes =
                    parts.iter().map(|p| p.rows.byte_len()).sum::<usize>() / route.picks();
                let mut out = zeroed(row_bytes);
                Backend.moe_combine(cx.batch, route, &parts, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))?;
            }
            _ => unreachable!("owns only the blocks it inserts"),
        }
        Ok(())
    }
}

fn model() -> Model {
    Model {
        experts: store(0..8),
    }
}

fn decode_plan() -> StepPlan<Backend> {
    let backend = Backend::new();
    Model::plan(
        &(),
        StepShape::Decode { sequences: 1 },
        &mut PlanCtx::new(&backend),
    )
    .unwrap()
}

/// Lowers `plan` with `lowerers`, runs it on `x` and `route`, and returns `y`.
fn run(plan: &StepPlan<Backend>, lowerers: &impl Lower<Backend, ()>) -> Result<Vec<f32>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [x, route] = plan.inputs()[..] else {
        unreachable!("two inputs");
    };
    values.bind(x, Bound::Buffer(Buffer::from_f32s(&[0.5, -1.0, 0.25, 2.0])))?;
    values.bind(
        route,
        Bound::Route(Routing {
            ids: vec![6, 1, 3, 4],
            weights: vec![0.4, 0.3, 0.2, 0.1],
            ..Routing::default()
        }),
    )?;
    let mut sequence = Sequence::<(), Backend>::new(());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, 1)?;
    step.encode(plan, lowerers, &mut values, &[&sequence])?;
    step.submit(&queue)?.finish(&mut [&mut sequence], &[1])?;
    let y = plan.stages().last().unwrap().outputs[0];
    Ok(values.buffer(y)?.to_f32s())
}

fn expert_parallel() -> ExpertParallel {
    ExpertParallel {
        peer: 1,
        local: store((0..8).filter(|e| e % 2 == 0)),
        remote: store((0..8).filter(|e| e % 2 == 1)),
    }
}

fn index(plan: &StepPlan<Backend>, pred: impl Fn(&Block) -> bool) -> usize {
    plan.stages().iter().position(|s| pred(&s.block)).unwrap()
}

#[test]
fn two_rank_rewrite_overlaps_local_experts_with_exchange() {
    let mut plan = decode_plan();
    expert_parallel().run(&mut plan).unwrap();
    plan.validate().unwrap();

    let local = index(&plan, |b| matches!(b, Block::MoeLocal { .. }));
    let exchange = index(&plan, |b| matches!(b, Block::Exchange { .. }));
    let combine = index(&plan, |b| matches!(b, Block::Combine { .. }));

    assert!(!plan.depends_on(local, exchange) && !plan.depends_on(exchange, local));
    assert!(plan.depends_on(combine, local) && plan.depends_on(combine, exchange));
    assert_eq!(plan.stages()[exchange].lane, Lane::Nic);
    assert!(
        plan.stages()
            .iter()
            .all(|s| !matches!(s.block, Block::Moe { .. }))
    );
}

#[test]
fn two_rank_plan_matches_single_rank_bitwise() {
    let model = model();
    let single = run(&decode_plan(), &(Arch(&model),)).unwrap();

    // Composing passes composes the lowerers for the blocks they insert.
    let passes = ((), expert_parallel());
    let mut plan = decode_plan();
    passes.run(&mut plan).unwrap();
    let split = run(
        &plan,
        &(Arch(&model), rheon_plan::lowerer::<Backend, (), _>(&passes)),
    )
    .unwrap();

    assert!(single.iter().any(|v| *v != 0.0));
    assert_eq!(
        single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        split.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn stage_without_a_lowerer_is_rejected() {
    let mut plan = decode_plan();
    expert_parallel().run(&mut plan).unwrap();
    assert_matches!(
        run(&plan, &(Arch(&model()),)),
        Err(Error::Unsupported("dispatch"))
    );
}

#[test]
fn validate_rejects_swapped_operands() {
    let mut plan = decode_plan();
    plan.stages_mut()[0].inputs.reverse();
    assert_matches!(plan.validate(), Err(Error::InvalidConfig(_)));
}

#[test]
fn validate_rejects_reads_before_writes() {
    let mut plan = decode_plan();
    // Head reads the MoE output before the MoE stage runs.
    let y = plan.stages()[0].outputs[0];
    let logits = plan.value(ValueKind::Activation);
    plan.stages_mut().insert(
        0,
        Stage {
            block: Block::Head,
            lane: Lane::Gpu,
            inputs: vec![y],
            outputs: vec![logits],
        },
    );
    assert_matches!(plan.validate(), Err(Error::InvalidConfig(_)));
}
