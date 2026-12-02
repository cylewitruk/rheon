//! Prototype two-rank expert-parallel rewrite and lowering. The IR expresses dispatch, local experts in
//! parallel with the peer exchange, and an ordered combine. Lowered on the CPU backend, the rewritten plan
//! matches the single-rank plan bit for bit. The real pass lives in `rheon-parallel-expert` (Phase 2b); the
//! peer is simulated in-process here.

use std::{assert_matches, marker::PhantomData};

use rheon_backend_cpu::{Backend, Buffer, ResidentStore};
use rheon_core::{
    Architecture, Backend as _, CombineOrder, DType, Dense, DeviceBuffer as _, Error, ExpertKey,
    Picks, Priority, QuantFormat, Result, RouteRow, Routing, Sequence, SequenceState, Step,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::{
    ExactMoe, MoeBlock, MoeCombine as _, MoeExperts, PickRows, pick_order, request,
};
use rheon_plan::{Pass, Takes};

const HIDDEN: usize = 4;
const INTER: usize = 2;

/// Parameters of each layer. The clamp is low enough that it changes the result.
fn params() -> [SwigluParams; 2] {
    [Some(0.5), None].map(|clamp| SwigluParams {
        dtype: DType::F32,
        hidden: HIDDEN,
        intermediate: INTER,
        clamp,
    })
}

fn weights(layer: u16, expert: u16) -> Vec<f32> {
    (0..3 * INTER * HIDDEN)
        .map(|i| {
            let v = u16::try_from((usize::from(layer) * 5 + usize::from(expert) * 31 + i * 7) % 13)
                .unwrap();
            f32::from(v) / 8.0 - 0.7
        })
        .collect()
}

fn store(ids: impl Iterator<Item = u16>) -> ResidentStore {
    let keys = ids.flat_map(|expert| [0, 1].map(|layer| ExpertKey { layer, expert }));
    ResidentStore::new(16, keys.map(|k| (k, weights(k.layer, k.expert)))).unwrap()
}

fn zeroed(bytes: usize) -> Buffer {
    Buffer::from_bytes(vec![0; bytes])
}

/// Two MoE layers with weights in format `Q`: x, route of each layer → y.
struct Model<Q = Dense> {
    params: [SwigluParams; 2],
    experts: ResidentStore,
    quant: PhantomData<Q>,
}

/// The model's crate claims exactness wherever the families it uses are exact.
impl<Q: QuantFormat> ExactOn<Backend> for Model<Q> where Backend: ExactMoe<Q> {}

impl<Q: QuantFormat> Architecture<Backend> for Model<Q>
where
    Backend: MoeBlock<Q>,
{
    type Config = ();
    type State = ();
    type Quant = Q;

    fn plan(&(): &(), shape: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        let mut plan = StepPlan::new(shape);
        let mut x = plan.input(ValueKind::Activation);
        for layer in 0..2 {
            let route = plan.input(ValueKind::Route);
            let y = plan.value(ValueKind::Activation);
            plan.push(Block::Moe { layer }, Lane::Gpu, [x, route], [y]);
            x = y;
        }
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
        let experts = request(&self.experts, layer, &Picks::all(route), Priority::Demand)?;
        let x = cx.values.buffer(x)?;
        let mut out = zeroed(x.byte_len());
        let params = &self.params[usize::from(layer)];
        Backend.moe_block(cx.batch, params, x, route, experts, &mut out)?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Rewrites each `Moe` stage into dispatch → local experts ∥ exchange with `peer` → combine. Even expert ids
/// are local; odd ones belong to the peer.
struct ExpertParallel {
    peer: u16,
    params: [SwigluParams; 2],
    local: ResidentStore,
    remote: ResidentStore,
}

impl<B: rheon_core::Backend> Pass<B> for ExpertParallel {
    type Lower<'a, Q: QuantFormat> = Lowerer<'a, Q>;

    fn lowerer<Q: QuantFormat>(&self) -> Lowerer<'_, Q> {
        Lowerer {
            pass: self,
            quant: PhantomData,
        }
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

/// Lowers the blocks [`ExpertParallel`] inserts, with weights in format `Q`.
struct Lowerer<'a, Q> {
    pass: &'a ExpertParallel,
    quant: PhantomData<Q>,
}

impl<Q: QuantFormat> Takes<Q> for Lowerer<'_, Q> {}

/// Runs `store`'s experts on `x` for a pick set, binding their per-pick rows to the stage's output.
fn run_experts<Q: QuantFormat, S: SequenceState>(
    store: &ResidentStore,
    params: &SwigluParams,
    layer: u16,
    stage: &Stage,
    cx: &mut LowerCx<'_, Backend, S>,
) -> Result<()>
where
    Backend: MoeExperts<Q>,
{
    let [x, picks] = stage.inputs[..] else {
        unreachable!("validated");
    };
    let picks = cx.values.picks(picks)?;
    let experts = request(store, layer, picks, Priority::Demand)?;
    let mut rows = Backend.alloc(&params.rows(picks.picks.len()))?;
    let x = cx.values.buffer(x)?;
    params.rows(picks.rows).check_bytes(x.byte_len())?;
    Backend.moe_experts(cx.batch, params, x, experts, &mut rows)?;
    cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
}

impl<Q: QuantFormat, S: SequenceState> Lower<Backend, S> for Lowerer<'_, Q>
where
    Backend: MoeExperts<Q>,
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

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, S>) -> Result<()> {
        match stage.block {
            Block::Dispatch { .. } => {
                let route = cx.values.route(stage.inputs[0])?;
                let local = Picks::select(route, |id| id % 2 == 0);
                let remote = Picks::select(route, |id| id % 2 == 1);
                cx.values.bind(stage.outputs[0], Bound::Picks(local))?;
                cx.values.bind(stage.outputs[1], Bound::Picks(remote))?;
            }
            Block::MoeLocal { layer } => {
                let params = &self.pass.params[usize::from(layer)];
                run_experts::<Q, S>(&self.pass.local, params, layer, stage, cx)?;
            }
            Block::Exchange { layer, .. } => {
                let params = &self.pass.params[usize::from(layer)];
                run_experts::<Q, S>(&self.pass.remote, params, layer, stage, cx)?;
            }
            Block::Combine { layer, .. } => {
                let [route, local, local_rows, remote, remote_rows] = stage.inputs[..] else {
                    unreachable!("validated");
                };
                let v = &*cx.values;
                let route = v.route(route)?;
                let (local, remote) = (served(v.picks(local)?), served(v.picks(remote)?));
                let parts = [
                    PickRows {
                        picks: &local,
                        rows: v.buffer(local_rows)?,
                    },
                    PickRows {
                        picks: &remote,
                        rows: v.buffer(remote_rows)?,
                    },
                ];
                let params = &self.pass.params[usize::from(layer)];
                let mut out = Backend.alloc(&params.rows(route.rows.len()))?;
                Backend.moe_combine(cx.batch, params, route, &parts, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))?;
            }
            _ => unreachable!("owns only the blocks it inserts"),
        }
        Ok(())
    }
}

/// The picks of a pick set in the order their experts' outputs are in.
fn served(picks: &Picks) -> Vec<rheon_core::PickId> {
    picks.by_expert().into_values().flatten().collect()
}

fn model() -> Model {
    Model {
        params: params(),
        experts: store(0..8),
        quant: PhantomData,
    }
}

fn decode_plan() -> StepPlan<Backend> {
    let backend = Backend::new();
    Model::<Dense>::plan(
        &(),
        StepShape::Decode { sequences: 2 },
        &mut PlanCtx::new(&backend),
    )
    .unwrap()
}

/// One row per sequence.
const X: [f32; 2 * HIDDEN] = [0.5, -1.0, 0.25, 2.0, -0.75, 1.5, 3.0, -2.0];

/// Lowers `plan` with `lowerers`, runs it on `rows` and returns `y`.
fn run(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    rows: &[f32],
) -> Result<Vec<f32>> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [x, first, second] = plan.inputs()[..] else {
        unreachable!("three inputs");
    };
    values.bind(x, Bound::Buffer(Buffer::from_f32s(rows)))?;
    let picks = [
        [[6, 1, 3, 4], [3, 0, 7, 6]], // each row's picks in the first layer
        [[2, 5, 4, 0], [1, 2, 6, 5]], // and in the second
    ];
    for (route, picks) in [first, second].into_iter().zip(picks) {
        let rows = picks.map(|ids| RouteRow {
            ids: ids.into(),
            weights: vec![0.4, 0.3, 0.2, 0.1],
        });
        values.bind(
            route,
            Bound::Route(Routing {
                rows: rows.into(),
                order: CombineOrder::ExpertId,
            }),
        )?;
    }
    let [mut a, mut b] = [(); 2].map(|()| Sequence::<(), Backend>::new(()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1)?;
    step.stage(&mut b, 1)?;
    step.encode(plan, lowerers, &mut values, &[&a, &b])?;
    step.submit(&queue)?
        .finish(&mut [&mut a, &mut b], &[1, 1])?;
    let y = plan.stages().last().unwrap().outputs[0];
    Ok(values.buffer(y)?.to_f32s())
}

fn expert_parallel() -> ExpertParallel {
    ExpertParallel {
        peer: 1,
        params: params(),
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

fn run_single(rows: &[f32]) -> Result<Vec<f32>> {
    run(&decode_plan(), &(Arch(&model()),), rows)
}

fn run_split(rows: &[f32]) -> Result<Vec<f32>> {
    // Composing passes composes the lowerers for the blocks they insert.
    let passes = ((), expert_parallel());
    let mut plan = decode_plan();
    passes.run(&mut plan)?;
    let lowerer = rheon_plan::lowerer::<Backend, Model, _>(&passes);
    run(&plan, &(Arch(&model()), lowerer), rows)
}

#[test]
fn both_plans_reject_rows_the_route_does_not_have() {
    let more = [X, X].concat();
    for rows in [&more[..], &X[..HIDDEN]] {
        assert_matches!(run_single(rows), Err(Error::Shape(_)));
        assert_matches!(run_split(rows), Err(Error::Shape(_)));
    }
}

#[test]
fn two_rank_plan_matches_single_rank_bitwise() {
    let single = run_single(&X).unwrap();
    let split = run_split(&X).unwrap();
    assert!(single.iter().any(|v| *v != 0.0));
    assert_eq!(
        single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        split.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn a_model_is_exact_where_its_families_are() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    exact(&model());
}

#[test]
fn served_picks_follow_the_experts() {
    let experts = store(0..8);
    let picks = Picks {
        rows: 1,
        picks: [(0, 5), (1, 2), (2, 5)]
            .map(|(position, id)| (rheon_core::PickId { row: 0, position }, id))
            .into(),
    };
    let rows = request(&experts, 0, &picks, Priority::Demand).unwrap();
    assert_eq!(pick_order(&rows), served(&picks));
}

#[test]
fn stage_without_a_lowerer_is_rejected() {
    let mut plan = decode_plan();
    expert_parallel().run(&mut plan).unwrap();
    assert_matches!(
        run(&plan, &(Arch(&model()),), &X),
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
