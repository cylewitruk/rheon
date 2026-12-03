//! Prototype two-rank expert-parallel rewrite and lowering. The IR expresses dispatch, local experts in
//! parallel with the peer exchange, and an ordered combine. Lowered on the CPU backend, the rewritten plan
//! matches the single-rank plan bit for bit. The real pass lives in `rheon-parallel-expert` (Phase 2b); the
//! peer is simulated in-process here.

use std::{
    assert_matches,
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
    sync::Arc,
};

use half::f16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture, Backend as _, CombineOrder, DType, Dense, DeviceBuffer as _, Error,
    ExpertCatalog, ExpertKey, ExpertStore, Picks, Priority, QuantFormat, RecordArithmetic,
    RecordLayout, Result, RouteRow, Routing, Sequence, SequenceState, Step, TensorDesc,
    TensorSource, TensorView, WeightArithmetic,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, Lane, PlanCtx, Stage, StepPlan, StepShape, ValueKind},
    lower::{Arch, Lower, LowerCx},
};
use rheon_experts::{OnDemand, Reader, SourceReader};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::{
    ExactMoe, MoeBlock, MoeCombine as _, MoeExperts, PickRows, pick_order, request, swiglu_shapes,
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
        stacked: false,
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

type Store<Q = Dense> = OnDemand<Backend, Owned<Q>>;

/// Reads only the experts that a rank owns.
struct Owned<Q: QuantFormat = Dense> {
    reader: SourceReader<Q, Weights>,
    ids: BTreeSet<u16>,
}

impl<Q: QuantFormat> Reader for Owned<Q> {
    fn size(&self) -> usize {
        self.reader.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if !self.ids.contains(&key.expert) {
            return Err(Error::InvalidConfig(format!(
                "{key:?} belongs to another rank"
            )));
        }
        self.reader.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        self.reader.read(key, part)
    }
}

/// The layers' experts, layer 1's in `f16`, so the two layers have different layouts.
struct Weights(HashMap<String, (TensorDesc, Vec<u8>)>);

impl Weights {
    fn new() -> Self {
        let mut tensors = HashMap::new();
        for layer in 0..2 {
            for expert in 0..8 {
                let values = weights(layer, expert);
                for (part, values) in ["gate", "up", "down"]
                    .into_iter()
                    .zip(values.chunks(INTER * HIDDEN))
                {
                    let shape = if part == "down" {
                        [HIDDEN, INTER]
                    } else {
                        [INTER, HIDDEN]
                    };
                    let (dtype, bytes) = match layer {
                        0 => (
                            DType::F32,
                            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        ),
                        _ => (
                            DType::F16,
                            values
                                .iter()
                                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                                .collect(),
                        ),
                    };
                    let desc = TensorDesc::new(dtype, shape);
                    tensors.insert(format!("{layer}.{expert}.{part}.weight"), (desc, bytes));
                }
            }
        }
        Self(tensors)
    }
}

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

fn catalog_layer(catalog: &mut ExpertCatalog<Dense>, weights: &Weights, layer: u16) {
    let shapes = swiglu_shapes(&params()[usize::from(layer)]);
    let names: Vec<Vec<String>> = (0..8)
        .map(|e| {
            ["gate", "up", "down"]
                .map(|p| format!("{layer}.{e}.{p}"))
                .into()
        })
        .collect();
    catalog
        .add(&Dense, weights, layer, &shapes, &names)
        .unwrap();
}

fn store(ids: impl Iterator<Item = u16>) -> Store {
    let weights = Weights::new();
    let mut catalog = ExpertCatalog::default();
    for layer in 0..2 {
        catalog_layer(&mut catalog, &weights, layer);
    }
    let reader = Owned {
        reader: SourceReader::new(Arc::new(catalog), weights),
        ids: ids.collect(),
    };
    OnDemand::new(Arc::new(Backend::new()), 16, reader).unwrap()
}

fn zeroed(bytes: usize) -> Buffer {
    Buffer::from_bytes(vec![0; bytes])
}

/// What layer `layer` chooses for a step of `picks` picks. Layer 1 rounds its weights from 8 picks on, which a whole step of
/// two rows has, but neither rank does.
fn arithmetic(layer: u16, picks: usize) -> RecordArithmetic {
    if layer == 1 && picks >= 8 {
        RecordArithmetic::from([WeightArithmetic::Rounded; 3])
    } else {
        RecordArithmetic::default()
    }
}

/// Two MoE layers with weights in format `Q`: x, route of each layer → y.
struct Model<Q: QuantFormat = Dense> {
    params: [SwigluParams; 2],
    catalog: Arc<ExpertCatalog<Q>>,
    experts: Store<Q>,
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

    fn experts(&self) -> Option<&ExpertCatalog<Q>> {
        Some(&self.catalog)
    }

    fn plan(&(): &(), shape: StepShape, _: &mut PlanCtx<'_, Backend>) -> Result<StepPlan<Backend>> {
        let mut plan = StepPlan::new(shape);
        let mut x = plan.input(ValueKind::Activation);
        for layer in 0..2 {
            let route = plan.input(ValueKind::Route);
            let y = plan.value(ValueKind::Activation);
            let StepShape::Decode { sequences } = shape else {
                return Err(Error::Unsupported("steps other than decode"));
            };
            let arithmetic = arithmetic(layer, 4 * sequences);
            plan.push(Block::Moe { layer, arithmetic }, Lane::Gpu, [x, route], [y]);
            x = y;
        }
        Ok(plan)
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Moe { .. })
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        let Block::Moe { layer, arithmetic } = &stage.block else {
            unreachable!("owns only Moe");
        };
        let layer = *layer;
        let [x, route] = stage.inputs[..] else {
            unreachable!("validated");
        };
        let route = cx.values.route(route)?;
        let experts = request(&self.experts, layer, &Picks::all(route), Priority::Demand)?;
        let x = cx.values.buffer(x)?;
        let mut out = zeroed(x.byte_len());
        let params = &self.params[usize::from(layer)];
        let record = self.catalog.layout(layer)?;
        Backend.moe_block(
            cx.batch, params, record, arithmetic, x, route, experts, &mut out,
        )?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

/// Rewrites each `Moe` stage into dispatch → local experts ∥ exchange with `peer` → combine. Even expert ids
/// are local; odd ones belong to the peer.
struct ExpertParallel<F: QuantFormat = Dense> {
    peer: u16,
    params: [SwigluParams; 2],
    local: Store<F>,
    remote: Store<F>,
}

impl<B: rheon_core::Backend, F: QuantFormat> Pass<B> for ExpertParallel<F> {
    type Lower<'a, Q: QuantFormat> = Lowerer<'a, Q, F>;

    fn lowerer<'a, Q: QuantFormat>(
        &'a self,
        experts: Option<&'a ExpertCatalog<Q>>,
    ) -> Lowerer<'a, Q, F> {
        Lowerer {
            pass: self,
            experts,
        }
    }

    fn run(&self, plan: &mut StepPlan<B>) -> Result<()> {
        let mut at = 0;
        while at < plan.stages().len() {
            let Block::Moe { layer, arithmetic } = plan.stages()[at].block.clone() else {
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
                arithmetic: arithmetic.clone(),
            };
            let rewritten = [
                stage(
                    Block::Dispatch { layer, parts: 2 },
                    Lane::Gpu,
                    &[route],
                    &[local, remote],
                ),
                stage(
                    Block::MoeLocal { layer, arithmetic },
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
struct Lowerer<'a, Q: QuantFormat, F: QuantFormat> {
    pass: &'a ExpertParallel<F>,
    experts: Option<&'a ExpertCatalog<Q>>,
}

impl<Q: QuantFormat, F: QuantFormat> Lowerer<'_, Q, F> {
    fn record(&self, layer: u16) -> Result<&RecordLayout<Q::Layout>> {
        let experts = self
            .experts
            .ok_or(Error::Unsupported("a model without experts"))?;
        experts.layout(layer)
    }
}

/// The stores hold records in the model's format.
#[expect(clippy::mismatching_type_param_order, reason = "one format for both")]
impl<Q: QuantFormat> Takes<Q> for Lowerer<'_, Q, Q> {}

/// Runs `store`'s experts on `x` for a pick set, binding their per-pick rows to the stage's output.
fn run_experts<Q: QuantFormat, S: SequenceState>(
    store: &impl ExpertStore<Backend>,
    record: &RecordLayout<Q::Layout>,
    params: &SwigluParams,
    arithmetic: &RecordArithmetic,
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
    Backend.moe_experts(cx.batch, params, record, arithmetic, x, experts, &mut rows)?;
    cx.values.bind(stage.outputs[0], Bound::Buffer(rows))
}

impl<Q: QuantFormat, F: QuantFormat, S: SequenceState> Lower<Backend, S> for Lowerer<'_, Q, F>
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
        match &stage.block {
            Block::Dispatch { .. } => {
                let route = cx.values.route(stage.inputs[0])?;
                let local = Picks::select(route, |id| id % 2 == 0);
                let remote = Picks::select(route, |id| id % 2 == 1);
                cx.values.bind(stage.outputs[0], Bound::Picks(local))?;
                cx.values.bind(stage.outputs[1], Bound::Picks(remote))?;
            }
            Block::MoeLocal { layer, arithmetic } => {
                let params = &self.pass.params[usize::from(*layer)];
                run_experts::<Q, S>(
                    &self.pass.local,
                    self.record(*layer)?,
                    params,
                    arithmetic,
                    *layer,
                    stage,
                    cx,
                )?;
            }
            Block::Exchange {
                layer, arithmetic, ..
            } => {
                let params = &self.pass.params[usize::from(*layer)];
                run_experts::<Q, S>(
                    &self.pass.remote,
                    self.record(*layer)?,
                    params,
                    arithmetic,
                    *layer,
                    stage,
                    cx,
                )?;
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
                let params = &self.pass.params[usize::from(*layer)];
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
    let weights = Weights::new();
    let mut catalog = ExpertCatalog::default();
    for layer in 0..2 {
        catalog_layer(&mut catalog, &weights, layer);
    }
    Model {
        params: params(),
        catalog: Arc::new(catalog),
        experts: store(0..8),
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
    run_on(plan, lowerers, Buffer::from_f32s(rows)).map(|y| y.to_f32s())
}

/// The same for rows of any activation type.
fn run_on(
    plan: &StepPlan<Backend>,
    lowerers: &impl Lower<Backend, ()>,
    rows: Buffer,
) -> Result<Buffer> {
    let backend = Backend::new();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    let [x, first, second] = plan.inputs()[..] else {
        unreachable!("three inputs");
    };
    values.bind(x, Bound::Buffer(rows))?;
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
    Ok(Buffer::from_bytes(values.buffer(y)?.to_bytes()))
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
    let model = model();
    let lowerer = rheon_plan::lowerer::<Backend, Model, _>(&passes, &model);
    run(&plan, &(Arch(&model), lowerer), rows)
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

mod quantized {
    //! The same rewrite with 4-bit experts. Layer 1 rounds its weights, as the choice was made for the whole step.

    use half::bf16;
    use rheon_quant_mlx::{Affine, AffineParams, AffineWeight};

    use super::*;

    /// Width of a row, and between an expert's projections.
    const WIDE: usize = 32;

    fn params() -> [SwigluParams; 2] {
        [Some(0.5), None].map(|clamp| SwigluParams {
            dtype: DType::BF16,
            hidden: WIDE,
            intermediate: WIDE,
            clamp,
            stacked: false,
        })
    }

    fn name(layer: u16, expert: u16, part: &str) -> String {
        format!("{layer}.{expert}.{part}")
    }

    /// The experts of both layers. If `copied`, those of layer 1 are unquantized copies of their rounded weights.
    fn weights(copied: bool) -> (Affine, Weights) {
        let mut tensors = HashMap::new();
        let mut format = Affine {
            default: Some(AffineParams::new(4, WIDE).unwrap()),
            overrides: BTreeMap::new(),
        };
        for (layer, expert) in (0..2).flat_map(|layer| (0..8).map(move |expert| (layer, expert))) {
            for (at, part) in (0..).zip(["gate", "up", "down"]) {
                let name = name(layer, expert, part);
                let seed = u32::from(layer * 100 + expert * 10) + at;
                let words: Vec<u8> = (0..u32::try_from(WIDE * WIDE / 8).unwrap())
                    .flat_map(|i| (i.wrapping_mul(0x9E37_79B9) ^ (seed * 7919)).to_le_bytes())
                    .collect();
                let scale = |i: usize| {
                    let v = u16::try_from((i * 37 + seed as usize * 13) % 97).unwrap();
                    f32::from(v) / 4000.0 + 0.008
                };
                let part = |factor: f32| -> Vec<u8> {
                    let values = (0..WIDE).map(|i| bf16::from_f32(scale(i) * factor));
                    values.flat_map(bf16::to_le_bytes).collect()
                };
                let group = TensorDesc::new(DType::BF16, [WIDE, 1]);
                let parts = [
                    (TensorDesc::new(DType::U32, [WIDE, WIDE / 8]), words),
                    (group.clone(), part(1.0)),
                    (group, part(-7.4)),
                ];
                if layer == 1 && copied {
                    let [weight, scales, biases] = parts
                        .each_ref()
                        .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap());
                    let params = AffineParams::new(4, WIDE).unwrap();
                    let matrix = AffineWeight::new(&weight, &scales, &biases, params).unwrap();
                    let values = (0..WIDE).flat_map(|row| matrix.embedding(row));
                    let bytes = values
                        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
                        .collect();
                    let desc = TensorDesc::new(DType::BF16, [WIDE, WIDE]);
                    tensors.insert(format!("{name}.weight"), (desc, bytes));
                    format.overrides.insert(name, None);
                } else {
                    let names = ["weight", "scales", "biases"].map(|p| format!("{name}.{p}"));
                    tensors.extend(names.into_iter().zip(parts));
                }
            }
        }
        (format, Weights(tensors))
    }

    /// The catalog of the two layers.
    fn catalog(copied: bool) -> (Arc<ExpertCatalog<Affine>>, Weights) {
        let (format, weights) = weights(copied);
        let mut catalog = ExpertCatalog::default();
        for layer in 0..2 {
            let names: Vec<Vec<String>> = (0..8)
                .map(|e| ["gate", "up", "down"].map(|p| name(layer, e, p)).into())
                .collect();
            let shapes = swiglu_shapes(&params()[usize::from(layer)]);
            catalog
                .add(&format, &weights, layer, &shapes, &names)
                .unwrap();
        }
        (Arc::new(catalog), weights)
    }

    fn store(copied: bool, ids: impl Iterator<Item = u16>) -> Store<Affine> {
        let (catalog, weights) = catalog(copied);
        let reader = Owned {
            reader: SourceReader::new(catalog, weights),
            ids: ids.collect(),
        };
        OnDemand::new(Arc::new(Backend::new()), 16, reader).unwrap()
    }

    fn model(copied: bool) -> Model<Affine> {
        Model {
            params: params(),
            catalog: catalog(copied).0,
            experts: store(copied, 0..8),
        }
    }

    fn rows() -> Buffer {
        let values = (0..2 * WIDE).map(|i| {
            let v = u16::try_from((i * 29 + i * i * 3) % 89).unwrap();
            bf16::from_f32(f32::from(v) / 40.0 - 1.1)
        });
        Buffer::from_bytes(values.flat_map(bf16::to_le_bytes).collect())
    }

    /// What the single-rank plan gives, and the rewritten one after `change`.
    fn run_split(copied: bool, change: impl Fn(&mut StepPlan<Backend>)) -> [Vec<u8>; 2] {
        let model = model(copied);
        let mut plan = decode_plan();
        let single = run_on(&plan, &(Arch(&model),), rows()).unwrap();
        let pass = ExpertParallel {
            peer: 1,
            params: params(),
            local: store(copied, (0..8).filter(|e| e % 2 == 0)),
            remote: store(copied, (0..8).filter(|e| e % 2 == 1)),
        };
        pass.run(&mut plan).unwrap();
        change(&mut plan);
        let lowerer = rheon_plan::lowerer::<Backend, Model<Affine>, _>(&pass, &model);
        let split = run_on(&plan, &(Arch(&model), lowerer), rows()).unwrap();
        [single, split].map(|y| y.to_bytes())
    }

    #[test]
    fn both_ranks_use_the_choice_made_for_the_whole_step() {
        let [single, split] = run_split(false, |_| ());
        assert_eq!(single, split);
        // The choice is to round: with rounded copies of layer 1's weights, nothing changes.
        assert_eq!(run_split(true, |_| ()), [single.clone(), single.clone()]);
        // It reaches each rank: where one loses it, the result changes.
        for lost in ["moe-local", "exchange"] {
            let [_, changed] = run_split(false, |plan| {
                for stage in plan.stages_mut() {
                    let found = stage.block.name() == lost;
                    if let Block::MoeLocal { arithmetic, .. } | Block::Exchange { arithmetic, .. } =
                        &mut stage.block
                        && found
                    {
                        *arithmetic = RecordArithmetic::default();
                    }
                }
            });
            assert_ne!(changed, single, "{lost}");
        }
    }
}
