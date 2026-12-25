//! Mixture-of-experts against the CPU backend: experts on records in leased buffers, of each SwiGLU arithmetic, the router,
//! combination, logits and an expert's steps.

use std::{
    ptr,
    sync::{Arc, mpsc},
};

use rheon_core::{
    Backend, Batch as _, CombineOrder, Completion as _, DType, Dense, DenseLayout, Error, Picks,
    Priority, Queue as _, ReadBack, RecordArithmetic, RecordLayout, RouteRow, Routing, Signal as _,
    TensorDesc,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{
        ExpertSteps, MoeBlock, MoeCombine, MoeExperts, MoeRouted, MoeRouter, Normalize, PickRows,
        RouteSteps, RouterParams, RouterWeights, Sum, Swiglu, pick_order, request, swiglu_shapes,
    },
};
use rheon_testing::{
    device::{read_bytes as read, upload, upload_bytes},
    values::{bytes, pattern, within_steps as same},
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The layer is absent.
    #[error("no such layer")]
    Layer,
}

/// The backend checked against the CPU.
type Device = Cuda;

fn device() -> Device {
    Device::new().unwrap()
}

trait Families:
    Backend
    + ReadBack
    + MoeBlock<Swiglu, Dense>
    + MoeRouter
    + MoeCombine
    + RouteSteps
    + ExpertSteps<Dense>
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + MoeBlock<Swiglu, Dense>
        + MoeRouter
        + MoeCombine
        + RouteSteps
        + ExpertSteps<Dense>
{
}

const EXPERTS: u16 = 6;

fn params(dtype: DType) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden: 64,
        intermediate: 32,
        clamp: Some(7.0),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// The layout of an expert whose matrices are stored as `weights`.
fn layout(params: &SwigluParams, weights: DType) -> RecordLayout<DenseLayout> {
    RecordLayout::new(
        swiglu_shapes(params).map(|[rows, cols]| (rows, cols, DenseLayout::Plain(weights))),
    )
    .unwrap()
}

/// A store of every expert, each with weights of its own, stored as `weights`.
fn store<B: Families>(
    backend: &Arc<B>,
    params: &SwigluParams,
    weights: DType,
) -> OnDemand<B, MemoryReader> {
    let layout = layout(params, weights);
    let records = (0..EXPERTS).map(|expert| {
        let parts: Vec<Vec<u8>> = swiglu_shapes(params)
            .iter()
            .zip(0..)
            .map(|([rows, cols], at)| {
                bytes(weights, &pattern(rows * cols, u32::from(expert) * 3 + at))
            })
            .collect();
        (
            expert,
            layout.pack(parts.iter().map(Vec::as_slice)).unwrap(),
        )
    });
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, records).unwrap();
    OnDemand::new(Arc::clone(backend), u32::from(EXPERTS), reader).unwrap()
}

fn route() -> Routing {
    let row = |ids: &[u16], weights: &[f32]| RouteRow {
        ids: ids.to_vec(),
        weights: weights.to_vec(),
    };
    Routing {
        rows: vec![
            row(&[4, 1], &[0.7, 0.3]),
            row(&[1], &[1.0]),
            row(&[0, 5, 1], &[0.2, 0.3, 0.5]),
        ],
        order: CombineOrder::ExpertId,
    }
}

fn block<B: Families>(backend: &Arc<B>, params: &SwigluParams, weights: DType) -> Vec<u8> {
    let dtype = params.dtype;
    let store = store(backend, params, weights);
    let route = route();
    let x = upload(
        &**backend,
        dtype,
        &pattern(route.rows.len() * params.hidden, 17),
    );
    let mut out = backend.alloc(&params.rows(route.rows.len())).unwrap();
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let records = layout(params, weights);
    let arithmetic = RecordArithmetic::default();
    backend
        .moe_block(
            &mut batch,
            params,
            &records,
            &arithmetic,
            &x,
            &route,
            experts,
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(&**backend, &out)
}

/// Every choice of a SwiGLU's arithmetic.
fn arithmetics() -> impl Iterator<Item = SwigluArithmetic> {
    let roundings = [SwigluRounding::Twice, SwigluRounding::Once].into_iter();
    roundings.flat_map(|rounding| {
        [PickWeight::Output, PickWeight::Activation]
            .map(|weight| SwigluArithmetic { rounding, weight })
    })
}

/// The block's sums of products of the device's SwiGLU, of each arithmetic: within its steps, which sums carry; a few steps of the
/// type. Experts that weigh their activations by the route's unequal weights are then added as they are: weighing them again, or
/// not at all, would miss.
#[test]
#[ignore = "needs a CUDA device"]
fn the_experts_block_agrees_with_the_cpus() {
    let cuda = Arc::new(device());
    let cpu = Arc::new(Cpu::new());
    for dtype in [DType::F32, DType::BF16] {
        for arithmetic in arithmetics() {
            let params = SwigluParams {
                arithmetic,
                ..params(dtype)
            };
            for weights in [DType::F32, DType::BF16, DType::F16] {
                let limit = if dtype == DType::F32 { 64 } else { 2 };
                let what = format!("{dtype:?} activations, {weights:?} weights, {arithmetic:?}");
                let want = block(&cpu, &params, weights);
                assert!(want.iter().any(|b| *b != 0), "{what}: zeros");
                same(dtype, &block(&cuda, &params, weights), &want, limit, &what);
            }
        }
    }
}

/// Experts of `arithmetic` on every pick of the route, then their outputs added as they are, with a shared expert's rows if
/// `shared`.
fn weighed<B: Families>(
    backend: &Arc<B>,
    dtype: DType,
    arithmetic: SwigluArithmetic,
    shared: bool,
) -> Vec<u8> {
    let params = SwigluParams {
        arithmetic,
        ..params(dtype)
    };
    let store = store(backend, &params, DType::BF16);
    let route = route();
    let rows = route.rows.len();
    let x = upload(&**backend, dtype, &pattern(rows * params.hidden, 19));
    let common = upload(&**backend, dtype, &pattern(rows * params.hidden, 20));
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let picks = pick_order(&experts);
    let mut outputs = backend.alloc(&params.rows(picks.len())).unwrap();
    let mut out = backend.alloc(&params.rows(rows)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let records = layout(&params, DType::BF16);
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &**backend,
        &mut batch,
        &params,
        &records,
        &RecordArithmetic::default(),
        &x,
        experts,
        &mut outputs,
    )
    .unwrap();
    let parts = [PickRows {
        picks: &picks,
        rows: &outputs,
    }];
    let sum = Sum::Added {
        shared: shared.then_some(&common),
    };
    backend
        .moe_combine(
            &mut batch,
            &params.activations(),
            &route,
            &parts,
            sum,
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(&**backend, &out)
}

/// Experts that weigh their picks by unequal weights, each from its expert's rows in pick order, and their outputs added as they
/// are, with a shared expert's row and without: near the CPU's, within the steps that sums of the device's SwiGLU carry.
#[test]
#[ignore = "needs a CUDA device"]
fn weighed_picks_added_with_a_shared_row_or_not_agree_with_the_cpus() {
    let cuda = Arc::new(device());
    let cpu = Arc::new(Cpu::new());
    for dtype in [DType::F32, DType::BF16] {
        let limit = if dtype == DType::F32 { 64 } else { 2 };
        for rounding in [SwigluRounding::Twice, SwigluRounding::Once] {
            let arithmetic = SwigluArithmetic {
                rounding,
                weight: PickWeight::Activation,
            };
            for shared in [false, true] {
                let what = format!("{dtype:?}, {rounding:?}, shared {shared}");
                let want = weighed(&cpu, dtype, arithmetic, shared);
                assert!(want.iter().any(|b| *b != 0), "{what}: zeros");
                same(
                    dtype,
                    &weighed(&cuda, dtype, arithmetic, shared),
                    &want,
                    limit,
                    &what,
                );
            }
        }
    }
}

fn routed<B: Families>(backend: &B, dtype: DType, normalize: Normalize) -> Vec<u8> {
    let params = RouterParams {
        dtype,
        hidden: 64,
        experts: 16,
        top: 4,
        normalize,
        scale: 2.5,
        order: CombineOrder::ExpertId,
    };
    let rows = 5;
    let weights = RouterWeights {
        matrix: upload(backend, DType::F32, &pattern(16 * 64, 3)),
        bias: upload(backend, DType::F32, &pattern(16, 4)),
    };
    let x = upload(backend, dtype, &pattern(rows * 64, 5));
    let mut out = backend.alloc(&params.route(rows)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .route(&mut batch, &params, &weights, &x, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

/// The same picks; weights within the device's `exp`'s steps.
#[test]
#[ignore = "needs a CUDA device"]
fn routes_pick_the_cpus_experts() {
    let cuda = device();
    for dtype in [DType::F32, DType::BF16] {
        for normalize in [Normalize::Never, Normalize::Always] {
            let (got, want) = (
                routed(&cuda, dtype, normalize),
                routed(&Cpu::new(), dtype, normalize),
            );
            for (row, (g, w)) in got.chunks(32).zip(want.chunks(32)).enumerate() {
                assert_eq!(g[..16], w[..16], "row {row}: picks");
                same(
                    DType::F32,
                    &g[16..],
                    &w[16..],
                    8,
                    &format!("row {row}: weights"),
                );
            }
        }
    }
}

/// The route's picks combined: weighted if `added` is `None`, else added as they are, with a shared expert's rows if it is true.
fn combined<B: Families>(backend: &B, dtype: DType, added: Option<bool>) -> Vec<u8> {
    let route = route();
    let width = 48;
    let picks: Vec<_> = Picks::all(&route)
        .picks
        .into_iter()
        .map(|(pick, _)| pick)
        .collect();
    let (first, second) = picks.split_at(2);
    let parts = [first, second].map(|picks| {
        upload(
            backend,
            dtype,
            &pattern(picks.len() * width, u32::try_from(picks.len()).unwrap()),
        )
    });
    let shared = upload(backend, dtype, &pattern(route.rows.len() * width, 31));
    let sum = match added {
        None => Sum::Weighted,
        Some(common) => Sum::Added {
            shared: common.then_some(&shared),
        },
    };
    let mut out = backend
        .alloc(&TensorDesc::new(dtype, [route.rows.len(), width]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let activations = rheon_core::Activations { dtype, width };
    let rows = [
        PickRows {
            picks: first,
            rows: &parts[0],
        },
        PickRows {
            picks: second,
            rows: &parts[1],
        },
    ];
    backend
        .moe_combine(&mut batch, &activations, &route, &rows, sum, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

/// Weighted, each product and sum rounded; or added as they are from `+0` in combine order, then a shared row if given, rounded
/// once: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn combinations_equal_the_cpus_bytes() {
    let cuda = device();
    for dtype in [DType::F32, DType::BF16] {
        for added in [None, Some(false), Some(true)] {
            let want = combined(&Cpu::new(), dtype, added);
            assert!(want.iter().any(|b| *b != 0), "{dtype:?}, {added:?}: zeros");
            same(
                dtype,
                &combined(&cuda, dtype, added),
                &want,
                0,
                &format!("{dtype:?}, {added:?}"),
            );
        }
    }
}

/// One row of three picks, two values each, `outputs` in pick order, added with the shared row `shared`.
fn subnormal_sum<B: Families>(
    backend: &B,
    dtype: DType,
    outputs: &[f32],
    shared: &[f32],
) -> Vec<u8> {
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![0, 1, 2],
            weights: vec![0.5, 0.25, 0.75],
        }],
        order: CombineOrder::ExpertId,
    };
    let picks: Vec<_> = (0..3)
        .map(|position| rheon_core::PickId { row: 0, position })
        .collect();
    let activations = rheon_core::Activations { dtype, width: 2 };
    let (rows, shared) = (
        upload(backend, dtype, outputs),
        upload(backend, dtype, shared),
    );
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    let mut out = backend.alloc(&activations.rows(1)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let sum = Sum::Added {
        shared: Some(&shared),
    };
    backend
        .moe_combine(&mut batch, &activations, &route, &parts, sum, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

/// Added sums of subnormal terms: partial sums of the type's least subnormals, then a shared row of the least normal, a subnormal;
/// the least normal and the least subnormal, a normal a step above it. The CPU's bytes, which a device that flushed subnormals
/// would miss.
#[test]
#[ignore = "needs a CUDA device"]
fn added_sums_keep_subnormals() {
    let cuda = device();
    for dtype in [DType::F32, DType::BF16] {
        // The type's least subnormal, as an `f32`.
        let least = f32::from_bits(if dtype == DType::F32 { 1 } else { 1 << 16 });
        let normal = f32::MIN_POSITIVE;
        let outputs = [least, least, 2.0 * least, normal, -5.0 * least, 0.0];
        let shared = [normal, -0.0];
        let want = subnormal_sum(&Cpu::new(), dtype, &outputs, &shared);
        let sums = [normal - 2.0 * least, normal + least];
        assert_eq!(want, bytes(dtype, &sums), "{dtype:?}: the CPU");
        let got = subnormal_sum(&cuda, dtype, &outputs, &shared);
        assert_eq!(got, want, "{dtype:?}");
    }
}

fn logits<B: Families>(backend: &B, types: [DType; 2], biased: bool) -> Vec<u8> {
    let (rows, hidden, experts) = (3, 64, 10);
    let matrix = upload(backend, DType::F32, &pattern(experts * hidden, 1));
    let bias = upload(backend, DType::F32, &pattern(experts, 2));
    let x = upload(backend, types[0], &pattern(rows * hidden, 3));
    let mut out = backend
        .alloc(&TensorDesc::new(types[1], [rows, experts]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let bias = biased.then_some(&bias);
    backend
        .logits(&mut batch, types, hidden, &matrix, bias, &x, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

#[test]
#[ignore = "needs a CUDA device"]
fn logits_equal_the_cpus_bytes() {
    let cuda = device();
    for from in [DType::F32, DType::BF16] {
        for to in [DType::F32, DType::BF16] {
            for biased in [false, true] {
                let what = format!("{from:?} to {to:?}, biased {biased}");
                same(
                    to,
                    &logits(&cuda, [from, to], biased),
                    &logits(&Cpu::new(), [from, to], biased),
                    0,
                    &what,
                );
            }
        }
    }
}

fn taken<B: Families>(backend: &Arc<B>, dtype: DType) -> Vec<u8> {
    let params = params(dtype);
    let store = store(backend, &params, DType::F32);
    let route = route();
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let order = pick_order(&experts);
    let x = upload(
        &**backend,
        dtype,
        &pattern(route.rows.len() * params.hidden, 9),
    );
    let mut out = backend.alloc(&params.rows(order.len())).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    ExpertSteps::<Dense>::take(
        &**backend,
        &mut batch,
        &params.activations(),
        &x,
        &order,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(&**backend, &out)
}

#[test]
#[ignore = "needs a CUDA device"]
fn taken_rows_equal_the_cpus() {
    let cuda = Arc::new(device());
    let cpu = Arc::new(Cpu::new());
    for dtype in [DType::F32, DType::BF16] {
        assert_eq!(taken(&cuda, dtype), taken(&cpu, dtype));
    }
}

/// Records of one matrix, by layer: each layer's experts have their own shape.
struct ByLayer(Vec<RecordLayout<DenseLayout>>);

impl rheon_core::Records<DenseLayout> for ByLayer {
    fn of(&self, key: rheon_core::ExpertKey) -> rheon_core::Result<&RecordLayout<DenseLayout>> {
        self.0
            .get(usize::from(key.layer))
            .ok_or_else(|| rheon_core::Error::mismatch(FixtureError::Layer))
    }

    fn layouts(&self) -> &[RecordLayout<DenseLayout>] {
        &self.0
    }
}

/// Experts of `shapes`, one layer each, every one serving `rows` rows: `record_product` (or `record_sum` for one column) with
/// the layers in the order given.
fn unequal<B: Families>(
    backend: &Arc<B>,
    shapes: &[[usize; 2]],
    rows: usize,
    sum: bool,
) -> Vec<u8> {
    let layouts: Vec<_> = shapes
        .iter()
        .map(|&[r, c]| RecordLayout::new([(r, c, DenseLayout::Plain(DType::F32))]).unwrap())
        .collect();
    let mut reader = MemoryReader::new();
    for (layer, (layout, [r, c])) in layouts.iter().zip(shapes).enumerate() {
        let record = layout
            .pack([bytes(
                DType::F32,
                &pattern(r * c, 7 + u32::try_from(layer).unwrap()),
            )
            .as_slice()])
            .unwrap();
        reader
            .add(u16::try_from(layer).unwrap(), layout, [(0, record)])
            .unwrap();
    }
    let store = OnDemand::new(Arc::clone(backend), 4, reader).unwrap();
    let mut experts = Vec::new();
    for layer in 0..shapes.len() {
        let picks = Picks {
            rows,
            picks: (0..rows)
                .map(|row| (rheon_core::PickId { row, position: 0 }, 0))
                .collect(),
            weights: Vec::new(),
        };
        experts.extend(
            request(
                &store,
                u16::try_from(layer).unwrap(),
                &picks,
                Priority::Demand,
            )
            .unwrap(),
        );
    }
    let width = |[r, c]: [usize; 2]| if sum { r } else { c };
    let inputs: usize = shapes.iter().map(|&s| rows * width(s)).sum();
    let outputs: usize = shapes.iter().map(|&[r, _]| rows * r).sum();
    let x = upload(&**backend, DType::F32, &pattern(inputs, 3));
    let mut out = backend
        .alloc(&TensorDesc::new(DType::F32, [outputs]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    for expert in &experts {
        rheon_core::Batch::wait(&mut batch, expert.lease.loaded());
    }
    let records = ByLayer(layouts);
    if sum {
        ExpertSteps::<Dense>::record_sum(
            &**backend,
            &mut batch,
            DType::F32,
            &records,
            &experts,
            0,
            &x,
            &mut out,
        )
        .unwrap();
    } else {
        ExpertSteps::<Dense>::record_product(
            &**backend,
            &mut batch,
            DType::F32,
            rheon_core::WeightArithmetic::Stored,
            &records,
            &experts,
            0,
            &x,
            &mut out,
        )
        .unwrap();
    }
    queue.commit(batch).wait_host().unwrap();
    read(&**backend, &out)
}

/// Experts of different widths in one call, in both orders; and vectors added.
#[test]
#[ignore = "needs a CUDA device"]
fn experts_of_different_widths_and_vectors_equal_the_cpus_bytes() {
    let cuda = Arc::new(device());
    let cpu = Arc::new(Cpu::new());
    for shapes in [[[3, 2], [5, 4]], [[5, 4], [3, 2]]] {
        assert_eq!(
            unequal(&cuda, &shapes, 2, false),
            unequal(&cpu, &shapes, 2, false),
            "{shapes:?}"
        );
    }
    for shapes in [[[6, 1], [3, 1]], [[3, 1], [6, 1]]] {
        assert_eq!(
            unequal(&cuda, &shapes, 2, true),
            unequal(&cpu, &shapes, 2, true),
            "{shapes:?}"
        );
    }
}

/// On one device, each row of the block is the same alone as with the others.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_of_the_block_is_the_same_alone() {
    let cuda = Arc::new(device());
    let params = params(DType::BF16);
    let store = store(&cuda, &params, DType::BF16);
    let records = layout(&params, DType::BF16);
    let route = route();
    let x = pattern(route.rows.len() * params.hidden, 17);
    let run = |route: &Routing, x: &[f32]| {
        let input = upload(&*cuda, DType::BF16, x);
        let mut out = cuda.alloc(&params.rows(route.rows.len())).unwrap();
        let experts = request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
        let queue = cuda.new_queue().unwrap();
        let mut batch = queue.batch();
        MoeBlock::<Swiglu, Dense>::moe_block(
            &*cuda,
            &mut batch,
            &params,
            &records,
            &RecordArithmetic::default(),
            &input,
            route,
            experts,
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        read(&*cuda, &out)
    };
    let all = run(&route, &x);
    let width = params.hidden * 2;
    for (at, row) in route.rows.iter().enumerate() {
        let alone = Routing {
            rows: vec![row.clone()],
            order: route.order,
        };
        let got = run(&alone, &x[at * params.hidden..][..params.hidden]);
        assert_eq!(got, all[at * width..][..width], "row {at}");
    }
}

/// Two experts of equal scores: the lower id first; a NaN bias: last.
#[test]
#[ignore = "needs a CUDA device"]
fn router_ties_go_to_the_lower_expert_and_nan_last() {
    let cuda = device();
    let params = RouterParams {
        dtype: DType::F32,
        hidden: 4,
        experts: 4,
        top: 4,
        normalize: Normalize::Never,
        scale: 1.0,
        order: CombineOrder::ExpertId,
    };
    let row = [0.5, -1.0, 2.0, 0.25];
    let matrix: Vec<f32> = [row, row, [0.0; 4], row].concat();
    let weights = RouterWeights {
        matrix: upload(&cuda, DType::F32, &matrix),
        bias: upload(&cuda, DType::F32, &[0.0, 0.0, 0.0, f32::NAN]),
    };
    let x = upload(&cuda, DType::F32, &[1.0, 1.0, 1.0, 1.0]);
    let mut out = cuda.alloc(&params.route(1)).unwrap();
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    cuda.route(&mut batch, &params, &weights, &x, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let routing = cuda.read_route(&params, &out).unwrap();
    assert_eq!(routing.rows[0].ids, [0, 1, 2, 3]);
}

/// Two calls share a batch. An invalid first pick must still fail at completion.
fn resident<B: Families + MoeRouted<Swiglu, Dense>>(
    backend: &Arc<B>,
    p: &SwigluParams,
    order: CombineOrder,
) {
    let router = RouterParams {
        dtype: p.dtype,
        hidden: p.hidden,
        experts: usize::from(EXPERTS),
        top: 3,
        normalize: Normalize::Never,
        scale: 1.,
        order,
    };
    let mut route = three_picks(order);
    let records = layout(p, DType::BF16);
    let store = store(backend, p, DType::BF16);
    let queue = backend.new_queue().unwrap();
    let x = upload(&**backend, p.dtype, &pattern(2 * p.hidden, 17));
    let arithmetic = RecordArithmetic::default();
    let mut expected = backend.alloc(&p.rows(2)).unwrap();
    let mut got = backend.alloc(&p.rows(2)).unwrap();
    let load = || request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let mut batch = queue.batch();
    backend
        .moe_block(
            &mut batch,
            p,
            &records,
            &arithmetic,
            &x,
            &route,
            load(),
            &mut expected,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let leases = load().into_iter().map(|e| e.lease).collect();
    let list = Arc::new(
        backend
            .list(p, &records, router.experts, leases, None)
            .unwrap(),
    );
    assert!(backend.takes(&list, &arithmetic));
    let bytes = router.encode(&route.rows).unwrap();
    let valid = upload_bytes(&**backend, &bytes);
    let run = |batch: &mut B::Batch, picks: &B::Buffer, out: &mut B::Buffer| {
        backend
            .moe_routed(batch, p, &list, &arithmetic, &router, picks, &x, out)
            .unwrap();
    };
    let mut batch = queue.batch();
    run(&mut batch, &valid, &mut got);
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(read(&**backend, &got), read(&**backend, &expected));

    // Id 3 is a valid expert absent from this list.
    route.rows[0].ids[0] = 3;
    let invalid = upload_bytes(&**backend, &router.encode(&route.rows).unwrap());
    let mut batch = queue.batch();
    run(&mut batch, &invalid, &mut got);
    run(&mut batch, &valid, &mut got);
    assert!(queue.commit(batch).wait_host().is_err());

    // What the batch hands over to is told of an invalid pick before it, not of one after it, which still fails the batch.
    for picks in [[&invalid, &valid], [&valid, &invalid]] {
        let (tell, told) = mpsc::channel();
        let mut batch = queue.batch();
        run(&mut batch, picks[0], &mut got);
        batch.hand_over(move |before, signal| {
            tell.send(before.is_ok()).unwrap();
            signal.complete(Ok(()));
        });
        run(&mut batch, picks[1], &mut got);
        assert!(queue.commit(batch).wait_host().is_err());
        assert_eq!(told.recv().unwrap(), ptr::eq(picks[0], &raw const valid));
    }

    // A hand-over that is taken back leaves the picks before it to be checked.
    let mut batch = queue.batch();
    run(&mut batch, &invalid, &mut got);
    let taken = batch.atomically(|batch| {
        batch.hand_over(|_, _| ());
        Err::<(), _>(Error::Unassigned(0))
    });
    assert!(taken.is_err());
    assert!(queue.commit(batch).wait_host().is_err());
}

/// Pick order differs from expert order, with repeated ids.
fn three_picks(order: CombineOrder) -> Routing {
    let mut r = route();
    r.order = order;
    r.rows.remove(1);
    r.rows[0].ids.push(4);
    r.rows[0].weights.push(-0.125);
    r
}

#[test]
fn resident_reference() {
    let cpu = Arc::new(Cpu::new());
    for order in [CombineOrder::Pick, CombineOrder::ExpertId] {
        resident(&cpu, &params(DType::BF16), order);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn resident_routes_match_landing_and_report_missing_experts() {
    let backend = Arc::new(device());
    for arithmetic in arithmetics() {
        for order in [CombineOrder::Pick, CombineOrder::ExpertId] {
            resident(
                &backend,
                &SwigluParams {
                    arithmetic,
                    ..params(DType::BF16)
                },
                order,
            );
        }
    }
}
