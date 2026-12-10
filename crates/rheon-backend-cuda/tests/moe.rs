//! Mixture-of-experts against the CPU backend: experts on records in leased buffers, the router, combination, logits and an
//! expert's steps.

use std::sync::Arc;

use rheon_core::{
    Backend, CombineOrder, Completion as _, DType, Dense, DenseLayout, Picks, Priority, Queue as _,
    ReadBack, RecordArithmetic, RecordLayout, RouteRow, Routing, TensorDesc, TensorView,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{
    ExpertSteps, MoeBlock, MoeCombine, MoeRouter, Normalize, PickRows, RouteSteps, RouterParams,
    RouterWeights, Sum, Swiglu, pick_order, request, swiglu_shapes,
};
use values::{bytes, pattern, same};

mod values;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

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

fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    backend
        .upload(&TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap())
        .unwrap()
}

fn read<B: Families>(backend: &B, buffer: &B::Buffer) -> Vec<u8> {
    backend.read_back(buffer).unwrap()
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

fn block<B: Families>(backend: &Arc<B>, dtype: DType, weights: DType) -> Vec<u8> {
    let params = params(dtype);
    let store = store(backend, &params, weights);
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
    let records = layout(&params, weights);
    let arithmetic = RecordArithmetic::default();
    backend
        .moe_block(
            &mut batch,
            &params,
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

/// The block's sums of products of the device's SwiGLU: within its steps, which sums carry; a few steps of the type.
#[test]
#[ignore = "needs a CUDA device"]
fn the_experts_block_agrees_with_the_cpus() {
    let cuda = Arc::new(Cuda::new().unwrap());
    let cpu = Arc::new(Cpu::new());
    for dtype in [DType::F32, DType::BF16] {
        for weights in [DType::F32, DType::BF16, DType::F16] {
            let limit = if dtype == DType::F32 { 64 } else { 2 };
            let what = format!("{dtype:?} activations, {weights:?} weights");
            same(
                dtype,
                &block(&cuda, dtype, weights),
                &block(&cpu, dtype, weights),
                limit,
                &what,
            );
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
    let cuda = Cuda::new().unwrap();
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

fn combined<B: Families>(backend: &B, dtype: DType) -> Vec<u8> {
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
        .moe_combine(
            &mut batch,
            &activations,
            &route,
            &rows,
            Sum::Weighted,
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

#[test]
#[ignore = "needs a CUDA device"]
fn combinations_equal_the_cpus_bytes() {
    let cuda = Cuda::new().unwrap();
    for dtype in [DType::F32, DType::BF16] {
        same(
            dtype,
            &combined(&cuda, dtype),
            &combined(&Cpu::new(), dtype),
            0,
            &format!("{dtype:?}"),
        );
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
    let cuda = Cuda::new().unwrap();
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
    let cuda = Arc::new(Cuda::new().unwrap());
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
            .ok_or_else(|| rheon_core::Error::Shape("no such layer".into()))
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
    let cuda = Arc::new(Cuda::new().unwrap());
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
    let cuda = Arc::new(Cuda::new().unwrap());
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
    let cuda = Cuda::new().unwrap();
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
