//! The CPU backend's MoE op families, called through their bounds.

use std::{
    alloc::LayoutError,
    assert_matches,
    collections::TryReserveError,
    sync::{Arc, Mutex, PoisonError},
};

use half::bf16;
use rheon_backend_cpu::{AllocationError, Backend, Buffer, StorageError};
use rheon_core::{
    Backend as _, Batch as _, Blocks as _, BufferWriter as _, CombineOrder, Completion as _, DType,
    Dense, DenseLayout, Error, ExpertKey, ExpertStore, Lease, PickId, Picks, Priority, Queue as _,
    RecordArithmetic, RecordLayout, Result, RouteRow, Routing, Set, Signal as _, Slot, TensorDesc,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{
        ByParts, ExactMoe, ExpertRows, MoeBlock, MoeCombine as _, MoeExperts, MoeRouter as _,
        Normalize, PickRows, RouterParams, RouterWeights, RunsExperts, Sum, Swiglu, pick_order,
        request, swiglu_shapes,
    },
};
use rheon_testing::cause;

const PARAMS: SwigluParams = SwigluParams {
    dtype: DType::F32,
    hidden: 2,
    intermediate: 1,
    clamp: None,
    stacked: false,
    arithmetic: SwigluArithmetic::DEFAULT,
};

fn silu(v: f32) -> f32 {
    v * (1.0 / (1.0 + (-v).exp()))
}

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

const fn pick(row: usize, position: usize) -> PickId {
    PickId { row, position }
}

fn row(ids: &[u16], weights: &[f32]) -> RouteRow {
    RouteRow {
        ids: ids.to_vec(),
        weights: weights.to_vec(),
    }
}

type Store = OnDemand<Backend, MemoryReader>;

fn stored(slots: u32, experts: impl IntoIterator<Item = (ExpertKey, Vec<f32>)>) -> Store {
    let records = experts
        .into_iter()
        .map(|(key, weights)| (key.expert, dense_record(&PARAMS, &weights)));
    let mut reader = MemoryReader::new();
    reader.add(0, &dense_layout(&PARAMS), records).unwrap();
    OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
}

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Reading the fixture failed.
    #[error("read failed")]
    Read,
}

/// Experts 3 and 5, each `gate [1×2]`, `up [1×2]`, `down [2×1]`.
fn store() -> Store {
    stored(
        4,
        [
            (key(5), vec![0.5, 0.25, 1.0, 0.0, 1.0, 2.0]),
            (key(3), vec![-1.0, 1.0, 0.0, 0.5, 3.0, -1.0]),
        ],
    )
}

/// A dense `f32` expert's record layout.
fn dense_layout(params: &SwigluParams) -> RecordLayout<DenseLayout> {
    let shapes = swiglu_shapes(params);
    RecordLayout::new(shapes.map(|[rows, cols]| (rows, cols, DenseLayout::Plain(DType::F32))))
        .unwrap()
}

/// A dense `f32` expert's record: gate, up and down, one after the other in `weights`.
fn dense_record(params: &SwigluParams, weights: &[f32]) -> Vec<u8> {
    let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let size = params.hidden * params.intermediate * 4;
    dense_layout(params).pack(bytes.chunks(size)).unwrap()
}

/// Two rows: the first picks both experts, the second only expert 3.
fn route() -> Routing {
    Routing {
        rows: vec![row(&[5, 3], &[0.25, 0.75]), row(&[3], &[0.5])],
        order: CombineOrder::ExpertId,
    }
}

const X: [f32; 4] = [1.0, 2.0, -0.5, 3.0];

fn experts(store: &Store, picks: &Picks) -> Vec<ExpertRows<Backend>> {
    request(store, 0, picks, Priority::Demand).unwrap()
}

/// Encodes through the op-family bound, as an architecture's lowering would.
fn encode<B: MoeBlock<Swiglu, Dense>>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    x: &B::Buffer,
    route: &Routing,
    experts: Vec<ExpertRows<B>>,
    out: &mut B::Buffer,
) -> Result<()> {
    backend.moe_block(
        batch,
        params,
        &dense_layout(params),
        &RecordArithmetic::default(),
        x,
        route,
        experts,
        out,
    )
}

/// Runs the whole block on `x` and returns its output.
fn run(params: &SwigluParams, x: &[f32], route: &Routing) -> Vec<f32> {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = store();
    let mut out = Buffer::from_f32s(&vec![0.0; x.len()]);
    let mut batch = queue.batch();
    encode(
        &backend,
        &mut batch,
        params,
        &Buffer::from_f32s(x),
        route,
        experts(&store, &Picks::all(route)),
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_f32s()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// What expert 3 makes of `x`.
fn expert3(x: [f32; 2]) -> [f32; 2] {
    let act = silu(x[1] - x[0]) * (0.5 * x[1]);
    [3.0 * act, -act]
}

#[test]
fn each_row_combines_its_own_weighted_experts() {
    let five = silu(0.5 + 0.5) * 1.0;
    let three = expert3([1.0, 2.0]);
    let other = expert3([-0.5, 3.0]);
    let want = [
        0.75 * three[0] + 0.25 * five,
        0.75 * three[1] + 0.25 * five * 2.0,
        0.5 * other[0],
        0.5 * other[1],
    ];
    let got = run(&PARAMS, &X, &route());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-6, "{got:?} instead of {want:?}");
    }
}

#[test]
fn a_row_does_not_depend_on_the_others() {
    fn exact<B: ExactMoe<Swiglu, Dense>>(_: &B) {}
    exact(&Backend::new());

    let route = route();
    let both = run(&PARAMS, &X, &route);
    for (i, row) in route.rows.iter().enumerate() {
        let alone = Routing {
            rows: vec![row.clone()],
            ..route.clone()
        };
        let x = &X[i * 2..][..2];
        assert_eq!(bits(&run(&PARAMS, x, &alone)), bits(&both[i * 2..][..2]));
    }
}

#[test]
fn the_clamp_limits_both_halves_of_the_activation() {
    let route = Routing {
        rows: vec![row(&[3], &[1.0])],
        ..Routing::default()
    };
    let clamped = |clamp, x: [f32; 2]| run(&SwigluParams { clamp, ..PARAMS }, &x, &route);

    // gate = 5, up = 4: both capped at 2.
    let act = silu(2.0) * 2.0;
    assert_eq!(clamped(Some(2.0), [3.0, 8.0]), [3.0 * act, -act]);
    // gate = -5 isn't raised (only its top is capped), up = -4 becomes -2.
    let act = silu(-5.0) * -2.0;
    assert_eq!(clamped(Some(2.0), [-3.0, -8.0]), [3.0 * act, -act]);
    assert_ne!(clamped(None, [3.0, 8.0]), clamped(Some(2.0), [3.0, 8.0]));
}

#[test]
fn an_expert_is_leased_once_for_all_its_rows() {
    let store = store();
    let experts = experts(&store, &Picks::all(&route()));
    let served: Vec<_> = experts
        .iter()
        .map(|e| (e.lease.key().expert, e.picks.clone()))
        .collect();
    assert_eq!(
        served,
        [(3, vec![pick(0, 1), pick(1, 0)]), (5, vec![pick(0, 0)]),]
    );
    assert_eq!(pick_order(&experts), [pick(0, 1), pick(1, 0), pick(0, 0)]);
}

/// Picks without weights, one expert picked twice in a row: outputs follow the experts, as the picks sorted by expert do.
#[test]
fn unweighted_picks_are_served_in_the_order_of_their_experts() {
    let weights = vec![0.5, 0.25, 1.0, 0.0, 1.0, 2.0];
    let store = stored(4, [5, 2].map(|expert| (key(expert), weights.clone())));
    let picks = Picks {
        rows: 1,
        picks: vec![(pick(0, 0), 5), (pick(0, 1), 2), (pick(0, 2), 5)],
        weights: Vec::new(),
    };
    let served = pick_order(&experts(&store, &picks));
    assert_eq!(served, [pick(0, 1), pick(0, 0), pick(0, 2)]);
    let by_expert: Vec<PickId> = (picks.by_expert_weighted().into_values().flatten())
        .map(|(pick, _)| pick)
        .collect();
    assert_eq!(served, by_expert);
}

#[test]
fn combine_restores_split_picks_to_their_rows() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = store();
    let x = Buffer::from_f32s(&X);
    let route = route();

    // Each expert computed separately, as two ranks would, then combined.
    let mut batch = queue.batch();
    let parts: Vec<(Vec<PickId>, Buffer)> = [5, 3]
        .into_iter()
        .map(|id| {
            let experts = experts(&store, &Picks::select(&route, |e| e == id));
            let picks = pick_order(&experts);
            let mut rows = Buffer::from_f32s(&vec![0.0; picks.len() * 2]);
            MoeExperts::<Swiglu, Dense>::moe_experts(
                &backend,
                &mut batch,
                &PARAMS,
                &dense_layout(&PARAMS),
                &RecordArithmetic::default(),
                &x,
                experts,
                &mut rows,
            )
            .unwrap();
            (picks, rows)
        })
        .collect();
    let parts: Vec<_> = parts
        .iter()
        .map(|(picks, rows)| PickRows { picks, rows })
        .collect();
    let mut out = Buffer::from_f32s(&[0.0; 4]);
    backend
        .moe_combine(
            &mut batch,
            &PARAMS.activations(),
            &route,
            &parts,
            Sum::Weighted,
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(bits(&out.to_f32s()), bits(&run(&PARAMS, &X, &route)));
}

#[test]
fn combine_follows_the_route_order() {
    // Rows chosen so that f32 association matters: 1e8 + 1 rounds back to 1e8.
    let combine = |order| {
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        let route = Routing {
            rows: vec![row(&[2, 3, 1], &[1.0; 3])],
            order,
        };
        let rows = Buffer::from_f32s(&[1e8, -1e8, 1.0]);
        let mut out = Buffer::from_f32s(&[0.0]);
        let mut batch = queue.batch();
        let parts = [PickRows {
            picks: &[pick(0, 0), pick(0, 1), pick(0, 2)],
            rows: &rows,
        }];
        let params = SwigluParams {
            hidden: 1,
            ..PARAMS
        };
        backend
            .moe_combine(
                &mut batch,
                &params.activations(),
                &route,
                &parts,
                Sum::Weighted,
                &mut out,
            )
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_f32s()
    };
    // Pick order: (1e8 - 1e8) + 1. Expert-id order (picks 2, 0, 1): (1 + 1e8) - 1e8.
    assert_eq!(combine(CombineOrder::Pick), [1.0]);
    assert_eq!(combine(CombineOrder::ExpertId), [0.0]);
}

#[test]
fn combine_rejects_missing_repeated_and_unknown_picks() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let mut combine = |picks: &[PickId]| {
        let rows = Buffer::from_f32s(&vec![0.0; picks.len() * 2]);
        let mut out = Buffer::from_f32s(&[0.0; 4]);
        let parts = [PickRows { picks, rows: &rows }];
        backend.moe_combine(
            &mut batch,
            &PARAMS.activations(),
            &route(),
            &parts,
            Sum::Weighted,
            &mut out,
        )
    };
    let (a, b, c) = (pick(0, 0), pick(0, 1), pick(1, 0));
    combine(&[a, b, c]).unwrap();
    for picks in [&[a, b][..], &[a, b, b], &[a, b, pick(2, 0)]] {
        assert_matches!(combine(picks), Err(Error::Mismatch(_)), "{picks:?}");
    }
}

/// Encodes a block for `route` on experts leased for `leased`, with `x` and `out` floats in and out.
fn block(route: &Routing, leased: &Picks, x: usize, out: usize) -> Result<()> {
    let backend = Backend::new();
    let mut batch = backend.new_queue()?.batch();
    MoeBlock::<Swiglu, Dense>::moe_block(
        &backend,
        &mut batch,
        &PARAMS,
        &dense_layout(&PARAMS),
        &RecordArithmetic::default(),
        &Buffer::from_f32s(&vec![1.0; x]),
        route,
        experts(&store(), leased),
        &mut Buffer::from_f32s(&vec![0.0; out]),
    )
}

#[test]
fn block_rejects_picks_no_expert_serves() {
    let route = route();
    let some = Picks::select(&route, |e| e == 5);
    assert_matches!(block(&route, &some, 4, 4), Err(Error::Mismatch(_)));
}

#[test]
fn block_rejects_experts_leased_for_another_route() {
    let one = |ids: &[u16]| Routing {
        rows: vec![row(ids, &[0.5, 0.5])],
        ..Routing::default()
    };
    let leased = Picks::all(&one(&[3, 5]));
    block(&one(&[3, 5]), &leased, 2, 2).unwrap();
    assert_matches!(block(&one(&[5, 3]), &leased, 2, 2), Err(Error::Mismatch(_)));
}

#[test]
fn block_needs_a_row_in_and_out_per_row_of_the_route() {
    let route = route();
    let picks = Picks::all(&route);
    block(&route, &picks, 4, 4).unwrap();
    for (x, out) in [(6, 4), (2, 4), (4, 6), (4, 2), (6, 6)] {
        assert_matches!(block(&route, &picks, x, out), Err(Error::Mismatch(_)));
    }
    assert_matches!(
        block(&Routing::default(), &Picks::default(), 4, 4),
        Err(Error::Mismatch(_))
    );
}

#[test]
fn a_route_without_picks_gives_zeros_of_the_right_width() {
    let none = Routing {
        rows: vec![RouteRow::default(); 2],
        ..Routing::default()
    };
    assert_eq!(run(&PARAMS, &X, &none), [0.0; 4]);
    for (x, out) in [(4, 2), (4, 8), (8, 8)] {
        let got = block(&none, &Picks::default(), x, out);
        assert_matches!(got, Err(Error::Mismatch(_)), "{x} in, {out} out");
    }
}

#[test]
fn a_batch_keeps_its_experts_after_their_command_has_run() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let weights = [(key(3), vec![1.0; 6]), (key(5), vec![2.0; 6])];
    let store = stored(1, weights);
    let route = Routing {
        rows: vec![row(&[3], &[1.0])],
        ..Routing::default()
    };
    let mut out = Buffer::from_f32s(&[0.0; 2]);
    let mut batch = queue.batch();
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        &PARAMS,
        &dense_layout(&PARAMS),
        &RecordArithmetic::default(),
        &Buffer::from_f32s(&[1.0, 2.0]),
        experts(&store, &Picks::all(&route)),
        &mut out,
    )
    .unwrap();
    batch.wait(&opened);
    let done = queue.commit(batch);

    // The command has run and let go of its buffers, but the batch hasn't completed.
    while out.to_f32s() == [0.0; 2] || rheon_core::DeviceBuffer::in_use(&out) {
        std::thread::yield_now();
    }
    assert_matches!(
        store.request(0, &[5], Priority::Demand),
        Err(Error::Pinned(_))
    );

    gate.complete(Ok(()));
    done.wait_host().unwrap();
    store.request(0, &[5], Priority::Demand).unwrap();
}

/// Experts, how many rows a step has, and how many of them use each.
type Uses = (Vec<u16>, usize, Vec<usize>);

/// Notes what a store is asked for.
struct Told(Store, Mutex<Vec<Uses>>);

impl ExpertStore<Backend> for Told {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<Backend>>> {
        self.0.request(layer, ids, prio)
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<Backend>>> {
        let asked = (ids.to_vec(), rows, used.to_vec());
        (self.1.lock().unwrap_or_else(PoisonError::into_inner)).push(asked);
        self.0.request(layer, ids, prio)
    }
}

/// A row that picks an expert twice uses it once.
#[test]
fn stores_are_told_how_many_rows_use_an_expert() {
    let told = Told(store(), Mutex::default());
    let route = Routing {
        rows: vec![
            row(&[5, 3, 5], &[0.25, 0.5, 0.25]),
            row(&[3, 3, 3], &[0.5; 3]),
        ],
        order: CombineOrder::ExpertId,
    };
    let experts = request(&told, 0, &Picks::all(&route), Priority::Demand).unwrap();
    assert_eq!(experts.len(), 2);
    let told = told.1.lock().unwrap();
    assert_eq!(*told, [(vec![3, 5], 2, vec![2, 1])]);
}

/// A guess that is left out leaves the others with their own picks.
#[test]
fn guessed_experts_keep_their_picks() {
    let records = [3, 5].map(|id| (key(id), vec![0.5, 0.25, 1.0, 0.0, 1.0, 2.0]));
    let store = stored(1, records);
    let picks = Picks::all(&route());
    let held = store.request(0, &[5], Priority::Demand).unwrap();
    let rows = request(&store, 0, &picks, Priority::Prefetch).unwrap();
    let [only] = &rows[..] else {
        panic!("{rows:?}")
    };
    assert_eq!(only.lease.key(), key(5));
    assert_eq!(only.picks, [pick(0, 0)]);
    drop(held);
}

#[test]
fn an_expert_that_fails_to_load_leaves_the_output_untouched() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let desc = TensorDesc::new(DType::U8, [dense_layout(&PARAMS).size()]);
    let mut slot = Slot::new(&backend, 0, &desc).unwrap();
    let fill = Slot::assign(&mut slot, key(3), &backend).unwrap();
    let experts = vec![ExpertRows {
        lease: Slot::lease(&slot).unwrap(),
        picks: vec![pick(0, 0)],
        weights: Vec::new(),
    }];
    let mut out = Buffer::from_f32s(&[7.0; 2]);
    let x = Buffer::from_f32s(&[1.0, 2.0]);
    let mut batch = queue.batch();
    MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        &PARAMS,
        &dense_layout(&PARAMS),
        &RecordArithmetic::default(),
        &x,
        experts,
        &mut out,
    )
    .unwrap();
    let done = queue.commit(batch);
    fill.writer()
        .write(0, &dense_record(&PARAMS, &[1.0; 6]))
        .unwrap();
    fill.finish(Err(Error::backend(FixtureError::Read)));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert_eq!(out.to_f32s(), [7.0; 2]);
    assert!(!Slot::is_busy(&slot));
}

#[test]
fn sizes_that_overflow_are_rejected() {
    let backend = Backend::new();
    let huge = TensorDesc::new(DType::F32, [usize::MAX, 2]);
    assert_matches!(backend.alloc(&huge), Err(Error::Mismatch(_)));
    // Fits a size, but not an allocation.
    let huge = TensorDesc::new(DType::U8, [usize::MAX]);
    let error = backend.alloc(&huge).unwrap_err();
    assert_matches!(&error, Error::Operation(_));
    assert_matches!(
        cause::<AllocationError>(&error),
        AllocationError::Reserve {
            bytes: usize::MAX,
            ..
        }
    );
    cause::<TryReserveError>(&error);
    assert!(error.fault().is_none());
    backend.alloc(&TensorDesc::new(DType::U8, [8])).unwrap();

    // Blocks use aligned storage, whose layout must fit before asking the allocator.
    let Err(error) = backend.block(usize::MAX) else {
        panic!("accepted a block larger than the address space");
    };
    assert_matches!(&error, Error::Operation(_));
    assert_matches!(
        cause::<AllocationError>(&error),
        AllocationError::Layout {
            bytes: usize::MAX,
            ..
        }
    );
    cause::<LayoutError>(&error);
    assert!(error.fault().is_none());
    backend.block(8).unwrap();

    let mut batch = backend.new_queue().unwrap().batch();
    let store = store();
    let picks = Picks::all(&route());
    let wide = |hidden, intermediate| SwigluParams {
        hidden,
        intermediate,
        ..PARAMS
    };
    for params in [
        wide(1, usize::MAX),
        wide(2, usize::MAX),
        wide(usize::MAX, 1),
    ] {
        let x = Buffer::from_f32s(&X);
        let mut out = Buffer::from_f32s(&[0.0; 4]);
        let got = MoeExperts::<Swiglu, Dense>::moe_experts(
            &backend,
            &mut batch,
            &params,
            &dense_layout(&PARAMS),
            &RecordArithmetic::default(),
            &x,
            experts(&store, &picks),
            &mut out,
        );
        assert_matches!(got, Err(Error::Mismatch(_)), "{params:?}");
        let got = MoeBlock::<Swiglu, Dense>::moe_block(
            &backend,
            &mut batch,
            &params,
            &dense_layout(&PARAMS),
            &RecordArithmetic::default(),
            &x,
            &route(),
            experts(&store, &picks),
            &mut out,
        );
        assert_matches!(got, Err(Error::Mismatch(_)), "{params:?}");
    }
}

fn routed(params: &RouterParams, matrix: &[f32], bias: &[f32], x: &[f32]) -> Routing {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut out = backend.alloc(&params.route(x.len() / 2)).unwrap();
    let weights = RouterWeights {
        matrix: Buffer::from_f32s(matrix),
        bias: Buffer::from_f32s(bias),
    };
    let mut batch = queue.batch();
    backend
        .route(
            &mut batch,
            params,
            &weights,
            &Buffer::from_f32s(x),
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_route(params, &out).unwrap()
}

const ROUTER: RouterParams = RouterParams {
    dtype: DType::F32,
    hidden: 2,
    experts: 4,
    top: 2,
    normalize: Normalize::Several,
    scale: 2.5,
    order: CombineOrder::ExpertId,
};

#[test]
fn a_router_picks_by_biased_score_and_weighs_by_plain_score() {
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    // Scores of row 0: sigmoid of 1, 2, 3, 0. The bias lifts expert 3 above the others.
    let matrix = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 1.0];
    let got = routed(
        &ROUTER,
        &matrix,
        &[0.0, 0.0, 0.0, 1.0],
        &[1.0, 0.0, 0.0, 4.0],
    );
    assert_eq!(got.order, CombineOrder::ExpertId);
    assert_eq!(got.rows[0].ids, [3, 2]);
    let (a, b) = (sigmoid(0.0), sigmoid(3.0));
    let sum = a + b + 1e-20;
    assert_eq!(got.rows[0].weights, [a / sum * 2.5, b / sum * 2.5]);
    // Row 1: experts 0 to 2 tie at sigmoid(0); the lowest id comes first.
    assert_eq!(got.rows[1].ids, [3, 0]);
}

#[test]
fn a_single_pick_is_normalized_if_asked_for() {
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let params = RouterParams { top: 1, ..ROUTER };
    let got = routed(
        &params,
        &[1.0, 0.0, 2.0, 0.0, 0.5, 0.0, 0.0, 0.0],
        &[0.0; 4],
        &[1.0, 0.0],
    );
    assert_eq!(got.rows[0], row(&[1], &[sigmoid(2.0) * 2.5]));
    let always = RouterParams {
        normalize: Normalize::Always,
        ..params
    };
    let got = routed(
        &always,
        &[1.0, 0.0, 2.0, 0.0, 0.5, 0.0, 0.0, 0.0],
        &[0.0; 4],
        &[1.0, 0.0],
    );
    let weight = sigmoid(2.0);
    assert_eq!(got.rows[0], row(&[1], &[weight / (weight + 1e-20) * 2.5]));
    let params = RouterParams {
        normalize: Normalize::Never,
        ..ROUTER
    };
    let got = routed(
        &params,
        &[1.0, 0.0, 2.0, 0.0, 0.5, 0.0, 0.0, 0.0],
        &[0.0; 4],
        &[1.0, 0.0],
    );
    assert_eq!(got.rows[0].weights[0], sigmoid(2.0) * 2.5);
}

#[test]
fn bf16_rounds_projections_activation_products_and_sums() {
    let t = |v: f32| bf16::from_f32(v).to_f32();
    let encode = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    };
    let params = SwigluParams {
        dtype: DType::BF16,
        ..PARAMS
    };
    let x = [1.0, 2.0, -0.5, 3.0];
    let route = Routing {
        rows: vec![row(&[5, 3], &[0.3, 0.7]), row(&[3], &[0.6])],
        order: CombineOrder::ExpertId,
    };
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = store();
    let mut out = backend.alloc(&params.rows(2)).unwrap();
    let mut batch = queue.batch();
    let experts = experts(&store, &Picks::all(&route));
    let input = Buffer::from_bytes(encode(&x));
    MoeBlock::<Swiglu, Dense>::moe_block(
        &backend,
        &mut batch,
        &params,
        &dense_layout(&params),
        &RecordArithmetic::default(),
        &input,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();

    let expert = |w: [f32; 6], x: &[f32]| {
        let gate = t(w[0] * x[0] + w[1] * x[1]);
        let up = t(w[2] * x[0] + w[3] * x[1]);
        let act = t(t(silu(gate)) * up);
        [t(w[4] * act), t(w[5] * act)]
    };
    let five = expert([0.5, 0.25, 1.0, 0.0, 1.0, 2.0], &x[..2]);
    let three = expert([-1.0, 1.0, 0.0, 0.5, 3.0, -1.0], &x[..2]);
    let other = expert([-1.0, 1.0, 0.0, 0.5, 3.0, -1.0], &x[2..]);
    let want: Vec<f32> = (0..2)
        .map(|i| t(t(0.7 * three[i]) + t(0.3 * five[i])))
        .chain((0..2).map(|i| t(0.6 * other[i])))
        .collect();
    assert_eq!(out.to_bytes(), encode(&want));
}

#[test]
fn other_element_types_are_unsupported() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    // Four f16 values take as many bytes as two f32 values.
    let params = SwigluParams {
        dtype: DType::F16,
        hidden: 4,
        ..PARAMS
    };
    let x = Buffer::from_f32s(&X);
    let mut rows = Buffer::from_f32s(&[0.0; 6]);
    let route = route();
    let experts = experts(&store(), &Picks::all(&route));
    let picks = pick_order(&experts);
    let failure = MoeExperts::<Swiglu, Dense>::moe_experts(
        &backend,
        &mut batch,
        &params,
        &dense_layout(&params),
        &RecordArithmetic::default(),
        &x,
        experts,
        &mut rows,
    )
    .unwrap_err();
    assert_matches!(&failure, Error::Capability(_));
    assert_matches!(
        cause::<StorageError>(&failure),
        StorageError::Activation { dtype: DType::F16 }
    );

    let mut out = Buffer::from_f32s(&[0.0; 4]);
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    assert_matches!(
        backend.moe_combine(
            &mut batch,
            &params.activations(),
            &route,
            &parts,
            Sum::Weighted,
            &mut out
        ),
        Err(Error::Capability(_))
    );
}

#[test]
fn combine_rejects_rows_of_another_width() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let route = Routing {
        rows: vec![row(&[3], &[1.0])],
        ..Routing::default()
    };
    let mut combine = |rows: usize, out: usize| {
        let rows = Buffer::from_f32s(&vec![0.0; rows]);
        let parts = [PickRows {
            picks: &[pick(0, 0)],
            rows: &rows,
        }];
        let mut out = Buffer::from_f32s(&vec![0.0; out]);
        backend.moe_combine(
            &mut batch,
            &PARAMS.activations(),
            &route,
            &parts,
            Sum::Weighted,
            &mut out,
        )
    };
    combine(2, 2).unwrap();
    for (rows, out) in [(4, 4), (1, 2), (2, 4), (2, 0)] {
        assert_matches!(combine(rows, out), Err(Error::Mismatch(_)), "{rows}, {out}");
    }
}

#[test]
fn experts_reject_sizes_that_do_not_fit() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let store = store();
    let picks = Picks::all(&route());
    let mut run = |params: SwigluParams, x: &[f32], out: usize| {
        MoeExperts::<Swiglu, Dense>::moe_experts(
            &backend,
            &mut batch,
            &params,
            &dense_layout(&PARAMS),
            &RecordArithmetic::default(),
            &Buffer::from_f32s(x),
            experts(&store, &picks),
            &mut Buffer::from_f32s(&vec![0.0; out]),
        )
    };
    run(PARAMS, &X, 6).unwrap();
    let zero = SwigluParams {
        hidden: 0,
        ..PARAMS
    };
    let wide = SwigluParams {
        intermediate: 2,
        ..PARAMS
    };
    // No width, experts of another size, no input, part of a row, a missing row, and a short output.
    for (params, x, out) in [
        (zero, &X[..], 6),
        (wide, &X[..], 6),
        (PARAMS, &[][..], 6),
        (PARAMS, &X[..3], 6),
        (PARAMS, &X[..2], 6),
        (PARAMS, &X[..], 4),
    ] {
        assert_matches!(run(params, x, out), Err(Error::Mismatch(_)), "{params:?}");
    }
}

/// Steps round each to `T` and have no weight of a pick: they run the experts the kernels run, but none whose activation rounds
/// once or weighs its pick.
#[test]
fn steps_refuse_experts_that_round_once_or_weigh_their_picks() {
    type Stepped = Set<Swiglu, Dense, ByParts>;
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let store = store();
    let picks = Picks::all(&route());
    let mut run = |rounding, weight| {
        let arithmetic = SwigluArithmetic { rounding, weight };
        <ByParts as RunsExperts<Backend, Stepped>>::experts(
            &backend,
            &mut batch,
            &SwigluParams {
                arithmetic,
                ..PARAMS
            },
            &dense_layout(&PARAMS),
            &RecordArithmetic::default(),
            &Buffer::from_f32s(&X),
            experts(&store, &picks),
            &mut Buffer::from_f32s(&[0.0; 6]),
        )
    };
    run(SwigluRounding::Twice, PickWeight::Output).unwrap();
    for (rounding, weight) in [
        (SwigluRounding::Once, PickWeight::Output),
        (SwigluRounding::Twice, PickWeight::Activation),
        (SwigluRounding::Once, PickWeight::Activation),
    ] {
        let case = format!("{rounding:?}, {weight:?}");
        assert_matches!(run(rounding, weight), Err(Error::Capability(_)), "{case}");
    }
}
