//! The CPU backend's MoE op families, called through their bounds.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer, ResidentStore};
use rheon_core::{
    Backend as _, CombineOrder, Completion as _, Dense, Error, ExpertKey, ExpertStore as _, Lease,
    MoeBlock, MoeCombine as _, MoeExperts as _, PickRows, Priority, Queue as _, Routing,
};

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Experts 3 and 5, each `gate [1×2]`, `up [1×2]`, `down [2×1]`.
fn store() -> ResidentStore {
    ResidentStore::new(
        4,
        [
            (key(5), vec![0.5, 0.25, 1.0, 0.0, 1.0, 2.0]),
            (key(3), vec![-1.0, 1.0, 0.0, 0.5, 3.0, -1.0]),
        ],
    )
    .unwrap()
}

fn leases(store: &ResidentStore, ids: &[u16]) -> Vec<Lease<Backend>> {
    store.request(0, ids, Priority::Demand).unwrap()
}

/// Encodes through the op-family bound, as an architecture's lowering would.
fn encode<B: MoeBlock<Dense>>(
    backend: &B,
    batch: &mut B::Batch,
    x: &B::Buffer,
    route: &Routing,
    experts: Vec<Lease<B>>,
    out: &mut B::Buffer,
) -> rheon_core::Result<()> {
    backend.moe_block(batch, x, route, experts, out)
}

const X: [f32; 2] = [1.0, 2.0];

fn route() -> Routing {
    Routing {
        ids: vec![5, 3],
        weights: vec![0.25, 0.75],
        ..Routing::default()
    }
}

#[test]
fn combines_weighted_swiglu_experts() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = store();
    let mut out = Buffer::from_f32s(&[0.0, 0.0]);

    let mut batch = queue.batch();
    encode(
        &backend,
        &mut batch,
        &Buffer::from_f32s(&X),
        &route(),
        leases(&store, &[5, 3]),
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();

    let a = 0.25 * silu(0.5 + 0.5) * 1.0;
    let b = 0.75 * silu(-1.0 + 2.0) * 1.0;
    let expected = [b * 3.0 + a * 1.0, -b + a * 2.0];
    let got = out.to_f32s();
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() < 1e-6, "{got:?} != {expected:?}");
    }
}

#[test]
fn combine_restores_split_rows_to_pick_order() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = store();
    let x = Buffer::from_f32s(&X);
    let route = route();

    // Fused: all picks at once.
    let mut fused = Buffer::from_f32s(&[0.0, 0.0]);
    let mut batch = queue.batch();
    encode(
        &backend,
        &mut batch,
        &x,
        &route,
        leases(&store, &[5, 3]),
        &mut fused,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();

    // Split: pick 1 and pick 0 computed separately, then combined.
    let (mut rows1, mut rows0) = (Buffer::from_f32s(&[0.0; 2]), Buffer::from_f32s(&[0.0; 2]));
    let mut out = Buffer::from_f32s(&[0.0, 0.0]);
    let mut batch = queue.batch();
    backend
        .moe_experts(&mut batch, &x, leases(&store, &[3]), &mut rows1)
        .unwrap();
    backend
        .moe_experts(&mut batch, &x, leases(&store, &[5]), &mut rows0)
        .unwrap();
    let parts = [
        PickRows {
            positions: &[1],
            rows: &rows1,
        },
        PickRows {
            positions: &[0],
            rows: &rows0,
        },
    ];
    backend
        .moe_combine(&mut batch, &route, &parts, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(
        out.to_f32s().map_bits(),
        fused.to_f32s().map_bits(),
        "split combine must be bitwise equal"
    );
}

#[test]
fn combine_follows_the_route_order() {
    // Rows chosen so that f32 association matters: 1e8 + 1 rounds back to 1e8.
    let combine = |order| {
        let backend = Backend::new();
        let queue = backend.new_queue().unwrap();
        let route = Routing {
            ids: vec![2, 3, 1],
            weights: vec![1.0; 3],
            order,
        };
        let rows = Buffer::from_f32s(&[1e8, -1e8, 1.0]);
        let mut out = Buffer::from_f32s(&[0.0]);
        let mut batch = queue.batch();
        let parts = [PickRows {
            positions: &[0, 1, 2],
            rows: &rows,
        }];
        backend
            .moe_combine(&mut batch, &route, &parts, &mut out)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_f32s()
    };
    // Pick order: (1e8 - 1e8) + 1. Expert-id order (picks 2, 0, 1): (1 + 1e8) - 1e8.
    assert_eq!(combine(CombineOrder::Pick), [1.0]);
    assert_eq!(combine(CombineOrder::ExpertId), [0.0]);
}

trait Bits {
    fn map_bits(self) -> Vec<u32>;
}

impl Bits for Vec<f32> {
    fn map_bits(self) -> Vec<u32> {
        self.into_iter().map(f32::to_bits).collect()
    }
}

#[test]
fn combine_rejects_uncovered_or_repeated_picks() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let rows = Buffer::from_f32s(&[0.0; 2]);
    let mut out = Buffer::from_f32s(&[0.0; 2]);
    let one = |positions| {
        [PickRows {
            positions,
            rows: &rows,
        }]
    };
    assert_matches!(
        backend.moe_combine(&mut batch, &route(), &one(&[0]), &mut out),
        Err(Error::Shape(_))
    );
    let twice = [
        PickRows {
            positions: &[0],
            rows: &rows,
        },
        PickRows {
            positions: &[0],
            rows: &rows,
        },
    ];
    assert_matches!(
        backend.moe_combine(&mut batch, &route(), &twice, &mut out),
        Err(Error::Shape(_))
    );
}

#[test]
fn rejects_route_and_expert_count_mismatch() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let store = store();
    let x = Buffer::from_f32s(&X);
    let mut out = Buffer::from_f32s(&[0.0; 2]);
    assert_matches!(
        backend.moe_block(&mut batch, &x, &route(), leases(&store, &[5]), &mut out),
        Err(Error::Shape(_))
    );
}

#[test]
fn rejects_zero_width_input_and_expert_at_encode() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let empty = ResidentStore::new(1, [(key(0), Vec::new())]).unwrap();
    let mut out = Buffer::from_f32s(&[0.0; 2]);
    assert_matches!(
        backend.moe_experts(
            &mut batch,
            &Buffer::from_f32s(&X),
            leases(&empty, &[0]),
            &mut out
        ),
        Err(Error::Shape(_))
    );
    assert_matches!(
        backend.moe_experts(
            &mut batch,
            &Buffer::default(),
            leases(&store(), &[5]),
            &mut out
        ),
        Err(Error::Shape(_))
    );
}
