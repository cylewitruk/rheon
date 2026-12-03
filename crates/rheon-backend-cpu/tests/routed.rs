//! Experts that the device finds itself: the same bytes as with a route on the host, and what can go wrong.

use std::{assert_matches, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, CombineOrder, Completion as _, DType, Dense, DenseLayout,
    DeviceBuffer as _, Error, ExpertKey, ExpertStore as _, Lease, Picks, Priority, Queue as _,
    RecordArithmetic, RecordLayout, Result, RouteRow, Routing, Slot, TensorDesc, TensorView,
    WeightArithmetic,
};
use rheon_experts::{MemoryReader, OnDemand, Resident};
use rheon_layers_ffn::SwigluParams;
use rheon_layers_moe::{
    MoeBlock, MoeRouted, Normalize, RouterParams, Swiglu, request, swiglu_shapes,
};

const EXPERTS: usize = 5;
const TOP: usize = 3;

const fn params(dtype: DType) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden: 4,
        intermediate: 3,
        clamp: Some(2.0),
        stacked: false,
    }
}

const fn router(dtype: DType, order: CombineOrder) -> RouterParams {
    RouterParams {
        dtype,
        hidden: 4,
        experts: EXPERTS,
        top: TOP,
        normalize: Normalize::Never,
        scale: 1.0,
        order,
    }
}

fn layout(dtype: DType) -> RecordLayout<DenseLayout> {
    let shapes = swiglu_shapes(&params(dtype));
    RecordLayout::new(shapes.map(|[rows, cols]| (rows, cols, DenseLayout(dtype)))).unwrap()
}

fn bytes(dtype: DType, values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    let values = values.into_iter();
    match dtype {
        DType::BF16 => values
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.flat_map(f32::to_le_bytes).collect(),
    }
}

fn made(n: usize, seed: usize) -> impl Iterator<Item = f32> {
    (0..n).map(move |i| f32::from(u16::try_from((i * 37 + seed * 101) % 199).unwrap()) / 71.0 - 1.4)
}

fn reader(dtype: DType) -> MemoryReader {
    let layout = layout(dtype);
    let records = (0..EXPERTS).map(|expert| {
        let parts = layout.parts().map(|part| {
            bytes(
                dtype,
                made(part.desc.numel(), expert * 7 + part.range.start),
            )
        });
        let parts: Vec<_> = parts.collect();
        let record = layout.pack(parts.iter().map(Vec::as_slice)).unwrap();
        (u16::try_from(expert).unwrap(), record)
    });
    let mut reader = MemoryReader::new();
    reader.add(3, &layout, records).unwrap();
    reader
}

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 3, expert }
}

fn resident(backend: Backend, dtype: DType, experts: &[u16]) -> Resident<Backend> {
    Resident::load(&backend, &reader(dtype), experts.iter().map(|&e| key(e))).unwrap()
}

const ALL: [u16; EXPERTS] = [0, 1, 2, 3, 4];

fn upload(backend: Backend, dtype: DType, rows: usize, values: &[u8]) -> Buffer {
    let desc = TensorDesc::new(dtype, [rows, values.len() / rows / dtype.size_bytes()]);
    backend
        .upload(&TensorView::new(desc, values).unwrap())
        .unwrap()
}

/// The picks and weights of a route, as a router writes them.
fn written(backend: Backend, rows: &[([u32; TOP], [f32; TOP])]) -> Buffer {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|(ids, weights)| {
            let ids = ids.iter().flat_map(|id| id.to_le_bytes());
            ids.chain(weights.iter().flat_map(|w| w.to_le_bytes()))
        })
        .collect();
    upload(backend, DType::U32, rows.len(), &bytes)
}

/// Three rows: an expert in several, one twice in a row, the last one.
const ROUTE: [([u32; TOP], [f32; TOP]); 3] = [
    ([4, 0, 2], [0.5, 0.25, 0.125]),
    ([1, 1, 0], [0.3, 0.6, 0.1]),
    ([3, 4, 1], [1.0, -0.7, 0.2]),
];

fn routed(
    backend: Backend,
    dtype: DType,
    order: CombineOrder,
    list: &Arc<<Backend as MoeRouted<Swiglu, Dense>>::List>,
    route: &[([u32; TOP], [f32; TOP])],
) -> Result<Vec<u8>> {
    let x = bytes(dtype, made(route.len() * 4, 9));
    let x = upload(backend, dtype, route.len(), &x);
    let picks = written(backend, route);
    let mut out = backend.alloc(&x_desc(dtype, route.len()))?;
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    MoeRouted::<Swiglu, Dense>::moe_routed(
        &backend,
        &mut batch,
        &params(dtype),
        list,
        &RecordArithmetic::default(),
        &router(dtype, order),
        &picks,
        &x,
        &mut out,
    )?;
    queue.commit(batch).wait_host()?;
    Ok(out.to_bytes())
}

fn x_desc(dtype: DType, rows: usize) -> TensorDesc {
    TensorDesc::new(dtype, [rows, 4])
}

fn list(
    backend: Backend,
    dtype: DType,
    leases: Vec<Lease<Backend>>,
) -> Result<Arc<<Backend as MoeRouted<Swiglu, Dense>>::List>> {
    let params = params(dtype);
    let made = MoeRouted::<Swiglu, Dense>::list(&backend, &params, &layout(dtype), EXPERTS, leases);
    made.map(Arc::new)
}

/// What a block gives for a route on the host.
fn block(backend: Backend, dtype: DType, order: CombineOrder) -> Vec<u8> {
    let store = OnDemand::new(Arc::new(backend), 5, reader(dtype)).unwrap();
    let route = Routing {
        rows: ROUTE
            .iter()
            .map(|(ids, weights)| RouteRow {
                ids: ids.iter().map(|&id| u16::try_from(id).unwrap()).collect(),
                weights: weights.to_vec(),
            })
            .collect(),
        order,
    };
    let experts = request(&store, 3, &Picks::all(&route), Priority::Demand).unwrap();
    let x = bytes(dtype, made(ROUTE.len() * 4, 9));
    let x = upload(backend, dtype, ROUTE.len(), &x);
    let mut out = backend.alloc(&x_desc(dtype, ROUTE.len())).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Dense>::moe_block(
        &backend,
        &mut batch,
        &params(dtype),
        &layout(dtype),
        &RecordArithmetic::default(),
        &x,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_bytes()
}

#[test]
fn routed_experts_are_those_of_a_route_on_the_host() {
    let backend = Backend::new();
    for dtype in [DType::F32, DType::BF16] {
        let store = resident(backend, dtype, &ALL);
        let list = list(backend, dtype, store.stay(3).unwrap()).unwrap();
        let orders = [CombineOrder::ExpertId, CombineOrder::Pick].map(|order| {
            let got = routed(backend, dtype, order, &list, &ROUTE).unwrap();
            assert_eq!(got, block(backend, dtype, order), "{dtype:?} {order:?}");
            got
        });
        // The order matters here.
        assert_ne!(orders[0], orders[1], "{dtype:?}");
    }
}

/// One that isn't on the list, and one that isn't an expert. The batch fails, and the next one works.
#[test]
fn picks_that_are_not_listed_fail_their_batch() {
    let backend = Backend::new();
    let store = resident(backend, DType::F32, &[0, 1, 2, 4]);
    let list = list(backend, DType::F32, store.stay(3).unwrap()).unwrap();
    let order = CombineOrder::Pick;
    for id in [3, 5, 65_536 + 1, u32::MAX] {
        let mut route = ROUTE;
        route[2].0 = [0, id, 1];
        let got = routed(backend, DType::F32, order, &list, &route);
        assert_matches!(got, Err(Error::Upstream(_)), "{id}");
    }
    routed(backend, DType::F32, order, &list, &ROUTE[..2]).unwrap();
}

/// They can't be evicted while a list, or a batch with it, is there.
#[test]
fn lists_hold_their_experts() {
    let backend = Backend::new();
    let store = OnDemand::new(Arc::new(backend), 2, reader(DType::F32)).unwrap();
    let ask = |expert| store.request(3, &[expert], Priority::Demand);
    let leases = [0, 1].map(|expert| ask(expert).unwrap().remove(0));
    let list = list(backend, DType::F32, leases.into()).unwrap();
    assert_matches!(ask(2), Err(Error::Pinned));
    let (gate, opened) = backend.host_completion().unwrap();
    let x = upload(backend, DType::F32, 1, &bytes(DType::F32, made(4, 9)));
    let picks = written(backend, &[([0, 1, 0], [1.0; 3])]);
    let mut out = backend.alloc(&x_desc(DType::F32, 1)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    batch.wait(&opened);
    MoeRouted::<Swiglu, Dense>::moe_routed(
        &backend,
        &mut batch,
        &params(DType::F32),
        &list,
        &RecordArithmetic::default(),
        &router(DType::F32, CombineOrder::Pick),
        &picks,
        &x,
        &mut out,
    )
    .unwrap();
    let done = queue.commit(batch);
    drop(list);
    assert_matches!(ask(2), Err(Error::Pinned));
    rheon_core::Signal::complete(gate, Ok(()));
    done.wait_host().unwrap();
    drop(queue);
    ask(2).unwrap();
}

#[test]
fn lists_of_what_is_not_there_are_refused() {
    let backend = Backend::new();
    let store = resident(backend, DType::F32, &ALL);
    let twice = [store.stay(3).unwrap(), store.stay(3).unwrap()]
        .into_iter()
        .flatten()
        .collect();
    assert_matches!(
        list(backend, DType::F32, twice).err(),
        Some(Error::InvalidConfig(_))
    );
    // Too many, and of another type.
    let few = MoeRouted::<Swiglu, Dense>::list(
        &backend,
        &params(DType::F32),
        &layout(DType::F32),
        EXPERTS - 1,
        store.stay(3).unwrap(),
    );
    assert_matches!(few.err(), Some(Error::InvalidConfig(_)));
    assert!(list(backend, DType::U8, Vec::new()).is_err());
    // Still loading, then failed.
    let desc = TensorDesc::new(DType::U8, [layout(DType::F32).size()]);
    let mut slot = Slot::new(&backend, 0, &desc).unwrap();
    let load = Slot::assign(&mut slot, key(0), &backend).unwrap();
    let leases = || vec![Slot::lease(&slot).unwrap()];
    assert_matches!(
        list(backend, DType::F32, leases()).err(),
        Some(Error::InvalidConfig(_))
    );
    load.finish(Err(Error::Abandoned));
    assert_matches!(
        list(backend, DType::F32, leases()).err(),
        Some(Error::Upstream(_))
    );
}

#[test]
fn calls_that_do_not_fit_are_refused() {
    let backend = Backend::new();
    let store = resident(backend, DType::F32, &ALL);
    let list = list(backend, DType::F32, store.stay(3).unwrap()).unwrap();
    let picks = written(backend, &ROUTE);
    let x = upload(backend, DType::F32, 3, &bytes(DType::F32, made(12, 9)));
    let mut out = backend.alloc(&x_desc(DType::F32, 3)).unwrap();
    let mut short = backend.alloc(&x_desc(DType::F32, 2)).unwrap();
    let queue = backend.new_queue().unwrap();
    let own = router(DType::F32, CombineOrder::Pick);
    let mut call = |p: SwigluParams, r: RouterParams, short_out: bool, arithmetic| {
        let mut batch = queue.batch();
        let out = if short_out { &mut short } else { &mut out };
        MoeRouted::<Swiglu, Dense>::moe_routed(
            &backend,
            &mut batch,
            &p,
            &list,
            &arithmetic,
            &r,
            &picks,
            &x,
            out,
        )
    };
    let stored = RecordArithmetic::default;
    let p = params(DType::F32);
    call(p, own, false, stored()).unwrap();
    call(p, own, true, stored()).unwrap_err();
    call(p, RouterParams { top: 2, ..own }, false, stored()).unwrap_err();
    call(p, RouterParams { experts: 6, ..own }, false, stored()).unwrap_err();
    call(p, RouterParams { hidden: 2, ..own }, false, stored()).unwrap_err();
    let other = SwigluParams { clamp: None, ..p };
    call(other, own, false, stored()).unwrap_err();
    // Both kinds of weights are the same for unquantized experts.
    let rounded = RecordArithmetic::from([WeightArithmetic::Rounded; 3]);
    let takes = MoeRouted::<Swiglu, Dense>::takes(&backend, &list, &rounded);
    assert_eq!(takes, call(p, own, false, rounded).is_ok());
}

#[test]
fn resident_experts_are_there_by_number() {
    let backend = Backend::new();
    let store = resident(backend, DType::F32, &[4, 1, 2]);
    let ids = |leases: Vec<Lease<Backend>>| -> Vec<u16> {
        leases.iter().map(|lease| lease.key().expert).collect()
    };
    assert_eq!(ids(store.stay(3).unwrap()), [1, 2, 4]);
    assert!(store.stay(2).unwrap().is_empty());
    assert_eq!(
        ids(store.request(3, &[2, 4, 2], Priority::Demand).unwrap()),
        [2, 4, 2]
    );
    assert!(store.request(3, &[0], Priority::Demand).is_err());
    let on_demand = OnDemand::new(Arc::new(backend), 5, reader(DType::F32)).unwrap();
    on_demand.request(3, &[1], Priority::Demand).unwrap();
    assert!(on_demand.stay(3).unwrap().is_empty());
    // What was read is what is there.
    let one = store.request(3, &[1], Priority::Demand).unwrap().remove(0);
    let other = on_demand
        .request(3, &[1], Priority::Demand)
        .unwrap()
        .remove(0);
    let size = one.buffer().byte_len();
    assert_eq!(one.buffer().to_bytes(), other.buffer().to_bytes()[..size]);
    let again = Resident::load(&backend, &reader(DType::F32), [key(1), key(1)]);
    assert_matches!(again.err(), Some(Error::InvalidConfig(_)));
    assert!(Resident::load(&backend, &reader(DType::F32), [key(9)]).is_err());
}
