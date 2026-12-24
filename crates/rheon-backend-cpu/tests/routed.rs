//! Experts that the device finds itself: the same bytes as with a route on the host, and what can go wrong.

use std::{assert_matches, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer, ExpertError, Queue};
use rheon_core::{
    Backend as _, Batch as _, CombineOrder, Completion as _, DType, Dense, DenseLayout,
    DeviceBuffer as _, Error, ExpertKey, ExpertStore as _, Lease, Picks, Priority, Queue as _,
    RecordArithmetic, RecordLayout, Result, RouteRow, Routing, Slot, TensorDesc, TensorView,
    WeightArithmetic,
};
use rheon_experts::{AccessError, Keep, MemoryReader, OnDemand, Resident};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{
        ExpertRows, MoeBlock, MoeEarly, MoeError, MoeRouted, Normalize, RouterParams, Swiglu,
        request, swiglu_shapes,
    },
};
use rheon_testing::cause;

const EXPERTS: usize = 5;
const TOP: usize = 3;

const fn params(dtype: DType) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden: 4,
        intermediate: 3,
        clamp: Some(2.0),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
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
    RecordLayout::new(shapes.map(|[rows, cols]| (rows, cols, DenseLayout::Plain(dtype)))).unwrap()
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
    queue: &Queue,
    dtype: DType,
    order: CombineOrder,
    list: &Arc<<Backend as MoeRouted<Swiglu, Dense>>::List>,
    route: &[([u32; TOP], [f32; TOP])],
) -> Result<Vec<u8>> {
    let x = bytes(dtype, made(route.len() * 4, 9));
    let x = upload(backend, dtype, route.len(), &x);
    let picks = written(backend, route);
    let mut out = backend.alloc(&x_desc(dtype, route.len()))?;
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
    let made =
        MoeRouted::<Swiglu, Dense>::list(&backend, &params, &layout(dtype), EXPERTS, leases, None);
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
            let got = routed(
                backend,
                &backend.new_queue().unwrap(),
                dtype,
                order,
                &list,
                &ROUTE,
            )
            .unwrap();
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
    let queue = backend.new_queue().unwrap();

    for id in [3, 5, 65_536 + 1, u32::MAX] {
        let mut route = ROUTE;
        route[2].0 = [0, id, 1];
        let got = routed(backend, &queue, DType::F32, order, &list, &route);
        let error = got.unwrap_err();
        assert_matches!(&error, Error::Upstream(_), "{id}");
        assert_matches!(error.primary(), Error::Contract(_));
        assert!(error.fault().is_none());

        if id == 3 {
            assert_matches!(
                cause::<ExpertError>(&error),
                ExpertError::Unlisted { id: 3, row: 2 }
            );
        } else {
            assert_matches!(cause::<MoeError>(&error), MoeError::Expert { id: got, experts: EXPERTS } if *got == id);
        }
    }

    routed(backend, &queue, DType::F32, order, &list, &ROUTE[..2]).unwrap();
}

/// They can't be evicted while a list, or a batch with it, is there.
#[test]
fn lists_hold_their_experts() {
    let backend = Backend::new();
    let store = OnDemand::new(Arc::new(backend), 2, reader(DType::F32)).unwrap();
    let ask = |expert| store.request(3, &[expert], Priority::Demand);
    let leases = [0, 1].map(|expert| ask(expert).unwrap().remove(0));
    let list = list(backend, DType::F32, leases.into()).unwrap();
    assert_matches!(ask(2), Err(Error::Pinned(_)));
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
    assert_matches!(ask(2), Err(Error::Pinned(_)));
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
        Some(Error::Contract(_))
    );
    // Too many, and of another type.
    let few = MoeRouted::<Swiglu, Dense>::list(
        &backend,
        &params(DType::F32),
        &layout(DType::F32),
        EXPERTS - 1,
        store.stay(3).unwrap(),
        None,
    );
    assert_matches!(few.err(), Some(Error::Contract(_)));
    assert!(list(backend, DType::U8, Vec::new()).is_err());
    // Still loading, then failed.
    let desc = TensorDesc::new(DType::U8, [layout(DType::F32).size()]);
    let mut slot = Slot::new(&backend, 0, &desc).unwrap();
    let load = Slot::assign(&mut slot, key(0), &backend).unwrap();
    let leases = || vec![Slot::lease(&slot).unwrap()];
    assert_matches!(
        list(backend, DType::F32, leases()).err(),
        Some(Error::Contract(_))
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
    let error = again.unwrap_err();
    assert_matches!(cause::<AccessError>(&error), AccessError::Duplicate{key:duplicate} if *duplicate==key(1));
    assert!(Resident::load(&backend, &reader(DType::F32), [key(9)]).is_err());
}

type List = <Backend as MoeRouted<Swiglu, Dense>>::List;

/// `ROUTE` on the host.
fn on_host(order: CombineOrder) -> Routing {
    let row = |(ids, weights): &([u32; TOP], [f32; TOP])| RouteRow {
        ids: ids.iter().map(|&id| u16::try_from(id).unwrap()).collect(),
        weights: weights.to_vec(),
    };
    Routing {
        rows: ROUTE.iter().map(row).collect(),
        order,
    }
}

/// Starts early with `list`, and runs `rest` of the picks, which is asked for with the others.
fn halves(
    backend: Backend,
    dtype: DType,
    order: CombineOrder,
    list: &Arc<List>,
    rest: Vec<ExpertRows<Backend>>,
) -> Result<Vec<u8>> {
    let params = params(dtype);
    let rows = ROUTE.len();
    let x = upload(backend, dtype, rows, &bytes(dtype, made(rows * 4, 9)));
    let picks = written(backend, &ROUTE);
    let stored = RecordArithmetic::default();
    let mut outputs = backend.alloc(&x_desc(dtype, rows * TOP))?;
    let mut out = backend.alloc(&x_desc(dtype, rows))?;
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    MoeEarly::<Swiglu, Dense>::moe_early(
        &backend,
        &mut batch,
        &params,
        list,
        &stored,
        &router(dtype, order),
        &picks,
        &x,
        &mut outputs,
    )?;
    queue.commit(batch).wait_host()?;
    let mut batch = queue.batch();
    MoeEarly::<Swiglu, Dense>::moe_rest(
        &backend,
        &mut batch,
        &params,
        &layout(dtype),
        &stored,
        &x,
        &on_host(order),
        &outputs,
        rest,
        &mut out,
    )?;
    queue.commit(batch).wait_host()?;
    Ok(out.to_bytes())
}

/// The same bytes for every split of the experts between the two halves.
#[test]
fn early_picks_and_the_rest_are_a_block() {
    let backend = Backend::new();
    for dtype in [DType::F32, DType::BF16] {
        let all = resident(backend, dtype, &ALL);
        for order in [CombineOrder::ExpertId, CombineOrder::Pick] {
            let want = block(backend, dtype, order);
            for split in 0..1_u16 << EXPERTS {
                let listed = |id: u16| split >> id & 1 == 1;
                let leases = all.stay(3).unwrap().into_iter();
                let leases = leases.filter(|lease| listed(lease.key().expert)).collect();
                let list = list(backend, dtype, leases).unwrap();
                let known = MoeEarly::<Swiglu, Dense>::listed(&backend, &list);
                assert_eq!(known, (0..5).map(listed).collect::<Vec<_>>());
                let picks = Picks::select(&on_host(order), |id| !listed(id));
                let rest = request(&all, 3, &picks, Priority::Demand).unwrap();
                let got = halves(backend, dtype, order, &list, rest).unwrap();
                assert_eq!(got, want, "{dtype:?} {order:?} {split:b}");
            }
        }
    }
}

#[test]
fn rests_that_do_not_fit_are_refused() {
    let backend = Backend::new();
    let (dtype, order) = (DType::F32, CombineOrder::Pick);
    let all = resident(backend, dtype, &ALL);
    let list = list(backend, dtype, all.stay(3).unwrap()).unwrap();
    let ask = |keep: fn(u16) -> bool| {
        let picks = Picks::select(&on_host(order), keep);
        request(&all, 3, &picks, Priority::Demand).unwrap()
    };
    let run = |rest| halves(backend, dtype, order, &list, rest);
    run(ask(|_| false)).unwrap();
    // A pick twice, one that isn't in the route, and one of another expert.
    let mut twice = ask(|id| id == 1);
    let again = twice[0].picks[0];
    twice[0].picks.push(again);
    assert_matches!(run(twice), Err(Error::Mismatch(_)));
    let mut outside = ask(|id| id == 1);
    outside[0].picks[0].position = TOP;
    assert_matches!(run(outside), Err(Error::Mismatch(_)));
    let mut other = ask(|id| id == 1 || id == 2);
    other.swap(0, 1);
    let [a, b] = &mut other[..] else {
        panic!("two")
    };
    std::mem::swap(&mut a.picks, &mut b.picks);
    assert_matches!(run(other), Err(Error::Mismatch(_)));
}

/// A table is used again for the same experts in the same places, and only then.
#[test]
fn tables_are_used_again_where_they_fit() {
    let backend = Backend::new();
    let dtype = DType::F32;
    let store = OnDemand::new(Arc::new(backend), 3, reader(dtype)).unwrap();
    let make = |ids: &[u16], known| {
        let leases = store.request(3, ids, Priority::Demand).unwrap();
        MoeRouted::<Swiglu, Dense>::list(
            &backend,
            &params(dtype),
            &layout(dtype),
            EXPERTS,
            leases,
            known,
        )
        .unwrap()
    };
    let table = |list: &List| Arc::clone(<Backend as MoeRouted<Swiglu, Dense>>::table(list));
    let first = make(&[0, 1], None);
    let known = table(&first);
    assert!(Arc::ptr_eq(&known, &table(&make(&[0, 1], Some(&known)))));
    assert!(!Arc::ptr_eq(&known, &table(&make(&[0], Some(&known)))));
    drop(first);
    // It pins nothing. The same experts in other places are another table.
    drop(make(&[2, 3, 4], None));
    drop(make(&[1], None));
    assert!(!Arc::ptr_eq(&known, &table(&make(&[1, 0], Some(&known)))));
}

/// Means to keep those below a number.
struct Below(u16);

impl Keep for Below {
    fn used(&mut self, _: u16, _: &[u16], _: Priority) -> bool {
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }

    fn stays(&self, key: ExpertKey) -> bool {
        key.expert < self.0
    }
}

#[test]
fn kept_experts_leave_the_room_that_is_needed() {
    const NONE: [u16; 0] = [];
    let backend = Arc::new(Backend::new());
    let store = OnDemand::with_rule(backend, 5, reader(DType::F32), Below(3)).unwrap();
    let kept = |layer, need| -> Vec<u16> {
        let leases = store.kept(layer, need).unwrap();
        leases.iter().map(|lease| lease.key().expert).collect()
    };
    assert_eq!(kept(3, 0), NONE);
    drop(store.request(3, &[2, 4, 0], Priority::Demand).unwrap());
    assert_eq!(kept(3, 0), [0, 2]);
    assert_eq!(kept(2, 0), NONE);
    // Two rooms are free, and a third holds one that it doesn't mean to keep.
    assert_eq!(kept(3, 3), [0, 2]);
    assert_eq!(kept(3, 4).len(), 1);
    assert_eq!(kept(3, 5), NONE);
    // What others pin takes no more room, and leaves less.
    let pinned = store.request(3, &[0, 4], Priority::Demand).unwrap();
    assert_eq!(kept(3, 2), [0, 2]);
    assert_eq!(kept(3, 3), [0]);
    drop(pinned);
    // A rule that means to keep none.
    let store = OnDemand::new(Arc::new(Backend::new()), 5, reader(DType::F32)).unwrap();
    drop(store.request(3, &[0], Priority::Demand).unwrap());
    assert!(store.kept(3, 0).unwrap().is_empty());
}

/// The rest's outputs are weighed as they are combined: experts that weigh their own picks are refused there.
#[test]
fn the_rest_of_experts_that_weigh_their_own_picks_is_refused() {
    let backend = Backend::new();
    let (dtype, order) = (DType::F32, CombineOrder::ExpertId);
    let all = resident(backend, dtype, &ALL);
    let rest = request(&all, 3, &Picks::all(&on_host(order)), Priority::Demand).unwrap();
    let params = SwigluParams {
        arithmetic: SwigluArithmetic {
            rounding: SwigluRounding::Once,
            weight: PickWeight::Activation,
        },
        ..params(dtype)
    };
    let rows = ROUTE.len();
    let x = upload(backend, dtype, rows, &bytes(dtype, made(rows * 4, 9)));
    let outputs = backend.alloc(&x_desc(dtype, rows * TOP)).unwrap();
    let mut out = backend.alloc(&x_desc(dtype, rows)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let rest = MoeEarly::<Swiglu, Dense>::moe_rest(
        &backend,
        &mut batch,
        &params,
        &layout(dtype),
        &RecordArithmetic::default(),
        &x,
        &on_host(order),
        &outputs,
        rest,
        &mut out,
    );
    assert_matches!(rest, Err(Error::Capability(_)));
}
