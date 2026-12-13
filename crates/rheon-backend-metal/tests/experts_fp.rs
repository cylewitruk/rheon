//! Routed experts of small floats on Metal, from their records: a pick's bytes are the same whatever other picks its expert has, and
//! close to the CPU's.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use both::Read;
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{Backend, tiles};
use rheon_core::{
    Backend as BackendTrait, Batch as _, BlockEncoding, Completion as _, DType, Minifloat, PickId,
    Picks, Priority, Queue as _, RecordArithmetic, RecordLayout, RouteRow, Routing, ScaleRule,
    WeightArithmetic,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding};
use rheon_layers_moe::{MoeExperts, Swiglu, pick_order, request, swiglu_shapes};
use rheon_quant_fp::{BlockFloat, BlockLayout};
use rheon_testing::{
    device::run,
    values::{bytes, floats, rows_view as view, same},
};

mod both;

/// Experts of a layer.
const EXPERTS: u16 = 8;

/// Rows of the input.
const ROWS: usize = 40;

fn params() -> SwigluParams {
    params_with(SwigluArithmetic::DEFAULT)
}

fn params_with(arithmetic: SwigluArithmetic) -> SwigluParams {
    SwigluParams {
        dtype: DType::BF16,
        hidden: 64,
        intermediate: 96,
        clamp: None,
        stacked: false,
        arithmetic,
    }
}

/// FP4 matrices with a scale per 32 inputs, whose products round their input to E4M3 in blocks of 32.
fn layout() -> RecordLayout<BlockLayout> {
    let inputs = BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    )
    .unwrap();
    let layout = BlockLayout::Fp4 {
        block: 32,
        inputs: Some(inputs),
    };
    RecordLayout::new(swiglu_shapes(&params()).map(|[rows, cols]| (rows, cols, layout))).unwrap()
}

/// An expert's record: every code, scales of 2^-3 to 2^2.
fn record(layout: &RecordLayout<BlockLayout>, expert: u16) -> Vec<u8> {
    let seed = usize::from(expert);
    let tensors: Vec<Vec<u8>> = (layout.parts())
        .enumerate()
        .map(|(part, desc)| {
            let count = desc.desc.numel();
            (0..count)
                .map(|i| {
                    let mixed = (i * 37 + i / 11 + seed * 101 + part * 7) % 256;
                    let byte = u8::try_from(mixed).unwrap();
                    if part % 2 == 0 { byte } else { 124 + byte % 6 }
                })
                .collect()
        })
        .collect();
    layout.pack(tensors.iter().map(Vec::as_slice)).unwrap()
}

/// Each row's input: ordinary values of `bf16`.
fn input<B: BackendTrait>(backend: &B) -> B::Buffer {
    let hidden = params().hidden;
    let values: Vec<f32> = (0..ROWS * hidden)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small numbers")]
            let i = i as f32;
            (i * 0.37).sin() * (1.0 + (i * 0.011).cos())
        })
        .collect();
    backend
        .upload(&view(DType::BF16, ROWS, &bytes(DType::BF16, &values)))
        .unwrap()
}

/// The output of every pick of `route`, by its expert and row.
fn outputs<B>(backend: &B, route: &Routing) -> Vec<((u16, usize), Vec<u8>)>
where
    B: Read + MoeExperts<Swiglu, BlockFloat> + Clone,
{
    outputs_with(backend, route, SwigluArithmetic::DEFAULT)
}

/// The same, with `arithmetic`.
fn outputs_with<B>(
    backend: &B,
    route: &Routing,
    arithmetic: SwigluArithmetic,
) -> Vec<((u16, usize), Vec<u8>)>
where
    B: Read + MoeExperts<Swiglu, BlockFloat> + Clone,
{
    let (layout, params) = (layout(), params_with(arithmetic));
    let mut reader = MemoryReader::new();
    let records = (0..EXPERTS).map(|id| (id, record(&layout, id)));
    reader.add(0, &layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), u32::from(EXPERTS), reader).unwrap();
    let x = input(backend);
    let experts = request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
    let order = pick_order(&experts);
    let mut out = backend.alloc(&params.rows(order.len())).unwrap();
    run(backend, |batch| {
        backend.moe_experts(
            batch,
            &params,
            &layout,
            &RecordArithmetic::from([WeightArithmetic::Stored; 3]),
            &x,
            experts,
            &mut out,
        )
    })
    .unwrap();
    let got = B::read(&out);
    let width = params.hidden * params.dtype.size_bytes();
    let expert = |&PickId { row, position }: &PickId| route.rows[row].ids[position];
    let mut picks: Vec<_> = (order.iter())
        .zip(got.chunks(width))
        .map(|(pick, bytes)| ((expert(pick), pick.row), bytes.to_vec()))
        .collect();
    picks.sort_by_key(|(key, _)| *key);
    picks
}

/// `picks` picks a row, of experts that each row starts at another.
fn route(picks: usize) -> Routing {
    let rows = (0..ROWS).map(|row| {
        let ids: Vec<u16> = (0..picks)
            .map(|k| u16::try_from((row * 3 + k) % usize::from(EXPERTS)).unwrap())
            .collect();
        RouteRow {
            weights: vec![1.0; ids.len()],
            ids,
        }
    });
    Routing {
        rows: rows.collect(),
        ..Routing::default()
    }
}

/// Every row picking each expert alone: each expert's 40 rows, which the tiled form takes, against six picks a row (30 rows an
/// expert, tiled) and one (5 rows an expert, the vector form).
#[test]
fn a_picks_bytes_dont_depend_on_its_experts_other_picks() {
    let backend = Backend::new().unwrap();
    let alone: Vec<_> = (0..EXPERTS)
        .flat_map(|id| {
            let ids = RouteRow {
                ids: vec![id],
                weights: vec![1.0],
            };
            let route = Routing {
                rows: vec![ids; ROWS],
                ..Routing::default()
            };
            outputs(&backend, &route)
        })
        .collect();
    let alone = |key: (u16, usize)| &alone.iter().find(|(k, _)| *k == key).unwrap().1;
    for picks in [1, 6] {
        for (key, got) in outputs(&backend, &route(picks)) {
            same(
                &format!("{picks} picks, {key:?}"),
                &got,
                alone(key),
                DType::BF16,
            );
        }
    }
}

/// The CPU computes the format's arithmetic in another order: each output within a small part of its row's largest.
#[test]
fn experts_are_close_to_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    for picks in [1, 6] {
        let route = route(picks);
        for ((key, got), (_, want)) in outputs(&metal, &route).iter().zip(outputs(&cpu, &route)) {
            let (got, want) = (floats(DType::BF16, got), floats(DType::BF16, &want));
            let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= largest / 64.0,
                    "{picks} picks, {key:?}: {g} instead of {w}"
                );
            }
        }
    }
}

/// Experts that round once and weigh their activations by their picks' unequal weights, near the CPU's.
#[test]
fn experts_that_weigh_their_picks_are_close_to_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    let arithmetics = [
        SwigluArithmetic {
            rounding: SwigluRounding::Once,
            ..SwigluArithmetic::DEFAULT
        },
        SwigluArithmetic {
            weight: PickWeight::Activation,
            ..SwigluArithmetic::DEFAULT
        },
        SwigluArithmetic {
            rounding: SwigluRounding::Once,
            weight: PickWeight::Activation,
        },
    ];
    for arithmetic in arithmetics {
        for picks in [1, 6] {
            let mut route = route(picks);
            for (r, row) in route.rows.iter_mut().enumerate() {
                for (k, weight) in row.weights.iter_mut().enumerate() {
                    #[expect(clippy::cast_precision_loss, reason = "small numbers")]
                    let at = (r * 7 + k * 3) as f32;
                    *weight = 0.05 + (at * 0.37).sin().abs();
                }
            }
            let got = outputs_with(&metal, &route, arithmetic);
            let want = outputs_with(&cpu, &route, arithmetic);
            for ((key, got), (_, want)) in got.iter().zip(&want) {
                let (got, want) = (floats(DType::BF16, got), floats(DType::BF16, want));
                let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= largest / 64.0,
                        "{arithmetic:?}, {picks} picks, {key:?}: {g} instead of {w}"
                    );
                }
            }
            // Weighed, the outputs aren't the unweighted ones.
            if arithmetic.weight == PickWeight::Activation {
                let plain = SwigluArithmetic {
                    weight: PickWeight::Output,
                    ..arithmetic
                };
                assert_ne!(got, outputs_with(&metal, &route, plain), "{arithmetic:?}");
            }
        }
    }
}

/// Experts of one shape share launches: one expert of 20 rows (tiles) beside four of 5 (the vector form), gate and up on one packing
/// of their input, then the down projection on one of its own, each product's two forms a launch each.
#[test]
fn experts_share_their_launches() {
    let backend = Backend::new().unwrap();
    let rows = (0..ROWS).map(|row| RouteRow {
        ids: vec![if row < 20 {
            0
        } else {
            u16::try_from(1 + row % 4).unwrap()
        }],
        weights: vec![1.0],
    });
    let route = Routing {
        rows: rows.collect(),
        ..Routing::default()
    };
    let (layout, params) = (layout(), params());
    let mut reader = MemoryReader::new();
    let records = (0..EXPERTS).map(|id| (id, record(&layout, id)));
    reader.add(0, &layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), u32::from(EXPERTS), reader).unwrap();
    let x = input(&backend);
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let mut out = backend.alloc(&params.rows(ROWS)).unwrap();
    let queue = backend.new_timed_queue().unwrap();
    let mut batch = queue.batch();
    let id = batch.id();
    MoeExperts::<Swiglu, BlockFloat>::moe_experts(
        &backend,
        &mut batch,
        &params,
        &layout,
        &RecordArithmetic::from([WeightArithmetic::Stored; 3]),
        &x,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let launches: Vec<&str> = (queue.take_times(id).into_iter())
        .flat_map(|ran| ran.launches)
        .collect();
    let count = |name: &str| launches.iter().filter(|&&l| l == name).count();
    // Without reading by address, each expert takes launches of its own.
    if !backend.reads_addresses() {
        return;
    }
    let tiled = usize::from(tiles(&backend).unwrap());
    assert_eq!(
        [
            count("pack_blocks"),
            count("blocks_listed"),
            count("blocks_prefill_listed"),
        ],
        [2, 2, 2 * tiled],
        "{launches:?}"
    );
}
