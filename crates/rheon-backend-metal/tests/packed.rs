//! A softmax's best picks, finished on the device: near the CPU's, which is the host's arithmetic.

#![cfg(target_os = "macos")]

use both::{Read, metal};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{Backend as _, CombineOrder, DType, Queue as _, Routing};
use rheon_layers::moe::{
    ExactPackedRoutes, Normalize, OfScores, OfScoresParams, PackedRoutes, PartedParams, Softmax,
    packed_router,
};
use rheon_testing::{
    device::{run, shaped as upload},
    values::around as values,
};

mod both;

/// Experts, and those a row picks.
const EXPERTS: usize = 256;
const TOP: usize = 8;

fn params(logits: DType, to: Option<DType>, normalize: Normalize) -> PartedParams<OfScoresParams> {
    sized(EXPERTS, TOP, logits, to, normalize)
}

fn sized(
    experts: usize,
    top: usize,
    logits: DType,
    to: Option<DType>,
    normalize: Normalize,
) -> PartedParams<OfScoresParams> {
    PartedParams {
        dtype: DType::BF16,
        logits,
        hidden: 64,
        experts,
        top,
        weigh: OfScoresParams {
            normalize,
            epsilon: 0.0,
            scale: 1.0,
            to,
        },
        order: CombineOrder::ExpertId,
    }
}

/// The route of `logits` on `backend`.
fn finished<B: Read + PackedRoutes<Softmax, OfScores>>(
    backend: &B,
    params: &PartedParams<OfScoresParams>,
    logits: &[f32],
) -> Routing {
    let rows = logits.len() / params.experts;
    let input = upload(backend, params.logits, &[rows, params.experts], logits);
    let mut out = backend.alloc(&packed_router(params).route(rows)).unwrap();
    run(backend, |batch| {
        backend.finish(batch, params, &input, &mut out)
    })
    .unwrap();
    packed_router(params).decode(&B::read(&out)).unwrap()
}

/// Rows of logits: made-up ones, distinct enough that no pick is within rounding of a tie; then rows whose other scores underflow, all
/// equal, with a NaN, with an infinity, and all `-∞` but the picks.
fn rows() -> Vec<Vec<f32>> {
    let mut rows: Vec<Vec<f32>> = (0..6)
        .map(|seed| {
            let mut row = values(EXPERTS, seed, 4.0);
            // Eight clear winners, apart from each other and from the rest.
            for (k, value) in (0..TOP).zip((12_u8..).map(|v| f32::from(v) * 0.5)) {
                row[(seed * 31 + k * 29) % EXPERTS] = value;
            }
            row
        })
        .collect();
    let spread: Vec<f32> = (0..EXPERTS)
        .map(|e| if e % 32 == 3 { 1.0 } else { -100.0 })
        .collect();
    let mut nan = values(EXPERTS, 9, 2.0);
    nan[17] = f32::NAN;
    let mut infinite = values(EXPERTS, 10, 2.0);
    infinite[40] = f32::INFINITY;
    let mut fewer = vec![f32::NEG_INFINITY; EXPERTS];
    for (at, value) in [7, 70, 140, 200, 9, 90, 180, 250]
        .into_iter()
        .zip((0_u8..).map(f32::from))
    {
        fewer[at] = value;
    }
    rows.extend([spread, vec![0.5; EXPERTS], nan, infinite, fewer]);
    rows
}

/// `got` near `want`: the same picks, and weights within a few ulps of `f32`, or a step of `bf16` where they're rounded to it; a
/// subnormal weight may be zero on Metal.
#[track_caller]
fn same_route(name: &str, got: &Routing, want: &Routing, bf16: bool) {
    for (row, (got, want)) in got.rows.iter().zip(&want.rows).enumerate() {
        assert_eq!(got.ids, want.ids, "{name}, row {row}");
        for (g, w) in got.weights.iter().zip(&want.weights) {
            let close = if bf16 {
                w.abs() / 128.0
            } else {
                w.abs() * 1e-6
            };
            let same_nan = g.is_nan() && w.is_nan();
            let near = (g - w).abs() <= close.max(f32::MIN_POSITIVE);
            assert!(same_nan || near, "{name}, row {row}: {g} instead of {w}");
        }
    }
}

#[test]
fn routes_of_other_sizes_are_near_the_cpus_and_bad_sizes_fail() {
    let (gpu, cpu) = (metal(), Cpu::new());
    // Experts not a multiple of the lanes, more picks than lanes; one pick, never divided; a picked score that is subnormal.
    let mut subnormal = vec![-88.0_f32; EXPERTS];
    subnormal[100] = 0.0;
    let cases = [
        (35, 33, Normalize::Always, values(35 * 3, 4, 3.0)),
        (EXPERTS, 1, Normalize::Several, values(EXPERTS * 2, 5, 3.0)),
        (EXPERTS, TOP, Normalize::Always, subnormal),
    ];
    for (experts, top, normalize, logits) in cases {
        let params = sized(experts, top, DType::F32, None, normalize);
        let (got, want) = (
            finished(&gpu, &params, &logits),
            finished(&cpu, &params, &logits),
        );
        same_route(
            &format!("{experts} experts, {top} picks"),
            &got,
            &want,
            false,
        );
    }
    // Sizes that no route has: refused by every backend's `finish` itself, before anything is encoded.
    let shape =
        |result: rheon_core::Result<()>| matches!(result, Err(rheon_core::Error::Mismatch(_)));
    for (experts, top) in [(EXPERTS, 0), (8, 9), ((1 << 16) + 1, 8)] {
        let params = sized(experts, top, DType::F32, None, Normalize::Always);
        let out = packed_router(&params).route(1);
        let zeros = vec![0.0; experts];
        let logits = upload(&gpu, DType::F32, &[1, experts], &zeros);
        let mut gpu_out = gpu.alloc(&out).unwrap();
        let mut batch = gpu.new_queue().unwrap().batch();
        assert!(
            shape(gpu.finish(&mut batch, &params, &logits, &mut gpu_out)),
            "{experts}, {top}"
        );
        let logits = upload(&cpu, DType::F32, &[1, experts], &zeros);
        let mut cpu_out = cpu.alloc(&out).unwrap();
        let mut batch = cpu.new_queue().unwrap().batch();
        assert!(
            shape(cpu.finish(&mut batch, &params, &logits, &mut cpu_out)),
            "{experts}, {top}"
        );
    }
}

#[test]
fn routes_finished_on_metal_are_near_the_cpus() {
    let (gpu, cpu) = (metal(), Cpu::new());
    let logits: Vec<f32> = rows().concat();
    for (dtype, to, normalize) in [
        (DType::F32, None, Normalize::Always),
        (DType::BF16, Some(DType::BF16), Normalize::Always),
        (DType::BF16, Some(DType::BF16), Normalize::Never),
    ] {
        let params = params(dtype, to, normalize);
        let (got, want) = (
            finished(&gpu, &params, &logits),
            finished(&cpu, &params, &logits),
        );
        let name = format!("{dtype:?} to {to:?}, {normalize:?}");
        same_route(&name, &got, &want, to == Some(DType::BF16));
    }
}

/// A row's route is the same alone as among others, on Metal and on the CPU: rows of ties, of a NaN, of an infinity and of scores that
/// underflow beside plain ones.
#[test]
fn a_rows_finished_route_is_the_same_alone_and_among_others() {
    fn alone<B: Read + ExactPackedRoutes<Softmax, OfScores>>(name: &str, backend: &B) {
        for (dtype, to, normalize) in [
            (DType::F32, None, Normalize::Always),
            (DType::BF16, Some(DType::BF16), Normalize::Always),
            (DType::BF16, Some(DType::BF16), Normalize::Never),
        ] {
            let params = params(dtype, to, normalize);
            let route = |rows: &[Vec<f32>]| {
                let finished = finished(backend, &params, &rows.concat()).rows;
                let bits = |weights: Vec<f32>| weights.into_iter().map(f32::to_bits).collect();
                (finished.into_iter())
                    .map(|row| (row.ids, bits(row.weights)))
                    .collect::<Vec<(Vec<u16>, Vec<u32>)>>()
            };
            let rows = rows();
            let whole = route(&rows);
            assert_eq!(whole.len(), rows.len());

            let each: Vec<_> = rows.chunks(1).flat_map(route).collect();
            assert_eq!(each, whole, "{name}, {dtype:?}, {normalize:?}: alone");
            let cut = [&rows[..3], &rows[3..]].map(route).concat();
            assert_eq!(cut, whole, "{name}, {dtype:?}, {normalize:?}: cut");
        }
    }
    alone("Metal", &metal());
    alone("the CPU", &Cpu::new());
}
