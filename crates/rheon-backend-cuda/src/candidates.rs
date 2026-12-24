//! The same calls on CPU, CUDA controls, and opt-in kernels. A separate ignored
//! pilot alternates warm calls and times recording through queue completion.

#[path = "../tests/common/affine.rs"]
mod affine;

use std::{assert_matches, collections::HashMap, sync::Arc, time::Instant};

use affine::Host;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    CacheRows, Completion as _, DType, Dense, Error, Profile, Queue as _, ReadBack, Result,
    TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, Combining, DotOrder, HeadSum, IndexScores, KeyedRows,
        PickedSource, ScoreParams, ScoreStep, ScoredRows, UNPICKED, Weighting,
    },
    base::{
        BestTokens, BiasedLinear, GroupedLinear, GroupedLinearTransposed, LayerNorm, Linear,
        NormParams, RmsNorm, RmsNormOnce,
    },
};
use rheon_quant_mlx::{Affine, fused};
use rheon_testing::{
    cause,
    device::{matrix, output, upload, upload_bytes},
    values::{bytes, floats, group_of, hashed, scaled},
};

use crate::{
    Backend, Candidate, DriverFailure, DriverOperation,
    base::{Element, Family},
    kernels::Kernels,
};

/// CPU results by case, generated before any device measurements.
type Answers = HashMap<String, Vec<u8>>;

/// Each arm uses the same inputs, queue, memory pool and device.
struct Pilot<B> {
    backend: B,
    select: fn(&B, Candidate) -> B,
    answers: Answers,
    reference: bool,
    kernels: Option<Arc<Kernels>>,
    samples: usize,
}

/// The controls and candidates owe the CPU's bytes except for explicit changes of order.
enum Check {
    Exact,
    Near,
    Packed(Vec<u8>),
}

impl<B: ReadBack> Pilot<B> {
    /// Check each arm before timing. Read back outside the timer and verify each repetition.
    fn compare(
        &mut self,
        name: &str,
        arm: Candidate,
        entry: &'static str,
        desc: &TensorDesc,
        check: &Check,
        record: impl Fn(&B, &mut B::Batch, &mut B::Buffer) -> Result<()>,
    ) -> Vec<u8> {
        let control = &self.backend;
        let candidate = (self.select)(control, arm);
        let queue = control.new_queue().unwrap();
        let mut left = control.alloc(desc).unwrap();
        let run = |b: &B, out: &mut B::Buffer| {
            let start = Instant::now();
            let mut batch = queue.batch();
            record(b, &mut batch, out).unwrap();
            queue.commit(batch).wait_host().unwrap();
            let elapsed = start.elapsed();
            (elapsed, b.read_back(out).unwrap())
        };

        // Make this specific entry unavailable for an untimed recording.
        // A fallback, or the control accidentally using it, must fail the test.
        if let Some(kernels) = &self.kernels {
            kernels.break_kernel(Some(entry));
            record(control, &mut queue.batch(), &mut left).unwrap();
            let failed = record(&candidate, &mut queue.batch(), &mut left);
            kernels.break_kernel(None);
            let error = failed.unwrap_err();
            assert_matches!(&error, Error::Operation(_), "{name}");
            assert_matches!(
                cause::<DriverFailure>(&error).operation,
                DriverOperation::Lookup { name: missing } if missing == entry,
                "{name}"
            );
        }

        let baseline = run(control, &mut left).1;
        if self.reference {
            assert!(
                self.answers
                    .insert(name.to_owned(), baseline.clone())
                    .is_none()
            );
            return baseline;
        }
        let expected = &self.answers[name];
        let mut right = candidate.alloc(desc).unwrap();
        let actual = run(&candidate, &mut right).1;
        if arm == Candidate::Attention {
            assert_eq!(actual, baseline, "{name}");
        }
        for (is_candidate, got) in [(false, &baseline), (true, &actual)] {
            match check {
                Check::Packed(fused) if is_candidate => {
                    assert_eq!(got, fused, "{name}");
                }
                Check::Near
                    if is_candidate
                        || matches!(
                            arm,
                            Candidate::Stream | Candidate::Paired | Candidate::Attention
                        ) =>
                {
                    assert_eq!(got.len(), expected.len());
                    let tolerance = if desc.dtype == DType::BF16 {
                        0.008
                    } else {
                        0.00005
                    };
                    let values = |data| floats(desc.dtype, data);
                    for (i, (x, y)) in values(got).into_iter().zip(values(expected)).enumerate() {
                        assert!(
                            (x - y).abs() <= tolerance * (1. + y.abs()),
                            "{name}[{i}] {x} vs {y}"
                        );
                    }
                }
                _ => assert_eq!(got, expected, "{name}"),
            }
        }

        for sample in 0..self.samples {
            let mut pair = [
                (Candidate::Control, control, &baseline, &mut left),
                (arm, &candidate, &actual, &mut right),
            ];
            if sample % 2 != 0 {
                pair.reverse();
            }
            for (kind, backend, checked, out) in pair {
                let (elapsed, bytes) = run(backend, out);
                assert_eq!(&bytes, checked, "{name} {kind:?}");
                println!("{name},{kind:?},{sample},{}", elapsed.as_nanos());
            }
        }
        actual
    }
}

/// Packed groups with or without palette decoding, then each group and each row alone.
fn projections<B: BiasedLinear<Affine> + GroupedLinear<Affine> + ReadBack>(
    pilot: &mut Pilot<B>,
    rows: usize,
    mixed: bool,
    single: bool,
) {
    let (cols, outputs) = if pilot.samples == 0 {
        (512, 16)
    } else {
        (2048, 512)
    };
    let dtype = DType::BF16;
    let groups = if single { 1 } else { 2 };
    let hosts: Vec<_> = (0..groups)
        .map(|g| {
            let bits = if mixed && g == 1 { 8 } else { 4 };
            Host::new(
                [outputs, cols],
                (bits, 64),
                dtype,
                (5, 13 + u32::try_from(g).unwrap()),
            )
        })
        .collect();
    let b = &pilot.backend;
    let matrices: Vec<_> = hosts
        .iter()
        .enumerate()
        .map(|(g, host)| Linear::<Affine>::matrix(b, &host.tensors(g == 0)).unwrap())
        .collect();
    let values = hashed(rows * groups * cols, 72);
    let x = upload(b, dtype, &values);
    let offsets = scaled(outputs, 39, 47.);
    let bias = upload(b, DType::F32, &offsets);
    let arithmetic = WeightArithmetic::Fused;
    let desc = TensorDesc::new(dtype, [rows, groups, outputs]);
    let name = format!("packed-{rows}x{groups}x{cols}x{outputs}-mixed{mixed}");
    let check = if pilot.kernels.is_some() {
        // Keep the CPU's exact bytes for the ineligible group of a mixed call.
        let mut expected = floats(dtype, &pilot.answers[&name]);
        for (g, host) in hosts.iter().enumerate() {
            if mixed && g == 1 {
                continue;
            }
            let scales = floats(dtype, &host.scales);
            let biases = floats(dtype, &host.biases);
            let pair = |i: usize| (scales[i], biases[i]);
            for r in 0..rows {
                let at = r * groups + g;
                for o in 0..outputs {
                    let v = fused::output(
                        &host.weight,
                        (cols, 64, true),
                        pair,
                        &values[at * cols..],
                        o,
                    );
                    expected[at * outputs + o] = if single { v + offsets[o] } else { v };
                }
            }
        }
        Check::Packed(bytes(dtype, &expected))
    } else {
        Check::Exact
    };
    let answer = pilot.compare(
        &name,
        Candidate::Projections,
        "warp_linear",
        &desc,
        &check,
        |b, batch, out| {
            if single {
                b.matmul_biased(batch, dtype, arithmetic, &matrices[0], &bias, &x, out)
            } else {
                b.matmul_grouped(batch, dtype, arithmetic, &matrices, &x, out)
            }
        },
    );
    if single || pilot.samples != 0 {
        return;
    }

    let b = &(pilot.select)(&pilot.backend, Candidate::Projections);
    let row = TensorDesc::new(dtype, [outputs]);
    for (g, matrix) in matrices.iter().enumerate() {
        let own = group_of(&values, cols, groups, g);
        let expected = group_of(&answer, outputs * 2, groups, g);
        for (r, slice) in own.chunks_exact(cols).enumerate() {
            let x = upload(b, dtype, slice);
            let got = output(b, &row, |batch, out| {
                Linear::<Affine>::matmul(b, batch, dtype, arithmetic, matrix, &x, out)
            })
            .unwrap();
            assert_eq!(got, expected[r * outputs * 2..(r + 1) * outputs * 2]);
        }
    }
}

/// Forward tiles with a partial last tile, compared with one-row calls.
fn dense_rows<B: BiasedLinear<Dense> + ReadBack>(pilot: &mut Pilot<B>, rows: usize, dtype: DType) {
    let (cols, n) = if pilot.samples == 0 {
        (33, 11)
    } else {
        (2048, 512)
    };
    let w = matrix(&pilot.backend, dtype, [n, cols], &hashed(n * cols, 41));
    let values = hashed(rows * cols, 9);
    let bias = upload(&pilot.backend, DType::F32, &hashed(n, 5));
    let input = upload(&pilot.backend, dtype, &values);
    for biased in [false, true] {
        let name = format!("rows-{dtype:?}-{rows}x{cols}x{n}-bias{biased}");
        let family = Family::new("dense_rows_f32", "dense_rows_bf16");
        let record = |b: &B, batch: &mut B::Batch, x: &B::Buffer, out: &mut B::Buffer| {
            if biased {
                b.matmul_biased(batch, dtype, WeightArithmetic::Stored, &w, &bias, x, out)
            } else {
                Linear::<Dense>::matmul(b, batch, dtype, WeightArithmetic::Stored, &w, x, out)
            }
        };
        let got = pilot.compare(
            &name,
            Candidate::Rows,
            Element::new(dtype).unwrap().kernel(family),
            &TensorDesc::new(dtype, [rows, n]),
            &Check::Exact,
            |b, batch, out| record(b, batch, &input, out),
        );
        if pilot.samples == 0 {
            let b = (pilot.select)(&pilot.backend, Candidate::Rows);
            for (row, expected) in values
                .chunks_exact(cols)
                .zip(got.chunks_exact(n * dtype.size_bytes()))
            {
                let x = upload(&b, dtype, row);
                let alone = output(&b, &TensorDesc::new(dtype, [n]), |batch, out| {
                    record(&b, batch, &x, out)
                })
                .unwrap();
                assert_eq!(alone, expected);
            }
        }
    }
}

/// Independent dense matrices on interleaved heads, in both directions.
fn dense<B: GroupedLinearTransposed<Dense> + ReadBack>(
    pilot: &mut Pilot<B>,
    rows: usize,
    dtype: DType,
) {
    let (groups, inputs, outputs) = if pilot.samples == 0 {
        (3, 17, 7)
    } else {
        (32, 512, 128)
    };
    let matrices: Vec<_> = (0..groups)
        .map(|g| {
            let values = hashed(outputs * inputs, u64::try_from(g).unwrap() + 1);
            matrix(&pilot.backend, dtype, [outputs, inputs], &values)
        })
        .collect();
    for transpose in [false, true] {
        let (from, to) = if transpose {
            (outputs, inputs)
        } else {
            (inputs, outputs)
        };
        let name = format!("dense-{dtype:?}-{rows}x{groups}x{from}x{to}-transpose{transpose}");
        let x = upload(&pilot.backend, dtype, &hashed(rows * groups * from, 19));
        let desc = TensorDesc::new(dtype, [rows, groups, to]);
        let product = if transpose {
            GroupedLinearTransposed::<Dense>::matmul_grouped_transposed
        } else {
            GroupedLinear::<Dense>::matmul_grouped
        };
        pilot.compare(
            &name,
            Candidate::Projections,
            Element::new(dtype)
                .unwrap()
                .kernel(Family::new("dense_maps_f32", "dense_maps_bf16")),
            &desc,
            &Check::Exact,
            |b, batch, out| {
                product(
                    b,
                    batch,
                    dtype,
                    WeightArithmetic::Stored,
                    &matrices,
                    &x,
                    out,
                )
            },
        );
    }
}

/// Norms with a nontrivial affine transform and a full vocabulary score scan.
fn reductions<B: RmsNorm + RmsNormOnce + LayerNorm + BestTokens + ReadBack>(
    pilot: &mut Pilot<B>,
    rows: usize,
    dtype: DType,
) {
    let width = if pilot.samples == 0 { 97 } else { 4096 };
    let params = NormParams {
        dtype,
        width,
        eps: 1e-5,
    };
    let input = hashed(rows * width, 19);
    let x = upload(&pilot.backend, dtype, &input);
    let weights = scaled(rows * width, 29, 91.);
    let weight = upload(&pilot.backend, DType::F32, &weights[..width]);
    let element = Element::new(dtype).unwrap();
    let bias = upload(&pilot.backend, DType::F32, &scaled(width, 11, 75.));
    let desc = TensorDesc::new(dtype, [rows, width]);
    for (layer, extra) in [(false, false), (true, false), (true, true), (false, true)] {
        let kind = match (layer, extra) {
            (true, true) => "layer-biased",
            (true, false) => "layer",
            (false, true) => "rms-twice",
            (false, false) => "rms-once",
        };
        let name = format!("{kind}-{dtype:?}-{rows}x{width}");
        let entry = if layer {
            Family::new("warp_layer_f32", "warp_layer_bf16")
        } else {
            Family::new("warp_rms_f32", "warp_rms_bf16")
        };
        let record = |b: &B, batch: &mut B::Batch, x: &B::Buffer, out: &mut B::Buffer| {
            if layer {
                b.layer_norm(batch, &params, &weight, extra.then_some(&bias), x, out)
            } else if extra {
                b.rms_norm(batch, &params, &weight, x, out)
            } else {
                b.rms_norm_once(batch, &params, Some(&weight), x, out)
            }
        };
        let got = pilot.compare(
            &name,
            Candidate::Reductions,
            element.kernel(entry),
            &desc,
            &Check::Near,
            |b, batch, out| record(b, batch, &x, out),
        );
        if pilot.samples == 0 && rows > 1 {
            let b = &(pilot.select)(&pilot.backend, Candidate::Reductions);
            let x = upload(b, dtype, &input[width..]);
            let cut = output(
                b,
                &TensorDesc::new(dtype, [rows - 1, width]),
                |batch, out| record(b, batch, &x, out),
            )
            .unwrap();
            assert_eq!(cut, got[width * dtype.size_bytes()..]);
        }
    }

    if rows > 1 && pilot.samples == 0 {
        let grouped = upload(&pilot.backend, DType::F32, &weights);
        let name = format!("grouped-rms-{dtype:?}-{rows}x{width}");
        pilot.compare(
            &name,
            Candidate::Reductions,
            element.kernel(Family::new("warp_rms_f32", "warp_rms_bf16")),
            &desc,
            &Check::Near,
            |b, batch, out| b.rms_norm_once(batch, &params, Some(&grouped), &x, out),
        );
    }

    let vocab = if pilot.samples == 0 { 131 } else { 128_256 };
    let scores = upload(&pilot.backend, dtype, &hashed(rows * vocab, 51));
    let name = format!("greedy-{dtype:?}-{rows}x{vocab}");
    pilot.compare(
        &name,
        Candidate::Reductions,
        element.kernel(Family::new("warp_best_f32", "warp_best_bf16")),
        &TensorDesc::new(DType::U32, [rows]),
        &Check::Exact,
        |b, batch, out| b.best_tokens(batch, dtype, vocab, &scores, out),
    );
}

/// Causal index scores with a partial final warp of heads in the test.
fn index<B: IndexScores + ReadBack>(pilot: &mut Pilot<B>, rows: usize, dtype: DType) {
    let (heads, dim, places) = if pilot.samples == 0 {
        (35, 11, 13)
    } else {
        (32, 128, 2048)
    };
    let input = |n, seed| upload(&pilot.backend, dtype, &hashed(n, seed));
    let q = input(rows * heads * dim, 311);
    let w = input(rows * heads, 9);
    let split = places / 2;
    let keys = [input(split * dim, 7), input((places - split) * dim, 8)];
    let [q, w] = [&q, &w].map(|buffer| CacheRows {
        buffer,
        start: 0,
        rows,
    });
    let scored = [ScoredRows {
        rows,
        keys: vec![
            CacheRows {
                buffer: &keys[0],
                start: 0,
                rows: split,
            },
            CacheRows {
                buffer: &keys[1],
                start: 0,
                rows: places - split,
            },
        ],
    }];
    let counts: Vec<_> = (0..rows).map(|r| places - r % places).collect();
    for profile in [Profile::Native, Profile::Replay] {
        let params = ScoreParams {
            dtype,
            heads,
            dim,
            places,
            profile,
            scale: 0.03125,
            inner: Some(0.37),
            dots: DotOrder::default(),
            head_sum: HeadSum::InOrder,
        };
        let name = format!("scores-{profile:?}-{dtype:?}-{rows}x{heads}x{dim}x{places}");
        let desc = TensorDesc::new(DType::F32, [rows, places]);
        pilot.compare(
            &name,
            Candidate::Index,
            Element::new(dtype)
                .unwrap()
                .kernel(Family::new("warp_index_f32", "warp_index_bf16")),
            &desc,
            &Check::Exact,
            |b, batch, out| b.index_scores(batch, &params, &q, &w, &scored, &counts, out),
        );
    }
}

/// Read non-contiguous keys from two allocations. Re-run each row in its original slot.
#[expect(
    clippy::too_many_lines,
    reason = "the common cache and checks for three attention schedules"
)]
fn attention<B: AttendPicked + ReadBack>(
    pilot: &mut Pilot<B>,
    rows: usize,
    dtype: DType,
    wide: bool,
) {
    let (heads, width, picks) = if pilot.samples == 0 {
        (3, 513, 5)
    } else {
        (16, 512, 256)
    };
    let params = AttendParams {
        dtype,
        heads,
        key_heads: 1,
        key: width,
        value: width,
        scale: 0.03125,
    };
    let sink = upload(&pilot.backend, DType::F32, &scaled(heads, 13, 10.));
    let slopes = upload(&pilot.backend, DType::F32, &scaled(heads, 31, 512.));
    let combining = if wide {
        Combining {
            sink: Some(&sink),
            steps: vec![ScoreStep::Distance(&slopes)],
            weighting: Weighting::Wide,
        }
    } else {
        Combining {
            sink: None,
            steps: Vec::new(),
            weighting: Weighting::Once {
                profile: Profile::Native,
            },
        }
    };
    let input = |n, seed| upload(&pilot.backend, dtype, &scaled(n, seed, 98.));
    let q = input(rows * heads * width, 11);
    let keys = [input(picks * width, 17), input(picks * width, 47)];
    let segments = || {
        keys.iter()
            .map(|buffer| CacheRows {
                buffer,
                start: 0,
                rows: picks,
            })
            .collect()
    };
    let mut indices = Vec::new();
    for r in 0..rows {
        for i in 0..picks {
            let place = if r == 1 && pilot.samples == 0 {
                UNPICKED
            } else {
                u32::try_from(2 * i).unwrap()
            };
            indices.extend(place.to_le_bytes());
        }
    }
    let listed = upload_bytes(&pilot.backend, &indices);
    let record = |b: &B, batch: &mut B::Batch, out: &mut B::Buffer, start, count| {
        let queries = CacheRows {
            buffer: &q,
            start,
            rows: count,
        };
        let sequences = [KeyedRows {
            first: 0,
            start: 2 * picks + start,
            rows: count,
            keys: segments(),
            values: segments(),
        }];
        let sources = [PickedSource::ascending(&sequences, (&listed, picks))];
        b.attend_picked(batch, &params, &combining, &queries, &sources, out)
    };
    let desc = TensorDesc::new(dtype, [rows, heads, width]);
    let mut first = None;
    let arms: &[_] = if wide {
        &[Candidate::Attention]
    } else {
        &[Candidate::Stream, Candidate::Paired]
    };
    for &arm in arms {
        let name = format!("latent-{arm:?}-{dtype:?}-{rows}x{heads}x{width}x{picks}");
        let entry = if wide {
            Family::new("warp_weights_f32", "warp_weights_bf16")
        } else if arm == Candidate::Stream {
            Family::new("stream_f32", "stream_bf16")
        } else {
            Family::new("paired_f32", "paired_bf16")
        };
        let got = pilot.compare(
            &name,
            arm,
            Element::new(dtype).unwrap().kernel(entry),
            &desc,
            &Check::Near,
            |b, batch, out| record(b, batch, out, 0, rows),
        );
        if let Some(previous) = first.replace(got.clone()) {
            assert_eq!(got, previous);
        }
        if pilot.samples == 0 && rows > 1 {
            let b = &(pilot.select)(&pilot.backend, arm);
            let cut = output(b, &desc, |batch, out| {
                for r in 0..rows {
                    record(b, batch, out, r, 1)?;
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(got, cut);
        }
    }
}

/// Small correctness shapes and separate decode and prompt pilots.
fn suite<B>(mut pilot: Pilot<B>) -> Answers
where
    B: ReadBack
        + BiasedLinear<Dense>
        + BiasedLinear<Affine>
        + GroupedLinear<Affine>
        + GroupedLinearTransposed<Dense>
        + RmsNorm
        + RmsNormOnce
        + LayerNorm
        + BestTokens
        + IndexScores
        + AttendPicked,
{
    for rows in [1, if pilot.samples == 0 { 7 } else { 16 }] {
        projections(&mut pilot, rows, false, true);
        projections(&mut pilot, rows, false, false);
        if pilot.samples == 0 {
            projections(&mut pilot, rows, true, false);
        }
        for dtype in [DType::BF16, DType::F32] {
            dense(&mut pilot, rows, dtype);
            reductions(&mut pilot, rows, dtype);
            index(&mut pilot, rows, dtype);
            if rows > 1 {
                dense_rows(&mut pilot, rows, dtype);
            }
            for wide in [false, true] {
                attention(&mut pilot, rows, dtype, wide);
            }
        }
    }
    pilot.answers
}

/// The independent control values for each shape.
fn reference(samples: usize) -> Answers {
    suite(Pilot {
        backend: Cpu::new(),
        select: |cpu, _| *cpu,
        answers: Answers::new(),
        reference: true,
        kernels: None,
        samples,
    })
}

#[test]
fn cpu_stand_in() {
    suite(Pilot {
        backend: Cpu::new(),
        select: |cpu, _| *cpu,
        answers: reference(0),
        reference: false,
        kernels: None,
        samples: 0,
    });
}

/// Run the verified pair on one CUDA device, with timing only in the pilot.
fn device(samples: usize) {
    let answers = reference(samples);
    let backend = Backend::new().unwrap();
    let backend = if samples == 0 {
        backend.with_packed_scratch(2 * 2 * 512 * 9 / 2)
    } else {
        backend
    };
    backend.keep_freed(256 << 20);
    suite(Pilot {
        backend: backend.clone(),
        select: |b, arm| b.clone().with_candidate(arm),
        answers,
        reference: false,
        kernels: Some(Arc::clone(&backend.kernels)),
        samples,
    });
}

#[test]
#[ignore = "needs a CUDA device"]
fn device_candidates() {
    device(0);
}

#[test]
#[ignore = "needs an idle CUDA device for timing"]
fn time_candidates() {
    println!("case,arm,sample,record_to_completion_ns");
    device(5);
}
