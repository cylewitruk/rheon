//! Independent differentiation of the resident projection chain.

use rheon_core::{Batch as _, Completion as _, Queue as _};
use rheon_layers::{
    base::{AddGradient, Elementwise, LinearGrad, LowRankBack, TermBack},
    ffn::{SwigluGrads, SwigluWeights, trained},
    moe::terms::{
        EXPERT_TERM_ADD, LeasedMatrices, Picked, PickedBack, PickedSwiglu, expert_back_with,
        expert_with,
    },
};

use super::*;

const WIDTH: usize = 8;
const N: usize = WIDTH * WIDTH;
const PICKS: usize = 3;
const A: usize = RANK * WIDTH;

/// Deterministic inputs for a single expert, including a repeated input and a zero-weight slot.
#[derive(Clone)]
struct Example {
    base: [[f32; N]; 3],
    a: [[f32; A]; 3],
    b: [[f32; A]; 3],
    values: [f32; WIDTH * 2],
    seeds: [f32; WIDTH * 2],
    weights: [f32; PICKS],
}

impl Example {
    fn new() -> Self {
        let values = |i, p: usize| {
            let small = u8::try_from((i + p * 11) % 19).unwrap();
            (f32::from(small) - 9.0) * 0.029
        };
        Self {
            base: std::array::from_fn(|p| std::array::from_fn(|i| values(i, p))),
            a: std::array::from_fn(|p| std::array::from_fn(|i| values(i, p + 3))),
            b: std::array::from_fn(|p| std::array::from_fn(|i| values(i, p + 6))),
            values: std::array::from_fn(|i| values(i, 9)),
            seeds: std::array::from_fn(|i| values(i, 10)),
            weights: [0.0, 0.8, -0.35],
        }
    }

    /// Dense matrix plus low-rank term, evaluated in f64 without any native kernels.
    fn project(&self, matrix: usize, x: &[f64; WIDTH]) -> [f64; WIDTH] {
        let ax: [f64; RANK] = std::array::from_fn(|r| {
            (0..WIDTH)
                .map(|i| f64::from(self.a[matrix][r * WIDTH + i]) * x[i])
                .sum()
        });
        std::array::from_fn(|o| {
            let base: f64 = (0..WIDTH)
                .map(|i| f64::from(self.base[matrix][o * WIDTH + i]) * x[i])
                .sum();
            let extra: f64 = (0..RANK)
                .map(|r| f64::from(self.b[matrix][o * RANK + r]) * ax[r])
                .sum();
            base + f64::from(SCALE) * extra
        })
    }

    /// Describes the scalar objective the native backward is seeded from.
    fn objective(&self, weight: PickWeight) -> f64 {
        [0, 0, 1]
            .into_iter()
            .enumerate()
            .map(|(at, row)| {
                let input = std::array::from_fn(|i| f64::from(self.values[row * WIDTH + i]));
                let gate = self.project(0, &input);
                let up = self.project(1, &input);
                let w = f64::from(self.weights[at]);
                let activation = std::array::from_fn(|i| {
                    let value = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
                    if weight == PickWeight::Activation {
                        value * w
                    } else {
                        value
                    }
                });
                let down = self.project(2, &activation);
                (0..WIDTH)
                    .map(|i| {
                        let y = if weight == PickWeight::Output {
                            w * down[i]
                        } else {
                            down[i]
                        };
                        y * f64::from(self.seeds[row * WIDTH + i])
                    })
                    .sum::<f64>()
            })
            .sum()
    }

    /// A symmetric perturbation of one named scalar, keeping the same picks.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "compare numerical derivatives to f32 cotangents"
    )]
    fn differentiate(&self, weight: PickWeight, field: impl Fn(&mut Self) -> &mut f32) -> f32 {
        let (mut plus, mut minus) = (self.clone(), self.clone());
        let delta = 0.001;
        *field(&mut plus) += delta;
        *field(&mut minus) -= delta;
        ((plus.objective(weight) - minus.objective(weight)) / f64::from(2.0 * delta)) as f32
    }
}

/// Uses a resident dense record with independent host finite differences.
#[expect(
    clippy::too_many_lines,
    reason = "one fixture checks parameters and both cotangents against the same objective"
)]
fn derivatives<B>(backend: &B)
where
    B: ReadBack
        + LeasedMatrices<Dense>
        + PickedSwiglu
        + AddGradient
        + LinearGrad
        + Elementwise
        + LowRankBack,
    LowRank: TermBack<B, Record = LowRankRecord<B>>,
{
    let case = Example::new();
    let layout = RecordLayout::new([(WIDTH, WIDTH, DenseLayout::Plain(DType::F32)); 3]).unwrap();
    let bytes: [[u8; N * 4]; 3] = case.base.map(|matrix| {
        let bytes: Vec<_> = matrix.into_iter().flat_map(f32::to_le_bytes).collect();
        bytes.try_into().unwrap()
    });
    let frozen = layout
        .pack(bytes.iter().map(<[u8; N * 4]>::as_slice))
        .unwrap();
    let mut slot = Slot::new(backend, 0, &TensorDesc::new(DType::U8, [frozen.len()])).unwrap();
    let fill = Slot::assign(
        &mut slot,
        ExpertKey {
            layer: 1,
            expert: 0,
        },
        backend,
    )
    .unwrap();
    fill.writer().write(0, &frozen).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    let [gate, up, down] = <&[_; 3]>::try_from(layout.matrices()).unwrap();
    let matrices = SwigluWeights {
        gate: backend.leased_matrix(gate, &lease).unwrap(),
        up: backend.leased_matrix(up, &lease).unwrap(),
        down: backend.leased_matrix(down, &lease).unwrap(),
    };
    // A native matrix view can be constructed before the slot's load completes.
    fill.finish(Ok(()));
    let operands = |rows: &[f32]| [&rows[..WIDTH], &rows[..WIDTH], &rows[WIDTH..]].concat();
    let x = upload(backend, DType::F32, &operands(&case.values));
    let dy = upload(backend, DType::F32, &operands(&case.seeds));
    let term = |m: usize| LowRankRecord {
        a: upload(backend, DType::F32, &case.a[m]),
        b: upload(backend, DType::F32, &case.b[m]),
        rank: RANK,
        scale: SCALE,
    };
    let record = [term(0), term(1), term(2)];
    let slot = |at: usize| Some((&record[at], EXPERT_TERM_ADD));
    let slots = SwigluWeights {
        gate: slot(0),
        up: slot(1),
        down: slot(2),
    };
    let arithmetic = RecordArithmetic::default();
    for weight in [PickWeight::Activation, PickWeight::Output] {
        let params = SwigluParams {
            dtype: DType::F32,
            hidden: WIDTH,
            intermediate: WIDTH,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic {
                rounding: SwigluRounding::Once,
                weight,
            },
        };
        let (mut y, mut dx) = (
            backend.alloc_unset(&params.rows(PICKS)).unwrap(),
            backend.alloc_unset(&params.rows(PICKS)).unwrap(),
        );
        let mut dw = backend
            .alloc_unset(&TensorDesc::new(DType::F32, [PICKS]))
            .unwrap();
        let grad = |i: usize| {
            Some((
                LowRank::grads(backend, &record[i]).unwrap(),
                EXPERT_TERM_ADD,
            ))
        };
        let mut grads: SwigluGrads<_> = SwigluWeights {
            gate: grad(0),
            up: grad(1),
            down: grad(2),
        };
        let picked = || Picked {
            x: &x,
            weights: &case.weights,
        };
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        expert_with::<_, Dense, LowRank>(
            backend,
            &mut batch,
            &params,
            (&matrices, &arithmetic),
            slots,
            &picked(),
            &mut y,
        )
        .unwrap();
        expert_back_with::<_, Dense, LowRank>(
            backend,
            &mut batch,
            &params,
            (&matrices, &arithmetic),
            trained(&slots, &mut grads).unwrap(),
            PickedBack {
                picked: picked(),
                dy: &dy,
                dx: Some(&mut dx),
                dw: Some(&mut dw),
            },
        )
        .unwrap();
        let gradients = [grads.gate, grads.up, grads.down].map(|slot| {
            let (grads, _) = slot.unwrap();
            LowRank::gradients(LowRank::finish(backend, &mut batch, grads).unwrap())
        });
        batch.retain(lease.clone());
        queue.commit(batch).wait_host().unwrap();

        let y = read(backend, DType::F32, &y);
        let dx = read(backend, DType::F32, &dx);
        let dw = read(backend, DType::F32, &dw);
        let seeds = operands(&case.seeds);
        let objective: f32 = y
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(seeds.as_chunks::<WIDTH>().0)
            .zip(case.weights)
            .map(|((y, seed), w)| {
                let dot: f32 = y.iter().zip(seed).map(|(out, dy)| out * dy).sum();
                if weight == PickWeight::Output {
                    dot * w
                } else {
                    dot
                }
            })
            .sum();
        let expected = case.objective(weight);
        assert!(
            (f64::from(objective) - expected).abs() < 2e-6,
            "projection forward"
        );

        assert!(dw[0].abs() > 1e-5);
        for i in 0..PICKS {
            near(
                &[dw[i]],
                &[case.differentiate(weight, |e| &mut e.weights[i])],
                2e-6,
                "pick weight",
            );
        }
        for i in 0..WIDTH {
            near(
                &[dx[i] + dx[WIDTH + i]],
                &[case.differentiate(weight, |e| &mut e.values[i])],
                3e-6,
                "repeated input",
            );
            near(
                &[dx[2 * WIDTH + i]],
                &[case.differentiate(weight, |e| &mut e.values[WIDTH + i])],
                3e-6,
                "input cotangent",
            );
        }
        for projection in 0..3 {
            let [a, b] = <&[_; 2]>::try_from(gradients[projection].as_slice()).unwrap();
            let (a, b) = (read(backend, DType::F32, a), read(backend, DType::F32, b));
            for i in 0..A {
                near(
                    &[a[i]],
                    &[case.differentiate(weight, |e| &mut e.a[projection][i])],
                    2e-6,
                    "term A",
                );
                near(
                    &[b[i]],
                    &[case.differentiate(weight, |e| &mut e.b[projection][i])],
                    2e-6,
                    "term B",
                );
            }
        }
        assert_eq!(backend.read_back(lease.buffer()).unwrap(), frozen);
    }
}

#[test]
fn expert_projection_derivatives_cpu() {
    derivatives(&rheon_backend_cpu::Backend::new());
}

#[cfg(target_os = "macos")]
#[test]
fn expert_projection_derivatives_metal() {
    derivatives(&rheon_backend_metal::Backend::new().unwrap());
}

#[test]
#[ignore = "needs a CUDA device"]
fn expert_projection_derivatives_cuda() {
    derivatives(&rheon_backend_cuda::Backend::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn expert_projection_derivatives_vulkan() {
    derivatives(&rheon_backend_vulkan::Backend::new().unwrap());
}

/// Uses mixed affine and palette parts directly in their resident record, with an initially zero term.
#[expect(
    clippy::too_many_lines,
    reason = "the frozen and adapted forwards share the same lease"
)]
fn affine_term<B>(backend: &B, weight: PickWeight)
where
    B: ReadBack
        + LeasedMatrices<Affine>
        + PickedSwiglu
        + AddGradient
        + LinearGrad
        + Elementwise
        + LowRankBack
        + MoeExpertsBack<Swiglu, Affine>,
    LowRank: TermBack<B, Record = LowRankRecord<B>>,
{
    let width = 128;
    let params = SwigluParams {
        dtype: DType::BF16,
        hidden: width,
        intermediate: width,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic {
            weight,
            ..SwigluArithmetic::DEFAULT
        },
    };
    let (layout, packed) = record(&params, 0, [(32, true, 5), (64, true, 5), (128, false, 5)]);
    let mut slot = Slot::new(backend, 0, &TensorDesc::new(DType::U8, [packed.len()])).unwrap();
    let fill = Slot::assign(
        &mut slot,
        ExpertKey {
            layer: 0,
            expert: 0,
        },
        backend,
    )
    .unwrap();
    fill.writer().write(0, &packed).unwrap();
    fill.finish(Ok(()));
    let lease = Slot::lease(&slot).unwrap();
    let [gate, up, down] = <&[_; 3]>::try_from(layout.matrices()).unwrap();
    let matrices = SwigluWeights {
        gate: backend.leased_matrix(gate, &lease).unwrap(),
        up: backend.leased_matrix(up, &lease).unwrap(),
        down: backend.leased_matrix(down, &lease).unwrap(),
    };
    let x = upload(backend, params.dtype, &pattern(width, 53));
    let dy = upload(backend, DType::F32, &pattern(width, 13));
    let mut dw = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [1]))
        .unwrap();
    let mut frozen_dw = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [1]))
        .unwrap();
    let term = LowRankRecord {
        a: upload(backend, DType::F32, &pattern(width, 17)),
        b: backend
            .alloc(&TensorDesc::new(DType::F32, [width, 1]))
            .unwrap(),
        rank: 1,
        scale: SCALE,
    };
    let arithmetic = RecordArithmetic::default();
    let pick = || Picked {
        x: &x,
        weights: &[0.7],
    };
    let terms = SwigluWeights {
        gate: None,
        up: None,
        down: Some((&term, EXPERT_TERM_ADD)),
    };
    let mut grads = SwigluWeights {
        gate: None,
        up: None,
        down: Some((LowRank::grads(backend, &term).unwrap(), EXPERT_TERM_ADD)),
    };
    let mut frozen = backend.alloc_unset(&params.rows(1)).unwrap();
    let mut adapted = backend.alloc_unset(&params.rows(1)).unwrap();

    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let expert = || ExpertRows {
        lease: lease.clone(),
        picks: vec![PickId {
            row: 0,
            position: 0,
        }],
        weights: vec![0.7],
    };
    backend
        .moe_experts(
            &mut batch,
            &params,
            &layout,
            &arithmetic,
            &x,
            vec![expert()],
            &mut frozen,
        )
        .unwrap();
    backend
        .moe_experts_back(
            &mut batch,
            &params,
            &layout,
            &arithmetic,
            vec![expert()],
            ExpertBackward {
                listed: None,
                x: &x,
                dy: &dy,
                inputs: None,
                weights: Some(&mut frozen_dw),
            },
        )
        .unwrap();
    expert_with::<_, Affine, LowRank>(
        backend,
        &mut batch,
        &params,
        (&matrices, &arithmetic),
        terms,
        &pick(),
        &mut adapted,
    )
    .unwrap();
    expert_back_with::<_, Affine, LowRank>(
        backend,
        &mut batch,
        &params,
        (&matrices, &arithmetic),
        trained(&terms, &mut grads).unwrap(),
        PickedBack {
            picked: pick(),
            dy: &dy,
            dx: None,
            dw: Some(&mut dw),
        },
    )
    .unwrap();
    let gradient =
        LowRank::gradients(LowRank::finish(backend, &mut batch, grads.down.unwrap().0).unwrap());
    queue.commit(batch).wait_host().unwrap();

    assert_eq!(
        backend.read_back(&adapted).unwrap(),
        backend.read_back(&frozen).unwrap()
    );
    near(
        &read(backend, DType::F32, &dw),
        &read(backend, DType::F32, &frozen_dw),
        2e-5,
        "affine weight cotangent with a zero term",
    );
    let a = read(backend, DType::F32, &gradient[0]);
    let b = read(backend, DType::F32, &gradient[1]);
    assert!(a.iter().all(|&g| g == 0.0));
    assert!(b.iter().any(|&g| g.abs() > 1e-6));
    assert_eq!(backend.read_back(lease.buffer()).unwrap(), packed);
}

/// Compares zero terms with native frozen arithmetic at both weight points.
macro_rules! affine_expert_terms {
    ($backend:expr) => {{
        let backend = $backend;
        for weight in [PickWeight::Output, PickWeight::Activation] {
            affine_term(&backend, weight);
        }
    }};
}

#[test]
fn affine_expert_term_cpu() {
    affine_expert_terms!(rheon_backend_cpu::Backend::new());
}

#[cfg(target_os = "macos")]
#[test]
fn affine_expert_term_metal() {
    affine_expert_terms!(rheon_backend_metal::Backend::new().unwrap());
}

#[test]
#[ignore = "needs a CUDA device"]
fn affine_expert_term_cuda() {
    affine_expert_terms!(rheon_backend_cuda::Backend::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn affine_expert_term_vulkan() {
    affine_expert_terms!(rheon_backend_vulkan::Backend::new().unwrap());
}
