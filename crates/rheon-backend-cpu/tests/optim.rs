//! Optimizers' steps against their reference: `AdamStep` against `torch.optim.Adam`'s single-tensor path over several steps
//! (`fixtures/generate_adam.py`).

mod common;

use common::{fixture, near, run};
use rheon_backend_cpu::Buffer;
use rheon_layers::base::{AdamParams, AdamStep as _};

fn reference(name: &str) -> Vec<f32> {
    fixture("reference_adam", name)
}

#[test]
fn adams_moments_and_parameters_are_torchs_over_several_steps() {
    let mut param = reference("p");
    let (mut m, mut v) = (vec![0.0; param.len()], vec![0.0; param.len()]);
    for step in 1..=4 {
        let grad = reference(&format!("g{step}"));
        let params = AdamParams {
            rate: 1e-2,
            betas: [0.9, 0.999],
            eps: 1e-8,
            step,
        };
        let inputs = [&param, &grad, &m, &v].map(|values| Buffer::from_f32s(values));
        let [mut next_m, mut next_v, mut next_p] =
            [0; 3].map(|_| Buffer::from_f32s(&vec![0.0; param.len()]));
        run(|b, batch| {
            let inputs = [&inputs[0], &inputs[1], &inputs[2], &inputs[3]];
            b.adam_step(
                batch,
                &params,
                inputs,
                [&mut next_m, &mut next_v, &mut next_p],
            )
        });
        (m, v, param) = (next_m.to_f32s(), next_v.to_f32s(), next_p.to_f32s());
        // Measured: 6e-8 at most.
        near(
            &m,
            &reference(&format!("m{step}")),
            1e-6,
            &format!("step {step}, m"),
        );
        near(
            &v,
            &reference(&format!("v{step}")),
            1e-6,
            &format!("step {step}, v"),
        );
        near(
            &param,
            &reference(&format!("p{step}")),
            1e-6,
            &format!("step {step}, p"),
        );
    }
}

#[test]
fn adams_update_scales_its_first_moment_then_divides() {
    // Moments 13 and 169, exact: scaling 13 by the rate and then dividing by 13 is one unit in the last place off dividing first.
    let params = AdamParams {
        rate: 0.1,
        betas: [0.0, 0.0],
        eps: 0.0,
        step: 1,
    };
    let inputs = [0.0, 13.0, 0.0, 0.0].map(|value| Buffer::from_f32s(&[value]));
    let [mut m, mut v, mut p] = [0; 3].map(|_| Buffer::from_f32s(&[0.0]));
    run(|b, batch| {
        let inputs = [&inputs[0], &inputs[1], &inputs[2], &inputs[3]];
        b.adam_step(batch, &params, inputs, [&mut m, &mut v, &mut p])
    });
    assert_eq!((m.to_f32s(), v.to_f32s()), (vec![13.0], vec![169.0]));
    let size = 0.1_f32;
    let scaled = -size * 13.0 / 13.0;
    assert_ne!(scaled.to_bits(), (-size * (13.0_f32 / 13.0)).to_bits());
    assert_eq!(p.to_f32s()[0].to_bits(), scaled.to_bits());
}
