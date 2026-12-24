//! Sums of partials: the first copied, each next added, in their order.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Completion as _, Queue as _,
    ir::{Bindings, Block, Lane, StepPlan, StepShape, ValueKind},
    sequence,
};
use rheon_testing::cause;
use rheon_train::{GradientError, Sums, add_partial};

#[test]
fn partials_add_in_their_order() {
    // Large ones that cancel, then a small one: in order, the small one is left; another order would lose it.
    let partials = [[1e20_f32, -3.0], [-1e20, 2.0], [1.0, 0.5]];
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut sum = None;
    let buffers: Vec<[Buffer; 2]> = partials
        .iter()
        .map(|[a, b]| [Buffer::from_f32s(&[*a]), Buffer::from_f32s(&[*b])])
        .collect();
    for [a, b] in &buffers {
        add_partial(&backend, &mut batch, &mut sum, &[a, b]).unwrap();
    }
    queue.commit(batch).wait_host().unwrap();
    let sum: Vec<f32> = sum.unwrap().iter().flat_map(Buffer::to_f32s).collect();
    assert_eq!(
        sum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [1.0_f32, -0.5].map(f32::to_bits)
    );
    // The partials themselves are left as they were.
    assert_eq!(buffers[0][0].to_f32s(), [1e20]);
}

/// An empty plan sum is distinct from a malformed contribution.
#[test]
fn sum_without_inputs() {
    let backend = Backend::new();
    let mut plan = StepPlan::new(StepShape::Prefill { tokens: 1 });
    let kind = ValueKind::Activation;
    let out = plan.value(kind);
    plan.push(Block::GradSum { kind, parts: 0 }, Lane::Gpu, [], [out]);

    let error = sequence::encode_stateless::<Backend, ()>(
        &plan,
        0..1,
        &Sums(&backend),
        &mut Bindings::new(&plan),
        &mut backend.new_queue().unwrap().batch(),
    )
    .unwrap_err();
    assert_matches!(cause::<GradientError>(&error), GradientError::Empty);
}

/// A bad second tensor must not leave a pending addition to the first.
#[test]
fn partial_dimensions_are_checked_before_recording() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut sum = Some(vec![Buffer::from_f32s(&[1.0]), Buffer::from_f32s(&[2.0])]);
    let short = Buffer::from_f32s(&[3.0]);
    let long = Buffer::from_f32s(&[4.0, 5.0]);

    let error = add_partial(&backend, &mut batch, &mut sum, &[&short]).unwrap_err();
    assert_matches!(
        cause::<GradientError>(&error),
        GradientError::Count {
            actual: 1,
            expected: 2
        }
    );

    let error = add_partial(&backend, &mut batch, &mut sum, &[&short, &long]).unwrap_err();
    assert_matches!(
        cause::<GradientError>(&error),
        GradientError::Size {
            tensor: 1,
            actual: 8,
            expected: 4
        }
    );
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(sum.unwrap()[0].to_f32s(), [1.0]);
}
