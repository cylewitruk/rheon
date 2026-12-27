//! Sums of partials: each added to the first, in their order.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, BufferId, Completion as _, DeviceBuffer as _, Queue as _,
    ir::{Bindings, Block, Bound, Lane, StepPlan, StepShape, ValueId, ValueKind},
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
    let partials = partials.map(|partial| Vec::from(partial.map(|v| Buffer::from_f32s(&[v]))));
    let first: Vec<BufferId> = partials[0].iter().map(Buffer::id).collect();
    for partial in partials {
        add_partial(&backend, &mut batch, &mut sum, partial).unwrap();
    }
    queue.commit(batch).wait_host().unwrap();
    let sum = sum.unwrap();
    // The first partial's own buffers, not copies.
    assert_eq!(sum.iter().map(Buffer::id).collect::<Vec<_>>(), first);
    let sum: Vec<f32> = sum.iter().flat_map(Buffer::to_f32s).collect();
    assert_eq!(
        sum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [1.0_f32, -0.5].map(f32::to_bits)
    );
}

/// The parts of a plan's sum, by which value each is.
struct Summed {
    plan: StepPlan<Backend>,
    parts: Vec<ValueId>,
    sum: ValueId,
}

/// A plan of one sum of `values`' inputs, taken in the order of `parts`, and of a second that reads the first input again if `later`.
fn summed(values: usize, parts: &[usize], later: bool) -> Summed {
    let kind = ValueKind::Activation;
    let mut plan = StepPlan::new(StepShape::Prefill { tokens: 1 });
    let inputs: Vec<ValueId> = (0..values).map(|_| plan.input(kind)).collect();
    let sum = plan.value(kind);
    let taken: Vec<ValueId> = parts.iter().map(|&n| inputs[n]).collect();
    let count = u16::try_from(taken.len()).unwrap();
    let block = Block::GradSum { kind, parts: count };
    plan.push(block, Lane::Gpu, taken, [sum]);
    if later {
        let other = plan.value(kind);
        let block = Block::GradSum { kind, parts: 1 };
        plan.push(block, Lane::Gpu, [inputs[0]], [other]);
    }
    Summed {
        plan,
        parts: inputs,
        sum,
    }
}

#[test]
fn a_sum_goes_on_in_its_first_part_only_where_nothing_else_reads_it() {
    // In order the small part is left; another order would lose it.
    let parts = [1e20_f32, -1e20, 1.0];
    let twice = [0, 0, 1, 1, 2];
    // What is summed, whether a later stage reads the first part, whether it is kept, and whether its buffer is the sum's.
    let cases: [(&[usize], bool, bool, bool); 4] = [
        (&[0, 1, 2], false, false, true),
        (&[0, 1, 2], true, false, false),
        (&[0, 1, 2], false, true, false),
        (&twice, false, false, false),
    ];
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    for (taken, later, kept, own) in cases {
        let Summed {
            plan,
            parts: values,
            sum,
        } = summed(parts.len(), taken, later);
        let buffers = parts.map(|v| Buffer::from_f32s(&[v]));
        let first = buffers[0].id();
        let mut bindings = Bindings::new(&plan);
        for (&value, buffer) in values.iter().zip(buffers) {
            bindings.bind(value, Bound::Buffer(buffer)).unwrap();
        }
        if kept {
            bindings.keep(values[0]);
        }

        let mut batch = queue.batch();
        let all = 0..plan.stages().len();
        let sums = Sums(&backend);
        sequence::encode_stateless::<_, ()>(&plan, all, &sums, &mut bindings, &mut batch).unwrap();
        queue.commit(batch).wait_host().unwrap();

        let case = format!("{taken:?}, later {later}, kept {kept}");
        let got = bindings.buffer(sum).unwrap();
        assert_eq!(got.to_f32s(), [1.0], "{case}");
        assert_eq!(got.id() == first, own, "{case}");
        if kept {
            assert_eq!(bindings.buffer(values[0]).unwrap().to_f32s(), [1e20]);
        }
    }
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
    let short = || Buffer::from_f32s(&[3.0]);
    let long = Buffer::from_f32s(&[4.0, 5.0]);

    let error = add_partial(&backend, &mut batch, &mut sum, vec![short()]).unwrap_err();
    assert_matches!(
        cause::<GradientError>(&error),
        GradientError::Count {
            actual: 1,
            expected: 2
        }
    );

    let error = add_partial(&backend, &mut batch, &mut sum, vec![short(), long]).unwrap_err();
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
