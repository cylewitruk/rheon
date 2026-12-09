//! Sums of partials: the first copied, each next added, in their order.

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, Completion as _, Queue as _};
use rheon_train::add_partial;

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
