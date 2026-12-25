//! The gradient of the rows `Rows` keeps, by chunk: what a chunk is given, and where.

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, Completion as _, DType, Queue as _};
use rheon_states::{Place, RowTensor, Rows, RowsParams, StateBack as _};

/// Rows of one value each.
fn params() -> RowsParams {
    RowsParams {
        tensors: vec![RowTensor {
            dtype: DType::F32,
            width: 1,
        }],
        window: None,
    }
}

#[test]
fn a_chunk_at_the_last_places_takes_a_row_from_late_in_its_source() {
    let backend = Backend::new();
    let first = usize::MAX - 2;
    let chunk = Place {
        start: first,
        rows: 1,
    };
    let mut kept = Rows::kept_grad(&backend, &params(), &[chunk]).unwrap();
    // A source of four rows, the last of which is the chunk's.
    let source = Buffer::from_f32s(&[1.0, 2.0, 3.0, 4.0]);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let added = kept
        .add(&backend, &mut batch, (first, 1), (&[&source], 3))
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(added, [chunk]);
    kept.given(&added);
    let given = Rows::take_kept(&mut kept, chunk).unwrap();
    assert_eq!(given[0].to_f32s(), [4.0]);
}

#[test]
fn chunks_out_of_order_or_overlapping_are_refused() {
    let backend = Backend::new();
    let at = |start, rows| Place { start, rows };
    for chunks in [[at(2, 2), at(0, 2)], [at(0, 3), at(2, 2)]] {
        assert!(Rows::kept_grad(&backend, &params(), &chunks).is_err());
    }
    assert!(Rows::kept_grad(&backend, &params(), &[at(0, 2), at(2, 2)]).is_ok());
}
