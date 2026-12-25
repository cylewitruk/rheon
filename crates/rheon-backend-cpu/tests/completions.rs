//! Completion points: independence, ordering, failure propagation, no unresolved completions.

use std::assert_matches;

use common::device;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, Error, Queue as _};
use rheon_testing::{completions_contract, handed_contract};

mod common;

completions_contract!(device());
handed_contract!(device());

#[test]
fn write_must_fill_its_buffer() {
    let mut out = Buffer::from_f32s(&[0.0, 0.0]);
    let mut batch = Backend::new().new_queue().unwrap().batch();
    assert_matches!(
        batch.write_f32s(&mut out, vec![1.0]),
        Err(Error::Mismatch(_))
    );
}
