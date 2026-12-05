//! Rows that grow, on the device: what moves, counted by the device. Rows move only when their memory is full, or a fork has
//! taken its room, and then only the kept ones; nothing else is copied.

use rheon_backend_cuda::Backend;
use rheon_core::{
    Backend as _, BufferWriter as _, Completion as _, DType, DeviceBuffer as _, Queue as _,
    TensorDesc,
};
use rheon_states::{Grown, RowTensor};

/// Values of a row: four `f32`s.
const WIDTH: usize = 4;
const ROW: usize = WIDTH * 4;

/// Stages, records, writes and publishes a step of `rows` rows, keeping `accepted`. Returns the bytes its move copies, if it moves.
fn append(backend: &Backend, grown: &mut Grown<Backend>, rows: usize, accepted: usize) -> u64 {
    let mut step = grown.stage(backend, rows).unwrap();
    let moved = if step.moves() {
        (grown.rows() * ROW) as u64
    } else {
        0
    };
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let (_, next) = step.record(grown, backend, &mut batch).unwrap();
    queue.commit(batch).wait_host().unwrap();
    next.writer().write(0, &vec![7; rows * ROW]).unwrap();
    assert!(step.is_settled());
    grown.publish(backend, step, accepted);
    moved
}

/// Growth past several memories, checks that keep part of their rows, and a fork that wants the same room, which moves once.
#[test]
#[ignore = "needs a CUDA device"]
fn only_the_kept_rows_of_a_move_are_copied() {
    let backend = Backend::new().unwrap();
    let mut grown = Grown::new(RowTensor {
        dtype: DType::F32,
        width: WIDTH,
    });
    let start = backend.traffic();
    let (mut moved, mut steps, mut forked) = (0, 0, false);
    for at in 0..3000 {
        // Every 50th step is a check of four rows that keeps two.
        let (rows, accepted) = if at % 50 == 7 { (4, 2) } else { (1, 1) };
        let now = append(&backend, &mut grown, rows, accepted);
        moved += now;
        steps += 1;
        if now > 0 && at > 2000 && !forked {
            // Right after a move there is room. A fork, then a row of the first, which takes that room in place.
            let mut fork = grown.clone();
            assert_eq!(append(&backend, &mut grown, 1, 1), 0);
            // The fork wants the same room: it moves, once.
            let first = append(&backend, &mut fork, 1, 1);
            assert!(first > 0);
            assert_eq!(append(&backend, &mut fork, 1, 1), 0);
            moved += first;
            steps += 3;
            forked = true;
        }
    }
    assert!(forked);
    let traffic = backend.traffic();
    assert_eq!(traffic.copied - start.copied, moved);
    // A row's bytes are moved fewer than five times on average.
    assert!(
        moved > 0 && moved < 5 * (grown.rows() * ROW) as u64,
        "{moved}"
    );
    // Each step's rows are written once from the host; zeroing isn't a transfer.
    assert_eq!(traffic.transfers - start.transfers, steps);
    let zeroed = backend.alloc(&TensorDesc::new(DType::U8, [4])).unwrap();
    assert!(backend.traffic().zeroed > traffic.zeroed);
    drop(zeroed);
}
