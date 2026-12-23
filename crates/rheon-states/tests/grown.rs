//! Rows that grow, against a plain list of them.

use std::{
    assert_matches,
    error::Error as _,
    panic::{self, AssertUnwindSafe},
};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, BufferWriter as _, CacheRows, Completion as _, DType, DeviceBuffer as _, Error,
    Queue as _,
};
use rheon_states::{Grown, GrownStep, GrowthError, RowTensor};

const WIDTH: usize = 3;

fn empty() -> Grown<Backend> {
    empty_of(WIDTH)
}

fn empty_of(width: usize) -> Grown<Backend> {
    Grown::new(RowTensor {
        dtype: DType::F32,
        width,
    })
}

/// The bytes of row `value`.
fn row(value: usize) -> Vec<u8> {
    let value = f32::from(u16::try_from(value).unwrap());
    (0..WIDTH).flat_map(|_| value.to_le_bytes()).collect()
}

fn bytes(rows: &[CacheRows<'_, Backend>]) -> Vec<u8> {
    let size = WIDTH * 4;
    rows.iter()
        .flat_map(|r| r.buffer.to_bytes()[r.start * size..(r.start + r.rows) * size].to_vec())
        .collect()
}

fn list(rows: &[usize]) -> Vec<u8> {
    rows.iter().flat_map(|value| row(*value)).collect()
}

/// Records and runs a step of `rows`, and checks that it is given the kept rows.
fn run(kept: &Grown<Backend>, step: &mut GrownStep<Backend>, rows: &[usize], want: &[usize]) {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let (_, next) = step.record(kept, &backend, &mut batch).unwrap();
    queue.commit(batch).wait_host().unwrap();
    next.writer().write(0, &list(rows)).unwrap();
    assert!(step.is_recorded());
    let mut batch = queue.batch();
    let (seen, _) = step.record(kept, &backend, &mut batch).unwrap();
    drop(batch);
    assert_eq!(bytes(&seen), list(want));
    assert!(seen.len() <= 1, "all in one memory");
}

fn append(
    grown: &mut Grown<Backend>,
    want: &mut Vec<usize>,
    rows: &[usize],
    accepted: usize,
) -> bool {
    let backend = Backend::new();
    let mut step = grown.stage(&backend, rows.len()).unwrap();
    let moves = step.moves();
    run(grown, &mut step, rows, want);
    assert!(step.is_settled());
    grown.publish(&backend, step, accepted);
    want.extend(&rows[..accepted]);
    moves
}

fn check(grown: &Grown<Backend>, want: &[usize]) {
    assert_eq!(grown.rows(), want.len());
    assert_eq!(bytes(&grown.cached()), list(want));
}

/// Appending moves only when the memory is full, and copies fewer than five rows per row.
#[test]
fn rows_move_only_when_there_is_no_room() {
    let (mut grown, mut want, mut copied) = (empty(), Vec::new(), 0);
    let mut moves = Vec::new();
    for at in 0..3000 {
        if append(&mut grown, &mut want, &[at % 500], 1) {
            moves.push(at);
            copied += at;
        }
    }
    check(&grown, &want);
    assert_eq!(moves, [256, 512, 768, 1024, 1536, 2048, 2816]);
    assert!(copied < 5 * 3000, "{copied}");
}

/// Made-up steps that keep none, some or all of their rows, checkpoints and going back to them, and forks.
#[test]
fn rows_are_those_of_a_list() {
    let mut seed = 7_usize;
    let mut draw = move |below: usize| {
        seed = (seed * 1_103_515_245 + 12_345) % (1 << 31);
        seed / 65_536 % below
    };
    for _ in 0..6 {
        let (mut grown, mut want) = (empty(), Vec::new());
        let mut kept: Vec<(Grown<Backend>, Vec<usize>)> = Vec::new();
        for _ in 0..120 {
            match draw(8) {
                0 => kept.push((grown.clone(), want.clone())),
                1 if !kept.is_empty() => {
                    let at = draw(kept.len());
                    (grown, want) = (kept[at].0.clone(), kept[at].1.clone());
                }
                2 if !kept.is_empty() => drop(kept.remove(draw(kept.len()))),
                3 => {
                    // A step that is dropped.
                    let rows = vec![1; 1 + draw(40)];
                    let mut step = grown.stage(&Backend::new(), rows.len()).unwrap();
                    run(&grown, &mut step, &rows, &want);
                }
                4 => {
                    let left = draw(want.len() + 1);
                    grown.keep_last(left);
                    want.drain(..want.len() - left);
                }
                _ => {
                    let rows: Vec<usize> = (0..=draw(60)).map(|_| draw(1000)).collect();
                    let accepted = draw(rows.len() + 1);
                    append(&mut grown, &mut want, &rows, accepted);
                }
            }
            check(&grown, &want);
        }
        for (grown, want) in &kept {
            check(grown, want);
        }
    }
}

/// A window of few rows moves when its memory is full, not for each row. One that held a huge step gives its memory up at once.
#[test]
fn windows_move_seldom() {
    let (mut grown, mut want) = (empty(), Vec::new());
    let mut moves = 0;
    for at in 0..2000 {
        moves += usize::from(append(&mut grown, &mut want, &[at % 300], 1));
        grown.keep_last(15);
        let left = want.len().min(15);
        want.drain(..want.len() - left);
        check(&grown, &want);
    }
    assert_eq!(moves, 8);
    let many = vec![5; 4000];
    append(&mut grown, &mut want, &many, 1);
    grown.keep_last(15);
    want.drain(..1);
    check(&grown, &want);
    assert!(append(&mut grown, &mut want, &[6], 1));
    check(&grown, &want);
    assert!(!append(&mut grown, &mut want, &[7], 1));
    check(&grown, &want);
}

/// Two forks want the same room. One gets it, and the other moves, once.
#[test]
fn one_of_two_forks_moves() {
    let (mut grown, mut want) = (empty(), Vec::new());
    append(&mut grown, &mut want, &[1, 2, 3], 3);
    let (mut other, mut others) = (grown.clone(), want.clone());
    for at in 0..5 {
        assert!(!append(&mut grown, &mut want, &[10 + at], 1));
        assert_eq!(append(&mut other, &mut others, &[20 + at], 1), at == 0);
    }
    check(&grown, &want);
    check(&other, &others);
}

/// A step is only added to the rows that it was staged from, as many as it has, and when nothing uses it any more.
#[test]
fn steps_that_do_not_fit_are_refused() {
    let backend = Backend::new();
    let (mut grown, mut want) = (empty(), Vec::new());
    append(&mut grown, &mut want, &[1, 2], 2);
    let fork = grown.clone();
    append(&mut grown, &mut want, &[3], 1);
    let queue = backend.new_queue().unwrap();
    let panics = |change: &dyn Fn()| panic::catch_unwind(AssertUnwindSafe(change)).is_err();
    // Empty sources can disagree on the tensor alone.
    let mut staged = empty().stage(&backend, 1).unwrap();
    let other = empty_of(WIDTH + 1);
    let Err(Error::Contract(cause)) = staged.record(&other, &backend, &mut queue.batch()) else {
        panic!("different tensor widths must be refused")
    };
    assert_matches!(cause.source().and_then(|e| e.downcast_ref()),
        Some(GrowthError::Source {expected_tensor,actual_tensor,..})
            if expected_tensor.width == WIDTH && actual_tensor.width == WIDTH + 1);

    // Staged from others.
    let mut step = fork.stage(&backend, 1).unwrap();
    assert!(step.record(&grown, &backend, &mut queue.batch()).is_err());
    assert!(panics(&|| {
        let step = fork.stage(&backend, 1).unwrap();
        grown.clone().publish(&backend, step, 0);
    }));
    // More rows than it has.
    assert!(panics(&|| {
        let step = grown.stage(&backend, 2).unwrap();
        grown.clone().publish(&backend, step, 3);
    }));
    // A move that isn't recorded, and rows that somebody still writes.
    assert!(step.moves());
    assert!(panics(&|| {
        let step = fork.stage(&backend, 1).unwrap();
        fork.clone().publish(&backend, step, 1);
    }));
    assert!(panics(&|| {
        let mut step = grown.stage(&backend, 1).unwrap();
        let mut batch = queue.batch();
        let (_, next) = step.record(&grown, &backend, &mut batch).unwrap();
        let _writer = next.writer();
        grown.clone().publish(&backend, step, 1);
    }));
    // Rows of another width, though both have none.
    let wide = empty_of(WIDTH + 1);
    assert!(panics(&|| {
        let step = empty().stage(&backend, 1).unwrap();
        wide.clone().publish(&backend, step, 1);
    }));
    // A buffer that was exchanged for another.
    assert!(panics(&|| {
        let mut step = grown.stage(&backend, 1).unwrap();
        let mut batch = queue.batch();
        let (_, next) = step.record(&grown, &backend, &mut batch).unwrap();
        *next = Buffer::from_bytes(row(1));
        drop(batch);
        grown.clone().publish(&backend, step, 1);
    }));
    assert!(empty_of(usize::MAX).stage(&backend, 1).is_err());
    // None of either is kept without a check.
    fork.clone().publish(&backend, step, 0);
    check(&grown, &want);
    append(&mut grown, &mut want, &[4], 1);
    check(&grown, &want);
}

/// What a first step doesn't keep isn't between the rows.
#[test]
fn rejected_rows_are_never_read() {
    let (mut grown, mut want) = (empty(), Vec::new());
    append(&mut grown, &mut want, &[1, 2, 3, 4], 2);
    check(&grown, &want);
    assert!(!append(&mut grown, &mut want, &[5, 6], 1));
    assert!(!append(&mut grown, &mut want, &[7], 1));
    assert_eq!(want, [1, 2, 5, 7]);
    check(&grown, &want);
}

/// A step that moves, and whose move isn't recorded, says so.
#[test]
fn a_move_has_to_be_recorded() {
    let backend = Backend::new();
    let (mut grown, mut want) = (empty(), Vec::new());
    append(&mut grown, &mut want, &[1], 1);
    let held: Buffer = backend
        .alloc_after(
            grown.cached()[0].buffer,
            &rheon_core::TensorDesc::new(DType::F32, [1, WIDTH]),
        )
        .unwrap()
        .unwrap();
    let step = grown.stage(&backend, 1).unwrap();
    assert!(step.moves() && !step.is_recorded());
    assert!(step.buffers().iter().all(Option::is_some) && !step.is_settled());
    drop(held);
    assert!(grown.stage(&backend, 1).unwrap().is_recorded());
}
