//! Blocks of memory that their user divides, and the uses of their parts.

use std::{
    assert_matches,
    ops::Range,
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use rheon_core::{
    Batch as _, Blocks, BufferWriter as _, Completion as _, DeviceBuffer as _, Error, ExpertKey,
    Queue as _, ReadBack, Result, Signal as _, Slot,
};

use super::{
    Device,
    behind::{after, freeze, write},
};
use crate::device::{read_bytes, upload_bytes};

/// Bytes of the blocks: eight places where a part may start.
const LEN: usize = 128;
/// How long a use may take that waits for no other: a test whose uses wait for each other then fails, and doesn't hang.
const SOON: Duration = Duration::from_secs(10);

fn block<B: Blocks>(device: &Device<B>) -> B::Block {
    device.backend.block(LEN).unwrap()
}

fn take<B: Blocks>(block: &B::Block, range: Range<usize>) -> B::Buffer {
    B::take(block, range).unwrap()
}

/// Checks that some of bytes `range` are in use.
#[track_caller]
fn in_use<B: Blocks>(block: &B::Block, range: Range<usize>) {
    let taken = B::take(block, range.clone());
    assert_matches!(taken, Err(Error::Pinned(_)), "{range:?}");
}

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Parts of any length are as long as asked, hold their own bytes, and are told from each other and from those before them.
pub fn parts_hold_their_own_bytes<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = backend.block(LEN - 3).unwrap();
    let ranges = [0..18, 32..37, 48..64, 64..65, 80..LEN - 3];
    let mut ids = Vec::new();
    for round in 0..2_u8 {
        let mut parts: Vec<_> = ranges
            .iter()
            .map(|r| take::<B>(&block, r.clone()))
            .collect();
        for (value, part) in (10 * round..).zip(&mut parts) {
            write(part, value);
        }
        for ((value, part), range) in (10 * round..).zip(&parts).zip(&ranges) {
            assert_eq!(part.byte_len(), range.len());
            assert_eq!(read_bytes(backend, part), vec![value; range.len()]);
            assert!(!part.in_use() && !ids.contains(&part.id()));
            ids.push(part.id());
        }
        // Only its own.
        let first = parts[0].writer();
        assert_matches!(
            first.write(17, &[9; 2]),
            Err(Error::Shape(_) | Error::Mismatch(_))
        );
        assert_matches!(
            first.write_with(0, 19, |_| panic!("called")),
            Err(Error::Shape(_) | Error::Mismatch(_))
        );
    }
    assert!(backend.largest_block() >= LEN);
}

/// What can't be a part is told from what is one's already, whether or not it is.
pub fn a_part_that_cannot_be_is_told_from_one_in_use<B: Blocks + ReadBack>(device: &Device<B>) {
    let block = block(device);
    #[expect(clippy::reversed_empty_ranges, reason = "refused")]
    let never = [
        0..0,
        8..16,
        112..LEN + 1,
        LEN..LEN + 16,
        32..16,
        16..usize::MAX,
    ];
    let refused = || {
        for range in &never {
            let got = B::take(&block, range.clone());
            assert_matches!(got, Err(Error::Mismatch(_)), "{range:?}");
        }
    };
    refused();
    let held = take::<B>(&block, 0..LEN);
    refused();
    in_use::<B>(&block, 112..LEN);
    drop(held);
    // Up to where the next may start.
    let held = take::<B>(&block, 16..34);
    for range in [0..17, 32..33, 32..48, 0..LEN] {
        in_use::<B>(&block, range);
    }
    let around = [0..16, 48..LEN].map(|range| take::<B>(&block, range));
    drop((held, around));
    assert_matches!(
        device.backend.block(usize::MAX),
        Err(Error::Backend(_) | Error::Operation(_) | Error::Shape(_))
    );
}

/// Tells threads to end once it is dropped, also by a failure.
struct Ends<'a>(&'a AtomicBool);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Threads fill pieces of one part at once, each waiting for the other inside its own, while others read the parts beside it.
pub fn pieces_of_a_part_written_at_once_all_stay<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let mut filled = take::<B>(&block, 48..82);
    let beside = [(1, 0..48), (2, 96..LEN)].map(|(value, range)| {
        let mut part = take::<B>(&block, range);
        write(&mut part, value);
        (value, part)
    });
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        for (value, part) in &beside {
            let done = &done;
            scope.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    assert_eq!(read_bytes(backend, part), vec![*value; part.byte_len()]);
                }
            });
        }
        let _ends = Ends(&done);
        for round in 0..20_u8 {
            // Not whole words.
            let pieces = [0..7, 7..34].map(|piece: Range<usize>| (piece, filled.writer()));
            let (one, two) = (mpsc::channel(), mpsc::channel());
            let met = [(one.0, two.1), (two.0, one.1)];
            let mut met = met.into_iter();
            let fills = pieces.map(|(piece, writer)| {
                let (here, there) = met.next().unwrap();
                scope.spawn(move || {
                    let value = round + u8::try_from(piece.start).unwrap();
                    writer.write_with(piece.start, piece.len(), |to| {
                        // The other may have given up on this one.
                        here.send(()).ok();
                        there.recv_timeout(SOON).map_err(|_| {
                            Error::Backend("the other piece isn't written meanwhile".into())
                        })?;
                        to.fill(value);
                        Ok(())
                    })
                })
            });
            for fill in fills {
                fill.join().unwrap().unwrap();
            }
            let want = [vec![round; 7], vec![round + 7; 27]].concat();
            assert_eq!(read_bytes(backend, &filled), want);
        }
    });
}

/// A part is loaded while the host reads the one before it, and while work waits for the one behind it.
pub fn loading_a_part_waits_for_no_use_of_another<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let [mut read, mut loaded, mut written] =
        [0..20, 32..52, 64..84].map(|range| take::<B>(&block, range));
    write(&mut read, 1);
    let queue = backend.new_queue().unwrap();
    let (begun, begins) = mpsc::channel();
    let (end, ends) = mpsc::channel::<()>();
    let (filled, fills) = mpsc::channel();
    thread::scope(|scope| {
        let writer = written.writer();
        let holding = scope.spawn(move || {
            writer.write_with(0, 20, |to| {
                begun.send(()).unwrap();
                ends.recv().unwrap();
                to.fill(3);
                Ok(())
            })
        });
        begins.recv().unwrap();
        // It reads the first, and can't write the last yet.
        let mut batch = queue.batch();
        (device.copy)(&mut batch, &read, &mut written).unwrap();
        let done = queue.commit(batch);
        let seen = backend.read_with(&read, |bytes| {
            let loaded = &mut loaded;
            scope.spawn(move || {
                write(loaded, 2);
                // Nobody listens once it has taken too long.
                drop(filled.send(read_bytes(backend, loaded)));
            });
            (bytes.to_vec(), fills.recv_timeout(SOON))
        });
        end.send(()).unwrap();
        let (seen, loaded) = seen.unwrap();
        assert_eq!(seen, [1; 20]);
        let loaded = loaded.expect("loaded while another part is read, and a third written");
        assert_eq!(loaded, [2; 20]);
        holding.join().unwrap().unwrap();
        done.wait_host().unwrap();
    });
    let written = read_bytes(backend, &written);
    assert!(written == [1; 20] || written == [3; 20], "{written:?}");
}

/// Bytes are nobody else's while a handle, a writer, a fill, a lease, a frozen handle, one behind it, or a command has them, and can
/// be taken once the last of those has gone.
pub fn bytes_are_given_again_once_nothing_uses_them<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let whole = || drop(take::<B>(&block, 0..LEN));
    // A writer, once its handle has gone.
    let mut part = take::<B>(&block, 32..64);
    let writer = part.writer();
    drop(part);
    in_use::<B>(&block, 48..64);
    drop(writer);
    whole();
    // A fill, and then a lease, once their slot has gone.
    let mut slot = Slot::over(0, take::<B>(&block, 32..50)).unwrap();
    let fill = Slot::assign(&mut slot, key(1), backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    drop(slot);
    in_use::<B>(&block, 32..33);
    fill.writer().write(0, &[5; 18]).unwrap();
    fill.finish(Ok(()));
    in_use::<B>(&block, 48..64);
    lease.loaded().wait_host().unwrap();
    assert_eq!(read_bytes(backend, lease.buffer()), [5; 18]);
    drop(lease);
    whole();
    // What is frozen of it, and what is put behind that.
    let frozen = freeze(backend, None, take::<B>(&block, 32..64), 20);
    in_use::<B>(&block, 48..64);
    let more = take::<B>(&block, 64..LEN);
    assert!(after(backend, &frozen, 4).is_none());
    drop(more);
    let next = after(backend, &frozen, 24).unwrap();
    in_use::<B>(&block, 64..LEN);
    let both = freeze(backend, Some(&frozen), next, 16);
    drop(frozen);
    in_use::<B>(&block, 32..33);
    in_use::<B>(&block, 64..LEN);
    drop(take::<B>(&block, 80..LEN));
    drop(both);
    whole();
    // A command recorded and dropped; and one that waits, and then runs.
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let from = upload_bytes(backend, &[7; 18]);
    let mut part = take::<B>(&block, 32..50);
    let mut batch = queue.batch();
    (device.copy)(&mut batch, &from, &mut part).unwrap();
    drop(part);
    in_use::<B>(&block, 48..64);
    drop(batch);
    whole();
    let (mut part, mut seen) = (take::<B>(&block, 32..50), take::<B>(&block, 0..18));
    let mut batch = queue.batch();
    batch.wait(&gate);
    (device.copy)(&mut batch, &from, &mut part).unwrap();
    (device.copy)(&mut batch, &part, &mut seen).unwrap();
    let done = queue.commit(batch);
    drop(part);
    in_use::<B>(&block, 48..64);
    let beside = take::<B>(&block, 64..LEN);
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(read_bytes(backend, &seen), [7; 18]);
    let part = take::<B>(&block, 32..64);
    drop((part, seen, beside));
    whole();
}

/// Bytes that many ask for at once go to one.
pub fn bytes_go_to_one_of_many<B: Blocks + ReadBack>(device: &Device<B>) {
    let block = block(device);
    for _ in 0..20 {
        let start = Barrier::new(6);
        let got = thread::scope(|scope| {
            // Each of them has byte 64.
            let asking: Vec<_> = (0..6)
                .map(|at| {
                    let (start, block) = (&start, &block);
                    scope.spawn(move || {
                        start.wait();
                        B::take(block, at % 5 * 16..65 + at)
                    })
                })
                .collect();
            let got = asking.into_iter().map(|asked| asked.join().unwrap());
            got.collect::<Vec<Result<B::Buffer>>>()
        });
        assert_eq!(got.iter().filter(|got| got.is_ok()).count(), 1);
        let others = got.iter().filter_map(|got| got.as_ref().err());
        assert!(others.into_iter().all(|e| matches!(e, Error::Pinned(_))));
    }
}

/// Threads that take parts of one block, fill them in pieces, copy them and let them go find in each what they put there.
pub fn threads_that_divide_a_block_keep_their_bytes<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let taken = thread::scope(|scope| {
        let threads: Vec<_> = (0..4_usize)
            .map(|thread| {
                let block = &block;
                scope.spawn(move || {
                    let queue = backend.new_queue().unwrap();
                    let mut taken = 0;
                    for round in 0..60 {
                        let start = (round * 5 + thread * 3) % 8 * 16;
                        let len = 1 + (round * 7 + thread * 11) % 40;
                        let range = start..(start + len).min(LEN);
                        let mut part = match B::take(block, range.clone()) {
                            Ok(part) => part,
                            Err(Error::Pinned(_)) => continue,
                            Err(error) => panic!("{range:?}: {error}"),
                        };
                        taken += 1;
                        let want: Vec<_> = range
                            .map(|at| u8::try_from((at * 3 + round + thread * 64) % 251).unwrap())
                            .collect();
                        let (one, two) = want.split_at(want.len() / 2);
                        let [first, second] = [part.writer(), part.writer()];
                        thread::scope(|scope| {
                            scope.spawn(move || first.write(0, one).unwrap());
                            second.write(one.len(), two).unwrap();
                        });
                        let mut copy = upload_bytes(backend, &vec![0; want.len()]);
                        let mut batch = queue.batch();
                        (device.copy)(&mut batch, &part, &mut copy).unwrap();
                        let done = queue.commit(batch);
                        assert_eq!(read_bytes(backend, &part), want);
                        drop(part);
                        done.wait_host().unwrap();
                        assert_eq!(read_bytes(backend, &copy), want);
                    }
                    taken
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum::<u32>()
    });
    assert!(taken >= 60, "{taken} parts");
    drop(take::<B>(&block, 0..LEN));
}

/// A part is there, and its neighbour's bytes are, once the block has gone.
pub fn parts_outlive_their_block<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let [mut one, mut two] = [0..16, 16..LEN].map(|range| take::<B>(&block, range));
    drop(block);
    write(&mut one, 1);
    write(&mut two, 2);
    drop(one);
    assert_eq!(read_bytes(backend, &two), [2; LEN - 16]);
}

/// A slot is made over a buffer that nothing uses, and no other; and what fills it knows of a lease whose slot has gone.
pub fn a_slot_is_given_only_a_buffer_that_nothing_uses<B: Blocks + ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let block = block(device);
    let mut part = take::<B>(&block, 0..18);
    let writer = part.writer();
    assert_matches!(Slot::<B>::over(0, part).map(drop), Err(Error::Pinned(_)));
    // It is refused, and gone once its writer has.
    in_use::<B>(&block, 0..16);
    drop(writer);
    let queue = backend.new_queue().unwrap();
    let mut part = take::<B>(&block, 0..18);
    let mut batch = queue.batch();
    let from = upload_bytes(backend, &[7; 18]);
    (device.copy)(&mut batch, &from, &mut part).unwrap();
    assert_matches!(Slot::<B>::over(0, part).map(drop), Err(Error::Pinned(_)));
    drop(batch);
    let mut slot = Slot::over(3, take::<B>(&block, 0..18)).unwrap();
    assert_eq!((slot.index(), slot.key()), (3, None));
    assert_matches!(Slot::lease(&slot).map(drop), Err(Error::Unassigned(index)) if index == slot.index());
    for expert in [1, 2] {
        let fill = Slot::assign(&mut slot, key(expert), backend).unwrap();
        assert!(!fill.is_leased());
        let lease = Slot::lease(&slot).unwrap();
        assert!(fill.is_leased());
        let value = u8::try_from(expert).unwrap();
        fill.writer().write(0, &[value; 18]).unwrap();
        fill.finish(Ok(()));
        assert_eq!(read_bytes(backend, lease.buffer()), [value; 18]);
    }
    let fill = Slot::assign(&mut slot, key(3), backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    assert_eq!(Arc::strong_count(&slot), 3);
    drop(slot);
    assert!(fill.is_leased());
    let again = lease.clone();
    drop(lease);
    assert!(fill.is_leased());
    drop(again);
    assert!(!fill.is_leased());
    drop(fill);
    drop(take::<B>(&block, 0..LEN));
}
