//! Batches that hand over in between: to whom, when, and how they end.

use std::{
    assert_matches, io,
    sync::{
        Arc,
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Batch as _, Completion as _, Error, Queue as _, ReadBack, Result, Signal as _,
};

use super::Device;
use crate::device::{byte_desc as desc, read_bytes, upload_bytes};

/// Longer than anything here takes.
const PATIENCE: Duration = Duration::from_secs(30);

/// What a hand-over was told, and the signal it was given.
type Told<B> = (Result<()>, <B as Backend>::Signal);

/// Has `batch` hand over to a channel. Returns the channel, and what the batch may wait for.
fn hand_over<B: Backend>(batch: &mut B::Batch) -> (Receiver<Told<B>>, B::Completion) {
    let (tell, told) = mpsc::channel();
    let done = batch.hand_over(move |before, signal| {
        tell.send((before, signal)).ok();
    });
    (told, done)
}

/// Waits until `buffer`, which work under way writes, holds `bytes`.
fn holds<B: ReadBack>(backend: &B, buffer: &B::Buffer, bytes: &[u8]) {
    let until = Instant::now() + PATIENCE;
    while read_bytes(backend, buffer) != bytes {
        assert!(Instant::now() < until, "never written");
        thread::yield_now();
    }
}

/// Waits for `done`'s outcome, not forever.
#[expect(clippy::unwrap_in_result, reason = "a test that waits in vain fails")]
fn ended<B: Backend>(done: &B::Completion) -> Result<()> {
    let (tell, told) = mpsc::channel();
    done.then(move |outcome| {
        tell.send(outcome).ok();
    });
    told.recv_timeout(PATIENCE).expect("it ends")
}

/// A failure that isn't the engine's.
fn failed() -> Error {
    Error::Io(io::ErrorKind::UnexpectedEof.into())
}

/// Whether `outcome` fails first as [`failed`] does.
fn is_failed(outcome: &Result<()>) -> bool {
    matches!(outcome, Err(error) if matches!(error.primary(), Error::Io(_)))
}

/// What is before a hand-over has finished when it's told, what is after goes on beside it, and what is after a wait for it comes
/// once its signal has resolved.
pub fn a_batch_goes_on_beside_what_it_handed_over<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let [one, two, three] = [1, 2, 3].map(|byte| upload_bytes(backend, &[byte]));
    let [mut before, mut beside, mut after] = [0; 3].map(|_| backend.alloc(&desc(1)).unwrap());
    let (read, loaded) = backend.host_completion().unwrap();

    let mut batch = queue.batch();
    batch.wait(&loaded);
    (device.copy)(&mut batch, &one, &mut before).unwrap();
    let (told, there) = hand_over::<B>(&mut batch);
    (device.copy)(&mut batch, &two, &mut beside).unwrap();
    batch.wait(&there);
    (device.copy)(&mut batch, &three, &mut after).unwrap();
    let done = queue.commit(batch);

    // Nothing is handed over before what the batch waited for.
    assert_matches!(
        told.recv_timeout(Duration::from_millis(20)).map(drop),
        Err(RecvTimeoutError::Timeout)
    );
    read.complete(Ok(()));
    let (outcome, signal) = told.recv_timeout(PATIENCE).unwrap();
    outcome.unwrap();
    assert_eq!(read_bytes(backend, &before), [1]);

    holds(backend, &beside, &[2]);
    assert!(done.poll().is_none());
    assert_eq!(read_bytes(backend, &after), [0]);

    signal.complete(Ok(()));
    ended::<B>(&done).unwrap();
    assert_eq!(read_bytes(backend, &after), [3]);
}

/// A batch resolves after what it handed over to, though nothing waits for that, keeps what it holds until then, and fails if that
/// did. A batch behind it runs meanwhile, and resolves after it.
pub fn a_batch_outlasts_what_it_handed_over<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let one = upload_bytes(backend, &[1]);
    for fails in [false, true] {
        let queue = backend.new_queue().unwrap();
        let mut out = backend.alloc(&desc(1)).unwrap();
        let kept = Arc::new(());

        let mut batch = queue.batch();
        batch.keep(Arc::clone(&kept));
        let (told, _) = hand_over::<B>(&mut batch);
        let done = queue.commit(batch);
        let mut behind = queue.batch();
        (device.copy)(&mut behind, &one, &mut out).unwrap();
        let next = queue.commit(behind);
        drop(queue);

        let (outcome, signal) = told.recv_timeout(PATIENCE).unwrap();
        outcome.unwrap();
        holds(backend, &out, &[1]);
        assert!(done.poll().is_none() && next.poll().is_none());
        assert_eq!(Arc::strong_count(&kept), 2);

        signal.complete(if fails { Err(failed()) } else { Ok(()) });
        let outcome = ended::<B>(&done);
        assert!(if fails {
            is_failed(&outcome)
        } else {
            outcome.is_ok()
        });
        ended::<B>(&next).unwrap();
        assert_eq!(Arc::strong_count(&kept), 1);
    }
}

/// A failure before a hand-over is told to it, and to every later one; the batch still resolves after them.
pub fn a_failure_is_told_to_all_that_is_not_handed_over_yet<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let one = upload_bytes(backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let mut batch = queue.batch();
    let (before, _) = hand_over::<B>(&mut batch);
    batch.wait(&loaded);
    let (first, there) = hand_over::<B>(&mut batch);
    batch.wait(&there);
    (device.copy)(&mut batch, &one, &mut out).unwrap();
    let (second, _) = hand_over::<B>(&mut batch);
    let done = queue.commit(batch);

    let (outcome, handed) = before.recv_timeout(PATIENCE).unwrap();
    outcome.unwrap();
    read.complete(Err(failed()));
    for told in [first, second] {
        let (outcome, signal) = told.recv_timeout(PATIENCE).unwrap();
        assert!(is_failed(&outcome), "{outcome:?}");
        assert!(done.poll().is_none());
        // What it fails with itself comes after what it was told.
        signal.complete(Err(Error::Unassigned(0)));
    }

    // The one that was handed over before the failure is still out.
    assert!(done.poll().is_none());
    handed.complete(Ok(()));
    let outcome = ended::<B>(&done);
    assert!(is_failed(&outcome), "{outcome:?}");
    assert_eq!(read_bytes(backend, &out), [0]);
}

/// Two are out at once, whichever ends first; or the second only once the first has ended, if the batch waits for that.
pub fn a_batch_hands_over_twice<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let one = upload_bytes(backend, &[1]);

    for reversed in [false, true] {
        let mut out = backend.alloc(&desc(1)).unwrap();
        let mut batch = queue.batch();
        let (first, one_there) = hand_over::<B>(&mut batch);
        let (second, two_there) = hand_over::<B>(&mut batch);
        batch.wait(&one_there);
        batch.wait(&two_there);
        (device.copy)(&mut batch, &one, &mut out).unwrap();
        let done = queue.commit(batch);

        let mut signals = [first, second].map(|told| told.recv_timeout(PATIENCE).unwrap().1);
        if reversed {
            signals.reverse();
        }
        let [sooner, later] = signals;
        sooner.complete(Ok(()));
        assert!(done.poll().is_none());
        assert_eq!(read_bytes(backend, &out), [0]);
        later.complete(Ok(()));
        ended::<B>(&done).unwrap();
        assert_eq!(read_bytes(backend, &out), [1]);
    }

    let mut batch = queue.batch();
    let (first, there) = hand_over::<B>(&mut batch);
    batch.wait(&there);
    let (second, _) = hand_over::<B>(&mut batch);
    let done = queue.commit(batch);
    let (_, signal) = first.recv_timeout(PATIENCE).unwrap();
    assert_matches!(
        second.recv_timeout(Duration::from_millis(20)).map(drop),
        Err(RecvTimeoutError::Timeout)
    );
    signal.complete(Ok(()));
    let (_, signal) = second.recv_timeout(PATIENCE).unwrap();
    signal.complete(Ok(()));
    ended::<B>(&done).unwrap();
}

/// One that fails while the batch waits for something else stops it there, though that never comes.
pub fn a_failed_hand_over_ends_other_waits<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let (_never, pending) = backend.host_completion().unwrap();

    let mut batch = queue.batch();
    let (told, _) = hand_over::<B>(&mut batch);
    batch.wait(&pending);
    let done = queue.commit(batch);
    let (_, signal) = told.recv_timeout(PATIENCE).unwrap();
    signal.complete(Err(failed()));
    let outcome = ended::<B>(&done);
    assert!(is_failed(&outcome), "{outcome:?}");
}

/// A batch that has failed otherwise still outlasts what it handed over to, and a device that is lost there shows.
pub fn a_failed_batch_outlasts_what_it_handed_over<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();
    let kept = Arc::new(());

    let mut batch = queue.batch();
    batch.keep(Arc::clone(&kept));
    let (told, _) = hand_over::<B>(&mut batch);
    batch.wait(&loaded);
    let done = queue.commit(batch);
    // Runs once the worker has given the first up.
    let behind = {
        let mut batch = queue.batch();
        let (told, _) = hand_over::<B>(&mut batch);
        queue.commit(batch);
        told
    };
    let (_, signal) = told.recv_timeout(PATIENCE).unwrap();
    read.complete(Err(failed()));
    drop(behind.recv_timeout(PATIENCE).unwrap());
    assert!(done.poll().is_none());
    assert_eq!(Arc::strong_count(&kept), 2);

    signal.complete(Err(Error::device_lost(failed())));
    let error = ended::<B>(&done).unwrap_err();
    assert_matches!(error.fault(), Some(Error::DeviceLost(_)));
    assert_eq!(Arc::strong_count(&kept), 1);
}

/// What is handed over to and drops its signal, or panics, fails the batch; the queue goes on.
pub fn a_hand_over_given_up_fails_its_batch<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();

    let mut batch = queue.batch();
    let there = batch.hand_over(|_, signal| drop(signal));
    let done = queue.commit(batch);
    assert_matches!(ended::<B>(&done), Err(error) if matches!(error.primary(), Error::Abandoned));
    assert_matches!(there.poll(), Some(Err(_)));

    let mut batch = queue.batch();
    batch.hand_over(|_, _| panic!("test hand-over"));
    let (told, _) = hand_over::<B>(&mut batch);
    let done = queue.commit(batch);
    let (outcome, signal) = told.recv_timeout(PATIENCE).unwrap();
    assert_matches!(outcome, Err(_));
    signal.complete(Ok(()));
    assert_matches!(ended::<B>(&done), Err(error) if matches!(error.primary(), Error::Operation(_)));

    ended::<B>(&queue.commit(queue.batch())).unwrap();
}

/// A hand-over that is taken back, or whose batch is dropped, never happens: what it was to is dropped, and its completion fails.
pub fn a_hand_over_taken_back_never_happens<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut taken = None;
    let recorded = batch.atomically(|batch| {
        taken = Some(hand_over::<B>(batch));
        Err::<(), _>(Error::Unassigned(0))
    });
    assert_matches!(recorded, Err(Error::Unassigned(0)));
    ended::<B>(&queue.commit(batch)).unwrap();

    let mut batch = queue.batch();
    let dropped = hand_over::<B>(&mut batch);
    drop(batch);
    for (told, there) in [taken.unwrap(), dropped] {
        assert_matches!(
            told.recv_timeout(PATIENCE).map(drop),
            Err(RecvTimeoutError::Disconnected)
        );
        assert_matches!(there.poll(), Some(Err(error)) if matches!(error.primary(), Error::Abandoned));
    }
}

/// Whoever asks a completion for its outcome is told once: when it has one, or at once.
pub fn a_completion_tells_its_outcome_once<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    for fails in [false, true] {
        let (signal, done) = backend.host_completion().unwrap();
        let (tell, told) = mpsc::channel();
        let ask = || {
            let (tell, again) = (tell.clone(), done.clone());
            // The outcome is there, and nothing is locked.
            done.then(move |outcome| tell.send((outcome, again.poll())).unwrap());
        };
        // One that panics keeps the outcome from nobody.
        done.then(|_| panic!("test observer"));
        ask();
        assert_matches!(told.try_recv(), Err(_));
        signal.complete(if fails { Err(failed()) } else { Ok(()) });
        ask();
        drop(tell);
        let all: Vec<_> = told.iter().collect();
        assert_eq!(all.len(), 2);
        for (outcome, polled) in all {
            for outcome in [outcome, polled.unwrap()] {
                assert!(if fails {
                    is_failed(&outcome)
                } else {
                    outcome.is_ok()
                });
            }
        }
    }
}
