//! Work that a batch has done on another device: what crosses, when, and what is left of it when something fails. The CPU's backend is both
//! devices, each its own.

use std::{
    assert_matches, io,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon_backend_cpu::{Backend, Batch, Buffer};
use rheon_core::{
    Backend as _, Batch as _, CacheRows, Completion as _, DeviceBuffer, Error, Queue as _, Result,
    Signal as _, prepare::Hold,
};
use rheon_devices::{Devices, Works as _};
use rheon_elsewhere::{Carry, Crossing, CrossingError, Sent, There, ThroughHost};
use rheon_layers::base::CopyRows as _;
use rheon_testing::{
    cause,
    device::{byte_desc, read_bytes, upload_bytes},
};
use rheon_topology::{Driver, Host};

type Writer = <Buffer as DeviceBuffer>::Writer;

type Between = Crossing<Backend, Backend>;

/// A model's backend, and the way from it to another device.
fn devices() -> (Arc<Backend>, Between) {
    let here = Arc::new(Backend::new());
    let crossing = Crossing::new(Arc::clone(&here), Arc::new(Backend::new())).unwrap();
    (here, crossing)
}

fn room(len: usize) -> Buffer {
    Backend::new().alloc(&byte_desc(len)).unwrap()
}

/// Records a copy of all of `from`.
fn copy(batch: &mut Batch, from: &Buffer, to: &mut Buffer) -> Result<()> {
    Backend::new().copy_rows(
        batch,
        from.byte_len(),
        &Sent::<Backend>::whole(from).rows,
        to,
    )
}

/// Has the device there send back what it was sent.
fn echo(there: There<'_, Backend>) -> Result<Vec<Buffer>> {
    for (from, to) in there.sent.iter().zip(there.out) {
        copy(there.batch, from, to)?;
    }
    Ok(Vec::new())
}

/// A failure that isn't the engine's.
fn failed() -> Error {
    Error::Io(io::ErrorKind::UnexpectedEof.into())
}

/// Whether `outcome` fails first as [`failed`] does.
fn is_failed(outcome: &Result<()>) -> bool {
    matches!(outcome, Err(error) if matches!(error.primary(), Error::Io(_)))
}

/// Waits for `so`, not forever.
fn until(so: impl Fn() -> bool) {
    let until = Instant::now() + Duration::from_secs(30);
    while !so() {
        assert!(Instant::now() < until, "it never is");
        thread::yield_now();
    }
}

/// Waits for `done`'s outcome, not forever.
fn ended(done: &<Backend as rheon_core::Backend>::Completion) -> Result<()> {
    until(|| done.poll().is_some());
    done.poll().unwrap_or(Err(Error::Abandoned))
}

/// Waits until no call of `crossing` is out: a little after its batch has ended.
fn idle(crossing: &Between) {
    until(|| crossing.is_idle());
}

/// Rows of a buffer cross, in the order given; what is made there comes back into what is named for it, and into new buffers; what is
/// recorded after sees all of it, and what is recorded meanwhile runs beside it.
#[test]
fn what_is_made_there_comes_back() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[1, 1, 2, 2, 3, 3]);
    let [mut out, mut after] = [0; 2].map(|_| room(4));
    let mut beside = room(6);
    let (release, held) = crossing.there().host_completion().unwrap();

    let mut batch = queue.batch();
    let rows = [2, 0].map(|start| CacheRows {
        buffer: &x,
        start,
        rows: 1,
    });
    let sent = Sent {
        width: 2,
        rows: rows.into(),
    };
    let there = |there: There<'_, Backend>| {
        there.batch.wait(&held);
        copy(there.batch, &there.sent[0], &mut there.out[0])?;
        let mut made = room(6);
        copy(there.batch, &there.sent[1], &mut made)?;
        Ok(vec![made])
    };
    let sends = [sent, Sent::whole(&x)];
    let (value, made) = crossing
        .cross(&mut batch, &sends, &mut [&mut out], there, |batch| {
            copy(batch, &x, &mut beside).map(|()| 7)
        })
        .unwrap();
    assert_eq!((value, made.len()), (7, 1));
    copy(&mut batch, &out, &mut after).unwrap();
    let done = queue.commit(batch);

    // Beside it, though the device there hasn't begun.
    until(|| read_bytes(&*here, &beside) == [1, 1, 2, 2, 3, 3]);
    assert!(done.poll().is_none());
    assert_eq!(read_bytes(&*here, &after), [0; 4]);

    release.complete(Ok(()));
    ended(&done).unwrap();
    assert_eq!(read_bytes(&*here, &after), [3, 3, 1, 1]);
    assert_eq!(read_bytes(&*here, &made[0]), [1, 1, 2, 2, 3, 3]);
    idle(&crossing);
    crossing.end().unwrap();
}

/// Batches run there in the order in which they are submitted, whichever was recorded first, and one that never is holds up nobody.
#[test]
fn calls_go_as_their_batches_are_submitted() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let sent = [1, 2, 3].map(|byte| upload_bytes(&*here, &[byte]));
    // Kept there, as a state is.
    let mut kept = room(1);
    let mut outs = [0; 3].map(|_| room(1));

    let batches = sent.iter().zip(&mut outs).map(|(sent, out)| {
        let mut batch = queue.batch();
        // What the call before left there comes back, and this call's is left.
        let there = |there: There<'_, Backend>| {
            copy(there.batch, &kept, &mut there.out[0])?;
            copy(there.batch, &there.sent[0], &mut kept)?;
            Ok(Vec::new())
        };
        let sends = [Sent::whole(sent)];
        crossing
            .cross(&mut batch, &sends, &mut [out], there, |_| Ok(()))
            .unwrap();
        batch
    });
    let [first, never, last] = batches.collect::<Vec<_>>().try_into().ok().unwrap();
    assert!(!crossing.is_idle());

    let last = queue.commit(last);
    let first = queue.commit(first);
    for done in [last, first] {
        ended(&done).unwrap();
    }
    assert_eq!(outs.map(|out| read_bytes(&*here, &out)), [[3], [0], [0]]);
    assert_eq!(read_bytes(&**crossing.there(), &kept), [1]);

    // One that is out is all that keeps it from ending.
    assert!(!crossing.is_idle());
    drop(never);
    idle(&crossing);
    crossing.end().unwrap();
}

/// A call that can't be recorded leaves the batch as it was, whether what is there fails, or what goes on here does, or panics.
#[test]
fn a_call_that_fails_as_it_is_recorded_is_taken_back() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[5]);
    let (mut out, mut beside) = (room(1), room(1));
    let mut batch = queue.batch();

    let got = crossing.cross(
        &mut batch,
        &[Sent::whole(&x)],
        &mut [&mut out],
        |there| echo(there).and_then(|_| Err(failed())),
        |_| Ok(()),
    );
    assert!(is_failed(&got.map(drop)));

    let got = crossing.cross(
        &mut batch,
        &[Sent::whole(&x)],
        &mut [&mut out],
        echo,
        |batch| {
            copy(batch, &x, &mut beside)?;
            Err::<(), _>(failed())
        },
    );
    assert!(is_failed(&got.map(drop)));

    let panics = panic::catch_unwind(AssertUnwindSafe(|| {
        crossing.cross(
            &mut batch,
            &[Sent::whole(&x)],
            &mut [&mut out],
            echo,
            |batch| -> Result<()> {
                copy(batch, &x, &mut beside)?;
                panic!("as it was told to")
            },
        )
    }));
    assert!(panics.is_err());

    // Nothing of any is left to run or to wait for.
    assert!(crossing.is_idle());
    ended(&queue.commit(batch)).unwrap();
    for buffer in [&out, &beside] {
        assert_eq!(read_bytes(&*here, buffer), [0]);
    }
    crossing.end().unwrap();
}

/// If what is before it in the batch fails, nothing is done there. If something there fails, or the device is lost, so does the batch, also
/// if it has failed already.
#[test]
fn a_failure_crosses() {
    let (here, crossing) = devices();
    let there = Arc::clone(crossing.there());
    let x = upload_bytes(&*here, &[5]);

    for (before, during) in [(true, false), (false, true), (true, true)] {
        let queue = here.new_queue().unwrap();
        let mut out = room(1);
        let mut kept = room(1);
        let (stops, waited) = here.host_completion().unwrap();
        let (breaks, held) = there.host_completion().unwrap();

        let (tell, stopped) = mpsc::channel();
        let mut batch = queue.batch();
        if before && !during {
            batch.wait(&waited);
        }
        let record = |there: There<'_, Backend>| {
            there.batch.wait(&held);
            copy(there.batch, &there.sent[0], &mut kept)?;
            echo(there)
        };
        crossing
            .cross(
                &mut batch,
                &[Sent::whole(&x)],
                &mut [&mut out],
                record,
                |batch| {
                    // Once it is out, and said as soon as it has.
                    if before && during {
                        batch.wait(&waited);
                        batch.hand_over(move |before, signal| {
                            tell.send(before).ok();
                            signal.complete(Ok(()));
                        });
                    }
                    Ok(())
                },
            )
            .unwrap();
        let done = queue.commit(batch);

        stops.complete(if before { Err(failed()) } else { Ok(()) });
        if during {
            if before {
                let told = stopped.recv_timeout(Duration::from_secs(30)).unwrap();
                assert!(is_failed(&told));
            }
            assert!(done.poll().is_none(), "it outlasts what is out");
            breaks.complete(Err(Error::device_lost(failed())));
        } else {
            breaks.complete(Ok(()));
        }
        let error = ended(&done).unwrap_err();
        assert_eq!(error.fault().is_some(), during, "{error}");
        assert_eq!(read_bytes(&*here, &out), [0]);
        assert_eq!(read_bytes(&*there, &kept), [0]);
        idle(&crossing);
    }

    // The way is still there.
    let mut out = room(1);
    let queue = here.new_queue().unwrap();
    let mut batch = queue.batch();
    crossing
        .cross(
            &mut batch,
            &[Sent::whole(&x)],
            &mut [&mut out],
            echo,
            |_| Ok(()),
        )
        .unwrap();
    ended(&queue.commit(batch)).unwrap();
    assert_eq!(read_bytes(&*here, &out), [5]);
}

/// A wait that fails while a call is out lets the batches behind go on: what they write where its rows were to go stays.
#[test]
fn what_comes_back_late_writes_over_nothing() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let [x, later] = [5, 9].map(|byte| upload_bytes(&*here, &[byte]));
    let mut out = room(1);
    let (fails, waited) = here.host_completion().unwrap();
    let (release, held) = crossing.there().host_completion().unwrap();

    let mut batch = queue.batch();
    let record = |there: There<'_, Backend>| {
        there.batch.wait(&held);
        echo(there)
    };
    let meanwhile = |batch: &mut Batch| {
        batch.wait(&waited);
        Ok(())
    };
    crossing
        .cross(
            &mut batch,
            &[Sent::whole(&x)],
            &mut [&mut out],
            record,
            meanwhile,
        )
        .unwrap();
    let first = queue.commit(batch);
    let mut batch = queue.batch();
    copy(&mut batch, &later, &mut out).unwrap();
    queue.commit(batch);

    fails.complete(Err(failed()));
    until(|| read_bytes(&*here, &out) == [9]);
    assert!(first.poll().is_none());

    release.complete(Ok(()));
    assert!(is_failed(&ended(&first)));
    idle(&crossing);
    assert_eq!(read_bytes(&*here, &out), [9]);
}

/// A call within a call, back to the first device, which waits for the outer one meanwhile.
#[test]
fn a_call_may_be_within_another() {
    let (here, crossing) = devices();
    let back = Crossing::<_, _>::new(Arc::clone(crossing.there()), Arc::clone(&here)).unwrap();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[5]);
    let mut out = room(1);

    let mut batch = queue.batch();
    let outer = |there: There<'_, Backend>| {
        let sends = [Sent::whole(&there.sent[0])];
        let mut into = there.out.iter_mut().collect::<Vec<_>>();
        let ((), made) = back.cross(there.batch, &sends, &mut into, echo, |_| Ok(()))?;
        Ok(made)
    };
    crossing
        .cross(
            &mut batch,
            &[Sent::whole(&x)],
            &mut [&mut out],
            outer,
            |_| Ok(()),
        )
        .unwrap();
    ended(&queue.commit(batch)).unwrap();
    assert_eq!(read_bytes(&*here, &out), [5]);
}

/// By the same way, the inner call would wait behind the outer one, which waits for it: it is refused.
#[test]
fn a_call_within_another_goes_another_way() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[5]);
    let (mut out, mut second) = (room(1), room(1));

    let mut batch = queue.batch();
    let again = |there: There<'_, Backend>| {
        let sends = [Sent::whole(&there.sent[0])];
        let inner = crossing.cross(there.batch, &sends, &mut [], echo, |_| Ok(()));
        inner.map(|((), made)| made)
    };
    let sends = [Sent::whole(&x)];
    let got = crossing.cross(&mut batch, &sends, &mut [&mut out], again, |_| Ok(()));
    let refused = got.map(drop).unwrap_err();
    assert_eq!(cause::<CrossingError>(&refused), &CrossingError::Within);

    // Nor from another thread, by a way between.
    let back = Crossing::<_, _>::new(Arc::clone(crossing.there()), Arc::clone(&here)).unwrap();
    let around = |there: There<'_, Backend>| {
        let sends = [Sent::whole(&there.sent[0])];
        let inner = back.cross(there.batch, &sends, &mut [], again, |_| Ok(()));
        inner.map(|((), made)| made)
    };
    let on_a_thread = |there: There<'_, Backend>| {
        thread::scope(|scope| scope.spawn(|| around(there)).join().unwrap())
    };
    let got = crossing.cross(&mut batch, &sends, &mut [&mut out], on_a_thread, |_| Ok(()));
    let refused = got.map(drop).unwrap_err();
    assert_eq!(cause::<CrossingError>(&refused), &CrossingError::Within);

    // Beside each other, two may go the same way.
    let beside = |batch: &mut Batch| {
        let into = &mut [&mut second];
        crossing
            .cross(batch, &sends, into, echo, |_| Ok(()))
            .map(drop)
    };
    crossing
        .cross(&mut batch, &sends, &mut [&mut out], echo, beside)
        .unwrap();
    ended(&queue.commit(batch)).unwrap();
    for out in [&out, &second] {
        assert_eq!(read_bytes(&*here, out), [5]);
    }
}

/// Carries as [`ThroughHost`] does, but holds up the carry of [`GATE`].
#[derive(Default)]
struct HeldUp(ThroughHost, usize);

/// Which carry waits, from 0, and whether it does now.
static GATE: Mutex<(usize, bool)> = Mutex::new((0, false));

fn gate() -> MutexGuard<'static, (usize, bool)> {
    GATE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Carry<Backend, Backend> for HeldUp {
    fn carry(&mut self, from: (&Backend, &Buffer), to: &Writer) -> Result<()> {
        let own = self.1;
        self.1 += 1;
        if gate().0 == own {
            gate().1 = true;
            until(|| !gate().1);
        }
        Carry::<Backend, Backend>::carry(&mut self.0, from, to)
    }
}

/// Opens the CPU.
#[derive(Clone)]
struct Cores;

impl Driver for Cores {
    const NAME: &'static str = "cores";
}

/// Says, as it ends, whether what carried had gone.
struct Asks(Arc<Mutex<Option<bool>>>);

/// Whether a [`HeldUp`] has gone.
static GONE: AtomicBool = AtomicBool::new(false);

impl Drop for HeldUp {
    fn drop(&mut self) {
        GONE.store(true, Ordering::Release);
    }
}

impl Hold for Asks {
    fn finish(self) -> Result<()> {
        let ended = GONE.load(Ordering::Acquire);
        let mut told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *told = Some(ended);
        Ok(())
    }
}

/// Devices that are let go of while rows are on their way, there or back, keep what they hold until the call has ended.
#[test]
fn devices_outlast_what_is_on_its_way() {
    let desk = Host::local("desk");
    let cores = desk.device("cores").driven_by(Cores).host_memory();
    for held_up in 0..2 {
        *gate() = (held_up, false);
        GONE.store(false, Ordering::Release);
        let here = Arc::new(Backend::new());
        let there = Arc::new(Backend::new());
        let crossing = Crossing::<_, _, HeldUp>::new(Arc::clone(&here), there).unwrap();
        let crossing = Arc::new(crossing);
        let x = upload_bytes(&*here, &[5]);
        let mut out = room(1);
        let queue = here.new_queue().unwrap();
        let mut batch = queue.batch();
        crossing
            .cross(
                &mut batch,
                &[Sent::whole(&x)],
                &mut [&mut out],
                echo,
                |_| Ok(()),
            )
            .unwrap();
        let done = queue.commit(batch);

        let (mut devices, told) = (Devices::new(), Arc::default());
        let asks = Asks(Arc::clone(&told));
        drop(devices.keeping(&cores.reference(), asks));
        devices.ends(cores.reference().id(), crossing);
        until(|| gate().1);
        drop(devices);
        thread::sleep(Duration::from_millis(5));
        assert_eq!(*told.lock().unwrap(), None);

        gate().1 = false;
        until(|| told.lock().unwrap().is_some());
        assert_eq!(*told.lock().unwrap(), Some(true));
        ended(&done).unwrap();
        assert_eq!(read_bytes(&*here, &out), [5]);
    }
}

/// One that is dropped does what it was given first.
#[test]
fn a_call_outlasts_its_crossing() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[5]);
    let mut out = room(1);

    let mut batch = queue.batch();
    crossing
        .cross(
            &mut batch,
            &[Sent::whole(&x)],
            &mut [&mut out],
            echo,
            |_| Ok(()),
        )
        .unwrap();
    drop(crossing);
    ended(&queue.commit(batch)).unwrap();
    assert_eq!(read_bytes(&*here, &out), [5]);
}

/// Rows that aren't there are refused, and leave nothing.
#[test]
fn rows_that_are_not_there_are_refused() {
    let (here, crossing) = devices();
    let queue = here.new_queue().unwrap();
    let x = upload_bytes(&*here, &[5]);
    let mut batch = queue.batch();
    for rows in [2, usize::MAX] {
        let sent = Sent {
            width: 2,
            rows: vec![CacheRows {
                buffer: &x,
                start: 0,
                rows,
            }],
        };
        let got = crossing.cross(&mut batch, &[sent], &mut [], echo, |_| Ok(()));
        assert_matches!(got.map(drop), Err(Error::Mismatch(_)));
    }
    assert!(crossing.is_idle());
}
