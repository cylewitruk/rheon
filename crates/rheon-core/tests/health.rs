//! Fault propagation across external implementations and host completions.

use std::{
    assert_matches,
    error::Error as StdError,
    io,
    sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    task::{Wake, Waker},
    thread,
};

use rheon_core::{
    Completion as _, Error, Faults, Signal as _,
    host::{Completion, Signal},
};

#[derive(Debug, thiserror::Error)]
#[error("device read")]
struct ReadFailure(#[source] io::Error);

/// Find the original error by walking the public source chain.
fn find<'a, E: StdError + 'static>(mut error: &'a (dyn StdError + 'static)) -> &'a E {
    loop {
        if let Some(cause) = error.downcast_ref() {
            return cause;
        }
        error = error.source().expect("missing source");
    }
}

#[test]
fn typed_sources_survive_multiple_waits_and_observers() {
    let (signal, done) = Signal::new();
    let error = Error::backend(ReadFailure(io::ErrorKind::BrokenPipe.into()));
    signal.complete(Err(error));
    let (next, dependent) = Signal::new();
    next.complete(done.wait_host());

    for completion in [&done, &dependent, &dependent.clone()] {
        let error = completion.wait_host().unwrap_err();
        assert!(error.fault().is_none());
        let cause = find::<ReadFailure>(&error);
        let io = find::<io::Error>(&error);
        assert!(std::ptr::eq(io, &raw const cause.0));
        assert_eq!(io.kind(), io::ErrorKind::BrokenPipe);
    }
}

/// Reentering the completion here checks that notification holds no slot lock.
struct Notify(Completion, mpsc::Sender<()>);

impl Wake for Notify {
    fn wake(self: Arc<Self>) {
        assert!(self.0.poll().is_some());
        self.1.send(()).unwrap();
    }
}

#[test]
fn registering_before_during_or_after_resolution_observes_one_fault() {
    for timing in 0..3 {
        let record = Faults::default();
        let view = record.health().clone();
        let (signal, done) = Signal::new();
        let (tx, rx) = mpsc::channel();
        let wake = Waker::from(Arc::new(Notify(done.clone(), tx)));
        let _subscription = view.subscribe(wake.clone());
        let fail = || signal.complete(Err(Error::WorkerLost));
        match timing {
            0 => {
                done.report_fault_to(&record);
                fail();
            }
            1 => thread::scope(|scope| {
                let start = Arc::new(Barrier::new(2));
                let other = Arc::clone(&start);
                scope.spawn(move || {
                    other.wait();
                    fail();
                });
                start.wait();
                done.report_fault_to(&record);
            }),
            _ => {
                fail();
                done.report_fault_to(&record);
            }
        }
        rx.try_recv().unwrap();
        let _late = view.subscribe(wake);
        rx.try_recv().unwrap();

        record.record(&Arc::new(Error::UnpinPanic));
        assert!(rx.try_recv().is_err());
        let retained = view.fault().unwrap();
        assert_matches!(retained.as_ref(), Error::WorkerLost);
        assert_matches!(view.check(), Err(Error::Faulted(cause)) if Arc::ptr_eq(&cause, retained));
    }
}

#[test]
fn equal_messages_do_not_determine_health() {
    let faults = Faults::default();
    let request = Error::backend(io::Error::other("gone"));
    let message = request.to_string();
    faults.observe::<()>(Err(request)).unwrap_err();
    faults.health().check().unwrap();

    let same = Error::backend(io::Error::other("gone"));
    let lost = same.followed_by(Error::device_lost(io::Error::other("gone")));
    assert_eq!(message, lost.to_string());
    let error = faults.observe::<()>(Err(lost)).unwrap_err();
    assert_matches!(error.primary(), Error::Operation(_));
    assert_matches!(
        faults.health().fault().map(AsRef::as_ref),
        Some(Error::DeviceLost(_))
    );
}

/// An observer that only counts deliveries.
#[derive(Default)]
struct Count(AtomicUsize);

impl Wake for Count {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn subscriptions_coalesce_and_cancel_without_waiting_for_a_fault() {
    let faults = Faults::default();
    let view = faults.health();
    let count = Arc::new(Count::default());
    let waker = Waker::from(Arc::clone(&count));

    let first = view.subscribe(waker.clone());
    let second = view.subscribe(waker.clone());
    assert_eq!(Arc::strong_count(&count), 3);
    drop(first);
    drop(second);
    assert_eq!(Arc::strong_count(&count), 2);

    let _one = view.subscribe(waker.clone());
    let _two = view.subscribe(waker);
    faults.record(&Arc::new(Error::WorkerLost));
    assert_eq!(count.0.load(Ordering::Relaxed), 1);
    assert_eq!(Arc::strong_count(&count), 1);
}

#[test]
fn observation_preserves_shared_errors_and_refusals() {
    let faults = Faults::default();
    let cause = Arc::new(Error::WorkerLost);
    let upstream = Error::Upstream(Arc::clone(&cause));
    let error = faults.observe::<()>(Err(upstream)).unwrap_err();
    assert_matches!(error, Error::Upstream(shared) if Arc::ptr_eq(&shared, &cause));
    let refusal = faults.observe(faults.health().check()).unwrap_err();
    assert_matches!(refusal, Error::Faulted(shared) if Arc::ptr_eq(&shared, &cause));
}

/// A misbehaving subscriber must not prevent the other wakes.
struct Panics;

impl Wake for Panics {
    fn wake(self: Arc<Self>) {
        panic!("observer failed")
    }
}

#[test]
fn one_panicking_observer_does_not_interrupt_completion_or_other_wakes() {
    let faults = Faults::default();
    let (signal, done) = Signal::new();
    done.report_fault_to(&faults);
    let view = faults.health();
    let _bad = view.subscribe(Waker::from(Arc::new(Panics)));
    let count = Arc::new(Count::default());
    let _other = view.subscribe(Waker::from(Arc::clone(&count)));

    signal.complete(Err(Error::WorkerLost));
    assert_matches!(done.poll(), Some(Err(_)));
    assert_eq!(count.0.load(Ordering::Relaxed), 1);
}
