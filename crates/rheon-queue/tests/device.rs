//! Exercise the in-order queue with a driver whose waits the test controls.

use std::{
    assert_matches,
    convert::Infallible,
    io, iter,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use rheon_core::{
    BatchId, Completion as _, Error, Result,
    host::{Completion, Signal},
};
use rheon_queue::{
    access::{self, Access, Claim, Use, User},
    device::{self, Health},
    grant::Claimed,
    worker::{Commits, Step},
};

/// Where the test driver fails.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Bind(&'static str),
    BindLoss(&'static str),
    Encode,
    Record,
    StreamError,
    EncodeAndEvent,
    EncodeAndRecord,
    EventError,
    EventPanic,
    EncodePanic,
    DropPanic,
    EncodeAndDropPanic,
    DoublePanic,
}

/// The stream and its events share a single gate and report when they start waiting.
#[derive(Clone)]
struct Driver {
    health: Arc<Health>,
    gate: Completion,
    waiting: mpsc::Sender<&'static str>,
    fault: Fault,
    /// Number of commands that reached the driver.
    encoded: Arc<AtomicUsize>,
}

/// A queue that pins a handle until its batch resolves.
type Queue = Commits<Write, Infallible, Arc<()>>;

impl Driver {
    /// Starts with the gate closed. The caller owns the signal that lets work finish.
    fn new(fault: Fault) -> (Arc<Self>, Signal, mpsc::Receiver<&'static str>) {
        let (signal, gate) = Signal::new();
        let (waiting, waits) = mpsc::channel();
        (
            Arc::new(Self {
                health: Arc::new(Health::default()),
                gate,
                waiting,
                fault,
                encoded: Arc::default(),
            }),
            signal,
            waits,
        )
    }

    /// Binds the same driver to the two queue threads.
    fn open(self: &Arc<Self>) -> Result<Queue> {
        device::spawn(Arc::clone(self), ["worker", "completer"])
    }
}

impl device::Stream for Driver {
    type Event = Self;

    fn health(&self) -> &Health {
        &self.health
    }

    fn bind(&self) -> Result<()> {
        match self.fault {
            Fault::Bind(name) => assert_ne!(thread::current().name(), Some(name)),
            Fault::BindLoss(name) if thread::current().name() == Some(name) => {
                return Err(Error::device_lost(io::Error::other("bind")));
            }
            _ => {}
        }
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.waiting.send("stream").map_err(|_| Error::Abandoned)?;
        self.gate.wait_host()?;
        if self.fault == Fault::StreamError {
            return Err(Error::backend(io::Error::other("stream")));
        }
        assert!(self.fault != Fault::DoublePanic);
        Ok(())
    }

    fn record(&self) -> Result<Self> {
        if self.fault == Fault::EncodeAndRecord {
            return Err(Error::device_lost(io::Error::other("record")));
        }
        if matches!(self.fault, Fault::Record | Fault::StreamError) {
            return Err(Error::backend(io::Error::other("record")));
        }
        Ok(self.clone())
    }
}

impl device::Event for Driver {
    fn health(&self) -> &Health {
        &self.health
    }

    fn synchronize(&self) -> Result<()> {
        self.waiting.send("event").map_err(|_| Error::Abandoned)?;
        self.gate.wait_host()?;
        match self.fault {
            Fault::EventError | Fault::EncodeAndEvent => {
                Err(Error::backend(io::Error::other("event")))
            }
            Fault::EventPanic => panic!("event"),
            _ => Ok(()),
        }
    }
}

/// A single byte on one device.
struct Byte {
    id: u64,
    access: Access,
    device: Arc<Health>,
    /// Whether releasing a command using this byte should panic.
    panic_on_release: bool,
}

impl Claimed for Byte {
    fn memory_id(&self) -> u64 {
        self.id
    }

    fn access(&self) -> &Access {
        &self.access
    }
    fn claim(&self, user: User, mode: Use) -> Claim {
        Claim {
            user,
            mode,
            bytes: 0..1,
        }
    }
}

/// Writes the whole allocation.
struct Write(Arc<Byte>);

impl Drop for Write {
    fn drop(&mut self) {
        assert!(!self.0.panic_on_release, "release");
    }
}

impl device::Command<Driver> for Write {
    type Memory = Byte;

    fn uses(&self) -> impl Iterator<Item = (u64, &Arc<Byte>, Use)> {
        iter::once((self.0.id, &self.0, Use::Write))
    }

    fn is_for(&self, stream: &Driver) -> bool {
        Arc::ptr_eq(&self.0.device, &stream.health)
    }

    fn encode(&self, stream: &Driver) -> Result<()> {
        let at = stream.encoded.fetch_add(1, Ordering::Relaxed);
        if stream.fault == Fault::EncodeAndEvent && at == 1 {
            return Err(Error::backend(io::Error::other("second command")));
        }
        match stream.fault {
            Fault::Encode | Fault::EncodeAndRecord => {
                Err(Error::backend(io::Error::other("encode")))
            }
            Fault::DoublePanic | Fault::EncodePanic | Fault::EncodeAndDropPanic => panic!("encode"),
            _ => Ok(()),
        }
    }
}

/// A byte whose allocation the test can track across a submission.
fn byte(driver: &Driver) -> Arc<Byte> {
    Arc::new(Byte {
        id: access::unique_id(),
        access: Access::default(),
        device: Arc::clone(&driver.health),
        panic_on_release: matches!(driver.fault, Fault::DropPanic | Fault::EncodeAndDropPanic),
    })
}

/// Fail a stalled wait without sleeping on the success path.
fn receive<T>(rx: &mpsc::Receiver<T>) -> T {
    rx.recv_timeout(Duration::from_secs(5))
        .expect("queue stalled")
}

/// Both device threads must release their stream before an idle queue returns from drop.
#[test]
fn idle_queue_releases_its_driver() {
    let (driver, gate, waits) = Driver::new(Fault::None);
    let stream = Arc::downgrade(&driver);
    let queue = driver.open().unwrap();
    let done = queue.commit(
        BatchId::unique(),
        vec![Step::Run(Write(byte(&driver)))],
        Arc::default(),
    );
    drop(driver);

    assert_eq!(receive(&waits), "event");
    gate.resolve(Ok(()));
    done.wait_host().unwrap();
    drop(queue);

    assert!(stream.upgrade().is_none());
}

/// Neither a panic nor driver loss while binding may strand the other thread.
#[test]
fn failed_binding_cannot_strand_the_other_thread() {
    for name in ["worker", "completer"] {
        let (driver, _gate, _waits) = Driver::new(Fault::Bind(name));
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || tx.send(driver.open().is_err()).unwrap());
        assert!(receive(&rx));

        let (driver, _gate, _waits) = Driver::new(Fault::BindLoss(name));
        assert!(driver.open().is_err());
        assert_matches!(
            driver.health.check().unwrap_err().primary(),
            Error::DeviceLost(_)
        );
    }
}

/// Even a rejected command may follow submitted work. Release the batch only after the wait.
#[test]
fn known_completion_releases_pins_and_orders_empty_batches() {
    for (fault, wait) in [
        (Fault::None, "event"),
        (Fault::Encode, "event"),
        (Fault::Record, "stream"),
        (Fault::EncodePanic, "stream"),
        (Fault::DropPanic, "event"),
        (Fault::EncodeAndDropPanic, "stream"),
    ] {
        let (driver, gate, waits) = Driver::new(fault);
        let queue = driver.open().unwrap();
        let memory = byte(&driver);
        let pin = Arc::new(());
        let done = queue.commit(
            BatchId::unique(),
            vec![Step::Run(Write(memory.clone()))],
            pin.clone(),
        );
        let next = queue.commit(BatchId::unique(), vec![], Arc::default());

        assert_eq!(receive(&waits), wait);
        assert!(done.poll().is_none() && next.poll().is_none());
        assert_eq!(Arc::strong_count(&pin), 2);

        gate.resolve(Ok(()));
        let result = done.wait_host();
        match fault {
            Fault::None => result.unwrap(),
            Fault::DropPanic | Fault::EncodeAndDropPanic => {
                let error = result.unwrap_err();
                assert_matches!(error.fault(), Some(Error::Integrity(_)));
                if fault == Fault::EncodeAndDropPanic {
                    assert_matches!(error.primary(), Error::Operation(_));
                } else {
                    assert_matches!(error.primary(), Error::Integrity(_));
                }
            }
            _ => assert!(result.unwrap_err().fault().is_none()),
        }
        next.wait_host().unwrap();
        driver.health.check().unwrap();
        assert_eq!(Arc::strong_count(&pin), 1);
        assert_eq!(Arc::strong_count(&memory), 1);
    }
}

/// An indeterminate wait keeps the part and batch pinned, but ends claims and interrupts dependent waits.
#[test]
fn unknown_completion_breaks_the_device_and_wakes_waiters() {
    for fault in [
        Fault::EventError,
        Fault::EventPanic,
        Fault::StreamError,
        Fault::DoublePanic,
    ] {
        let (driver, gate, waits) = Driver::new(fault);
        let queue = driver.open().unwrap();
        let memory = byte(&driver);
        let pin = Arc::new(());
        let done = queue.commit(
            BatchId::unique(),
            vec![Step::Run(Write(memory.clone()))],
            pin.clone(),
        );
        assert_eq!(
            receive(&waits),
            if matches!(fault, Fault::DoublePanic | Fault::StreamError) {
                "stream"
            } else {
                "event"
            }
        );

        // The second queue shares device health but has no dependency on the first batch.
        let other = driver.open().unwrap();
        let (_unresolved, wait) = Signal::new();
        let next_pin = Arc::new(());
        let next = other.commit(BatchId::unique(), vec![Step::Wait(wait)], next_pin.clone());
        let (tx, rx) = mpsc::channel();
        let held = memory.clone();
        let reader = thread::spawn(move || {
            let _host = held.access.hold(0..1, Use::Read);
            tx.send((held.device.check(), next.wait_host())).unwrap();
        });

        gate.resolve(Ok(()));
        assert_matches!(receive(&rx), (Err(_), Err(_)));
        reader.join().unwrap();
        let error = done.wait_host().unwrap_err();
        assert_matches!(error.fault(), Some(Error::DeviceLost(_)));
        if fault == Fault::StreamError {
            assert_matches!(error.primary(), Error::Operation(_));
        }
        let cause = driver.health.failure().wait_outcome().unwrap_err();
        assert_matches!(driver.health.submitting(), Err(Error::Upstream(e)) if Arc::ptr_eq(&e, &cause));
        assert_eq!(Arc::strong_count(&pin), 2);
        assert_eq!(Arc::strong_count(&next_pin), 1);
        assert!(Arc::strong_count(&memory) > 1);
    }
}

/// The first command's device failure precedes the second command's encoding failure.
#[test]
fn the_event_error_precedes_a_later_encoding_error() {
    let (driver, gate, waits) = Driver::new(Fault::EncodeAndEvent);
    let queue = driver.open().unwrap();
    let steps = [byte(&driver), byte(&driver)].map(|memory| Step::Run(Write(memory)));
    let done = queue.commit(BatchId::unique(), steps.into(), Arc::default());

    assert_eq!(receive(&waits), "event");
    assert_eq!(driver.encoded.load(Ordering::Relaxed), 2);
    assert!(done.poll().is_none());
    gate.resolve(Ok(()));

    let error = done.wait_outcome().unwrap_err();
    assert_matches!(error.primary(), Error::DeviceLost(_));
    assert!(Arc::ptr_eq(
        &error,
        &driver.health.failure().wait_outcome().unwrap_err()
    ));
}

/// Losing the device while recording must not hide the original encoding error.
#[test]
fn record_loss_preserves_encoding_failure() {
    let (driver, gate, waits) = Driver::new(Fault::EncodeAndRecord);
    let queue = driver.open().unwrap();
    let done = queue.commit(
        BatchId::unique(),
        vec![Step::Run(Write(byte(&driver)))],
        Arc::default(),
    );

    assert_eq!(receive(&waits), "stream");
    assert_matches!(driver.health.check(), Err(Error::Upstream(_)));
    gate.resolve(Ok(()));

    let error = done.wait_host().unwrap_err();
    assert_matches!(error.primary(), Error::Operation(_));
    assert_matches!(error.fault(), Some(Error::DeviceLost(_)));
}

/// Context and operation failures belong to the submitting batch, not other queues.
#[test]
fn only_device_loss_is_shared_across_queues() {
    for contextual in [false, true] {
        let health = Health::default();
        let lost = Arc::new(Error::device_lost(io::Error::other("record")));
        let error = Error::Abandoned.followed_by(Error::Upstream(lost.clone()));
        let local = health.observe(if contextual { error.at_layer(1) } else { error });
        assert_matches!(local.primary(), Error::Abandoned);
        assert_matches!(local.fault(), Some(Error::DeviceLost(_)));

        let shared = health.failure().wait_outcome().unwrap_err();
        assert_matches!(&*shared, Error::DeviceLost(_));
        if !contextual {
            assert!(Arc::ptr_eq(&shared, &lost));
        }

        let rejected = health.observe(health.check().unwrap_err());
        assert_matches!(rejected, Error::Upstream(e) if Arc::ptr_eq(&e, &shared));

        // A late driver report must not overwrite the original shared cause.
        let _ = health.fail(Error::Busy);
        assert_matches!(health.check(), Err(Error::Upstream(e)) if Arc::ptr_eq(&e, &shared));
    }
}

/// A foreign allocation must reject the entire part before its first command reaches the driver.
#[test]
fn a_mixed_device_part_is_rejected_before_submission() {
    let (driver, gate, waits) = Driver::new(Fault::None);
    let (foreign, _, _) = Driver::new(Fault::None);
    let queue = driver.open().unwrap();
    let steps = [byte(&driver), byte(&foreign)].map(|memory| Step::Run(Write(memory)));
    gate.resolve(Ok(()));

    let done = queue.commit(BatchId::unique(), steps.into(), Arc::default());
    assert!(done.wait_host().is_err());
    assert_eq!(driver.encoded.load(Ordering::Relaxed), 0);
    assert_matches!(waits.try_recv(), Err(mpsc::TryRecvError::Empty));
    driver.health.check().unwrap();
}
