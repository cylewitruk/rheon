//! The engine thread: it owns the engine and runs one admitted request at a time, in order of arrival.

use std::{
    num::NonZeroUsize,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
    thread,
};

use rheon_chat::{Event, Format, Prepared, Report, run_prepared};
use rheon_sample::TokenEngine;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use crate::log::Log;

/// A request admitted to the queue, encoded and checked by a format of type `F`, waiting for the engine.
pub struct Job<F: Format> {
    /// The prepared request.
    pub prepared: Prepared<F>,
    /// How many choices to draw, one after another.
    pub n: u32,
    /// Where the choices go; closed if the client left.
    pub reply: oneshot::Sender<Result<Vec<Choice>, String>>,
}

/// One choice: its events in order and the runner's report.
pub struct Choice {
    /// The events.
    pub events: Vec<Event>,
    /// The report.
    pub report: Report,
}

/// Why a request wasn't admitted.
pub enum Refused {
    /// The queue is at its bound.
    Full,
    /// The engine has stopped.
    Stopped,
}

/// A job in the queue; in an unbounded queue, with its place in the waiting count, which it gives back when the engine takes it or
/// it is dropped unrun.
struct Waiting<F: Format> {
    job: Job<F>,
    _counted: Option<Counted>,
}

/// One request counted as waiting, until dropped.
struct Counted(Arc<AtomicUsize>);

impl Counted {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(count))
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The sending end of the queue: bounded, or not, with a count of the requests waiting in an unbounded one.
pub struct Queue<F: Format> {
    sender: Sender<F>,
    waiting: Arc<AtomicUsize>,
}

enum Sender<F: Format> {
    Bounded(mpsc::Sender<Waiting<F>>),
    Unbounded(mpsc::UnboundedSender<Waiting<F>>),
}

impl<F: Format> Queue<F> {
    /// Admits `job`, unless the queue is full or the engine stopped.
    pub fn admit(&self, job: Job<F>) -> Result<(), Refused> {
        match &self.sender {
            Sender::Bounded(queue) => {
                let place = queue.try_reserve().map_err(|error| match error {
                    mpsc::error::TrySendError::Full(()) => Refused::Full,
                    mpsc::error::TrySendError::Closed(()) => Refused::Stopped,
                })?;
                place.send(Waiting {
                    job,
                    _counted: None,
                });
                Ok(())
            }
            Sender::Unbounded(queue) => queue
                .send(Waiting {
                    job,
                    _counted: Some(Counted::new(&self.waiting)),
                })
                .map_err(|_| Refused::Stopped),
        }
    }

    /// How many requests wait for the engine: a bounded queue's occupied places, else the count.
    pub fn waiting(&self) -> usize {
        match &self.sender {
            Sender::Bounded(queue) => queue.max_capacity() - queue.capacity(),
            Sender::Unbounded(_) => self.waiting.load(Ordering::Acquire),
        }
    }
}

/// The receiving end of the queue.
pub struct Inbox<F: Format>(Receiver<F>);

enum Receiver<F: Format> {
    Bounded(mpsc::Receiver<Waiting<F>>),
    Unbounded(mpsc::UnboundedReceiver<Waiting<F>>),
}

impl<F: Format> Inbox<F> {
    /// The next job, no longer counted as waiting.
    fn next(&mut self) -> Option<Job<F>> {
        let waiting = match &mut self.0 {
            Receiver::Bounded(inbox) => inbox.blocking_recv(),
            Receiver::Unbounded(inbox) => inbox.blocking_recv(),
        };
        waiting.map(|waiting| waiting.job)
    }
}

/// A queue of at most `bound` waiting requests, or without a bound.
pub fn queue<F: Format>(bound: Option<NonZeroUsize>) -> (Queue<F>, Inbox<F>) {
    let waiting = Arc::new(AtomicUsize::new(0));
    let (sender, inbox) = if let Some(bound) = bound {
        let (sender, receiver) = mpsc::channel(bound.get());
        (Sender::Bounded(sender), Inbox(Receiver::Bounded(receiver)))
    } else {
        let (sender, receiver) = mpsc::unbounded_channel();
        (
            Sender::Unbounded(sender),
            Inbox(Receiver::Unbounded(receiver)),
        )
    };
    (Queue { sender, waiting }, inbox)
}

/// Whether the engine is starting, ready, or stopped.
#[derive(Debug, Default)]
pub struct Status(AtomicU8);

impl Status {
    const READY: u8 = 1;
    const STOPPED: u8 = 2;

    /// Whether the engine takes requests.
    pub fn ready(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::READY
    }

    /// Whether the engine has stopped.
    pub fn stopped(&self) -> bool {
        self.0.load(Ordering::Acquire) == Self::STOPPED
    }

    fn set(&self, to: u8) {
        self.0.store(to, Ordering::Release);
    }
}

/// Starts the engine thread: it makes the engine with `make`, then runs each admitted request with `format`. If the engine fails
/// to start or panics, it is marked stopped and the thread goes on taking jobs only to drop them, so a request admitted as it
/// stopped gets an answer (500) instead of waiting; the thread ends when every queue end is dropped.
pub fn spawn<F, E, M>(format: Arc<F>, make: M, mut inbox: Inbox<F>, status: Arc<Status>, log: Log)
where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, String> + Send + 'static,
{
    thread::spawn(move || {
        let served = panic::catch_unwind(AssertUnwindSafe(|| {
            let mut engine = make()?;
            status.set(Status::READY);
            while let Some(job) = inbox.next() {
                work(&*format, &mut engine, job);
            }
            Ok(())
        }));
        status.set(Status::STOPPED);
        let error = match served {
            Ok(Ok(())) => return,
            Ok(Err(error)) => error,
            Err(_) => "the engine panicked".to_owned(),
        };
        log.line(json!({"engine": "stopped", "error": error}));
        while let Some(job) = inbox.next() {
            drop(job);
        }
    });
}

/// Runs `job`'s choices one after another, unless its client left while it waited.
fn work<F: Format, E: TokenEngine>(format: &F, engine: &mut E, job: Job<F>) {
    if job.reply.is_closed() {
        return;
    }
    let mut choices = Vec::new();
    for choice in 0..job.n {
        let mut events = Vec::new();
        match run_prepared(format, engine, &job.prepared, choice, |event| {
            events.push(event);
        }) {
            Ok(report) => choices.push(Choice { events, report }),
            Err(error) => {
                let _ = job.reply.send(Err(error.to_string()));
                return;
            }
        }
    }
    let _ = job.reply.send(Ok(choices));
}
