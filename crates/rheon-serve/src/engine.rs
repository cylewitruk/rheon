//! The engine thread: it owns the engine and runs one admitted request at a time, in order of arrival.

use std::{
    fmt::Write as _,
    num::NonZeroUsize,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::Wake,
    thread,
    time::{Duration, Instant},
};

use rheon_chat::{Error, Event, Finish, Format, Listen, Prepared, Report, run_prepared};
use rheon_core::{Error as ExecutionError, Health, error::Cause};
use rheon_sample::{Pick, TokenEngine};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::{
    runtime::{self, Runtime},
    sync::{Notify, mpsc, oneshot},
    time,
};

use crate::{log::Log, progress::Progress};

/// A request admitted to the queue, encoded and checked by a format of type `F`, waiting for the engine.
pub struct Job<F: Format> {
    /// The prepared request.
    pub prepared: Prepared<F>,
    /// How many choices to draw, one after another.
    pub n: u32,
    /// Whether picks of visible text are sent, for their log probabilities.
    pub logprobs: bool,
    /// Where the choices go as they are made: a bounded buffer, closed if the client left.
    pub out: mpsc::Sender<Out>,
    /// Where how the request ended goes, once everything else is sent.
    pub done: oneshot::Sender<Ended>,
    /// Set when the client leaves; the engine sets it too when the send budget runs out.
    pub stop: Arc<Stop>,
    /// What the engine has done of it so far, for its telemetry.
    pub progress: Arc<Progress>,
    /// The request's id, if traces are written: the engine writes its own line for the request once it has run it.
    pub traced: Option<String>,
}

/// A request's stop flag, and whether the engine set it for want of budget: known to the request's connection as soon as the engine
/// sets it.
#[derive(Debug, Default)]
pub struct Stop {
    flag: AtomicBool,
    spent: AtomicBool,
}

impl Stop {
    /// The flag the engine reads.
    pub const fn flag(&self) -> &AtomicBool {
        &self.flag
    }

    /// Sets the flag.
    pub fn set(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Whether the flag is set.
    pub fn is_set(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Sets the flag as the budget ran out.
    pub fn spend(&self) {
        self.spent.store(true, Ordering::Release);
        self.set();
    }

    /// Whether the budget ran out.
    pub fn spent(&self) -> bool {
        self.spent.load(Ordering::Acquire)
    }
}

/// What a request's choices give, in order.
pub enum Out {
    /// An event of a choice.
    Event(u32, Event),
    /// A pick of a choice that the reader settled as visible text.
    Text(u32, Pick),
    /// A choice ended, as its report says.
    Ended(u32, Box<Report>),
}

/// How a request ended.
#[derive(Debug)]
pub enum Ended {
    /// Every choice was run and sent.
    Done,
    /// The engine failed.
    Failed(Error),
    /// Its client left.
    Cancelled,
    /// Its client didn't read within the send budget.
    OutOfBudget,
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
    /// Shutdown is independent of closing admission after a fault.
    _owner: oneshot::Sender<()>,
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
pub struct Inbox<F: Format> {
    receiver: Receiver<F>,
    shutdown: oneshot::Receiver<()>,
}

enum Receiver<F: Format> {
    Bounded(mpsc::Receiver<Waiting<F>>),
    Unbounded(mpsc::UnboundedReceiver<Waiting<F>>),
}

impl<F: Format> Inbox<F> {
    /// The next job, no longer counted as waiting.
    async fn next(&mut self) -> Option<Job<F>> {
        let waiting = match &mut self.receiver {
            Receiver::Bounded(inbox) => inbox.recv().await,
            Receiver::Unbounded(inbox) => inbox.recv().await,
        };
        waiting.map(|waiting| waiting.job)
    }
}

/// A queue of at most `bound` waiting requests, or without a bound.
pub fn queue<F: Format>(bound: Option<NonZeroUsize>) -> (Queue<F>, Inbox<F>) {
    let waiting = Arc::new(AtomicUsize::new(0));
    let (sender, receiver) = if let Some(bound) = bound {
        let (sender, receiver) = mpsc::channel(bound.get());
        (Sender::Bounded(sender), Receiver::Bounded(receiver))
    } else {
        let (sender, receiver) = mpsc::unbounded_channel();
        (Sender::Unbounded(sender), Receiver::Unbounded(receiver))
    };
    let (owner, shutdown) = oneshot::channel();
    (
        Queue {
            sender,
            waiting,
            _owner: owner,
        },
        Inbox { receiver, shutdown },
    )
}

/// The current state of the engine thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum State {
    /// Construction is still running.
    Starting,
    /// The engine can take work.
    Ready,
    /// The owner can inspect the engine but inference has stopped.
    Faulted,
    /// The engine is gone or construction failed.
    Stopped,
}

/// Local inspection without ownership of the engine or its request queue.
#[derive(Debug, Default)]
pub struct Inspection {
    /// Bound once after construction and subscription.
    health: OnceLock<Health>,
    /// Set when the worker exits, including a panic during construction or inference.
    stopped: AtomicBool,
}

impl Inspection {
    /// The current lifecycle state, reading faults directly from the engine.
    pub fn state(&self) -> State {
        if self.stopped.load(Ordering::Acquire) {
            return State::Stopped;
        }
        match self.health.get() {
            None => State::Starting,
            Some(health) if health.fault().is_some() => State::Faulted,
            Some(_) => State::Ready,
        }
    }

    /// The first permanent execution failure, available even after shutdown.
    pub fn fault(&self) -> Option<&Arc<ExecutionError>> {
        self.health.get()?.fault()
    }
}

/// Wakes only the engine thread, independently of the bounded request queue.
#[derive(Default)]
struct Alert(Notify);

impl Wake for Alert {
    fn wake(self: Arc<Self>) {
        self.0.notify_one();
    }
}

/// Start the engine on its owning thread. Neither the engine nor its peer hook
/// runs on a completion producer or HTTP task.
pub fn spawn<F, E, M>(
    format: Arc<F>,
    make: M,
    mut inbox: Inbox<F>,
    status: Arc<Inspection>,
    (log, traces): (Log, Option<Log>),
    budget: Option<Duration>,
    on_fault: impl FnOnce(&mut E) + Send + 'static,
) where
    F: Format + Send + Sync + 'static,
    F::Limits: Send + 'static,
    E: TokenEngine + 'static,
    M: FnOnce() -> Result<E, Cause> + Send + 'static,
{
    thread::spawn(move || {
        let served = panic::catch_unwind(AssertUnwindSafe(|| {
            let runtime = runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .map_err(Cause::new)?;
            let mut engine = make()?;
            let health = engine.health().clone();
            let alert = Arc::new(Alert::default());
            let _subscription = health.subscribe(Arc::clone(&alert).into());
            status.health.set(health.clone()).expect("one engine");

            let mut served = 0;
            while health.fault().is_none() {
                let next = runtime.block_on(async {
                    tokio::select! {
                        () = alert.0.notified() => None,
                        job = inbox.next() => job,
                    }
                });
                let Some(job) = next else { break };
                if let Err(error) = health.check() {
                    let _ = job.done.send(Ended::Failed(error.into()));
                    break;
                }
                work(
                    &*format,
                    &mut engine,
                    job,
                    (&runtime, &alert.0),
                    budget,
                    (traces.as_ref(), &mut served),
                );
            }

            // Queue closure can win the race with the wake. Drain admitted
            // work before any potentially blocking peer shutdown.
            if let Some(cause) = health.fault() {
                match &mut inbox.receiver {
                    Receiver::Bounded(receiver) => receiver.close(),
                    Receiver::Unbounded(receiver) => receiver.close(),
                }
                while let Some(job) = runtime.block_on(inbox.next()) {
                    let refusal = ExecutionError::Faulted(Arc::clone(cause));
                    let _ = job.done.send(Ended::Failed(refusal.into()));
                }
                log.line(json!({"engine": "faulted"}));
                on_fault(&mut engine);
                let _ = inbox.shutdown.blocking_recv();
            }
            Ok::<_, Cause>(())
        }));
        status.stopped.store(true, Ordering::Release);
        let error = match served {
            Ok(Ok(())) => return,
            Ok(Err(error)) => error.to_string(),
            Err(_) => "the engine panicked".to_owned(),
        };
        log.line(json!({"engine": "stopped", "error": error}));
    });
}

/// Run admitted choices in order, retaining the typed failure through delivery.
fn work<F: Format, E: TokenEngine>(
    format: &F,
    engine: &mut E,
    job: Job<F>,
    (runtime, alert): (&Runtime, &Notify),
    budget: Option<Duration>,
    (traces, served): (Option<&Log>, &mut u64),
) {
    if job.out.is_closed() || job.stop.is_set() {
        let _ = job.done.send(Ended::Cancelled);
        return;
    }
    let mut line = (traces.zip(job.traced.as_deref())).map(|(traces, id)| {
        let line = traced(id, *served, &job.prepared);
        (traces, line)
    });
    *served += 1;
    let mut sink = Sink {
        out: &job.out,
        stop: &job.stop,
        runtime,
        alert,
        budget,
        blocked: Duration::ZERO,
        logprobs: job.logprobs,
        choice: 0,
        progress: &job.progress,
    };
    let mut ended = Ended::Done;
    for choice in 0..job.n {
        sink.choice = choice;
        let running = job.progress.start();
        let run = run_prepared(
            format,
            engine,
            &job.prepared,
            choice,
            job.stop.flag(),
            &mut sink,
        );
        running.end(run.as_ref().ok().map(|report| report.finish));
        match run {
            Ok(report) if report.finish == Finish::Cancelled => {
                ran(&mut line, &report);
                ended = Ended::Cancelled;
                break;
            }
            Ok(report) => {
                ran(&mut line, &report);
                sink.send(Out::Ended(choice, Box::new(report)));
            }
            Err(error) => {
                ended = Ended::Failed(error);
                break;
            }
        }
        if job.stop.is_set() {
            ended = Ended::Cancelled;
            break;
        }
    }
    if matches!(ended, Ended::Cancelled) {
        if let Err(error) = engine.health().check() {
            ended = Ended::Failed(error.into());
        } else if job.stop.spent() {
            ended = Ended::OutOfBudget;
        }
    }
    if let Some((traces, mut line)) = line {
        if matches!(ended, Ended::Failed(_)) {
            line["failed"] = json!(true);
        }
        traces.line(line);
    }
    let _ = job.done.send(ended);
}

/// The engine's trace line of the request `id`, the `served`th it runs, before its choices: its prompt's digest and its seed.
fn traced<F: Format>(id: &str, served: u64, prepared: &Prepared<F>) -> Value {
    let mut digest = Sha256::new();
    for id in &prepared.encoded().ids {
        digest.update(id.to_le_bytes());
    }
    let digest = digest
        .finalize()
        .iter()
        .fold(String::new(), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        });
    let seed = prepared.request().choosing.seed.map(u64::cast_signed);
    json!({"id": id, "served": served, "prompt_sha256": digest, "seed": seed, "replies": [], "stopped_at": null})
}

/// Adds a choice that `report` ran to the trace `line`, if one is written: its ids and how it finished, and where its read stopped.
fn ran(line: &mut Option<(&Log, Value)>, report: &Report) {
    let Some((_, line)) = line else {
        return;
    };
    let reply = json!({"ids": report.reply, "finish": format!("{:?}", report.finish), "reused": report.reused,
        "again": report.again});
    if let Some(replies) = line["replies"].as_array_mut() {
        replies.push(reply);
    }
    if let Some(at) = report.stopped_at {
        line["stopped_at"] = json!(at);
    }
}

/// Sends what a run gives to its request's buffer, waiting for room within the send budget; once the client has left or the budget
/// is spent, it sets the stop flag and sends nothing more.
struct Sink<'a> {
    out: &'a mpsc::Sender<Out>,
    stop: &'a Stop,
    runtime: &'a Runtime,
    /// Interrupt backpressure if retired work faults the engine.
    alert: &'a Notify,
    budget: Option<Duration>,
    /// The time spent waiting for room so far, over every choice.
    blocked: Duration,
    logprobs: bool,
    choice: u32,
    progress: &'a Progress,
}

impl Sink<'_> {
    /// Sends `item`, waiting for room if the buffer is full: what that wait takes is charged to the budget, and the item is sent
    /// only if some is left.
    fn send(&mut self, item: Out) {
        if self.stop.is_set() {
            return;
        }
        let item = match self.out.try_send(item) {
            Ok(()) => return,
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.stop.set();
                return;
            }
            Err(mpsc::error::TrySendError::Full(item)) => item,
        };
        let left = self
            .budget
            .map(|budget| budget.saturating_sub(self.blocked));
        let waited = Instant::now();
        self.progress.waiting();
        let room = self.runtime.block_on(async {
            let reserve = async {
                match left {
                    Some(left) => time::timeout(left, self.out.reserve()).await.ok(),
                    None => Some(self.out.reserve().await),
                }
            };
            tokio::select! {
                room = reserve => room,
                () = self.alert.notified() => {
                    self.stop.set();
                    None
                }
            }
        });
        self.blocked += waited.elapsed();
        self.progress.waited(self.blocked);
        if !self.stop.is_set() {
            self.place(room, item);
        }
    }

    /// Sends `item` with the room a wait found, `None` if it ran out of time, if the budget has some left.
    fn place(
        &self,
        room: Option<Result<mpsc::Permit<'_, Out>, mpsc::error::SendError<()>>>,
        item: Out,
    ) {
        let within = self.budget.is_none_or(|budget| self.blocked < budget);
        match room {
            Some(Err(_)) => self.stop.set(),
            Some(Ok(permit)) if within => permit.send(item),
            // Out of time, or room came just as it ran out: nothing more is sent.
            _ => self.stop.spend(),
        }
    }
}

impl Listen for Sink<'_> {
    fn event(&mut self, event: Event) {
        self.progress.event(&event);
        self.send(Out::Event(self.choice, event));
    }

    fn text(&mut self, pick: &Pick) {
        if self.logprobs {
            self.send(Out::Text(self.choice, pick.clone()));
        }
    }

    fn read(&mut self, report: &Report) {
        self.progress.read(report);
    }

    fn picked(&mut self) {
        self.progress.picked();
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::{Completion as _, Signal as _, host::Signal};
    use std::{assert_matches, error::Error as _, io};

    use rheon_chat::testing::{Made, Scripted};
    use rheon_chat::{Request, prepare};

    use super::*;

    fn runtime() -> Runtime {
        runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    }

    /// A sink of `out` with a budget of `budget`, of which `blocked` is spent.
    fn sink<'a>(
        out: &'a mpsc::Sender<Out>,
        stop: &'a Stop,
        (runtime, progress, alert): (&'a Runtime, &'a Progress, &'a Notify),
        budget: Duration,
        blocked: Duration,
    ) -> Sink<'a> {
        Sink {
            out,
            stop,
            runtime,
            alert,
            budget: Some(budget),
            blocked,
            logprobs: false,
            choice: 0,
            progress,
        }
    }

    fn content(text: &str) -> Out {
        Out::Event(0, Event::Content(text.into()))
    }

    #[test]
    fn an_upstream_io_error_reaches_the_response_writer() {
        let format = Made::new();
        let (out, _reader) = mpsc::channel(2);
        let (done, mut ended) = oneshot::channel();
        let job = Job {
            prepared: prepare(&format, &Request::default()).unwrap(),
            n: 1,
            logprobs: false,
            out,
            done,
            stop: Arc::default(),
            progress: Arc::default(),
            traced: None,
        };
        let (signal, completion) = Signal::new();
        let io = io::Error::new(io::ErrorKind::BrokenPipe, "private-sentinel");
        signal.complete(Err(ExecutionError::backend(io)));
        let mut engine =
            Scripted::new(Vec::new()).failure_after(0, completion.wait_host().unwrap_err());

        work(
            &format,
            &mut engine,
            job,
            (&runtime(), &Notify::new()),
            None,
            (None, &mut 0),
        );
        let Ended::Failed(error) = ended.try_recv().unwrap() else {
            panic!("expected execution error")
        };
        let mut cause = error.source().unwrap();
        while let Some(next) = cause.source() {
            cause = next;
        }
        assert_eq!(
            cause.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert!(
            !crate::ApiError::from(error)
                .message
                .contains("private-sentinel")
        );
    }

    #[test]
    fn a_request_skipped_is_cancelled_not_failed() {
        let format = Made::new();
        let (out, inbox) = mpsc::channel(1);
        let (done, mut ended) = oneshot::channel();
        // Its client has left, though what answers it still waits for how it ended.
        drop(inbox);
        let job = Job {
            prepared: prepare(&format, &Request::default()).unwrap(),
            n: 1,
            logprobs: false,
            out,
            done,
            stop: Arc::default(),
            progress: Arc::default(),
            traced: None,
        };
        let mut engine = Scripted::new(Vec::new());
        work(
            &format,
            &mut engine,
            job,
            (&runtime(), &Notify::new()),
            None,
            (None, &mut 0),
        );
        assert_matches!(ended.try_recv(), Ok(Ended::Cancelled));
    }

    #[test]
    fn a_fault_interrupts_an_unbounded_wait_for_a_slow_reader() {
        let (out, _reader) = mpsc::channel(1);
        out.try_send(content("full")).unwrap();
        let (runtime, progress, alert) = (runtime(), Progress::default(), Notify::new());
        let stop = Stop::default();
        let mut sink = sink(
            &out,
            &stop,
            (&runtime, &progress, &alert),
            Duration::ZERO,
            Duration::ZERO,
        );
        sink.budget = None;
        alert.notify_one();
        sink.send(content("blocked"));
        assert!(stop.is_set());
        assert!(!stop.spent());
    }

    #[test]
    fn room_that_comes_after_the_budget_sends_nothing() {
        let runtime = runtime();
        let (out, mut inbox) = mpsc::channel(1);
        out.try_send(content("held"))
            .unwrap_or_else(|_| panic!("a full buffer"));
        let stop = Stop::default();
        let budget = Duration::from_millis(20);
        let progress = Progress::default();
        let alert = Notify::new();
        let mut sink = sink(
            &out,
            &stop,
            (&runtime, &progress, &alert),
            budget,
            Duration::ZERO,
        );
        // The reader makes room only after the budget has run out.
        let reader = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            let mut got = 0;
            while inbox.blocking_recv().is_some() {
                got += 1;
            }
            got
        });
        sink.send(content("late"));
        assert!(sink.blocked >= budget && stop.spent() && stop.is_set());
        drop(out);
        assert_eq!(reader.join().unwrap(), 1, "the late item was sent");
    }

    #[test]
    fn room_found_as_the_budget_runs_out_sends_nothing() {
        let runtime = runtime();
        let (out, mut inbox) = mpsc::channel(1);
        let stop = Stop::default();
        let budget = Duration::from_millis(20);
        let progress = Progress::default();
        let alert = Notify::new();
        let sink = sink(&out, &stop, (&runtime, &progress, &alert), budget, budget);
        let permit = out.try_reserve().unwrap_or_else(|_| panic!("no room"));
        sink.place(
            Some(Ok(permit)),
            Out::Ended(
                0,
                Box::new(Report {
                    prompt: Vec::new(),
                    prefix: 0,
                    reused: 0,
                    again: 0,
                    stopped_at: None,
                    reply: Vec::new(),
                    reasoning: 0,
                    chooser: rheon_sample::Chooser::greedy(),
                    finish: Finish::Stop,
                    logprobs: Vec::new(),
                    read: Duration::ZERO,
                    first: Duration::ZERO,
                    total: Duration::ZERO,
                }),
            ),
        );
        assert!(stop.spent());
        drop(out);
        assert!(
            inbox.try_recv().is_err(),
            "the end was sent past the budget"
        );
    }
}
