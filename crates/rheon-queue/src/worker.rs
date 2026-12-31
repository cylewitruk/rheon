//! A queue's worker: runs a batch's steps in parts between its waits, checks and hand-overs, and the commits that bring it batches.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    fmt,
    iter::Peekable,
    mem,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
    vec,
};

use rheon_core::{
    BatchId, Error, Result,
    backend::Completion as _,
    error::Failures,
    host::{Completion, Outcome, Signal},
};

use crate::{
    access::Use,
    contain,
    order::{Order, Owner},
};

/// A contained batch panic leaves the worker available.
#[derive(Debug, thiserror::Error)]
#[error("a queue worker panicked")]
pub struct BatchPanic;

/// A check that the worker runs on the host once the commands before it have succeeded, before it encodes those after it. A panic in
/// it fails the batch, as [`run_batch`] contains it.
pub trait HostCheck {
    /// Runs the check.
    ///
    /// # Errors
    ///
    /// When what it checks is wrong: the batch fails there.
    fn run(&self) -> Result<()>;
}

impl HostCheck for Infallible {
    fn run(&self) -> Result<()> {
        match *self {}
    }
}

/// What a batch [hands over](rheon_core::Batch::hand_over) to, once the commands before it have finished.
pub struct HandOver {
    work: Box<dyn FnOnce(Result<()>, Signal) + Send>,
    signal: Signal,
    done: Completion,
}

impl HandOver {
    /// Hands over to `work`, and the completion of the signal that `work` is given.
    pub fn new(work: impl FnOnce(Result<()>, Signal) + Send + 'static) -> (Self, Completion) {
        let (signal, done) = Signal::new();
        let handed = Self {
            work: Box::new(work),
            signal,
            done: done.clone(),
        };
        (handed, done)
    }
}

/// A step of a batch of commands `C`.
pub enum Step<C, K = Infallible> {
    /// Checks tokens, once the commands before it have succeeded.
    Check(K),
    /// Waits for a completion.
    Wait(Completion),
    /// Hands over, once the commands before it have finished, and goes on.
    HandOver(HandOver),
    /// Runs a command.
    Run(C),
    /// Ends a part: what follows is committed apart, as when each launch is timed alone.
    Cut,
}

/// Encodes parts of commands, and commits them.
///
/// [`run_batch`] returns once every part is committed, not once the device has finished them. Until it has, the batch must stay
/// unresolved: whoever commits a part keeps a share in its batch until the part has finished, and fails the batch there if the part
/// fails. A panic in any of its methods fails the batch, as [`run_batch`] contains it.
pub trait Parts<C> {
    /// A part, encoded but not committed. Dropped, it is never run.
    type Prepared;
    /// Encodes `part`.
    fn prepare(&mut self, part: Vec<C>) -> Result<Self::Prepared>;
    /// Commits what was prepared, the batch's `at`th part, once nothing else uses what it uses, and returns its completion. A part
    /// that fails afterwards fails the batch at `at`.
    fn commit(&mut self, prepared: Self::Prepared, at: usize) -> Result<Completion>;
    /// The next part committed is the one after `waits`, by their place among the batch's waits.
    fn after_waits(&mut self, _waits: &[usize]) {}

    /// A completion that fails when nothing more can run, such as when the device fails: a batch that waits stops waiting then,
    /// and fails with it. `None` by default.
    fn failure(&self) -> Option<Completion> {
        None
    }
}

/// `f`'s result, a panic as a failure.
fn contained<T>(f: impl FnOnce() -> Result<T>) -> std::result::Result<T, Arc<Error>> {
    contain(|| f().map_err(Arc::new)).unwrap_or_else(|| Err(panic()))
}

/// `result`, unless a part in `running` fails: that comes first.
fn after_running<T>(
    result: std::result::Result<T, Arc<Error>>,
    running: &mut Vec<Completion>,
) -> std::result::Result<T, Arc<Error>> {
    result.map_err(|error| match settle(running) {
        Ok(()) => error,
        Err(earlier) => {
            let mut failures = Failures::default();
            failures.record(0, earlier);
            failures.record(1, error);
            failures.into_error().expect("two failures")
        }
    })
}

/// Parts, and the batch they are of, with how many parts and hand-overs it has started: the place of the next.
struct Counted<'a, P, O> {
    parts: &'a mut P,
    owner: &'a Owner<O>,
    started: usize,
}

impl<P, O: Send + 'static> Counted<'_, P, O> {
    /// Commits `prepared` as the next part. It counts even if committing fails, so that its failure comes after every part before.
    fn commit<C>(&mut self, prepared: P::Prepared) -> Result<Completion>
    where
        P: Parts<C>,
    {
        let at = self.next();
        self.parts.commit(prepared, at)
    }

    /// Hands over to `handed`, telling it how what was `before` went. From then on it has a share in the batch, and fails it at a place
    /// of its own, until its signal has resolved. Fails if it panics.
    fn hand_over(&mut self, handed: HandOver, before: Outcome) -> Outcome {
        let at = self.next();
        let HandOver { work, signal, done } = handed;
        let given = contained(|| {
            work(before.map_err(Error::Upstream), signal);
            Ok(())
        });
        if let Err(error) = &given {
            self.owner.fail_at(at, Arc::clone(error));
        }

        let share = self.owner.clone();
        done.then_outcome(move |outcome| {
            if let Err(error) = outcome {
                share.fail_at(at, error);
            }
        });
        given
    }

    /// Fails the batch after all that it has started, and before what is still to start.
    fn fail(&self, error: &Arc<Error>) {
        self.owner.fail_at(self.started, Arc::clone(error));
    }

    /// The next place.
    const fn next(&mut self) -> usize {
        let at = self.started;
        self.started += 1;
        at
    }
}

/// Commits `part`, if there is any, after `running`, and returns its completion.
fn commit<C, P: Parts<C>, O: Send + 'static>(
    part: &mut Vec<C>,
    parts: &mut Counted<'_, P, O>,
    running: &mut Vec<Completion>,
) -> std::result::Result<Option<Completion>, Arc<Error>> {
    if part.is_empty() {
        return Ok(None);
    }
    let part = mem::take(part);
    let committed = contained(|| {
        let prepared = parts.parts.prepare(part)?;
        parts.commit(prepared)
    });
    after_running(committed, running).map(Some)
}

/// Waits until each of `running` has succeeded, in order.
fn settle(running: &mut Vec<Completion>) -> Outcome {
    running.drain(..).try_for_each(|done| done.wait_outcome())
}

/// Whether `completion` has succeeded.
pub fn succeeded(completion: &Completion) -> bool {
    matches!(completion.poll(), Some(Ok(())))
}

/// Whether `completion` has failed.
fn failed(completion: &Completion) -> bool {
    matches!(completion.poll(), Some(Err(_)))
}

/// Fails as the first of `handed` that has failed so far.
fn none_failed(handed: &[Completion]) -> Outcome {
    let failed = handed.iter().find(|done| failed(done));
    failed.map_or(Ok(()), Completion::wait_outcome)
}

/// Passes the commands between waits, checks and hand-overs to `parts`, stopping at the first failure. Commands that aren't committed drop here.
/// Waits for what has already succeeded cut nothing: otherwise the GPU would stop there.
///
/// At waits, the commands up to the next wait for what hasn't succeeded yet, check or hand-over are encoded while what is before them, and what
/// they wait for, run. They are committed once the waits have succeeded, behind what is before them, which may still run: if that
/// fails, their outputs aren't known. They are dropped if a wait, or what is before them, fails first. Failures are reported in
/// batch order, encoding's last; of adjacent waits, the first known to have failed. Commands after a wait for what has already
/// failed aren't encoded.
///
/// What the batch hands over to is waited for only where a wait says so. If it fails first, the batch stops at its next wait or
/// hand-over. The steps after a failure stay in `steps`.
fn run<C, K: HostCheck, P: Parts<C>, O: Send + 'static>(
    steps: &mut Peekable<vec::IntoIter<Step<C, K>>>,
    parts: &mut Counted<'_, P, O>,
) -> Outcome {
    let mut part = Vec::new();
    // The parts committed, in order, not known to have succeeded yet.
    let mut running: Vec<Completion> = Vec::new();
    // What the batch has handed over to, in order, not known to have succeeded yet.
    let mut handed: Vec<Completion> = Vec::new();
    // Waits so far, and of those before the part to come, the places of those that hadn't succeeded.
    let (mut seen, mut unresolved) = (0, Vec::new());
    while let Some(step) = steps.next() {
        match step {
            Step::Run(command) => part.push(command),
            Step::Cut => {
                let committed = commit(&mut part, parts, &mut running)?;
                running.extend(committed);
            }
            Step::Wait(completion) if succeeded(&completion) && none_failed(&handed).is_ok() => {
                seen += 1;
            }
            Step::Wait(completion) => {
                let committed = commit(&mut part, parts, &mut running)?;
                running.extend(committed);
                let (mut waits, mut after) = (vec![completion], Vec::new());
                unresolved.clear();
                unresolved.push(seen);
                seen += 1;
                while let Some(step) = steps.next_if(|step| match step {
                    Step::Run(_) => true,
                    Step::Wait(completion) => after.is_empty() || succeeded(completion),
                    Step::Check(_) | Step::HandOver(_) | Step::Cut => false,
                }) {
                    match step {
                        Step::Run(command) => after.push(command),
                        Step::Wait(completion) => {
                            if after.is_empty() {
                                if !succeeded(&completion) {
                                    unresolved.push(seen);
                                }
                                waits.push(completion);
                            }
                            seen += 1;
                        }
                        Step::Check(_) | Step::HandOver(_) | Step::Cut => {}
                    }
                }
                let known = waits.iter().any(failed);
                let prepared =
                    (!after.is_empty() && !known).then(|| contained(|| parts.parts.prepare(after)));
                // What runs fails before what is waited for, if at all: a wait for what never comes doesn't hold that up, and nor does
                // a failure of everything.
                let failure = parts.parts.failure();
                let mut watched = running.clone();
                watched.extend(handed.iter().chain(&failure).cloned());
                if !Completion::wait_all(&waits, &watched) {
                    // Keep the first diagnostic without hiding a known fault in
                    // another dependency. Unresolved waits must not hold us up.
                    let mut failures = Failures::default();
                    if let Err(error) = settle(&mut running) {
                        failures.record(0, error);
                    }
                    for wait in waits.iter().chain(&handed).chain(&failure) {
                        if failed(wait)
                            && let Err(error) = wait.wait_outcome()
                        {
                            failures.record(1, error);
                        }
                    }
                    if let Some(Err(error)) = prepared {
                        failures.record(2, error);
                    }
                    // A false result requires a failed running part, wait, hand-over or device signal.
                    return Err(failures.into_error().expect("wait_all reported failure"));
                }
                running.retain(|done| !succeeded(done));
                handed.retain(|done| !succeeded(done));
                if let Some(prepared) = prepared {
                    let prepared = after_running(prepared, &mut running)?;
                    parts.parts.after_waits(&unresolved);
                    let committed = contained(|| parts.commit(prepared));
                    let committed = after_running(committed, &mut running)?;
                    running.push(committed);
                }
            }
            Step::Check(check) => {
                let committed = commit(&mut part, parts, &mut running)?;
                running.extend(committed);
                settle(&mut running)?;
                check.run()?;
            }
            Step::HandOver(work) => {
                let before = commit(&mut part, parts, &mut running)
                    .and_then(|committed| {
                        running.extend(committed);
                        settle(&mut running)
                    })
                    .and_then(|()| none_failed(&handed));
                // Told first, as `work` may fail with it.
                if let Err(error) = &before {
                    parts.fail(error);
                }
                let done = work.done.clone();
                let given = parts.hand_over(work, before.clone());
                before.and(given)?;
                handed.push(done);
            }
        }
    }
    commit(&mut part, parts, &mut running)?;
    Ok(())
}

/// Runs a committed batch's `steps` with `parts`, in parts between its waits, checks and hand-overs, and tells `owner` how that went:
/// every part committed, or a failure after every part committed, a panic as one. Whoever commits a part fails the batch if the part
/// fails. What the batch hasn't handed over to by then is told of the failure.
pub fn run_batch<C, K: HostCheck, P: Send + 'static>(
    steps: Vec<Step<C, K>>,
    parts: &mut impl Parts<C>,
    owner: &Owner<P>,
) {
    let mut steps = steps.into_iter().peekable();
    let mut parts = Counted {
        parts,
        owner,
        started: 0,
    };
    let outcome = contain(|| run(&mut steps, &mut parts)).unwrap_or_else(|| Err(panic()));
    let Err(error) = outcome else {
        owner.ran();
        return;
    };

    parts.fail(&error);
    for step in steps {
        // Dropping a step may run code of others, too.
        contain(|| match step {
            Step::HandOver(work) => {
                parts.hand_over(work, Err(Arc::clone(&error))).ok();
            }
            other => drop(other),
        });
    }
}

/// A committed batch, as its queue's worker takes it: its steps, and its share in how it resolves.
pub struct Job<C, K, P> {
    /// The batch's identity.
    pub id: BatchId,
    /// What it runs.
    pub steps: Vec<Step<C, K>>,
    /// Its share in how it resolves, for [`run_batch`].
    pub owner: Owner<P>,
}

/// A queue's committing side: sends batches to its worker, and resolves them in the order they were committed, each holding `P` until
/// then.
pub struct Commits<C, K, P> {
    submit: Option<mpsc::Sender<Job<C, K, P>>>,
    order: Arc<Order<P>>,
    threads: Option<(JoinHandle<()>, JoinHandle<()>)>,
}

impl<C, K, P> Commits<C, K, P> {
    /// A queue's committing side, and the jobs for its worker.
    pub fn new() -> (Self, mpsc::Receiver<Job<C, K, P>>) {
        let (submit, jobs) = mpsc::channel();
        let order = Order::new();
        (
            Self {
                submit: Some(submit),
                order,
                threads: None,
            },
            jobs,
        )
    }

    /// Attach the two device threads once, before returning the queue to its caller.
    pub fn join_when_idle(&mut self, worker: JoinHandle<()>, completer: JoinHandle<()>) {
        debug_assert!(self.threads.is_none());
        self.threads = Some((worker, completer));
    }

    /// Commits batch `id`, of `steps`, which holds `pinned` until it resolves, and returns its completion.
    pub fn commit(&self, id: BatchId, steps: Vec<Step<C, K>>, pinned: P) -> Completion {
        let (signal, done) = Signal::new();
        let sent = self.order.add(signal, pinned, |owner| {
            let job = Job { id, steps, owner };
            match &self.submit {
                Some(submit) => submit.send(job),
                None => Err(mpsc::SendError(job)),
            }
        });
        // Only a disconnected receiver proves the worker was lost.
        if let Err(mpsc::SendError(job)) = sent {
            job.owner.fail_at(0, Arc::new(Error::WorkerLost));
        }
        done
    }
}

impl<C, K, P> Drop for Commits<C, K, P> {
    fn drop(&mut self) {
        let idle = self.order.idle();
        let threads = self.threads.take();
        drop(self.submit.take());

        if let Some((worker, completer)) = threads
            && idle
            && thread::current().id() != worker.thread().id()
            && thread::current().id() != completer.thread().id()
        {
            let _ = worker.join();
            let _ = completer.join();
        }
    }
}

impl<C, K, P> fmt::Debug for Commits<C, K, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Commits").finish_non_exhaustive()
    }
}

/// A function that commits a part, for tests: preparing a part only keeps it.
#[cfg(test)]
impl<C, F: FnMut(Vec<C>) -> Result<Completion>> Parts<C> for F {
    type Prepared = Vec<C>;

    fn prepare(&mut self, part: Vec<C>) -> Result<Vec<C>> {
        Ok(part)
    }

    fn commit(&mut self, part: Vec<C>, _at: usize) -> Result<Completion> {
        self(part)
    }
}

fn panic() -> Arc<Error> {
    Arc::new(Error::backend(BatchPanic))
}

/// Each id's value once, with its strongest use, in order of the ids. The ids tell the values apart: bytes of one memory that
/// another value doesn't cover need an id of their own.
pub fn strongest<T>(uses: impl Iterator<Item = (u64, T, Use)>) -> impl Iterator<Item = (T, Use)> {
    let mut merged = BTreeMap::new();
    for (id, value, mode) in uses {
        let (_, strongest) = merged.entry(id).or_insert((value, mode));
        *strongest = mode.max(*strongest);
    }
    merged.into_values()
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        collections::VecDeque,
        convert::Infallible,
        error::Error as _,
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use rheon_core::{
        BatchId, Error, Resource, Result,
        backend::Completion as _,
        host::{Completion, Outcome, Signal},
    };

    use super::{
        BatchPanic, Commits, Counted, HandOver, Parts, run as run_counted, run_batch, strongest,
        succeeded,
    };
    use crate::{
        access::Use,
        order::{Order, Owner},
    };

    /// Steps of numbered commands, without checks.
    type Step = super::Step<i32>;

    /// Dropping an idle queue waits for both driver threads to finish cleanup.
    #[test]
    fn idle_queue_joins_its_threads() {
        let (mut commits, jobs) = Commits::<i32, Infallible, ()>::new();
        let (worker_done, worker_finished) = mpsc::channel();
        let worker = thread::spawn(move || {
            for _ in jobs {}
            worker_done.send(()).unwrap();
        });
        let (done, finished) = mpsc::channel();
        let completer = thread::spawn(move || {
            worker_finished.recv().unwrap();
            thread::sleep(Duration::from_millis(20));
            done.send(()).unwrap();
        });
        commits.join_when_idle(worker, completer);

        drop(commits);

        finished.try_recv().unwrap();
    }

    /// The last owner may be released on either queue thread during cleanup.
    #[test]
    fn neither_queue_thread_joins_itself() {
        for on_worker in [true, false] {
            let (mut commits, jobs) = Commits::<i32, Infallible, ()>::new();
            let (send, receive) = mpsc::channel();
            let (returned, done) = mpsc::channel();
            let owner = thread::spawn(move || {
                drop(receive.recv().unwrap());
                returned.send(()).unwrap();
            });
            let other = thread::spawn(move || for _ in jobs {});

            if on_worker {
                commits.join_when_idle(owner, other);
            } else {
                commits.join_when_idle(other, owner);
            }
            send.send(commits).unwrap();
            done.recv_timeout(Duration::from_secs(10)).unwrap();
        }
    }

    /// A resolved batch is idle even before its publisher clears its bookkeeping flag.
    #[test]
    fn queue_joins_while_last_outcome_is_publishing() {
        /// Keep publication open after the last pending entry is removed.
        struct BlockingPin {
            /// Announces that publication has reached this pin.
            started: mpsc::Sender<()>,
            /// Lets publication finish after the queue has closed.
            release: mpsc::Receiver<()>,
        }

        impl Drop for BlockingPin {
            fn drop(&mut self) {
                self.started.send(()).unwrap();
                self.release.recv().unwrap();
            }
        }

        let (mut commits, jobs) = Commits::<i32, Infallible, BlockingPin>::new();
        let (started, publishing) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let (signal, _) = Signal::new();
        let owner = commits.order.add(
            signal,
            BlockingPin {
                started,
                release: blocked,
            },
            |owner| owner,
        );
        let publisher = thread::spawn(move || drop(owner));
        publishing.recv().unwrap();

        let (worker_done, finished) = mpsc::channel();
        let worker = thread::spawn(move || {
            for _ in jobs {}
            thread::sleep(Duration::from_millis(20));
            worker_done.send(()).unwrap();
        });
        let completer = thread::spawn(|| {});
        commits.join_when_idle(worker, completer);

        drop(commits);
        finished.try_recv().unwrap();

        release.send(()).unwrap();
        publisher.join().unwrap();
    }

    /// Dropping a queue with unfinished work leaves its threads free to finish later.
    #[test]
    fn unfinished_queue_does_not_wait_on_external_work() {
        let (mut commits, jobs) = Commits::<i32, Infallible, ()>::new();
        let (release, waiting) = Signal::new();
        let done = commits.commit(BatchId::unique(), vec![Step::Wait(waiting)], ());
        let (worker_done, finished) = mpsc::channel();
        let worker = thread::spawn(move || {
            for job in jobs {
                let mut parts = |_: Vec<i32>| Ok(resolved(Ok(())));
                run_batch(job.steps, &mut parts, &job.owner);
            }
            worker_done.send(()).unwrap();
        });
        let completer = thread::spawn(|| {});
        commits.join_when_idle(worker, completer);

        let (dropped, returned) = mpsc::channel();
        thread::spawn(move || {
            drop(commits);
            dropped.send(()).unwrap();
        });
        returned.recv_timeout(Duration::from_secs(10)).unwrap();

        release.resolve(Ok(()));
        assert!(done.wait_outcome().is_ok());
        finished.recv_timeout(Duration::from_secs(10)).unwrap();
    }

    /// Runs `steps` with `parts`, counting its parts from the first.
    fn run(steps: Vec<Step>, parts: &mut impl Parts<i32>) -> Outcome {
        let owner = Order::new().add(Signal::new().0, (), |owner| owner);
        run_counted(
            &mut steps.into_iter().peekable(),
            &mut Counted {
                parts,
                owner: &owner,
                started: 0,
            },
        )
    }

    fn resolved(outcome: Outcome) -> Completion {
        let (signal, done) = Signal::new();
        signal.resolve(outcome);
        done
    }

    #[test]
    fn a_disconnected_worker_faults_the_queue() {
        let (commits, jobs) = Commits::<i32, Infallible, ()>::new();
        drop(jobs);

        let done = commits.commit(BatchId::unique(), Vec::new(), ());
        let error = done.wait_host().unwrap_err();
        assert_matches!(error.fault(), Some(Error::WorkerLost));
    }

    #[test]
    fn a_dependent_batch_sees_both_the_first_failure_and_the_fault() {
        let first = resolved(Err(Arc::new(Error::Pinned(Resource::Sequence))));
        let lost = resolved(Err(Arc::new(Error::WorkerLost)));
        let steps = vec![Step::Wait(first), Step::Wait(lost)];
        let outcome = run(steps, &mut |_| panic!("no commands"));
        let error = outcome.unwrap_err();
        assert_matches!(error.primary(), Error::Pinned(_));
        assert_matches!(error.fault(), Some(Error::WorkerLost));

        let next = run(vec![Step::Wait(resolved(Err(error)))], &mut |_| {
            panic!("no commands")
        });
        let error = next.unwrap_err();
        assert_matches!(error.primary(), Error::Pinned(_));
        assert_matches!(error.fault(), Some(Error::WorkerLost));
    }

    /// A failed part stops its batch even though what the batch waits for next never resolves.
    #[test]
    fn a_failed_part_is_seen_before_the_next_wait() {
        let (_held, never) = Signal::new();
        let steps = vec![Step::Run(1), Step::Run(2), Step::Wait(never), Step::Run(3)];
        let mut parts = Vec::new();
        let outcome = run(steps, &mut |part| {
            parts.push(part);
            Ok(resolved(Err(Arc::new(Error::Unassigned(0)))))
        });
        assert_matches!(outcome, Err(e) if matches!(*e, Error::Unassigned(0)));
        assert_eq!(parts, [[1, 2]]);
    }

    /// A part that runs as it is committed, and fails there, stops its batch: what follows a later wait, which succeeded meanwhile, never
    /// runs. The part is prepared alone, before both waits resolve, the later one first.
    #[test]
    fn a_part_that_fails_as_it_is_committed_stops_its_batch() {
        /// Parts that run as they are committed, the one with command 1 failing; each part is told as it is prepared.
        struct Synchronous {
            prepared: mpsc::Sender<Vec<i32>>,
            committed: Vec<Vec<i32>>,
        }

        impl Parts<i32> for Synchronous {
            type Prepared = Vec<i32>;

            fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
                self.prepared.send(part.clone()).ok();
                Ok(part)
            }

            fn commit(&mut self, part: Vec<i32>, _at: usize) -> Result<Completion> {
                self.committed.push(part.clone());
                if part.contains(&1) {
                    return Err(Error::Unassigned(0));
                }
                Ok(resolved(Ok(())))
            }
        }

        let ((a, after_a), (b, after_b)) = (Signal::new(), Signal::new());
        let steps = vec![
            Step::Wait(after_a),
            Step::Run(1),
            Step::Wait(after_b),
            Step::Run(2),
        ];
        let (tell, told) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut parts = Synchronous {
                prepared: tell,
                committed: Vec::new(),
            };
            (run(steps, &mut parts), parts.committed)
        });

        assert_eq!(told.recv().unwrap(), [1]);
        b.resolve(Ok(()));
        a.resolve(Ok(()));
        let (outcome, committed) = worker.join().unwrap();
        assert_matches!(outcome, Err(e) if matches!(*e, Error::Unassigned(0)));
        assert_eq!(committed, [[1]]);
    }

    /// What each wait is for is done once the part before it has been submitted.
    #[test]
    fn parts_are_the_commands_between_waits() {
        let mut signals = VecDeque::new();
        let steps = [vec![], vec![1], vec![], vec![2, 3], vec![4]]
            .into_iter()
            .flat_map(|part| {
                let (signal, done) = Signal::new();
                let signal = if part.is_empty() {
                    signal.resolve(Ok(()));
                    None
                } else {
                    Some(signal)
                };
                signals.extend(signal);
                let commands = part.into_iter().map(Step::Run);
                commands.chain([Step::Wait(done)]).collect::<Vec<_>>()
            })
            .chain([Step::Run(5)])
            .collect();
        let mut parts = Vec::new();
        run(steps, &mut |part| {
            parts.push(part);
            if let Some(signal) = signals.pop_front() {
                signal.resolve(Ok(()));
            }
            Ok(resolved(Ok(())))
        })
        .unwrap();
        assert_eq!(parts, [vec![1], vec![2, 3], vec![4], vec![5]]);
    }

    #[test]
    fn waits_for_what_is_done_cut_nothing() {
        let done = || Step::Wait(resolved(Ok(())));
        let (signal, later) = Signal::new();
        let mut signal = Some(signal);
        let steps = vec![
            done(),
            Step::Run(1),
            done(),
            Step::Run(2),
            Step::Wait(later),
            done(),
            Step::Run(3),
            done(),
        ];
        let mut parts = Vec::new();
        run(steps, &mut |part| {
            parts.push(part);
            if let Some(signal) = signal.take() {
                signal.resolve(Ok(()));
            }
            Ok(resolved(Ok(())))
        })
        .unwrap();
        assert_eq!(parts, [vec![1, 2], vec![3]]);
    }

    /// Which part of the fixture failed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    #[error("{self:?}")]
    enum Failure {
        /// The prefix failed.
        Prefix,
        /// A dependency failed.
        Dependency,
        /// Preparation failed.
        Prepare,
        /// An earlier operation failed.
        Earlier,
        /// An individual part failed.
        Part,
        /// The device reported a failure.
        Device,
        /// The third operation failed.
        Third,
        /// The second operation failed.
        Second,
        /// The first operation failed.
        First,
        /// Enqueueing failed.
        Enqueue,
        /// A command panicked.
        Panic,
    }

    /// Inject a recoverable failure at this point.
    fn failed(why: Failure) -> Outcome {
        Err(Arc::new(Error::backend(why)))
    }

    /// Read the injected failure, distinguishing a real, contained panic.
    fn failed_for(outcome: &Outcome, why: Failure) -> bool {
        let Err(error) = outcome else { return false };
        let Error::Operation(cause) = error.primary() else {
            return false;
        };
        let source = cause.source().unwrap();
        match why {
            Failure::Panic => source.is::<BatchPanic>(),
            _ => source.downcast_ref::<Failure>() == Some(&why),
        }
    }

    /// Parts that tell what is done with them, and in which order.
    #[derive(Default)]
    struct Told {
        done: Vec<(&'static str, Vec<i32>)>,
        /// What waits are for, each resolved with its outcome when the part that starts with its command is prepared.
        waits: Vec<(i32, Signal, Completion, Outcome)>,
        /// How each of those was just before it resolved.
        seen: Vec<Option<Result<()>>>,
        /// The completions of parts that start with a command, once committed; others succeed at once.
        commits: Vec<(i32, Completion)>,
        /// The first command of a part whose preparing fails, and whether by panicking.
        prepare_fails: Option<(i32, bool)>,
        /// Told each time a part is prepared.
        prepared: Option<mpsc::Sender<()>>,
        /// Completions whose success is noted at each commit, in `at_commit`.
        watched: Vec<Completion>,
        at_commit: Vec<Vec<bool>>,
        /// The waits that each part committed after waits was after.
        after: Vec<Vec<usize>>,
    }

    impl Parts<i32> for Told {
        type Prepared = Vec<i32>;

        fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
            while let Some(at) = self
                .waits
                .iter()
                .position(|(first, ..)| part.first() == Some(first))
            {
                let (_, signal, waited, outcome) = self.waits.remove(at);
                self.seen.push(waited.poll());
                signal.resolve(outcome);
            }
            self.done.push(("prepare", part.clone()));
            if let Some(prepared) = &self.prepared {
                prepared.send(()).ok();
            }
            match self.prepare_fails {
                Some((first, true)) if part.first() == Some(&first) => panic!("preparing failed"),
                Some((first, false)) if part.first() == Some(&first) => {
                    Err(Error::backend(Failure::Prepare))
                }
                _ => Ok(part),
            }
        }

        fn commit(&mut self, part: Vec<i32>, _at: usize) -> Result<Completion> {
            let done = self
                .commits
                .iter()
                .find(|(first, _)| part.first() == Some(first));
            let done = done.map_or_else(|| resolved(Ok(())), |(_, done)| done.clone());
            self.at_commit
                .push(self.watched.iter().map(succeeded).collect());
            self.done.push(("commit", part));
            Ok(done)
        }

        fn after_waits(&mut self, waits: &[usize]) {
            self.after.push(waits.to_vec());
        }
    }

    impl Told {
        fn done(&self) -> Vec<(&'static str, &[i32])> {
            self.done
                .iter()
                .map(|(what, part)| (*what, part.as_slice()))
                .collect()
        }
    }

    /// The part after a wait is encoded before what it waits for has resolved, and committed after.
    #[test]
    fn the_part_after_a_wait_is_ready_before_it_ends() {
        let (signal, later) = Signal::new();
        let steps = vec![
            Step::Run(1),
            Step::Wait(later.clone()),
            Step::Run(2),
            Step::Run(3),
        ];
        let mut told = Told {
            waits: vec![(2, signal, later, Ok(()))],
            ..Told::default()
        };
        run(steps, &mut told).unwrap();
        assert_matches!(told.seen[..], [None]);
        assert_eq!(
            told.done(),
            [
                ("prepare", &[1][..]),
                ("commit", &[1]),
                ("prepare", &[2, 3]),
                ("commit", &[2, 3])
            ]
        );
    }

    /// Waits right after a wait, and waits for what has succeeded, don't split the part prepared after them.
    #[test]
    fn later_waits_join_the_part_prepared_after_them() {
        let (first, one) = Signal::new();
        let (second, two) = Signal::new();
        let (third, three) = Signal::new();
        let steps = vec![
            Step::Run(1),
            Step::Wait(one.clone()),
            Step::Wait(two.clone()),
            Step::Run(2),
            Step::Wait(resolved(Ok(()))),
            Step::Run(3),
            Step::Wait(three.clone()),
            Step::Run(4),
        ];
        let mut told = Told {
            waits: vec![
                (2, first, one, Ok(())),
                (2, second, two, Ok(())),
                (4, third, three, Ok(())),
            ],
            ..Told::default()
        };
        run(steps, &mut told).unwrap();
        assert_matches!(told.seen[..], [None, None, None]);
        // Waits for what had succeeded aren't of them.
        assert_eq!(told.after, [vec![0, 1], vec![3]]);
        assert_eq!(
            told.done(),
            [
                ("prepare", &[1][..]),
                ("commit", &[1]),
                ("prepare", &[2, 3]),
                ("commit", &[2, 3]),
                ("prepare", &[4]),
                ("commit", &[4])
            ]
        );
    }

    /// The part before a wait fails first, then what the wait is for, and then preparing the part after it, however it fails.
    #[test]
    fn failures_are_seen_in_order_and_preparing_last() {
        let cases = [
            (
                failed(Failure::Prefix),
                failed(Failure::Dependency),
                false,
                Failure::Prefix,
            ),
            (
                Ok(()),
                failed(Failure::Dependency),
                false,
                Failure::Dependency,
            ),
            (Ok(()), Ok(()), false, Failure::Prepare),
            (failed(Failure::Prefix), Ok(()), true, Failure::Prefix),
            (
                Ok(()),
                failed(Failure::Dependency),
                true,
                Failure::Dependency,
            ),
            (Ok(()), Ok(()), true, Failure::Panic),
        ];
        for (prefix, dependency, panics, why) in cases {
            let (signal, later) = Signal::new();
            let steps = vec![Step::Run(1), Step::Wait(later.clone()), Step::Run(2)];
            let mut told = Told {
                waits: vec![(2, signal, later, dependency)],
                commits: vec![(1, resolved(prefix))],
                prepare_fails: Some((2, panics)),
                ..Told::default()
            };
            let outcome = run(steps, &mut told);
            assert!(failed_for(&outcome, why), "{outcome:?}, not {why}");
            assert_eq!(
                told.done(),
                [("prepare", &[1][..]), ("commit", &[1]), ("prepare", &[2])]
            );
        }
    }

    /// The part after a wait is committed once the wait has succeeded, while the part before it still runs.
    #[test]
    fn the_part_after_a_wait_waits_for_the_wait_alone() {
        let (_prefix_done, prefix) = Signal::new();
        let (later_done, later) = Signal::new();
        let steps = vec![Step::Run(1), Step::Wait(later.clone()), Step::Run(2)];
        let mut told = Told {
            waits: vec![(2, later_done, later.clone(), Ok(()))],
            commits: vec![(1, prefix.clone())],
            watched: vec![prefix, later],
            ..Told::default()
        };
        run(steps, &mut told).unwrap();
        assert_eq!(told.at_commit, [[false, false], [false, true]]);
    }

    /// A wait that is still to succeed when the batch reaches it wakes it once it does, while the part before it still runs.
    #[test]
    fn a_wait_that_succeeds_later_wakes_the_batch() {
        let (_prefix_done, prefix) = Signal::new();
        let (later_done, later) = Signal::new();
        let (prepared, was_prepared) = mpsc::channel();
        let steps = vec![Step::Run(1), Step::Wait(later.clone()), Step::Run(2)];
        let mut told = Told {
            commits: vec![(1, prefix.clone())],
            prepared: Some(prepared),
            watched: vec![prefix, later],
            ..Told::default()
        };
        let (ended, outcome) = mpsc::channel();
        thread::spawn(move || {
            let outcome = run(steps, &mut told);
            ended.send((outcome, told.at_commit)).ok();
        });
        let patience = Duration::from_secs(10);
        was_prepared.recv_timeout(patience).unwrap();
        was_prepared.recv_timeout(patience).unwrap();
        thread::sleep(Duration::from_millis(20));
        later_done.resolve(Ok(()));
        let (outcome, at_commit) = outcome.recv_timeout(patience).unwrap();
        outcome.unwrap();
        assert_eq!(at_commit, [[false, false], [false, true]]);
    }

    /// Of adjacent waits, only those for what hadn't succeeded are those a part waited for.
    #[test]
    fn a_part_waited_for_what_had_not_succeeded() {
        let (signal, later) = Signal::new();
        let steps = vec![
            Step::Run(1),
            Step::Wait(later.clone()),
            Step::Wait(resolved(Ok(()))),
            Step::Run(2),
        ];
        let mut told = Told {
            waits: vec![(2, signal, later, Ok(()))],
            ..Told::default()
        };
        run(steps, &mut told).unwrap();
        assert_eq!(told.after, [vec![0]]);
    }

    /// A part before a wait that fails stops the batch, though what the wait is for never comes; the part after it isn't committed.
    #[test]
    fn a_failed_part_ends_a_wait_that_never_does() {
        let (prefix_done, prefix) = Signal::new();
        let (_never, later) = Signal::new();
        let (prepared, was_prepared) = mpsc::channel();
        let steps = vec![Step::Run(1), Step::Wait(later), Step::Run(2)];
        let mut told = Told {
            commits: vec![(1, prefix)],
            prepared: Some(prepared),
            ..Told::default()
        };
        let (ended, outcome) = mpsc::channel();
        thread::spawn(move || {
            let outcome = run(steps, &mut told);
            ended.send((outcome, told.done.len())).ok();
        });
        let patience = Duration::from_secs(10);
        was_prepared.recv_timeout(patience).unwrap();
        was_prepared.recv_timeout(patience).unwrap();
        prefix_done.resolve(failed(Failure::Prefix));
        let (outcome, done) = outcome.recv_timeout(patience).unwrap();
        assert!(failed_for(&outcome, Failure::Prefix), "{outcome:?}");
        // Prepared and committed the first part, and prepared the second.
        assert_eq!(done, 3);
    }

    /// A part that fails to be prepared while the part before it runs fails as that part does, if it does: at the end, and before a
    /// wait.
    #[test]
    fn a_running_part_fails_before_the_part_after_it() {
        for (wait_after, panics) in [(false, false), (true, false), (false, true), (true, true)] {
            let (first, one) = Signal::new();
            let (second, two) = Signal::new();
            let mut steps = vec![
                Step::Run(0),
                Step::Wait(one.clone()),
                Step::Run(1),
                Step::Wait(two.clone()),
                Step::Run(2),
            ];
            let (_unresolved, pending) = Signal::new();
            if wait_after {
                steps.push(Step::Wait(pending));
            }
            let mut told = Told {
                waits: vec![(1, first, one, Ok(())), (1, second, two, Ok(()))],
                commits: vec![(1, resolved(failed(Failure::Earlier)))],
                prepare_fails: Some((2, panics)),
                ..Told::default()
            };
            let outcome = run(steps, &mut told);
            assert!(failed_for(&outcome, Failure::Earlier), "{outcome:?}");
            assert_eq!(told.done().last(), Some(&("prepare", &[2][..])));
        }
    }

    /// A part that was prepared while an earlier part ran is never committed if that part fails.
    #[test]
    fn a_failed_earlier_part_drops_the_part_prepared_after_it() {
        let (first, one) = Signal::new();
        let (second, two) = Signal::new();
        let steps = vec![
            Step::Run(1),
            Step::Wait(one.clone()),
            Step::Run(2),
            Step::Wait(two.clone()),
            Step::Run(3),
        ];
        let mut told = Told {
            waits: vec![(2, first, one, Ok(())), (3, second, two, Ok(()))],
            commits: vec![(2, resolved(failed(Failure::Part)))],
            ..Told::default()
        };
        let outcome = run(steps, &mut told);
        assert!(failed_for(&outcome, Failure::Part), "{outcome:?}");
        let committed: Vec<_> = told
            .done()
            .into_iter()
            .filter(|(what, _)| *what == "commit")
            .collect();
        assert_eq!(committed, [("commit", &[1][..]), ("commit", &[2])]);
    }

    /// The part after a wait for what has already failed is never prepared.
    #[test]
    fn a_failed_wait_drops_the_part_after_it() {
        let steps = vec![
            Step::Run(1),
            Step::Wait(resolved(failed(Failure::Dependency))),
            Step::Run(2),
        ];
        let mut told = Told::default();
        let outcome = run(steps, &mut told);
        assert!(failed_for(&outcome, Failure::Dependency), "{outcome:?}");
        assert_eq!(told.done(), [("prepare", &[1][..]), ("commit", &[1])]);
    }

    /// `run` ends once its parts are committed: a part that fails afterwards is for whoever committed it to report.
    #[test]
    fn run_succeeds_before_its_last_part_has_finished() {
        let (finish, finished) = Signal::new();
        let mut committed = Some(finished.clone());
        let outcome = run(vec![Step::Run(1)], &mut |_part| {
            Ok(committed.take().unwrap())
        });
        assert_matches!(outcome, Ok(()));
        assert!(committed.is_none(), "the part was committed");
        assert!(finished.poll().is_none());
        finish.resolve(Err(Arc::new(Error::Unassigned(0))));
        assert_matches!(finished.poll(), Some(Err(_)));
    }

    /// Parts whose failure completion fails stop waiting for what never comes, and fail with it.
    #[test]
    fn a_failure_of_everything_ends_a_wait_that_never_does() {
        struct Failing(Completion);
        impl Parts<i32> for Failing {
            type Prepared = Vec<i32>;
            fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
                Ok(part)
            }
            fn commit(&mut self, _part: Vec<i32>, _at: usize) -> Result<Completion> {
                Ok(resolved(Ok(())))
            }
            fn failure(&self) -> Option<Completion> {
                Some(self.0.clone())
            }
        }
        let (_never, later) = Signal::new();
        let mut parts = Failing(resolved(failed(Failure::Device)));
        let outcome = run(
            vec![Step::Run(1), Step::Wait(later), Step::Run(2)],
            &mut parts,
        );
        assert!(failed_for(&outcome, Failure::Device), "{outcome:?}");
    }

    /// What was recorded before it is submitted, and what comes after it isn't.
    #[test]
    fn a_wait_for_what_failed_fails_the_batch() {
        let failed = resolved(Err(Arc::new(Error::Unassigned(0))));
        let steps = vec![Step::Run(1), Step::Wait(failed), Step::Run(2)];
        let mut parts = Vec::new();
        let outcome = run(steps, &mut |part| {
            parts.push(part);
            Ok(resolved(Ok(())))
        });
        assert_matches!(outcome, Err(e) if matches!(*e, Error::Unassigned(0)));
        assert_eq!(parts, [[1]]);
    }

    /// A committed batch's parts are told their places, and a failure to commit one fails the batch after those before it.
    #[test]
    fn a_committed_batch_runs_and_fails_at_its_part() {
        struct Placed(Vec<usize>);
        impl Parts<i32> for Placed {
            type Prepared = Vec<i32>;
            fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
                Ok(part)
            }
            fn commit(&mut self, part: Vec<i32>, at: usize) -> Result<Completion> {
                self.0.push(at);
                if part == [3] {
                    return Err(Error::backend(Failure::Third));
                }
                Ok(resolved(Ok(())))
            }
        }
        let (commits, jobs) = Commits::<i32, _, ()>::new();
        let cut = |part: i32| [Step::Run(part), Step::Cut];
        let steps = |parts: &[i32]| parts.iter().copied().flat_map(cut).collect();

        // Every part committed.
        let done = commits.commit(BatchId::unique(), steps(&[1, 2]), ());
        let job = jobs.recv().unwrap();
        let mut placed = Placed(Vec::new());
        run_batch(job.steps, &mut placed, &job.owner);
        drop(job.owner);
        done.wait_host().unwrap();
        assert_eq!(placed.0, [0, 1]);

        // The third fails to commit.
        let done = commits.commit(BatchId::unique(), steps(&[1, 2, 3, 4]), ());
        let job = jobs.recv().unwrap();
        let mut placed = Placed(Vec::new());
        run_batch(job.steps, &mut placed, &job.owner);
        drop(job.owner);
        assert!(failed_for(&done.wait_outcome(), Failure::Third));
        assert_eq!(placed.0, [0, 1, 2]);
    }

    /// A part that fails once committed fails its batch at its place, before a later part that failed to commit; and the batch
    /// resolves only once the part has finished.
    #[test]
    fn a_committed_part_fails_its_batch_at_its_place() {
        struct Sharing {
            owner: Owner<()>,
            running: Option<Owner<()>>,
        }
        impl Parts<i32> for Sharing {
            type Prepared = Vec<i32>;
            fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
                Ok(part)
            }
            fn commit(&mut self, part: Vec<i32>, at: usize) -> Result<Completion> {
                if part == [2] {
                    return Err(Error::backend(Failure::Second));
                }
                assert_eq!(at, 0);
                self.running = Some(self.owner.clone());
                Ok(resolved(Ok(())))
            }
        }
        let (commits, jobs) = Commits::<i32, _, ()>::new();
        let steps = vec![Step::Run(1), Step::Cut, Step::Run(2)];
        let done = commits.commit(BatchId::unique(), steps, ());
        let job = jobs.recv().unwrap();
        let mut parts = Sharing {
            owner: job.owner.clone(),
            running: None,
        };
        run_batch(job.steps, &mut parts, &job.owner);
        drop((job.owner, parts.owner));

        // The first part is still running.
        assert!(done.poll().is_none());
        let running = parts.running.take().unwrap();
        running.fail_at(0, Arc::new(Error::backend(Failure::First)));
        drop(running);
        assert!(failed_for(&done.wait_outcome(), Failure::First));
    }

    /// A part whose commit fails after it took its place, and that is still running, fails its batch at that place: what it reports
    /// once it has finished comes before the commit's error.
    #[test]
    fn a_part_that_failed_to_commit_keeps_its_place() {
        struct Partial {
            owner: Owner<()>,
            running: Option<(usize, Owner<()>)>,
        }
        impl Parts<i32> for Partial {
            type Prepared = Vec<i32>;
            fn prepare(&mut self, part: Vec<i32>) -> Result<Vec<i32>> {
                Ok(part)
            }
            fn commit(&mut self, _part: Vec<i32>, at: usize) -> Result<Completion> {
                self.running = Some((at, self.owner.clone()));
                Err(Error::backend(Failure::Enqueue))
            }
        }
        let (commits, jobs) = Commits::<i32, _, ()>::new();
        let done = commits.commit(BatchId::unique(), vec![Step::Run(1)], ());
        let job = jobs.recv().unwrap();
        let mut parts = Partial {
            owner: job.owner.clone(),
            running: None,
        };
        run_batch(job.steps, &mut parts, &job.owner);
        drop((job.owner, parts.owner));

        assert!(done.poll().is_none());
        let (at, running) = parts.running.take().unwrap();
        running.fail_at(at, Arc::new(Error::backend(Failure::Device)));
        drop(running);
        assert!(failed_for(&done.wait_outcome(), Failure::Device));
    }

    /// Commits `steps`, runs them, and returns their batch's completion. The part with command `failing` fails to commit.
    fn ran(steps: Vec<Step>, failing: i32) -> Completion {
        let (commits, jobs) = Commits::new();
        let done = commits.commit(BatchId::unique(), steps, ());
        let job = jobs.recv().unwrap();
        let mut parts = |part: Vec<i32>| {
            if part.contains(&failing) {
                return Err(Error::backend(Failure::Part));
            }
            Ok(resolved(Ok(())))
        };
        run_batch(job.steps, &mut parts, &job.owner);
        done
    }

    /// Hands over to a channel.
    fn hand_over() -> (Step, mpsc::Receiver<(Outcome, Signal)>) {
        let (tell, told) = mpsc::channel();
        let (work, _) = HandOver::new(move |before, signal| {
            tell.send((before.map_err(Arc::new), signal)).ok();
        });
        (Step::HandOver(work), told)
    }

    /// What a batch handed over to fails it at its place: before a part after it, though that failed first, and after a failure that it
    /// was told of.
    #[test]
    fn a_hand_over_fails_its_batch_at_its_place() {
        let (step, told) = hand_over();
        let done = ran(vec![step, Step::Run(1)], 1);
        let (before, signal) = told.recv().unwrap();
        before.unwrap();
        assert!(done.poll().is_none());
        signal.resolve(failed(Failure::Earlier));
        assert!(failed_for(&done.wait_outcome(), Failure::Earlier));

        let (step, told) = hand_over();
        let done = ran(vec![Step::Run(1), step], 1);
        let (before, signal) = told.recv().unwrap();
        assert!(failed_for(&before, Failure::Part), "{before:?}");
        assert!(done.poll().is_none());
        signal.resolve(failed(Failure::Second));
        assert!(failed_for(&done.wait_outcome(), Failure::Part));
    }

    /// What is before it has finished once a batch hands over: a part that still ran, and what it waited for.
    #[test]
    fn a_hand_over_comes_after_all_before_it() {
        for waits in [false, true] {
            let (finish, before) = Signal::new();
            let (tell, told) = mpsc::channel();
            let (work, _) = HandOver::new({
                let before = before.clone();
                move |_, _| tell.send(succeeded(&before)).unwrap()
            });
            let first = if waits {
                Step::Wait(before.clone())
            } else {
                Step::Run(1)
            };
            thread::spawn(move || {
                let steps = vec![first, Step::HandOver(work)];
                run(steps, &mut |_| Ok(before.clone()))
            });
            // Long enough for one that doesn't wait to be told.
            thread::sleep(Duration::from_millis(20));
            finish.resolve(Ok(()));
            assert!(told.recv_timeout(Duration::from_secs(10)).unwrap());
        }
    }

    /// A failure that is replaced by that of an earlier hand-over may hold another's signal, whose end fails the batch in turn.
    #[test]
    fn a_failure_that_holds_a_signal_may_be_replaced() {
        let [(one, first), (two, second), (three, third)] = [0; 3].map(|_| hand_over());
        let done = ran(vec![one, two, three], 0);
        let [first, second, third] = [first, second, third].map(|told| told.recv().unwrap().1);

        let (ended, outcome) = mpsc::channel();
        done.then_outcome(move |outcome| ended.send(outcome).unwrap());
        thread::spawn(move || {
            let holds = Error::backend(mpsc::SendError(third));
            second.resolve(Err(Arc::new(holds)));
            first.resolve(failed(Failure::First));
        });
        let outcome = outcome.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(failed_for(&outcome, Failure::First), "{outcome:?}");
    }

    /// One known to have failed stops its batch at a wait for what has succeeded, too.
    #[test]
    fn a_failed_hand_over_stops_its_batch_at_any_wait() {
        let (work, _) = HandOver::new(|_, signal| signal.resolve(failed(Failure::First)));
        let done = Step::Wait(resolved(Ok(())));
        let steps = vec![Step::HandOver(work), Step::Run(1), done, Step::Run(2)];
        let mut committed = Vec::new();
        let outcome = run(steps, &mut |part| {
            committed.push(part);
            Ok(resolved(Ok(())))
        });
        assert!(failed_for(&outcome, Failure::First), "{outcome:?}");
        assert_eq!(committed, [[1]]);
    }

    /// One known to have failed stops its batch before the next, which is told, though nothing waits for the first.
    #[test]
    fn a_failed_hand_over_stops_its_batch_before_the_next() {
        let (first, _) = HandOver::new(|_, signal| signal.resolve(failed(Failure::First)));
        let (second, told) = hand_over();
        let done = ran(vec![Step::HandOver(first), Step::Run(1), second], 0);
        let (before, signal) = told.recv().unwrap();
        assert!(failed_for(&before, Failure::First), "{before:?}");
        signal.resolve(Ok(()));
        assert!(failed_for(&done.wait_outcome(), Failure::First));
    }

    /// Work that panics fails its batch as a panic, whether it had passed its signal on, which the batch outlasts, or not; those after
    /// it are told, also past another that panics.
    #[test]
    fn a_hand_over_that_panics_fails_its_batch() {
        for passes in [false, true] {
            let (pass, passed) = mpsc::channel();
            let (first, _) = HandOver::new(move |_, signal| {
                if passes {
                    pass.send(signal).unwrap();
                }
                panic!("test hand-over");
            });
            let (second, _) = HandOver::new(|_, _| panic!("test hand-over"));
            let (third, told) = hand_over();
            let steps = vec![Step::HandOver(first), Step::HandOver(second), third];
            let done = ran(steps, 0);
            let (before, signal) = told.recv().unwrap();
            assert!(failed_for(&before, Failure::Panic), "{before:?}");
            signal.resolve(Ok(()));

            if passes {
                assert!(done.poll().is_none());
                passed.recv().unwrap().resolve(failed(Failure::First));
            }
            assert!(failed_for(&done.wait_outcome(), Failure::Panic));
        }
    }

    #[test]
    fn a_part_takes_each_allocation_once_for_its_strongest_use() {
        use Use::{Read, Write};
        let uses = [
            (9, 'i', Read),
            (2, 'b', Write),
            (9, 'i', Write),
            (2, 'b', Read),
            (5, 'e', Read),
            (5, 'e', Read),
        ];
        assert_eq!(
            strongest(uses.into_iter()).collect::<Vec<_>>(),
            [('b', Write), ('e', Read), ('i', Write)]
        );
    }
}
