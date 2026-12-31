//! A device whose work goes on an in-order queue of its own ([`Stream`]), with an [`Event`] behind each part: how a GPU backend's
//! queue submits parts and finishes them, whatever its driver.
//!
//! A queue has two threads. The worker waits for what a batch waits on, and puts each part's commands on the stream with an event
//! behind them. The completer waits for each event in turn, then ends the part's uses of memory and resolves it.
//!
//! From its first command on the stream until the device is known to have finished it, a part holds its memory. If that can't be
//! known, because waiting for the device failed, the device is marked broken ([`Health::fail`]) and the part's memory is never freed
//! or used again.

use std::{
    mem,
    sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard, mpsc},
    thread,
};

use rheon_core::{
    Error, Result,
    host::{Completion, Outcome, Signal},
};

use crate::{
    access::{self, Use, User},
    contain,
    grant::{Claimed, Grant, Wanted},
    order::Owner,
    worker::{Commits, HostCheck, Job, Parts, run_batch, strongest},
};

/// Whether a device still works: once work on it fails in a way that leaves it unknown what still runs, nothing may use it any more.
#[derive(Debug)]
pub struct Health {
    /// The first permanent failure, shared by all queues.
    broken: OnceLock<Arc<Error>>,
    /// Held to put work on the device, and taken whole to mark it broken, so nothing is put there after.
    gate: RwLock<()>,
    /// Fails when the device breaks, for those who wait for something else meanwhile.
    failure: (Mutex<Option<Signal>>, Completion),
}

impl Default for Health {
    fn default() -> Self {
        let (signal, failure) = Signal::new();
        Self {
            broken: OnceLock::new(),
            gate: RwLock::new(()),
            failure: (Mutex::new(Some(signal)), failure),
        }
    }
}

impl Health {
    /// Fails once the device is broken.
    ///
    /// # Errors
    ///
    /// Returns the first device loss.
    pub fn check(&self) -> Result<()> {
        if let Some(error) = self.broken.get() {
            return Err(Error::Upstream(Arc::clone(error)));
        }
        Ok(())
    }

    /// Publish permanent driver failures to the other queues sharing this context.
    /// Call only after releasing submission permission.
    pub fn observe(&self, error: Error) -> Error {
        if self.broken.get().is_none() && matches!(error.fault(), Some(Error::DeviceLost(_))) {
            Error::Upstream(self.fail(error))
        } else {
            error
        }
    }

    /// The first loss or uncertain retirement waits for active submissions and stops further work.
    /// Returns this operation's diagnostic. Other queues see only the first device fault.
    pub fn fail(&self, error: Error) -> Arc<Error> {
        let failure = match error {
            Error::Upstream(cause) if matches!(cause.fault(), Some(Error::DeviceLost(_))) => cause,
            lost if matches!(lost.fault(), Some(Error::DeviceLost(_))) => Arc::new(lost),
            other => Arc::new(Error::device_lost(other)),
        };

        // A second failed wait still reports its own diagnostic, without contending on publication.
        if self.broken.get().is_some() {
            return failure;
        }
        let gate = self.gate.write().unwrap_or_else(PoisonError::into_inner);
        let cause = self.broken.get_or_init(|| {
            // A driver may report both an operation error and loss while cleaning up.
            let fault = failure
                .shared_fault()
                .unwrap_or_else(|| Arc::clone(&failure));
            if matches!(*fault, Error::DeviceLost(_)) {
                fault
            } else {
                // A contextual wrapper can still carry another operation's primary error.
                Arc::new(Error::device_lost(Error::Upstream(fault)))
            }
        });
        drop(gate);

        let signal = self
            .failure
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(signal) = signal {
            signal.resolve(Err(Arc::clone(cause)));
        }
        failure
    }

    /// Leave to put work on the device, until it is dropped. Fails once the device is broken.
    ///
    /// # Errors
    ///
    /// Returns the first device loss.
    pub fn submitting(&self) -> Result<RwLockReadGuard<'_, ()>> {
        let gate = self.gate.read().unwrap_or_else(PoisonError::into_inner);
        self.check()?;
        Ok(gate)
    }

    /// Fails when the device breaks.
    pub fn failure(&self) -> Completion {
        self.failure.1.clone()
    }
}

/// Failures of the queue itself, independent of the driver.
#[derive(Debug, thiserror::Error)]
pub enum QueueError {
    /// A command or its memory belongs to another device.
    #[error("a command is for another device's queue")]
    Device,
    /// A driver thread exited before announcing readiness.
    #[error("a device queue thread stopped during startup")]
    Startup,
    /// Completion of submitted work is unknown.
    #[error("waiting for the device panicked")]
    WaitPanic,
    /// Releasing a completed part failed.
    #[error("releasing a device command panicked")]
    ReleasePanic,
}

/// A device's in-order queue of work. If a wait fails or panics, dropping the stream must leave all
/// driver resources still in use alive.
pub trait Stream: Send + Sync + 'static {
    /// A point in its work.
    type Event: Event;

    /// Its device's health.
    fn health(&self) -> &Health;

    /// Readies this thread for the driver's calls, such as by binding a context. Nothing to do by default.
    ///
    /// # Errors
    ///
    /// If the driver refuses.
    fn bind(&self) -> Result<()> {
        Ok(())
    }

    /// Waits until the work put on it so far has run, even on a broken device: work may still run there.
    ///
    /// # Errors
    ///
    /// If waiting fails.
    fn synchronize(&self) -> Result<()>;

    /// An event behind the work put on it so far. Called under submission permission.
    /// Return device loss to the worker instead of publishing it while holding the guard.
    ///
    /// # Errors
    ///
    /// If the driver refuses.
    fn record(&self) -> Result<Self::Event>;
}

/// A point in a stream's work. After a failed or panicking wait, dropping the event must preserve
/// any resources the device may still use.
pub trait Event: Send + 'static {
    /// Waits until the work before it has run.
    ///
    /// # Errors
    ///
    /// If the work failed, or waiting did.
    fn synchronize(&self) -> Result<()>;

    /// Its device's health.
    fn health(&self) -> &Health;
}

/// A command that a part puts on a stream `S`. Host access to its memory must check the device's
/// [health](Health::check) after obtaining access. Claims end even when a failed wait leaves work live.
pub trait Command<S: Stream>: Send + 'static {
    /// The memory it uses.
    type Memory: Claimed + Send + Sync + 'static;

    /// The memory it uses, each with its own id (of these bytes, not of their memory) and use.
    fn uses(&self) -> impl Iterator<Item = (u64, &Arc<Self::Memory>, Use)>;

    /// Whether it, and the memory it uses, are for `stream`'s device.
    fn is_for(&self, stream: &S) -> bool;

    /// Puts it on `stream` under submission permission. Return device loss to the worker
    /// instead of publishing it while holding the guard.
    ///
    /// # Errors
    ///
    /// If the driver refuses.
    fn encode(&self, stream: &S) -> Result<()>;
}

/// What a part holds until the device has finished it: its memory, and its commands.
struct Held<S: Stream, C: Command<S>> {
    grants: Vec<Grant<C::Memory>>,
    part: Vec<C>,
}

impl<S: Stream, C: Command<S>> Held<S, C> {
    /// Waits for completion before releasing holds. If completion is unknown, the device is broken, and the memory
    /// is never freed or used again; its uses end, so the host isn't kept waiting, and sees the device fail instead.
    fn release<P>(
        self,
        health: &Health,
        owner: &Owner<P>,
        wait: impl FnOnce() -> Result<()>,
    ) -> Outcome {
        let finished =
            contain(wait).unwrap_or_else(|| Err(Error::device_lost(QueueError::WaitPanic)));
        let Self { grants, part } = self;
        if let Err(error) = finished {
            let cause = health.fail(error);
            owner.retain_pins();
            for grant in &grants {
                mem::forget(Arc::clone(grant.held()));
            }
            // What the commands own, such as a host function's data, may still be in use.
            mem::forget(part);
            return Err(cause);
        }
        // On the fallback path the worker may already be unwinding.
        contain(|| {
            drop(grants);
            drop(part);
        })
        .ok_or_else(|| Arc::new(Error::integrity(QueueError::ReleasePanic)))
    }
}

/// A part's hold, from its first command on the stream until the completer takes it. Dropped before then, by a failure or an unwind,
/// it waits for the stream first.
struct Retiring<'a, S: Stream, C: Command<S>, P> {
    /// Holds the batch's pins if the stream wait fails.
    owner: &'a Owner<P>,
    stream: &'a S,
    held: Option<Held<S, C>>,
}

impl<S: Stream, C: Command<S>, P> Retiring<'_, S, C, P> {
    /// The part's commands.
    fn part(&self) -> &[C] {
        self.held.as_ref().map_or(&[], |held| &held.part)
    }

    /// Hands the hold over, to be released once the part's event has passed.
    fn take(mut self) -> Held<S, C> {
        self.held.take().expect("taken once")
    }
}

impl<S: Stream, C: Command<S>, P> Drop for Retiring<'_, S, C, P> {
    fn drop(&mut self) {
        let Some(held) = self.held.take() else {
            return;
        };
        let finished = held.release(self.stream.health(), self.owner, || {
            self.stream.synchronize()
        });
        if let Err(fault) = finished {
            // The worker reports the original submission error after cleanup.
            self.owner.fail_at(usize::MAX, fault);
        }
    }
}

/// A part on the stream, and what it holds until the device has finished it. Dropped unfinished, as when the completer stopped
/// with it still in its channel, it waits for its event before it lets go.
struct Submitted<S: Stream, C: Command<S>, P> {
    event: S::Event,
    /// Taken when it is finished.
    held: Option<Held<S, C>>,
    signal: Option<Signal>,
    owner: Owner<P>,
    at: usize,
}

/// Waits until the device has finished it, ends its uses of memory, fails its batch if it failed, resolves it, and drops its share
/// in the batch, in that order: by the completer, or wherever it is dropped.
impl<S: Stream, C: Command<S>, P> Drop for Submitted<S, C, P> {
    fn drop(&mut self) {
        let Some(held) = self.held.take() else {
            return;
        };
        let outcome = held.release(self.event.health(), &self.owner, || {
            self.event.synchronize()
        });
        if let Err(error) = &outcome {
            self.owner.fail_at(self.at, Arc::clone(error));
        }
        if let Some(signal) = self.signal.take() {
            signal.resolve(outcome);
        }
    }
}

/// The worker's parts of one batch.
struct Encoding<'a, S: Stream, C: Command<S>, P> {
    stream: &'a S,
    user: User,
    owner: &'a Owner<P>,
    finished: &'a mpsc::Sender<Submitted<S, C, P>>,
}

/// A part, and the uses of memory it waits for.
struct Prepared<S: Stream, C: Command<S>> {
    part: Vec<C>,
    wanted: Wanted<C::Memory>,
}

impl<S: Stream, C: Command<S>, P: Send + 'static> Parts<C> for Encoding<'_, S, C, P> {
    type Prepared = Prepared<S, C>;

    fn prepare(&mut self, part: Vec<C>) -> Result<Prepared<S, C>> {
        if !part.iter().all(|command| command.is_for(self.stream)) {
            return Err(Error::contract(QueueError::Device));
        }
        let uses = part.iter().flat_map(Command::uses);
        let uses: Vec<_> = strongest(uses)
            .map(|(memory, mode)| (Arc::clone(memory), mode))
            .collect();
        Ok(Prepared {
            wanted: Wanted::new(self.user, uses),
            part,
        })
    }

    fn failure(&self) -> Option<Completion> {
        Some(self.stream.health().failure())
    }

    fn commit(&mut self, prepared: Prepared<S, C>, at: usize) -> Result<Completion> {
        let Prepared { part, wanted } = prepared;
        // Dropping kept values may have readied this thread for another device.
        self.stream
            .bind()
            .map_err(|error| self.stream.health().observe(error))?;
        let grants = wanted.grant();
        // Arm the fallback wait only after admission. It must run after the submission guard drops
        // because a failed wait needs the same lock exclusively.
        let retiring;
        let (enqueued, event) = {
            let _submitting = self.stream.health().submitting()?;
            retiring = Retiring {
                stream: self.stream,
                owner: self.owner,
                held: Some(Held { grants, part }),
            };
            let enqueued =
                (retiring.part().iter()).try_for_each(|command| command.encode(self.stream));
            (enqueued, self.stream.record())
        };
        // Publishing loss takes the submission gate exclusively. An earlier launch
        // failure remains the diagnostic even if recording the event lost the context.
        let device = self.stream.health();
        let enqueued = enqueued.map_err(|error| device.observe(error));
        let event = match event {
            Ok(event) => event,
            Err(error) => {
                let error = device.observe(error);
                return Err(match enqueued {
                    Ok(()) => error,
                    Err(first) => first.followed_by(error),
                });
            }
        };
        let (signal, done) = Signal::new();
        let submitted = Submitted {
            event,
            held: Some(retiring.take()),
            signal: Some(signal),
            owner: self.owner.clone(),
            at,
        };
        // The completer outlives the worker, so this fails only if it panicked: then the part is finished here.
        if let Err(mpsc::SendError(submitted)) = self.finished.send(submitted) {
            drop(submitted);
        }
        // Commands that weren't put on the stream fail the batch now; what was put there is released when it has run.
        enqueued?;
        Ok(done)
    }
}

/// Starts `stream`'s worker and completer, threads named as `[worker, completer]` say, once both have readied themselves for the
/// driver, and gives what sends batches to the worker.
///
/// # Errors
///
/// If a thread can't start, or can't be readied.
pub fn spawn<S, C, K, P>(stream: Arc<S>, [worker, completer]: [&str; 2]) -> Result<Commits<C, K, P>>
where
    S: Stream,
    C: Command<S>,
    K: HostCheck + Send + 'static,
    P: Send + 'static,
{
    let user = User::Queue(access::unique_id());
    let (mut commits, jobs) = Commits::new();
    let (finished, finishing) = mpsc::channel::<Submitted<S, C, P>>();
    let (started, starting) = mpsc::channel::<Result<()>>();

    let done = Arc::clone(&stream);
    let told = started.clone();
    // Each thread drops its startup sender immediately. If the other panics during binding,
    // the caller sees a disconnected channel even when this thread is waiting for work.
    let completer = thread::Builder::new()
        .name(completer.into())
        .spawn(move || {
            let bound = done.bind().map_err(|error| done.health().observe(error));
            let ok = bound.is_ok();
            told.send(bound).ok();
            drop(told);
            if ok {
                for submitted in finishing {
                    drop(submitted);
                }
            }
        })?;
    let worker = thread::Builder::new().name(worker.into()).spawn(move || {
        let bound = stream
            .bind()
            .map_err(|error| stream.health().observe(error));
        let ok = bound.is_ok();
        started.send(bound).ok();
        drop(started);
        if !ok {
            return;
        }
        for Job { steps, owner, .. } in jobs {
            let mut parts = Encoding {
                stream: &*stream,
                user,
                owner: &owner,
                finished: &finished,
            };
            run_batch(steps, &mut parts, &owner);
        }
    });
    let worker = match worker {
        Ok(worker) => worker,
        Err(error) => {
            let _ = completer.join();
            return Err(error.into());
        }
    };
    commits.join_when_idle(worker, completer);
    for _ in 0..2 {
        starting
            .recv()
            .map_err(|_| Error::backend(QueueError::Startup))??;
    }
    Ok(commits)
}
