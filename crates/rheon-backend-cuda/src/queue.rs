//! Queues and the batches they run.
//!
//! A queue has a stream and two threads. The worker waits for what a batch waits on, and puts each part's commands on the stream with
//! an event behind them. The completer waits for each event in turn, then ends the part's uses of memory and resolves it.
//!
//! From its first command on the stream until the device is known to have finished it, a part holds its memory. If that can't be
//! known, because waiting for the device failed, the device is marked broken and the part's memory is never freed or used again.

use std::{
    mem,
    sync::{Arc, mpsc},
    thread,
};

use rheon_core::{
    BatchId, Error, Lease, QueueId, Result,
    backend::{self, DeviceBuffer as _},
    host::Outcome,
};
pub use rheon_queue::kept::Kept;
use rheon_queue::{
    access::{self, Use, User},
    order::Owner,
    worker::{self, Commits, HandOver, Job, Parts, run_batch, strongest},
};

use crate::{
    Backend, Batch, Buffer, Completion, Signal,
    base::Check,
    device::{Device, DriverOperation, Event, Stream, failed},
    kernels::Launch,
    memory::{Allocation, Grant, Wanted},
};

/// The CUDA queue rejected a command.
#[derive(Debug, thiserror::Error)]
pub enum QueueError {
    /// Failure injected by a queue test.
    #[cfg(test)]
    #[error("injected queue failure")]
    Injected,
    /// A worker exited before the new queue accepted work.
    #[error("CUDA worker exited during queue setup")]
    Startup,
    /// Source and destination sizes differ.
    #[error("copy of {actual} bytes to {expected}")]
    Copy {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// A command or operand belongs to another device.
    #[error("a command is for another CUDA device")]
    Device,
}

/// The batch's leases, pinned until it resolves.
pub type Leases = Vec<Lease<Backend>>;

/// What a batch holds until it resolves: its leases, and what it [keeps](Batch::keep).
pub type Pins = (Leases, Kept);

/// A recorded command.
pub enum Command {
    /// Copies `len` bytes of one allocation, from a place on, to a place in another.
    Copy {
        from: Arc<Allocation>,
        from_at: usize,
        to: Arc<Allocation>,
        to_at: usize,
        len: usize,
    },
    /// A kernel launch.
    Launch(Launch),
    /// Holds the stream until the gate opens.
    #[cfg(test)]
    Hold(Arc<tests::Gate>),
    /// Fails to be put on the stream.
    #[cfg(test)]
    Fail,
    /// Panics while being put on the stream.
    #[cfg(test)]
    Panic,
}

impl Command {
    /// The allocations that the command uses.
    fn uses(&self) -> Vec<(&Arc<Allocation>, Use)> {
        match self {
            Self::Copy { from, to, .. } => vec![(from, Use::Read), (to, Use::Write)],
            Self::Launch(launch) => launch.uses().collect(),
            #[cfg(test)]
            Self::Hold(_) | Self::Fail | Self::Panic => Vec::new(),
        }
    }

    /// Whether it is for `device`: a launch's kernel was compiled there.
    fn is_for(&self, device: &Arc<Device>) -> bool {
        if let Self::Launch(launch) = self {
            Arc::ptr_eq(&launch.device, device)
        } else {
            true
        }
    }

    /// Puts the command on `stream`.
    fn encode(&self, stream: &Stream) -> Result<()> {
        match self {
            Self::Copy {
                from,
                from_at,
                to,
                to_at,
                len,
            } => {
                // SAFETY: both ranges are within their allocations, checked when recorded, and the part holds them until the device has
                // finished.
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        to.address() + *to_at as u64,
                        from.address() + *from_at as u64,
                        *len,
                        stream.raw(),
                    )
                }
                .map_err(|e| failed(DriverOperation::Copy, e))?;
                from.device().copied(*len);
                Ok(())
            }
            Self::Launch(launch) => launch.encode(stream),
            #[cfg(test)]
            Self::Hold(gate) => gate.hold(stream),
            #[cfg(test)]
            Self::Fail => Err(Error::backend(QueueError::Injected)),
            #[cfg(test)]
            Self::Panic => panic!("test command"),
        }
    }
}

/// A step of a batch.
pub type Step = worker::Step<Command, Check>;

impl Batch {
    /// Records a copy of `from` to `to`, which must have the same size.
    ///
    /// # Errors
    ///
    /// If their sizes differ.
    pub fn copy(&mut self, from: &Buffer, to: &mut Buffer) -> Result<()> {
        if from.byte_len() != to.byte_len() {
            return Err(Error::mismatch(QueueError::Copy {
                actual: from.byte_len(),
                expected: to.byte_len(),
            }));
        }
        copy(&mut self.steps, from, 0, to, 0, from.byte_len());
        Ok(())
    }

    /// Checks the routes recorded since this was last called, once they have run.
    fn check_routes(&mut self) {
        if let Some(flag) = self.route_error.take() {
            self.steps.push(Step::Check(Check::Route(flag)));
        }
    }
}

/// Adds a copy of `len` bytes of `from`, at `from_at`, to `to`, at `to_at`, to `steps`, unless there are none.
pub fn copy(
    steps: &mut Vec<Step>,
    from: &Buffer,
    from_at: usize,
    to: &Buffer,
    to_at: usize,
    len: usize,
) {
    if len > 0 {
        steps.push(Step::Run(Command::Copy {
            from: Arc::clone(&from.0),
            from_at,
            to: Arc::clone(&to.0),
            to_at,
            len,
        }));
    }
}

impl backend::Batch<Backend> for Batch {
    fn id(&self) -> BatchId {
        self.id
    }

    fn wait(&mut self, completion: &Completion) {
        self.steps.push(Step::Wait(completion.clone()));
    }

    /// Its routes so far are checked first.
    fn hand_over(&mut self, work: impl FnOnce(Result<()>, Signal) + Send + 'static) -> Completion {
        self.check_routes();
        let (work, done) = HandOver::new(work);
        self.steps.push(Step::HandOver(work));
        done
    }

    fn retain(&mut self, lease: Lease<Backend>) {
        self.leases.push(lease);
    }

    /// Kept until the stream has finished all of the batch, or it has failed.
    fn keep(&mut self, value: impl Send + 'static) {
        self.kept.0.push(Box::new(value));
    }

    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (steps, leases, kept) = (self.steps.len(), self.leases.len(), self.kept.0.len());
        let route_error = self.route_error.clone();
        let done = record(self);
        if done.is_err() {
            self.route_error = route_error;
            self.steps.truncate(steps);
            self.leases.truncate(leases);
            self.kept.0.truncate(kept);
        }
        done
    }
}

/// In-order queue: a stream, and a worker that puts batches on it.
#[derive(Debug)]
pub struct Queue {
    id: QueueId,
    commits: Commits<Command, Check, Pins>,
    /// Makes recording the next part's event fail, once.
    #[cfg(test)]
    fail_event: Arc<std::sync::atomic::AtomicBool>,
}

/// Opens a stream on `device` and starts its worker and completer, once both have the device's context.
pub fn spawn(device: &Arc<Device>) -> Result<Queue> {
    let stream = Stream::new(device)?;
    let user = User::Queue(access::unique_id());
    let (commits, jobs) = Commits::new();
    let (finished, finishing) = mpsc::channel::<Submitted>();
    let (started, starting) = mpsc::channel::<Result<()>>();
    #[cfg(test)]
    let fail_event = Arc::<std::sync::atomic::AtomicBool>::default();
    let completer = Arc::clone(device);
    let told = started.clone();
    thread::Builder::new()
        .name("rheon-cuda-done".into())
        .spawn(move || {
            let bound = completer.bind();
            let ok = bound.is_ok();
            told.send(bound).ok();
            if ok {
                for submitted in finishing {
                    finish(submitted);
                }
            }
        })?;
    let worker = Arc::clone(device);
    #[cfg(test)]
    let fail = Arc::clone(&fail_event);
    thread::Builder::new()
        .name("rheon-cuda-queue".into())
        .spawn(move || {
            let bound = worker.bind();
            let ok = bound.is_ok();
            started.send(bound).ok();
            if !ok {
                return;
            }
            for Job { steps, owner, .. } in jobs {
                let mut parts = Encoding {
                    stream: &stream,
                    user,
                    owner: &owner,
                    finished: &finished,
                    #[cfg(test)]
                    fail_event: &fail,
                };
                run_batch(steps, &mut parts, &owner);
            }
        })?;
    for _ in 0..2 {
        starting
            .recv()
            .map_err(|_| Error::backend(QueueError::Startup))??;
    }
    Ok(Queue {
        id: QueueId::unique(),
        commits,
        #[cfg(test)]
        fail_event,
    })
}

impl backend::Queue<Backend> for Queue {
    fn id(&self) -> QueueId {
        self.id
    }

    fn batch(&self) -> Batch {
        Batch {
            id: BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
            kept: Kept::default(),
            route_error: None,
        }
    }

    fn commit(&self, mut batch: Batch) -> Completion {
        batch.check_routes();
        let Batch {
            id,
            steps,
            leases,
            kept,
            route_error: _,
        } = batch;
        self.commits.commit(id, steps, (leases, kept))
    }
}

/// What a part holds until the device has finished it: its memory, and its commands.
struct Held {
    grants: Vec<Grant>,
    part: Vec<Command>,
}

impl Held {
    /// Lets go, once the device has finished: `finished` says whether that is known. If not, the device is broken, and the memory
    /// is never freed or used again; its uses end, so the host isn't kept waiting, and sees the device fail instead.
    fn release(self, device: &Device, finished: Result<()>) -> Outcome {
        let Self { grants, part } = self;
        if let Err(error) = finished {
            let cause = device.fail(error);
            for grant in &grants {
                mem::forget(Arc::clone(grant.held()));
            }
            // What the commands own, such as a host function's data, may still be in use.
            mem::forget(part);
            return Err(cause);
        }
        drop(grants);
        Ok(())
    }
}

/// A part's hold, from its first command on the stream until the completer takes it. Dropped before then, by a failure or an unwind,
/// it waits for the stream first.
struct Retiring<'a> {
    stream: &'a Stream,
    /// The submission may fail before the completer takes ownership.
    owner: &'a Owner<Pins>,
    held: Option<Held>,
}

impl Retiring<'_> {
    /// The part's commands.
    fn part(&self) -> &[Command] {
        self.held.as_ref().map_or(&[], |held| &held.part)
    }

    /// Hands the hold over, to be released once the part's event has passed.
    fn take(mut self) -> Held {
        self.held.take().expect("taken once")
    }
}

impl Drop for Retiring<'_> {
    fn drop(&mut self) {
        if let Some(held) = self.held.take() {
            let finished = self.stream.synchronize();
            if let Err(fault) = held.release(self.stream.device(), finished) {
                // Cleanup ranks after the submit error, which the worker reports on return.
                self.owner.fail_at(usize::MAX, fault);
            }
        }
    }
}

/// A part on the stream, and what it holds until the device has finished it. Dropped unfinished, as when the completer stopped
/// with it still in its channel, it waits for its event before it lets go.
struct Submitted {
    event: Event,
    /// Taken when it is finished.
    held: Option<Held>,
    signal: Option<Signal>,
    owner: Owner<Pins>,
    at: usize,
}

/// Waits until the device has finished it, ends its uses of memory, fails its batch if it failed, resolves it, and drops its share
/// in the batch, in that order: by the completer, or wherever it is dropped.
impl Drop for Submitted {
    fn drop(&mut self) {
        let Some(held) = self.held.take() else {
            return;
        };
        let ran = self.event.synchronize();
        let outcome = held.release(self.event.device(), ran);
        if let Err(error) = &outcome {
            self.owner.fail_at(self.at, Arc::clone(error));
        }
        if let Some(signal) = self.signal.take() {
            signal.resolve(outcome);
        }
    }
}

/// The worker's parts of one batch.
struct Encoding<'a> {
    stream: &'a Stream,
    user: User,
    owner: &'a Owner<Pins>,
    finished: &'a mpsc::Sender<Submitted>,
    #[cfg(test)]
    fail_event: &'a std::sync::atomic::AtomicBool,
}

impl Encoding<'_> {
    fn record(&self) -> Result<Event> {
        #[cfg(test)]
        if self
            .fail_event
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Err(Error::backend(QueueError::Injected));
        }
        Event::record(self.stream)
    }
}

/// A part, and the uses of memory it waits for.
struct Prepared {
    part: Vec<Command>,
    wanted: Wanted,
}

impl Parts<Command> for Encoding<'_> {
    type Prepared = Prepared;

    fn prepare(&mut self, part: Vec<Command>) -> Result<Prepared> {
        let device = self.stream.device();
        let uses = part.iter().flat_map(Command::uses);
        let uses = strongest(uses.map(|(allocation, mode)| (allocation.id(), allocation, mode)));
        let uses: Vec<_> = uses
            .map(|(allocation, mode)| (Arc::clone(allocation), mode))
            .collect();
        let elsewhere = uses
            .iter()
            .any(|(allocation, _)| !Arc::ptr_eq(allocation.device(), device));
        if elsewhere || !part.iter().all(|command| command.is_for(device)) {
            return Err(Error::contract(QueueError::Device));
        }
        Ok(Prepared {
            wanted: Wanted::new(self.user, uses),
            part,
        })
    }

    fn failure(&self) -> Option<Completion> {
        Some(self.stream.device().failure())
    }

    fn commit(&mut self, prepared: Prepared, at: usize) -> Result<Completion> {
        let Prepared { part, wanted } = prepared;
        // Dropping kept values may have bound another context on this thread.
        self.stream.device().bind()?;
        let grants = wanted.grant();
        let retiring = Retiring {
            stream: self.stream,
            owner: self.owner,
            held: Some(Held { grants, part }),
        };
        // Leave to submit is taken once the memory is granted, so a device that broke while waiting gets nothing more, and ends with
        // the event: nothing after may break the device while holding it.
        let (enqueued, event) = {
            let _submitting = self.stream.device().submitting()?;
            let enqueued = retiring
                .part()
                .iter()
                .try_for_each(|command| command.encode(self.stream));
            (enqueued, self.record())
        };
        // Publishing loss takes the submission gate exclusively. An earlier launch
        // failure remains the diagnostic even if recording the event lost the context.
        let device = self.stream.device();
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
            finish(submitted);
        }
        // Commands that weren't put on the stream fail the batch now; what was put there is released when it has run.
        enqueued?;
        Ok(done)
    }
}

/// Finishes `submitted`: see its drop.
fn finish(submitted: Submitted) {
    drop(submitted);
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        ffi::c_void,
        sync::{Arc, Condvar, Mutex, PoisonError, atomic::Ordering},
    };

    use rheon_core::{
        Backend as _, Batch as _, BufferWriter as _, Completion as _, DType, DeviceBuffer as _,
        Error, ExpertKey, Queue as _, Slot, TensorDesc, TensorView,
    };

    use super::{Command, Kept, QueueError, Step};
    use crate::{
        Backend, Batch, Buffer,
        device::{DriverOperation, Stream, failed},
    };

    /// A gate that holds a stream from a host function until it opens, and tells when the stream has reached it.
    #[derive(Debug, Default)]
    pub struct Gate {
        /// Whether the stream has reached it, and whether it is open.
        state: Mutex<(bool, bool)>,
        changed: Condvar,
    }

    impl Gate {
        fn lock(&self) -> std::sync::MutexGuard<'_, (bool, bool)> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        fn open(&self) {
            self.lock().1 = true;
            self.changed.notify_all();
        }

        /// Waits until the stream has reached the gate.
        fn wait_entered(&self) {
            let state = self.lock();
            drop(
                self.changed
                    .wait_while(state, |(entered, _)| !*entered)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }

        fn wait(&self) {
            let mut state = self.lock();
            state.0 = true;
            self.changed.notify_all();
            drop(
                self.changed
                    .wait_while(state, |(_, open)| !*open)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }

        /// Puts a host function on `stream` that waits for the gate. The command that holds the gate outlives it.
        pub fn hold(self: &Arc<Self>, stream: &Stream) -> crate::Result<()> {
            unsafe extern "C" fn wait(gate: *mut c_void) {
                // SAFETY: the gate outlives the host function: the command that holds it is kept until the part has run.
                unsafe { &*gate.cast::<Gate>() }.wait();
            }
            let gate = Arc::as_ptr(self).cast_mut().cast();
            // SAFETY: the stream is alive, and the function calls nothing of CUDA's.
            unsafe {
                cudarc::driver::result::stream::launch_host_function(stream.raw(), wait, gate)
            }
            .map_err(|e| failed(DriverOperation::Callback, e))
        }
    }

    fn upload(backend: &Backend, bytes: &[u8]) -> Buffer {
        let view = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes).unwrap();
        backend.upload(&view).unwrap()
    }

    fn zeros(backend: &Backend, len: usize) -> Buffer {
        backend.alloc(&TensorDesc::new(DType::U8, [len])).unwrap()
    }

    /// A batch of no queue, for what needs no device.
    fn batch() -> Batch {
        Batch {
            id: rheon_core::BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
            kept: Kept::default(),
            route_error: None,
        }
    }

    /// A failed recording takes back what it recorded, also in calls inside it that succeeded.
    #[test]
    fn a_failed_recording_takes_back_what_it_recorded_also_nested() {
        let mut batch = batch();
        batch.steps.push(Step::Run(Command::Fail));
        let failed = batch.atomically(|batch| {
            batch.steps.push(Step::Run(Command::Fail));
            batch.keep(1);
            batch.atomically(|batch| {
                batch.steps.push(Step::Run(Command::Fail));
                Ok(())
            })?;
            Err::<(), _>(Error::Unassigned(0))
        });
        assert_matches!(failed, Err(Error::Unassigned(0)));
        assert_eq!((batch.steps.len(), batch.kept.0.len()), (1, 0));
    }

    /// A part held on the stream keeps its memory, and its batch unresolved, though nothing else holds them; once it runs, they go.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_held_part_keeps_its_memory_and_its_batch() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let from = upload(&backend, &[1, 2, 3, 4]);
        let mut to = zeros(&backend, 4);
        let gate = Arc::new(Gate::default());
        let mut batch = queue.batch();
        batch
            .steps
            .push(Step::Run(Command::Hold(Arc::clone(&gate))));
        batch.copy(&from, &mut to).unwrap();
        let done = queue.commit(batch);
        gate.wait_entered();
        assert!(done.poll().is_none());
        assert!(to.in_use());
        gate.open();
        done.wait_host().unwrap();
        assert!(!to.in_use());
        assert_eq!(to.to_bytes().unwrap(), [1, 2, 3, 4]);
    }

    const EXPERT: ExpertKey = ExpertKey {
        layer: 0,
        expert: 1,
    };

    /// Loads `bytes` into `slot` as `key`.
    fn load(backend: &Backend, slot: &mut Arc<Slot<Backend>>, key: ExpertKey, bytes: &[u8]) {
        let fill = Slot::assign(slot, key, backend).unwrap();
        fill.writer().write(0, bytes).unwrap();
        fill.finish(Ok(()));
    }

    /// Copies what `slot` holds, once loaded, into a new buffer, behind `gate` if there is one, and gives up the lease to the batch.
    fn read(
        backend: &Backend,
        queue: &crate::Queue,
        slot: &Arc<Slot<Backend>>,
        gate: Option<&Arc<Gate>>,
    ) -> (crate::Completion, Buffer) {
        let lease = Slot::lease(slot).unwrap();
        let mut out = zeros(backend, 4);
        let mut batch = queue.batch();
        batch.wait(lease.loaded());
        if let Some(gate) = gate {
            batch.steps.push(Step::Run(Command::Hold(Arc::clone(gate))));
        }
        batch.copy(lease.buffer(), &mut out).unwrap();
        batch.retain(lease);
        (queue.commit(batch), out)
    }

    /// While a part that reads a slot is on the stream, the slot stays pinned, though no other lease is left; once it has run, the
    /// slot takes the same expert again, and what is read is the new bytes.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_slot_read_by_a_part_on_the_stream_stays_pinned() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let mut slot = Slot::new(&backend, 0, &TensorDesc::new(DType::U8, [4])).unwrap();
        load(&backend, &mut slot, EXPERT, &[1, 2, 3, 4]);
        let gate = Arc::new(Gate::default());
        let (done, out) = read(&backend, &queue, &slot, Some(&gate));
        gate.wait_entered();
        assert_matches!(
            Slot::assign(&mut slot, EXPERT, &backend),
            Err(Error::Pinned(_))
        );
        gate.open();
        done.wait_host().unwrap();
        assert_eq!(out.to_bytes().unwrap(), [1, 2, 3, 4]);
        load(&backend, &mut slot, EXPERT, &[5, 6, 7, 8]);
        let (done, out) = read(&backend, &queue, &slot, None);
        done.wait_host().unwrap();
        assert_eq!(out.to_bytes().unwrap(), [5, 6, 7, 8]);
    }

    /// A load that fails, and one that is given up, fail the batches that read them, which write nothing; the same expert then loads,
    /// and is read as its new bytes.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn failed_and_abandoned_loads_fail_their_readers_and_load_again() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let mut slot = Slot::new(&backend, 0, &TensorDesc::new(DType::U8, [4])).unwrap();
        for abandon in [false, true] {
            let fill = Slot::assign(&mut slot, EXPERT, &backend).unwrap();
            let (done, out) = read(&backend, &queue, &slot, None);
            fill.writer().write(0, &[7; 2].repeat(2)).unwrap();
            if abandon {
                drop(fill);
            } else {
                fill.finish(Err(Error::backend(QueueError::Injected)));
            }
            assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
            assert_eq!(out.to_bytes().unwrap(), [0; 4]);
        }
        load(&backend, &mut slot, EXPERT, &[9, 8, 7, 6]);
        let (done, out) = read(&backend, &queue, &slot, None);
        done.wait_host().unwrap();
        assert_eq!(out.to_bytes().unwrap(), [9, 8, 7, 6]);
    }

    /// A command that can't be put on the stream fails its batch, after what was put there ran; the queue goes on.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_command_that_fails_to_enqueue_fails_its_batch() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let from = upload(&backend, &[7; 4]);
        let [mut before, mut after] = [0, 1].map(|_| zeros(&backend, 4));
        for command in [Command::Fail, Command::Panic] {
            let mut batch = queue.batch();
            batch.copy(&from, &mut before).unwrap();
            batch.steps.push(Step::Run(command));
            batch.copy(&from, &mut after).unwrap();
            assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(_)));
            assert_eq!(before.to_bytes().unwrap(), [7; 4]);
            assert_eq!(after.to_bytes().unwrap(), [0; 4]);
            before.overwrite(&[0; 4]).unwrap();
        }
        let mut batch = queue.batch();
        batch.copy(&from, &mut after).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(after.to_bytes().unwrap(), [7; 4]);
    }

    /// Without an event, the worker waits for the stream before the part's memory goes; the batch fails and the queue goes on.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_part_without_an_event_is_waited_for() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let from = upload(&backend, &[5; 4]);
        let mut to = zeros(&backend, 4);
        queue.fail_event.store(true, Ordering::Relaxed);
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(_)));
        assert!(!to.in_use());
        assert_eq!(to.to_bytes().unwrap(), [5; 4]);
        let mut batch = queue.batch();
        batch.copy(&to, &mut zeros(&backend, 4)).unwrap();
        queue.commit(batch).wait_host().unwrap();
    }

    /// Memory of another device can't be used by a queue.
    #[test]
    #[ignore = "needs two CUDA devices"]
    fn memory_of_another_device_is_refused() {
        let (one, two) = (Backend::on(0).unwrap(), Backend::on(1).unwrap());
        let queue = one.new_queue().unwrap();
        let from = upload(&two, &[1]);
        let mut to = zeros(&one, 1);
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(_)));
    }
}
