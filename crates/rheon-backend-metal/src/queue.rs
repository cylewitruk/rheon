//! Command queues and the batches they run.

use std::{
    collections::HashMap,
    mem,
    ptr::NonNull,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::Duration,
};

use block2::RcBlock;
use objc2::{
    msg_send,
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder as _, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder as _, MTLCommandQueue, MTLComputeCommandEncoder as _, MTLDevice,
    MTLDispatchType,
};
use rheon_core::{
    BatchId, Error, Lease, QueueId, Result,
    backend::{self, DeviceBuffer as _},
    host::Outcome,
};
pub use rheon_queue::kept::Kept;
use rheon_queue::{
    access::{self, Use, User},
    order::{Order, Owner},
    worker::{self, HostCheck, Parts, run, strongest},
};

use crate::{
    Backend, Batch, Buffer, Completion, Signal,
    barrier::Running,
    dispatch::{Dispatch, Flag, Found},
    memory::{Allocation, Grant, Wanted},
    noted::Sink,
    ready::Ready,
};

/// A step of a batch: Metal's commands, and checks of tokens.
pub type Step = worker::Step<Command, Check>;

/// The batch's leases, pinned until it resolves.
pub type Leases = Vec<Lease<Backend>>;

/// What a batch holds until it resolves: its leases, and what it [keeps](Batch::keep).
pub type Pins = (Leases, Kept);

/// A recorded command.
pub enum Command {
    /// A kernel launch.
    #[cfg_attr(not(feature = "base"), allow(dead_code))]
    Dispatch(Dispatch),
    /// Copies whole words of one allocation, from a place on, to a place in another.
    Copy {
        from: Arc<Allocation>,
        from_at: usize,
        to: Arc<Allocation>,
        to_at: usize,
        len: usize,
    },
    #[cfg(test)]
    Panic,
}

impl Command {
    /// The name of the kernel it launches, if it is a launch.
    fn launched(&self) -> Option<&'static str> {
        self.dispatch().map(Dispatch::label)
    }

    /// The launch, if it is one.
    const fn dispatch(&self) -> Option<&Dispatch> {
        match self {
            Self::Dispatch(dispatch) => Some(dispatch),
            Self::Copy { .. } => None,
            #[cfg(test)]
            Self::Panic => None,
        }
    }

    /// The allocations that the command uses.
    fn uses(&self) -> Vec<(&Arc<Allocation>, Use)> {
        match self {
            Self::Dispatch(dispatch) => dispatch.uses(),
            Self::Copy { from, to, .. } => vec![(from, Use::Read), (to, Use::Write)],
            #[cfg(test)]
            Self::Panic => panic!("test command"),
        }
    }
}

/// Encodes launches in a row. If some use parts of allocations, those that don't depend on each other run together. Others run one
/// after another, as they mostly depend on the one before. Returns how many steps they take, each waiting for the one before.
fn launch(
    dispatches: &[&Dispatch],
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Result<usize> {
    let missing = || Error::Backend("no Metal command encoder".into());
    if !dispatches.iter().any(|d| d.has_parts()) {
        let encoder = commands.computeCommandEncoder().ok_or_else(missing)?;
        Dispatch::encode_all(dispatches, &encoder, |_| ());
        encoder.endEncoding();
        return Ok(dispatches.len());
    }
    let encoder = commands
        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        .ok_or_else(missing)?;
    let mut running = Running::default();
    let mut steps = usize::from(!dispatches.is_empty());
    Dispatch::encode_all(dispatches, &encoder, |dispatch| {
        if running.add(dispatch.spans()) {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            steps += 1;
        }
    });
    encoder.endEncoding();
    Ok(steps)
}

/// Encodes `part`; returns how many steps it takes, each waiting for the one before.
fn encode(part: &[Command], commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<usize> {
    let missing = || Error::Backend("no Metal command encoder".into());
    let mut steps = 0;
    let mut part = part.iter().peekable();
    while let Some(command) = part.next() {
        match command {
            Command::Dispatch(first) => {
                let mut dispatches = vec![first];
                while let Some(Command::Dispatch(next)) =
                    part.next_if(|next| matches!(next, Command::Dispatch(_)))
                {
                    dispatches.push(next);
                }
                steps += launch(&dispatches, commands)?;
            }
            Command::Copy {
                from,
                from_at,
                to,
                to_at,
                len,
            } => {
                let encoder = commands.blitCommandEncoder().ok_or_else(missing)?;
                // SAFETY: both buffers are as long as the copy, and the part's grants keep other users out until the GPU
                // has finished.
                unsafe {
                    encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        from.metal(),
                        from.start() + from_at,
                        to.metal(),
                        to.start() + to_at,
                        *len,
                    );
                }
                encoder.endEncoding();
                steps += 1;
            }
            #[cfg(test)]
            Command::Panic => {}
        }
    }
    Ok(steps)
}

/// Checks tokens on the host and copies them, for a kernel that can't reject any.
pub struct Check {
    tokens: Arc<Allocation>,
    checked: Arc<Allocation>,
    /// What every token has to be below.
    limit: usize,
}

impl Check {
    #[cfg_attr(not(feature = "base"), allow(dead_code))]
    /// Checks that `tokens`, which are `u32`, are below `limit`, and copies them to `checked`, which is as long.
    pub const fn new(tokens: Arc<Allocation>, checked: Arc<Allocation>, limit: usize) -> Self {
        Self {
            tokens,
            checked,
            limit,
        }
    }
}

impl HostCheck for Check {
    /// Checks and copies the tokens.
    fn run(&self) -> Result<()> {
        let bytes = self.tokens.read();
        for token in bytes.as_chunks().0 {
            let token = u32::from_le_bytes(*token);
            if usize::try_from(token).is_ok_and(|token| token < self.limit) {
                continue;
            }
            return Err(Error::Shape(format!("token {token} of {}", self.limit)));
        }
        self.checked.write(0, &bytes)
    }
}

impl Batch {
    /// How many waits it has: the place of the next among them.
    pub fn waits(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| matches!(step, Step::Wait(_)))
            .count()
    }

    /// Encodes a copy of `from` to `to`, which must have the same size.
    pub fn copy(&mut self, from: &Buffer, to: &mut Buffer) -> Result<()> {
        if from.byte_len() != to.byte_len() {
            return Err(Error::Shape(format!(
                "a copy of {} bytes to {}",
                from.byte_len(),
                to.byte_len()
            )));
        }
        // Metal has no empty copies.
        if from.byte_len() > 0 {
            self.steps.push(Step::Run(Command::Copy {
                from: Arc::clone(&from.0),
                from_at: 0,
                to: Arc::clone(&to.0),
                to_at: 0,
                len: from.0.padded(),
            }));
        }
        Ok(())
    }
}

impl backend::Batch<Backend> for Batch {
    fn id(&self) -> BatchId {
        self.id
    }

    fn wait(&mut self, completion: &Completion) {
        self.steps.push(Step::Wait(completion.clone()));
    }

    fn retain(&mut self, lease: Lease<Backend>) {
        self.leases.push(lease);
    }

    /// Kept until the GPU has finished all of the batch, or it has failed.
    fn keep(&mut self, value: impl Send + 'static) {
        self.kept.0.push(Box::new(value));
    }

    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let (steps, leases, kept) = (self.steps.len(), self.leases.len(), self.kept.0.len());
        let done = record(self);
        if done.is_err() {
            self.steps.truncate(steps);
            self.leases.truncate(leases);
            self.kept.0.truncate(kept);
        }
        done
    }
}

type Job = (BatchId, Vec<Step>, Owner<Pins>);

/// When each batch's command buffers were committed and run.
type Times = Arc<Mutex<HashMap<BatchId, Vec<Ran>>>>;

/// When a command buffer was about to be committed, once encoded and granted its memory, and when the GPU started and ended it, in
/// seconds of [`host_time`]. A buffer that failed, or whose times the device doesn't tell, has no GPU times.
#[derive(Clone, Debug, PartialEq)]
pub struct Ran {
    /// When it was about to be committed.
    pub committed: f64,
    /// When the GPU started and ended it.
    pub gpu: Option<[f64; 2]>,
    /// The waits that it was committed after, by their place among the batch's waits ([`Batch::waits`]): those that hadn't
    /// succeeded when the batch reached them. None for a part that didn't wait.
    pub waited: Vec<usize>,
    /// The kernels it launched, in order.
    pub launches: Vec<&'static str>,
    /// How many steps they took, each waiting for the one before: a launch after a barrier starts one, and so does a launch or copy
    /// that runs alone.
    pub steps: usize,
}

/// Now, in seconds of the clock that Metal's GPU times are on.
pub fn host_time() -> f64 {
    const CLOCK_UPTIME_RAW: u32 = 8;
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    // SAFETY: it only reads a clock.
    let nanos = unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) };
    Duration::from_nanos(nanos).as_secs_f64()
}

/// In-order queue: a Metal command queue, and a worker thread that submits to it.
#[derive(Debug)]
pub struct Queue {
    id: QueueId,
    submit: mpsc::Sender<Job>,
    order: Arc<Order<Pins>>,
    times: Option<Times>,
}

impl Queue {
    /// When the command buffers of the batch that `id` is of were committed and run, in the order they ended. Once the batch has
    /// completed, and once only: before, some may be missing. What nobody takes is kept as long as the queue. Nothing unless the queue
    /// is a [timed](Backend::new_timed_queue) one.
    pub fn take_times(&self, id: BatchId) -> Vec<Ran> {
        let times = self.times.as_ref();
        let taken = times.and_then(|times| lock(times).remove(&id));
        taken.unwrap_or_default()
    }
}

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Opens a command queue on `device`, which what is `ready` is kept ready for, and starts its worker. If `notes`, it notes when the GPU
/// runs what it's given, for [`Queue::take_times`]; with a `sink`, it writes it there too.
pub fn spawn(
    device: &ProtocolObject<dyn MTLDevice>,
    ready: &Ready,
    notes: bool,
    sink: Option<Arc<Sink>>,
) -> Result<Queue> {
    let metal = device
        .newCommandQueue()
        .ok_or_else(|| Error::Backend("no Metal command queue".into()))?;
    ready.tell(&metal);
    let times = notes.then(Times::default);
    let id = QueueId::unique();
    let worker = Worker {
        metal,
        user: User::Queue(access::unique_id()),
        id,
        times: times.clone(),
        sink,
    };
    let (submit, jobs) = mpsc::channel::<Job>();
    thread::Builder::new()
        .name("rheon-metal-queue".into())
        .spawn(move || {
            for (id, steps, owner) in jobs {
                let mut parts = Encoding {
                    worker: &worker,
                    id,
                    owner: &owner,
                    committed: 0,
                    waited: Vec::new(),
                };
                let outcome =
                    rheon_queue::contain(|| run(steps, &mut parts)).unwrap_or_else(panicked);
                match outcome {
                    Ok(()) => owner.ran(),
                    // After every part committed: one of those that fails comes first.
                    Err(error) => owner.fail_at(parts.committed, error),
                }
            }
        })?;
    Ok(Queue {
        id,
        submit,
        order: Order::new(),
        times,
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
        }
    }

    fn commit(&self, batch: Batch) -> Completion {
        let Batch {
            id,
            steps,
            leases,
            kept,
        } = batch;
        let (signal, done) = Signal::new();
        let sent = self.order.add(signal, (leases, kept), |owner| {
            self.submit.send((id, steps, owner))
        });
        // If the worker is gone, the batch comes back, and dropping its owner fails `done`.
        drop(sent);
        done
    }
}

fn panicked() -> Outcome {
    Err(panic())
}

fn panic() -> Arc<Error> {
    Arc::new(Error::Backend("Metal worker panicked".into()))
}

struct Worker {
    metal: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    user: User,
    id: QueueId,
    times: Option<Times>,
    sink: Option<Arc<Sink>>,
}

impl Worker {
    /// Whether command buffers' times are noted anywhere.
    const fn notes(&self) -> bool {
        self.times.is_some() || self.sink.is_some()
    }
}

/// The worker's parts of one batch.
struct Encoding<'a> {
    worker: &'a Worker,
    id: BatchId,
    owner: &'a Owner<Pins>,
    /// Parts committed so far.
    committed: usize,
    /// The waits that the next part committed is after, if its times are kept.
    waited: Vec<usize>,
}

/// A part, encoded, and what it will hold once committed.
struct Encoded {
    commands: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// Every allocation the part uses, once for its strongest use.
    wanted: Wanted,
    held: Held,
    /// How many steps it takes, each waiting for the one before.
    steps: usize,
    /// Kept until the part is committed.
    _part: Vec<Command>,
}

impl Parts<Command> for Encoding<'_> {
    type Prepared = Encoded;

    fn prepare(&mut self, part: Vec<Command>) -> Result<Encoded> {
        autoreleasepool(|_| {
            let commands = (self.worker.metal)
                .commandBuffer()
                .ok_or_else(|| Error::Backend("no Metal command buffer".into()))?;
            let steps = encode(&part, &commands)?;
            let uses = part.iter().flat_map(Command::uses);
            let uses =
                strongest(uses.map(|(allocation, mode)| (allocation.id(), allocation, mode)));
            let uses = uses
                .map(|(allocation, mode)| (Arc::clone(allocation), mode))
                .collect();
            Ok(Encoded {
                commands,
                wanted: Wanted::new(self.worker.user, uses),
                held: Held::new(&part),
                steps,
                _part: part,
            })
        })
    }

    fn after_waits(&mut self, waits: &[usize]) {
        if self.worker.notes() {
            self.waited = waits.to_vec();
        }
    }

    fn commit(&mut self, encoded: Encoded) -> Result<Completion> {
        let Encoded {
            commands,
            wanted,
            mut held,
            steps,
            _part: part,
        } = encoded;
        held.grants = wanted.grant();
        let (signal, done) = Signal::new();
        let waited = mem::take(&mut self.waited);
        let times = self.worker.notes().then(|| Noting {
            times: self.worker.times.clone(),
            sink: (self.worker.sink.as_ref()).map(|sink| (Arc::clone(sink), self.worker.id)),
            id: self.id,
            committed: host_time(),
            waited,
            launches: part.iter().filter_map(Command::launched).collect(),
            steps,
        });
        let at = self.committed;
        self.committed += 1;
        autoreleasepool(|_| {
            on_completed(&commands, held, times, signal, (self.owner.clone(), at));
            commands.commit();
        });
        Ok(done)
    }
}

/// What a part holds until the GPU has finished with it. Its grants are taken when it is committed.
struct Held {
    grants: Vec<Grant>,
    found: Vec<Arc<Found>>,
    flags: Vec<Flag>,
}

impl Held {
    fn new(part: &[Command]) -> Self {
        let (mut all_found, mut flags) = (Vec::<Arc<Found>>::new(), Vec::new());
        for (found, flag) in part
            .iter()
            .filter_map(Command::dispatch)
            .map(Dispatch::after)
        {
            // A layer's launches follow each other.
            let is_last = |found: &Arc<Found>| {
                all_found
                    .last()
                    .is_some_and(|last| Arc::ptr_eq(last, found))
            };
            all_found.extend(found.filter(|found| !is_last(found)).cloned());
            flags.extend(flag.cloned());
        }
        Self {
            grants: Vec::new(),
            found: all_found,
            flags,
        }
    }

    /// Lets go of all, and fails if a launch has set its flag.
    fn end(self) -> Result<()> {
        let Self {
            grants,
            found,
            flags,
        } = self;
        drop((grants, found));
        flags.iter().try_for_each(Flag::check)
    }
}

/// What is noted of a command buffer, once it has completed: where it goes (the timed queue's times, the sink with this queue's id),
/// and [`Ran`]'s fields but the GPU's times.
struct Noting {
    times: Option<Times>,
    sink: Option<(Arc<Sink>, QueueId)>,
    id: BatchId,
    committed: f64,
    waited: Vec<usize>,
    launches: Vec<&'static str>,
    steps: usize,
}

/// When `commands` complete: ends their access, resolves `signal`, and drops the share in the batch, in that order.
fn on_completed(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    held: Held,
    times: Option<Noting>,
    signal: Signal,
    (owner, at): (Owner<Pins>, usize),
) {
    let held = Mutex::new(Some((held, times, signal, owner)));
    let block = RcBlock::new(sendable(
        move |commands: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let Some((held, times, signal, owner)) = lock(&held).take() else {
                return;
            };
            // Nothing may unwind into Metal.
            let outcome = rheon_queue::contain(|| {
                let flagged = held.end();
                // SAFETY: Metal passes the command buffer that completed.
                let commands = unsafe { commands.as_ref() };
                let outcome = outcome(commands).and_then(|()| flagged.map_err(Arc::new));
                if let Some(Noting {
                    times,
                    sink,
                    id,
                    committed,
                    waited,
                    launches,
                    steps,
                }) = times
                {
                    let gpu = outcome.is_ok().then(|| ran(commands)).flatten();
                    let ran = Ran {
                        committed,
                        gpu,
                        waited,
                        launches,
                        steps,
                    };
                    if let Some((sink, queue)) = sink {
                        sink.note(queue, id, &ran);
                    }
                    if let Some(times) = times {
                        lock(&times).entry(id).or_default().push(ran);
                    }
                }
                outcome
            })
            .unwrap_or_else(panicked);
            if let Err(error) = &outcome {
                owner.fail_at(at, Arc::clone(error));
            }
            signal.resolve(outcome);
        },
    ));
    // SAFETY: the block is valid, and Metal copies it. It may be called on another thread; see `sendable`.
    unsafe { commands.addCompletedHandler(RcBlock::as_ptr(&block)) };
}

/// Checks that a completion handler may run on another thread.
const fn sendable<F>(handler: F) -> F
where
    F: Fn(NonNull<ProtocolObject<dyn MTLCommandBuffer>>) + Send + 'static,
{
    handler
}

/// When the GPU started and ended `commands`, which have completed, if it says.
pub fn ran(commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<[f64; 2]> {
    // SAFETY: both are properties of every command buffer, in seconds, as `f64`.
    let [start, end]: [f64; 2] = unsafe {
        [
            msg_send![commands, GPUStartTime],
            msg_send![commands, GPUEndTime],
        ]
    };
    (start > 0.0 && end >= start).then_some([start, end])
}

fn outcome(commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Outcome {
    if commands.status() == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let reason = commands.error().map_or_else(
        || "no reason given".into(),
        |e| e.localizedDescription().to_string(),
    );
    Err(Arc::new(Error::Backend(format!(
        "Metal commands failed: {reason}"
    ))))
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, thread};

    use rheon_core::{
        Backend as _, Batch as _, Completion as _, DType, Error, Queue as _, Signal as _,
        TensorDesc, TensorView,
    };

    use super::{Command, Step};
    use crate::Backend;

    #[test]
    fn a_panic_fails_its_batch_and_the_queue_keeps_running() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let desc = TensorDesc::new(DType::U8, [2]);
        let from = backend
            .upload(&TensorView::new(desc.clone(), &[1, 2]).unwrap())
            .unwrap();
        let mut to = backend.alloc(&desc).unwrap();

        // The panic comes after work that was submitted, and before work that wasn't.
        let mut after = backend.alloc(&desc).unwrap();
        let (gate, opened) = backend.host_completion().unwrap();
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        batch.wait(&opened);
        batch.steps.push(Step::Run(Command::Panic));
        batch.copy(&from, &mut after).unwrap();
        let done = queue.commit(batch);
        while to.to_bytes() != [1, 2] {
            thread::yield_now();
        }
        gate.complete(Ok(()));
        assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));
        assert_eq!(after.to_bytes(), [0, 0]);

        let mut batch = queue.batch();
        batch.copy(&from, &mut after).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(after.to_bytes(), [1, 2]);
    }
}
