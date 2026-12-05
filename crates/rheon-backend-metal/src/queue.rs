//! Command queues and the batches they run.

use std::{
    collections::{BTreeMap, HashMap},
    fmt, mem,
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
    backend::{self, Completion as _, DeviceBuffer as _},
    host::Outcome,
};

use crate::{
    Backend, Batch, Buffer, Completion, Signal,
    access::{self, Use, User},
    barrier::Running,
    dispatch::{Dispatch, Flag, Found},
    memory::{Allocation, Grant, Wanted},
    order::{Order, Owner},
    ready::Ready,
    unwind,
};

/// The batch's leases, pinned until it resolves.
pub type Leases = Vec<Lease<Backend>>;

/// What a batch holds until it resolves: its leases, and what it [keeps](Batch::keep).
pub type Pins = (Leases, Kept);

/// What a batch [keeps](Batch::keep).
#[derive(Default)]
pub struct Kept(pub Vec<Box<dyn Send>>);

impl fmt::Debug for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Kept({})", self.0.len())
    }
}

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
/// after another, as they mostly depend on the one before.
fn launch(dispatches: &[&Dispatch], commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    let missing = || Error::Backend("no Metal command encoder".into());
    if !dispatches.iter().any(|d| d.has_parts()) {
        let encoder = commands.computeCommandEncoder().ok_or_else(missing)?;
        Dispatch::encode_all(dispatches, &encoder, |_| ());
        encoder.endEncoding();
        return Ok(());
    }
    let encoder = commands
        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        .ok_or_else(missing)?;
    let mut running = Running::default();
    Dispatch::encode_all(dispatches, &encoder, |dispatch| {
        if running.add(dispatch.spans()) {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    });
    encoder.endEncoding();
    Ok(())
}

/// Encodes `part`.
fn encode(part: &[Command], commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    let missing = || Error::Backend("no Metal command encoder".into());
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
                launch(&dispatches, commands)?;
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
            }
            #[cfg(test)]
            Command::Panic => {}
        }
    }
    Ok(())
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

    /// Checks and copies the tokens.
    pub fn run(&self) -> Result<()> {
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

/// A step of a batch of commands `C`.
pub enum Step<C> {
    /// Checks tokens, once the commands before it have succeeded.
    #[cfg_attr(not(feature = "base"), allow(dead_code))]
    Check(Check),
    /// Waits for a completion.
    Wait(Completion),
    /// Runs a command.
    Run(C),
}

impl Batch {
    /// Keeps `value` until the batch resolves: once the GPU has finished all of it, or it has failed. For what another device's
    /// driver mustn't use again while the GPU may still read it.
    pub fn keep(&mut self, value: impl Send + 'static) {
        self.kept.0.push(Box::new(value));
    }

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

type Job = (BatchId, Vec<Step<Command>>, Owner<Pins>);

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
/// runs what it's given.
pub fn spawn(device: &ProtocolObject<dyn MTLDevice>, ready: &Ready, notes: bool) -> Result<Queue> {
    let metal = device
        .newCommandQueue()
        .ok_or_else(|| Error::Backend("no Metal command queue".into()))?;
    ready.tell(&metal);
    let times = notes.then(Times::default);
    let worker = Worker {
        metal,
        user: User::Queue(access::unique_id()),
        times: times.clone(),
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
                let outcome = unwind::contain(|| run(steps, &mut parts)).unwrap_or_else(panicked);
                match outcome {
                    Ok(()) => owner.ran(),
                    // After every part committed: one of those that fails comes first.
                    Err(error) => owner.fail_at(parts.committed, error),
                }
            }
        })?;
    Ok(Queue {
        id: QueueId::unique(),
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
    times: Option<Times>,
}

/// Encodes parts of commands, and commits them.
trait Parts<C> {
    /// A part, encoded but not committed. Dropped, it is never run.
    type Prepared;
    /// Encodes `part`.
    fn prepare(&mut self, part: Vec<C>) -> Result<Self::Prepared>;
    /// Commits what was prepared, once nothing else uses what it uses, and returns its completion.
    fn commit(&mut self, prepared: Self::Prepared) -> Result<Completion>;
    /// The next part committed is the one after `waits`, by their place among the batch's waits.
    fn after_waits(&mut self, _waits: &[usize]) {}
}

/// `f`'s result, a panic as a failure.
fn contained<T>(f: impl FnOnce() -> Result<T>) -> std::result::Result<T, Arc<Error>> {
    unwind::contain(|| f().map_err(Arc::new)).unwrap_or_else(|| Err(panic()))
}

/// `result`, unless a part in `running` fails: that comes first.
fn after_running<T>(
    result: std::result::Result<T, Arc<Error>>,
    running: &mut Vec<Completion>,
) -> std::result::Result<T, Arc<Error>> {
    if result.is_err() {
        settle(running)?;
    }
    result
}

/// Commits `part`, if there is any, after `running`, and returns its completion.
fn commit<C>(
    part: &mut Vec<C>,
    parts: &mut impl Parts<C>,
    running: &mut Vec<Completion>,
) -> std::result::Result<Option<Completion>, Arc<Error>> {
    if part.is_empty() {
        return Ok(None);
    }
    let part = mem::take(part);
    let committed = contained(|| {
        let prepared = parts.prepare(part)?;
        parts.commit(prepared)
    });
    after_running(committed, running).map(Some)
}

/// Waits until each of `running` has succeeded, in order.
fn settle(running: &mut Vec<Completion>) -> Outcome {
    running.drain(..).try_for_each(|done| done.wait_outcome())
}

/// Whether `completion` has succeeded.
fn succeeded(completion: &Completion) -> bool {
    matches!(completion.poll(), Some(Ok(())))
}

/// Whether `completion` has failed.
fn failed(completion: &Completion) -> bool {
    matches!(completion.poll(), Some(Err(_)))
}

/// Passes the commands between waits and checks to `parts`, stopping at the first failure. Commands that aren't committed drop here.
/// Waits for what has already succeeded cut nothing: otherwise the GPU would stop there.
///
/// At waits, the commands up to the next wait for what hasn't succeeded yet, or check, are encoded while what is before them, and what
/// they wait for, run. They are committed once the waits have succeeded, behind what is before them, which may still run: if that
/// fails, their outputs aren't known. They are dropped if a wait, or what is before them, fails first. Failures are reported in
/// batch order, encoding's last; of adjacent waits, the first known to have failed. Commands after a wait for what has already
/// failed aren't encoded.
fn run<C, P: Parts<C>>(steps: Vec<Step<C>>, parts: &mut P) -> Outcome {
    let (mut part, mut steps) = (Vec::new(), steps.into_iter().peekable());
    // The parts committed, in order, not known to have succeeded yet.
    let mut running: Vec<Completion> = Vec::new();
    // Waits so far, and of those before the part to come, the places of those that hadn't succeeded.
    let (mut seen, mut unresolved) = (0, Vec::new());
    while let Some(step) = steps.next() {
        match step {
            Step::Run(command) => part.push(command),
            Step::Wait(completion) if succeeded(&completion) => seen += 1,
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
                    Step::Check(_) => false,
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
                        Step::Check(_) => {}
                    }
                }
                let known = waits.iter().any(failed);
                let prepared =
                    (!after.is_empty() && !known).then(|| contained(|| parts.prepare(after)));
                // What runs fails before what is waited for, if at all: a wait for what never comes doesn't hold that up.
                if !Completion::wait_all(&waits, &running) {
                    settle(&mut running)?;
                    if let Some(wait) = waits.iter().find(|wait| failed(wait)) {
                        wait.wait_outcome()?;
                    }
                }
                running.retain(|done| !succeeded(done));
                if let Some(prepared) = prepared {
                    let prepared = after_running(prepared, &mut running)?;
                    parts.after_waits(&unresolved);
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
        }
    }
    commit(&mut part, parts, &mut running)?;
    Ok(())
}

/// A function that commits a part, for tests: preparing a part only keeps it.
#[cfg(test)]
impl<C, F: FnMut(Vec<C>) -> Result<Completion>> Parts<C> for F {
    type Prepared = Vec<C>;

    fn prepare(&mut self, part: Vec<C>) -> Result<Vec<C>> {
        Ok(part)
    }

    fn commit(&mut self, part: Vec<C>) -> Result<Completion> {
        self(part)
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
            encode(&part, &commands)?;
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
                _part: part,
            })
        })
    }

    fn after_waits(&mut self, waits: &[usize]) {
        if self.worker.times.is_some() {
            self.waited = waits.to_vec();
        }
    }

    fn commit(&mut self, encoded: Encoded) -> Result<Completion> {
        let Encoded {
            commands,
            wanted,
            mut held,
            _part,
        } = encoded;
        held.grants = wanted.grant();
        let (signal, done) = Signal::new();
        let waited = mem::take(&mut self.waited);
        let times = (self.worker.times.clone()).map(|times| (times, self.id, host_time(), waited));
        let at = self.committed;
        self.committed += 1;
        autoreleasepool(|_| {
            on_completed(&commands, held, times, signal, (self.owner.clone(), at));
            commands.commit();
        });
        Ok(done)
    }
}

/// Each id's value once, with its strongest use, in order of the ids.
fn strongest<T>(uses: impl Iterator<Item = (u64, T, Use)>) -> impl Iterator<Item = (T, Use)> {
    let mut merged = BTreeMap::new();
    for (id, value, mode) in uses {
        let (_, strongest) = merged.entry(id).or_insert((value, mode));
        *strongest = mode.max(*strongest);
    }
    merged.into_values()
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

/// When `commands` complete: ends their access, resolves `signal`, and drops the share in the batch, in that order.
fn on_completed(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    held: Held,
    times: Option<(Times, BatchId, f64, Vec<usize>)>,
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
            let outcome = unwind::contain(|| {
                let flagged = held.end();
                // SAFETY: Metal passes the command buffer that completed.
                let commands = unsafe { commands.as_ref() };
                let outcome = outcome(commands).and_then(|()| flagged.map_err(Arc::new));
                if let Some((times, id, committed, waited)) = times {
                    let gpu = outcome.is_ok().then(|| ran(commands)).flatten();
                    lock(&times).entry(id).or_default().push(Ran {
                        committed,
                        gpu,
                        waited,
                    });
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
    use std::{assert_matches, collections::VecDeque};

    use rheon_core::{
        Backend as _, Batch as _, Completion as _, DType, Error, Queue as _, Signal as _,
        TensorDesc, TensorView,
    };

    use std::sync::mpsc;

    use super::{
        Arc, Command, Completion, Duration, Outcome, Signal, Step, Use, run, strongest, thread,
    };
    use crate::Backend;

    fn resolved(outcome: Outcome) -> Completion {
        let (signal, done) = Signal::new();
        signal.resolve(outcome);
        done
    }

    /// A failed part stops its batch even though what the batch waits for next never resolves.
    #[test]
    fn a_failed_part_is_seen_before_the_next_wait() {
        let (_held, never) = Signal::new();
        let steps = vec![Step::Run(1), Step::Run(2), Step::Wait(never), Step::Run(3)];
        let mut parts = Vec::new();
        let outcome = run(steps, &mut |part| {
            parts.push(part);
            Ok(resolved(Err(Arc::new(Error::Unassigned))))
        });
        assert_matches!(outcome, Err(e) if matches!(*e, Error::Unassigned));
        assert_eq!(parts, [[1, 2]]);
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

    fn failed(why: &str) -> Outcome {
        Err(Arc::new(Error::Backend(why.into())))
    }

    /// Whether `outcome` failed for `why`.
    fn failed_for(outcome: &Outcome, why: &str) -> bool {
        matches!(outcome, Err(e) if matches!(&**e, Error::Backend(m) if m == why))
    }

    /// Parts that tell what is done with them, and in which order.
    #[derive(Default)]
    struct Told {
        done: Vec<(&'static str, Vec<i32>)>,
        /// What waits are for, each resolved with its outcome when the part that starts with its command is prepared.
        waits: Vec<(i32, Signal, Completion, Outcome)>,
        /// How each of those was just before it resolved.
        seen: Vec<Option<crate::Result<()>>>,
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

    impl super::Parts<i32> for Told {
        type Prepared = Vec<i32>;

        fn prepare(&mut self, part: Vec<i32>) -> crate::Result<Vec<i32>> {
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
                    Err(Error::Backend("prepare".into()))
                }
                _ => Ok(part),
            }
        }

        fn commit(&mut self, part: Vec<i32>) -> crate::Result<Completion> {
            let done = self
                .commits
                .iter()
                .find(|(first, _)| part.first() == Some(first));
            let done = done.map_or_else(|| resolved(Ok(())), |(_, done)| done.clone());
            self.at_commit
                .push(self.watched.iter().map(super::succeeded).collect());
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
            (failed("prefix"), failed("dependency"), false, "prefix"),
            (Ok(()), failed("dependency"), false, "dependency"),
            (Ok(()), Ok(()), false, "prepare"),
            (failed("prefix"), Ok(()), true, "prefix"),
            (Ok(()), failed("dependency"), true, "dependency"),
            (Ok(()), Ok(()), true, "Metal worker panicked"),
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
        prefix_done.resolve(failed("prefix"));
        let (outcome, done) = outcome.recv_timeout(patience).unwrap();
        assert!(failed_for(&outcome, "prefix"), "{outcome:?}");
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
                commits: vec![(1, resolved(failed("earlier")))],
                prepare_fails: Some((2, panics)),
                ..Told::default()
            };
            let outcome = run(steps, &mut told);
            assert!(failed_for(&outcome, "earlier"), "{outcome:?}");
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
            commits: vec![(2, resolved(failed("part")))],
            ..Told::default()
        };
        let outcome = run(steps, &mut told);
        assert!(failed_for(&outcome, "part"), "{outcome:?}");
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
            Step::Wait(resolved(failed("dependency"))),
            Step::Run(2),
        ];
        let mut told = Told::default();
        let outcome = run(steps, &mut told);
        assert!(failed_for(&outcome, "dependency"), "{outcome:?}");
        assert_eq!(told.done(), [("prepare", &[1][..]), ("commit", &[1])]);
    }

    /// What was recorded before it is submitted, and what comes after it isn't.
    #[test]
    fn a_wait_for_what_failed_fails_the_batch() {
        let failed = resolved(Err(Arc::new(Error::Unassigned)));
        let steps = vec![Step::Run(1), Step::Wait(failed), Step::Run(2)];
        let mut parts = Vec::new();
        let outcome = run(steps, &mut |part| {
            parts.push(part);
            Ok(resolved(Ok(())))
        });
        assert_matches!(outcome, Err(e) if matches!(*e, Error::Unassigned));
        assert_eq!(parts, [[1]]);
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
