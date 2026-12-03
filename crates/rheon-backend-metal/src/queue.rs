//! Command queues and the batches they run.

use std::{
    collections::{BTreeMap, HashMap},
    mem,
    ptr::NonNull,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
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
    memory::{Allocation, Grant},
    order::{Order, Owner},
    ready::Ready,
    unwind,
};

/// The batch's leases, pinned until it resolves.
pub type Leases = Vec<Lease<Backend>>;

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
        let (steps, leases) = (self.steps.len(), self.leases.len());
        let done = record(self);
        if done.is_err() {
            self.steps.truncate(steps);
            self.leases.truncate(leases);
        }
        done
    }
}

type Job = (BatchId, Vec<Step<Command>>, Owner<Leases>);

/// When the GPU ran each batch's command buffers: their starts and ends, in seconds. A buffer that failed, or whose times the
/// device doesn't tell, has none.
type Times = Arc<Mutex<HashMap<BatchId, Vec<Option<[f64; 2]>>>>>;

/// In-order queue: a Metal command queue, and a worker thread that submits to it.
#[derive(Debug)]
pub struct Queue {
    id: QueueId,
    submit: mpsc::Sender<Job>,
    order: Arc<Order<Leases>>,
    times: Option<Times>,
}

impl Queue {
    /// When the GPU ran the command buffers of the batch that `id` is of, in the order they ended: start and end in seconds. `None`
    /// for one whose times aren't known. Once the batch has completed, and once only: before, some may be missing. What nobody takes is
    /// kept as long as the queue. Nothing unless the queue is a
    /// [timed](Backend::new_timed_queue) one.
    pub fn take_times(&self, id: BatchId) -> Vec<Option<[f64; 2]>> {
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
                let submit = |part: Vec<Command>| worker.submit(&part, id, &owner);
                let outcome = unwind::contain(|| run(steps, submit)).unwrap_or_else(panicked);
                match outcome {
                    Ok(()) => owner.ran(),
                    Err(error) => owner.fail(error),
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
        }
    }

    fn commit(&self, batch: Batch) -> Completion {
        let Batch { id, steps, leases } = batch;
        let (signal, done) = Signal::new();
        let sent = self
            .order
            .add(signal, leases, |owner| self.submit.send((id, steps, owner)));
        // If the worker is gone, the batch comes back, and dropping its owner fails `done`.
        drop(sent);
        done
    }
}

fn panicked() -> Outcome {
    Err(Arc::new(Error::Backend("Metal worker panicked".into())))
}

struct Worker {
    metal: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    user: User,
    times: Option<Times>,
}

/// Submits `part`, if there is any, and waits until it has succeeded.
fn settle<C>(part: &mut Vec<C>, mut submit: impl FnMut(Vec<C>) -> Result<Completion>) -> Outcome {
    if part.is_empty() {
        return Ok(());
    }
    submit(mem::take(part))?.wait_outcome()
}

/// Passes the commands between waits and checks to `submit`, stopping at the first failure. Commands that aren't submitted drop here.
/// Waits for what has already succeeded cut nothing: otherwise the GPU would stop there.
fn run<C>(steps: Vec<Step<C>>, mut submit: impl FnMut(Vec<C>) -> Result<Completion>) -> Outcome {
    let mut part = Vec::new();
    for step in steps {
        match step {
            Step::Run(command) => part.push(command),
            Step::Wait(completion) if matches!(completion.poll(), Some(Ok(()))) => {}
            Step::Wait(completion) => {
                // First, so that a part's failure isn't held up by something that has yet to resolve.
                settle(&mut part, &mut submit)?;
                completion.wait_outcome()?;
            }
            Step::Check(check) => {
                settle(&mut part, &mut submit)?;
                check.run()?;
            }
        }
    }
    if !part.is_empty() {
        submit(part)?;
    }
    Ok(())
}

impl Worker {
    /// Encodes and commits one command buffer, and returns its completion.
    fn submit(&self, part: &[Command], id: BatchId, owner: &Owner<Leases>) -> Result<Completion> {
        autoreleasepool(|_| self.encode(part, id, owner))
    }

    fn encode(&self, part: &[Command], id: BatchId, owner: &Owner<Leases>) -> Result<Completion> {
        let held = Held::new(part, self.grants(part));
        let commands = self
            .metal
            .commandBuffer()
            .ok_or_else(|| Error::Backend("no Metal command buffer".into()))?;
        encode(part, &commands)?;
        let (signal, done) = Signal::new();
        let times = self.times.clone().map(|times| (times, id));
        on_completed(&commands, held, times, signal, owner.clone());
        commands.commit();
        Ok(done)
    }

    /// Access to every allocation the part uses, once for its strongest use.
    fn grants(&self, part: &[Command]) -> Vec<Grant> {
        let uses = part.iter().flat_map(Command::uses);
        let uses = strongest(uses.map(|(allocation, mode)| (allocation.id(), allocation, mode)));
        let uses = uses.map(|(allocation, mode)| (Arc::clone(allocation), mode));
        Grant::all(self.user, uses.collect())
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

/// What a part holds until the GPU has finished with it.
struct Held {
    grants: Vec<Grant>,
    found: Vec<Arc<Found>>,
    flags: Vec<Flag>,
}

impl Held {
    fn new(part: &[Command], grants: Vec<Grant>) -> Self {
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
            grants,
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
    times: Option<(Times, BatchId)>,
    signal: Signal,
    owner: Owner<Leases>,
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
                if let Some((times, id)) = times {
                    let ran = outcome.is_ok().then(|| ran(commands)).flatten();
                    lock(&times).entry(id).or_default().push(ran);
                }
                outcome
            })
            .unwrap_or_else(panicked);
            if let Err(error) = &outcome {
                owner.fail(Arc::clone(error));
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
fn ran(commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<[f64; 2]> {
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

    use super::{Arc, Command, Completion, Outcome, Signal, Step, Use, run, strongest, thread};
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
        let outcome = run(steps, |part| {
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
        run(steps, |part| {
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
        run(steps, |part| {
            parts.push(part);
            if let Some(signal) = signal.take() {
                signal.resolve(Ok(()));
            }
            Ok(resolved(Ok(())))
        })
        .unwrap();
        assert_eq!(parts, [vec![1, 2], vec![3]]);
    }

    /// What was recorded before it is submitted, and what comes after it isn't.
    #[test]
    fn a_wait_for_what_failed_fails_the_batch() {
        let failed = resolved(Err(Arc::new(Error::Unassigned)));
        let steps = vec![Step::Run(1), Step::Wait(failed), Step::Run(2)];
        let mut parts = Vec::new();
        let outcome = run(steps, |part| {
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
