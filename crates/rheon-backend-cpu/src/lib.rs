//! Reference CPU backend.
//!
//! Each [`Queue`] runs its batches in commit order on a worker thread. Committing never blocks, so a batch
//! may wait on a completion whose producer is committed or signalled later. Commands are a closed `enum`;
//! the execution path has no trait objects.
//!
//! Buffers can't be cloned outside this crate, so a reference borrowed from a [`Lease`] can't outlive it:
//!
//! ```compile_fail
//! let buffer = rheon_backend_cpu::Buffer::from_f32s(&[1.0]);
//! let alias = buffer.clone();
//! ```

use std::{
    collections::HashMap,
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Condvar, Mutex, PoisonError, RwLock, mpsc},
    thread,
};

use rheon_core::{
    BatchId, DType, Dense, Error, ExpertKey, ExpertStore, Lease, MoeBlock, MoeCombine, MoeExperts,
    PickRows, Priority, Result, Routing, Slot, TensorDesc,
    backend::{self, DeviceBuffer as _},
};

/// The CPU backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct Backend;

impl Backend {
    /// Creates the backend.
    pub const fn new() -> Self {
        Self
    }
}

impl backend::Backend for Backend {
    type Buffer = Buffer;
    type Queue = Queue;
    type Batch = Batch;
    type Completion = Completion;
    type Signal = Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<Buffer> {
        Ok(Buffer::from_bytes(vec![0; desc.byte_len()]))
    }

    fn new_queue(&self) -> Result<Queue> {
        Queue::spawn()
    }

    fn host_completion(&self) -> Result<(Signal, Completion)> {
        Ok(Signal::new())
    }
}

type Bytes = Arc<RwLock<Vec<u8>>>;

/// Host memory. Not `Clone`: aliases exist only inside this crate, for queued commands.
#[derive(Debug, Default)]
pub struct Buffer(Bytes);

impl Buffer {
    /// Wraps `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(Arc::new(RwLock::new(bytes)))
    }

    /// A buffer holding `values` as native-endian `f32`.
    pub fn from_f32s(values: &[f32]) -> Self {
        Self::from_bytes(values.iter().flat_map(|v| v.to_ne_bytes()).collect())
    }

    /// The contents as native-endian `f32`. Trailing bytes short of a whole value are ignored.
    pub fn to_f32s(&self) -> Vec<f32> {
        read_f32s(&self.0)
    }

    /// Overwrites the contents with `values`, which must fill the buffer exactly.
    pub fn write_f32s(&mut self, values: &[f32]) -> Result<()> {
        write_f32s(&self.0, values)
    }

    fn alias(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl backend::DeviceBuffer for Buffer {
    type Writer = Writer;

    fn byte_len(&self) -> usize {
        self.0.read().unwrap_or_else(PoisonError::into_inner).len()
    }

    fn writer(&mut self) -> Writer {
        Writer(Arc::clone(&self.0))
    }

    /// Writers and queued commands each hold an alias; a command drops its aliases once it has run.
    fn in_use(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

/// Write access to a [`Buffer`], from [`DeviceBuffer::writer`](backend::DeviceBuffer::writer).
#[derive(Debug)]
pub struct Writer(Bytes);

impl Writer {
    /// Overwrites the contents with `values`, which must fill the buffer exactly.
    pub fn write_f32s(&self, values: &[f32]) -> Result<()> {
        write_f32s(&self.0, values)
    }
}

fn read_f32s(bytes: &Bytes) -> Vec<f32> {
    let bytes = bytes.read().unwrap_or_else(PoisonError::into_inner);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn write_f32s(bytes: &Bytes, values: &[f32]) -> Result<()> {
    let mut bytes = bytes.write().unwrap_or_else(PoisonError::into_inner);
    if bytes.len() != values.len() * 4 {
        return Err(Error::Shape(format!(
            "{} f32 values into a {}-byte buffer",
            values.len(),
            bytes.len()
        )));
    }
    for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *dst = v.to_ne_bytes();
    }
    Ok(())
}

/// Outcome shared by a completion's handles. Failures are shared, not re-wrapped, along a chain of waits.
type Outcome = std::result::Result<(), Arc<Error>>;

/// A one-shot completion point, created only with its producer.
#[derive(Clone, Debug)]
pub struct Completion(Arc<CompletionState>);

#[derive(Debug, Default)]
struct CompletionState {
    outcome: Mutex<Option<Outcome>>,
    resolved: Condvar,
}

impl Completion {
    fn resolve(&self, outcome: Outcome) {
        let mut slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(outcome);
            self.0.resolved.notify_all();
        }
    }

    fn wait_outcome(&self) -> Outcome {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let slot = self
            .0
            .resolved
            .wait_while(slot, |o| o.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().unwrap_or(Ok(()))
    }
}

impl backend::Completion for Completion {
    fn poll(&self) -> Option<Result<()>> {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().map(|o| o.map_err(Error::Upstream))
    }

    fn wait_host(&self) -> Result<()> {
        self.wait_outcome().map_err(Error::Upstream)
    }
}

/// The single producer of a completion. Dropping it unresolved fails the completion with
/// [`Error::Abandoned`]; queued batches hold one, so a stopped queue fails them rather than hanging.
#[derive(Debug)]
pub struct Signal(Option<Completion>);

impl Signal {
    fn new() -> (Self, Completion) {
        let completion = Completion(Arc::default());
        (Self(Some(completion.clone())), completion)
    }

    fn resolve(mut self, outcome: Outcome) {
        if let Some(completion) = self.0.take() {
            completion.resolve(outcome);
        }
    }
}

impl backend::Signal for Signal {
    fn complete(self, outcome: Result<()>) {
        self.resolve(outcome.map_err(Arc::new));
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        if let Some(completion) = self.0.take() {
            completion.resolve(Err(Arc::new(Error::Abandoned)));
        }
    }
}

/// A command run by the queue worker.
enum Command {
    /// Overwrites `dst`.
    Write { dst: Buffer, values: Vec<f32> },
    /// Row `i` of `out` gets expert `i`'s SwiGLU output on `x`.
    Experts {
        x: Buffer,
        experts: Vec<Lease<Backend>>,
        out: Buffer,
    },
    /// Weighted sum of per-pick rows, in combine order.
    Combine {
        route: Routing,
        parts: Vec<(Vec<usize>, Buffer)>,
        out: Buffer,
    },
    #[cfg(test)]
    Panic,
}

impl Command {
    fn run(self) -> Result<()> {
        match self {
            Self::Write { dst, values } => write_f32s(&dst.0, &values),
            Self::Experts { x, experts, out } => {
                let x = x.to_f32s();
                let mut rows = Vec::with_capacity(experts.len() * x.len());
                for expert in &experts {
                    rows.extend(swiglu(&x, &expert.buffer().to_f32s())?);
                }
                write_f32s(&out.0, &rows)
            }
            Self::Combine { route, parts, out } => {
                let hidden = out.byte_len() / 4;
                let mut rows: Vec<&[f32]> = vec![&[]; route.picks()];
                let parts: Vec<(Vec<usize>, Vec<f32>)> =
                    parts.into_iter().map(|(p, b)| (p, b.to_f32s())).collect();
                for (positions, values) in &parts {
                    for (&pick, row) in positions.iter().zip(values.chunks_exact(hidden)) {
                        rows[pick] = row;
                    }
                }
                let mut acc = vec![0.0_f32; hidden];
                for pick in route.combine_order() {
                    for (a, v) in acc.iter_mut().zip(rows[pick]) {
                        *a += route.weights[pick] * v;
                    }
                }
                write_f32s(&out.0, &acc)
            }
            #[cfg(test)]
            Self::Panic => panic!("test command"),
        }
    }
}

enum Step {
    Wait(Completion),
    Run(Command),
}

/// Commands for one commit.
pub struct Batch {
    id: BatchId,
    steps: Vec<Step>,
    leases: Vec<Lease<Backend>>,
}

impl Batch {
    /// Encodes an overwrite of `dst` with `values`, which must fill it exactly.
    pub fn write_f32s(&mut self, dst: &mut Buffer, values: Vec<f32>) -> Result<()> {
        if dst.byte_len() != values.len() * 4 {
            return Err(Error::Shape(format!(
                "{} f32 values into a {}-byte buffer",
                values.len(),
                dst.byte_len()
            )));
        }
        self.steps.push(Step::Run(Command::Write {
            dst: dst.alias(),
            values,
        }));
        Ok(())
    }

    fn run(&mut self, command: Command) {
        self.steps.push(Step::Run(command));
    }

    /// Runs the steps in order, stopping at the first failure. Unrun commands (and their leases) drop here.
    fn execute(steps: Vec<Step>) -> Outcome {
        for step in steps {
            match step {
                Step::Wait(completion) => completion.wait_outcome()?,
                Step::Run(command) => command.run().map_err(Arc::new)?,
            }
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
}

/// In-order queue backed by a worker thread.
#[derive(Debug)]
pub struct Queue {
    submit: mpsc::Sender<(Batch, Signal)>,
}

impl Queue {
    fn spawn() -> Result<Self> {
        let (submit, batches) = mpsc::channel::<(Batch, Signal)>();
        thread::Builder::new()
            .name("rheon-cpu-queue".into())
            .spawn(move || {
                for (Batch { steps, leases, .. }, done) in batches {
                    let outcome = panic::catch_unwind(AssertUnwindSafe(|| Batch::execute(steps)))
                        .unwrap_or_else(|_| {
                            Err(Arc::new(Error::Backend("CPU command panicked".into())))
                        });
                    // Unpin before resolving, so observers of `done` see the slots free.
                    drop(leases);
                    done.resolve(outcome);
                }
            })?;
        Ok(Self { submit })
    }
}

impl backend::Queue<Backend> for Queue {
    fn batch(&self) -> Batch {
        Batch {
            id: BatchId::unique(),
            steps: Vec::new(),
            leases: Vec::new(),
        }
    }

    fn commit(&self, batch: Batch) -> Completion {
        let (signal, done) = Signal::new();
        // If the worker is gone, the returned batch and its signal drop here and fail `done`.
        drop(self.submit.send((batch, signal)));
        done
    }
}

/// Floats in `buffer`, which must be a non-empty whole number of `f32`s.
fn f32_len(buffer: &Buffer, what: &str) -> Result<usize> {
    let bytes = buffer.byte_len();
    if bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(Error::Shape(format!(
            "{what} of {bytes} bytes is not a non-empty f32 vector"
        )));
    }
    Ok(bytes / 4)
}

/// Dense SwiGLU experts in `f32`.
///
/// Each expert buffer is `gate [I×H]`, `up [I×H]`, `down [H×I]`, row-major, where `H` is the length of `x`
/// and `I ≥ 1`.
impl MoeExperts<Dense> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        x: &Buffer,
        experts: Vec<Lease<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let hidden = f32_len(x, "x")?;
        for expert in &experts {
            let params = f32_len(expert.buffer(), "expert")?;
            if !params.is_multiple_of(3 * hidden) {
                return Err(Error::Shape(format!(
                    "expert of {params} f32 for hidden size {hidden}"
                )));
            }
        }
        if out.byte_len() != experts.len() * hidden * 4 {
            return Err(Error::Shape(format!(
                "{} experts × {hidden} f32 into a {}-byte buffer",
                experts.len(),
                out.byte_len()
            )));
        }
        for expert in &experts {
            backend::Batch::wait(batch, expert.loaded());
        }
        batch.run(Command::Experts {
            x: x.alias(),
            experts,
            out: out.alias(),
        });
        Ok(())
    }
}

impl MoeCombine for Backend {
    fn moe_combine(
        &self,
        batch: &mut Batch,
        route: &Routing,
        parts: &[PickRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        route.validate()?;
        let hidden = f32_len(out, "out")?;
        let mut covered = vec![false; route.picks()];
        for part in parts {
            if part.rows.byte_len() != part.positions.len() * hidden * 4 {
                return Err(Error::Shape(format!(
                    "{} picks × {hidden} f32 in a {}-byte buffer",
                    part.positions.len(),
                    part.rows.byte_len()
                )));
            }
            for &pick in part.positions {
                match covered.get_mut(pick) {
                    Some(seen @ false) => *seen = true,
                    _ => {
                        return Err(Error::Shape(format!(
                            "pick {pick} missing from the route or repeated"
                        )));
                    }
                }
            }
        }
        if covered.contains(&false) {
            return Err(Error::Shape("parts don't cover every pick".into()));
        }
        batch.run(Command::Combine {
            route: route.clone(),
            parts: parts
                .iter()
                .map(|p| (p.positions.to_vec(), p.rows.alias()))
                .collect(),
            out: out.alias(),
        });
        Ok(())
    }
}

/// Uses the default composition: experts into scratch, then combine.
impl MoeBlock<Dense> for Backend {}

fn swiglu(x: &[f32], params: &[f32]) -> Result<Vec<f32>> {
    let hidden = x.len();
    if hidden == 0 || params.is_empty() || !params.len().is_multiple_of(3 * hidden) {
        return Err(Error::Shape(format!(
            "expert of {} f32 for hidden size {hidden}",
            params.len()
        )));
    }
    let inter = params.len() / (3 * hidden);
    let (gate, rest) = params.split_at(inter * hidden);
    let (up, down) = rest.split_at(inter * hidden);
    let act: Vec<f32> = gate
        .chunks_exact(hidden)
        .zip(up.chunks_exact(hidden))
        .map(|(g, u)| silu(dot(g, x)) * dot(u, x))
        .collect();
    Ok(down.chunks_exact(inter).map(|row| dot(row, &act)).collect())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Reference resident store: every expert's `f32` weights are supplied up front and loaded on demand into
/// a fixed set of slots.
#[derive(Debug)]
pub struct ResidentStore {
    backend: Backend,
    params: HashMap<ExpertKey, Vec<f32>>,
    slots: Mutex<Vec<Arc<Slot<Backend>>>>,
}

impl ResidentStore {
    /// A store with `slots` slots over `params`. All experts must have the same size.
    pub fn new(
        slots: u32,
        params: impl IntoIterator<Item = (ExpertKey, Vec<f32>)>,
    ) -> Result<Self> {
        let params: HashMap<_, _> = params.into_iter().collect();
        let mut lens = params.values().map(Vec::len);
        let len = lens.next().unwrap_or(0);
        if lens.any(|l| l != len) {
            return Err(Error::Shape("experts differ in size".into()));
        }
        let backend = Backend;
        let desc = TensorDesc::new(DType::F32, [len]);
        let slots = (0..slots)
            .map(|i| Slot::new(&backend, i, &desc))
            .collect::<Result<_>>()?;
        Ok(Self {
            backend,
            params,
            slots: Mutex::new(slots),
        })
    }
}

impl ExpertStore<Backend> for ResidentStore {
    fn request(&self, layer: u16, ids: &[u16], _prio: Priority) -> Result<Vec<Lease<Backend>>> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        let mut leases = Vec::with_capacity(ids.len());
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            if let Some(hit) = slots.iter().find(|s| s.key() == Some(key)) {
                leases.push(Slot::lease(hit)?);
                continue;
            }
            let params = self
                .params
                .get(&key)
                .ok_or_else(|| Error::InvalidConfig(format!("no weights for {key:?}")))?;
            // Leases taken earlier in this request keep their slots busy, so each pick gets its own slot.
            let free = slots
                .iter_mut()
                .find(|s| !Slot::is_busy(s))
                .ok_or(Error::Pinned)?;
            let fill = Slot::assign(free, key, &self.backend)?;
            let outcome = fill.writer().write_f32s(params);
            fill.finish(outcome);
            leases.push(Slot::lease(free)?);
        }
        Ok(leases)
    }

    fn hint(&self, _layer: u16, _ids: &[u16]) {}
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Completion as _, Queue as _};

    use super::*;

    #[test]
    fn panicking_command_fails_its_batch_and_the_queue_keeps_running() {
        let queue = Queue::spawn().unwrap();
        let mut batch = queue.batch();
        batch.run(Command::Panic);
        assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));

        let mut out = Buffer::from_f32s(&[0.0]);
        let mut batch = queue.batch();
        batch.write_f32s(&mut out, vec![2.0]).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(out.to_f32s(), [2.0]);
    }
}
