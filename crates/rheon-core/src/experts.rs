//! Expert store trait, slots, fills and leases.
//!
//! A [`Slot`] holds one expert's buffer: one that it allocates, or that it is given while nothing uses it, such as a
//! [part of a block](crate::Blocks), so that no writer to it exists outside the slot. A store keeps exactly one
//! `Arc<Slot>` per slot. Every [`Fill`] (an in-flight load) and every [`Lease`] (a reader) holds another.
//! [`Slot::assign`] needs the store's `Arc` to be the only one, and the buffer not to be
//! [in use](DeviceBuffer::in_use) by any queued command. So a slot can't be reassigned while a load is still writing it
//! or any reader (a lease, or a command that read the buffer through one) still uses it, and a late write can never land
//! in a newer expert. A slot that its store drops keeps its buffer until the last of those has gone.
//!
//! Writes go only through a fill's [`Writer`](DeviceBuffer::Writer). The fill's completion is created by
//! [`Slot::assign`] itself, so readers always wait on the load that writes the slot.
//!
//! Submitted work keeps its leases until its batch completes ([`Batch::retain`], or by moving them into
//! an op), so a slot stays pinned until its last reader is done.
//!
//! [`Batch::retain`]: crate::Batch::retain

use std::{
    cell::Cell,
    marker::PhantomData,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use crate::{
    Activations, Backend, Completion as _, DType, DeviceBuffer, Error, Resource, Result, Routing,
    Signal as _, TensorDesc,
};

/// Identifies one expert of one MoE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    /// MoE layer index.
    pub layer: u16,
    /// Expert index within the layer.
    pub expert: u16,
}

/// Whether a guesser takes an observation: not at all, if it is there, or only if it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Need {
    /// It doesn't take it.
    #[default]
    No,
    /// It takes it where it is there, and guesses without it elsewhere.
    Optional,
    /// It can't guess without it.
    Required,
}

/// What a guesser, as made, observes of each layer beside which asked for its experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Observing {
    /// Whether it needs the rows each layer's router read. Required or not at all: nothing tells a rank when it would have them.
    pub router_input: bool,
    /// Each layer's whole route, which only the rank that routes has.
    pub picks: Need,
}

impl Observing {
    /// Observes nothing.
    pub const NOTHING: Self = Self {
        router_input: false,
        picks: Need::No,
    };

    /// Whether it observes anything.
    pub fn any(self) -> bool {
        self != Self::NOTHING
    }

    /// As a byte: the router's rows its first bit, the picks its next two (none, optional, required).
    pub fn to_byte(self) -> u8 {
        let picks = match self.picks {
            Need::No => 0,
            Need::Optional => 1,
            Need::Required => 2,
        };
        u8::from(self.router_input) | (picks << 1)
    }

    /// Of `byte`, as [`to_byte`](Self::to_byte) writes it; none for bits it doesn't write.
    pub fn from_byte(byte: u8) -> Option<Self> {
        let picks = match (byte >> 1) & 0b11 {
            0 => Need::No,
            1 => Need::Optional,
            2 => Need::Required,
            _ => return None,
        };
        (byte >> 3 == 0).then_some(Self {
            router_input: byte & 1 == 1,
            picks,
        })
    }
}

/// What `guesses` observes where it guesses at all, and nothing where it doesn't ([`Guesses::on`]): what it is shown, and held to.
pub fn observed_by(guesses: &(impl Guesses + ?Sized)) -> Observing {
    if guesses.on() {
        guesses.observing()
    } else {
        Observing::NOTHING
    }
}

/// What a lowering tells a guesser of experts: which layer asked for its own, and what its router read. `()` tells nothing.
pub trait Guesses: Send + Sync {
    /// Whether it may guess at all: a lowering for one that can't need not split, or read rows, for it.
    const ON: bool = true;

    /// Whether it guesses: one that may can still be off, as [`ON`](Self::ON) says of a type.
    fn on(&self) -> bool {
        Self::ON
    }

    /// Lets go of every guess it holds: for what needs their room now.
    fn let_go(&self) {}

    /// `layer` asked for its own experts: guesses held for it, and for earlier layers, aren't needed any more.
    fn asked(&self, layer: u16) {
        let _ = layer;
    }

    /// What it observes, as made: what it must be shown to guess, and what it takes if it is there.
    fn observing(&self) -> Observing;

    /// Fails unless it can score the gates it would apply to rows of type `rows` that `layer`'s router read. By default it can.
    fn accepts(&self, layer: u16, rows: Activations) -> Result<()> {
        let _ = (layer, rows);
        Ok(())
    }

    /// `layer`'s router read `x`: `rows` rows of `dtype`, which are done. Called after the layer asked for its own, and only where
    /// the guesser observes the router's rows.
    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        let _ = (layer, x, dtype, rows);
    }

    /// Whether it holds a guess of `key`, until its layer asks: to tell a miss it guessed too late from one it didn't guess.
    fn holds(&self, key: ExpertKey) -> bool {
        let _ = key;
        false
    }

    /// What each row of `layer` picked, on the rank that routes, before the layer asks: for measuring guesses. Called only where the
    /// guesser observes picks.
    fn picked(&self, layer: u16, route: &Routing) {
        let _ = (layer, route);
    }
}

impl Guesses for () {
    const ON: bool = false;

    fn observing(&self) -> Observing {
        Observing::NOTHING
    }
}

/// A guesser that may be there.
impl<G: Guesses> Guesses for Option<G> {
    const ON: bool = G::ON;

    fn on(&self) -> bool {
        self.as_ref().is_some_and(G::on)
    }

    fn observing(&self) -> Observing {
        self.as_ref().map_or(Observing::NOTHING, G::observing)
    }

    fn accepts(&self, layer: u16, rows: Activations) -> Result<()> {
        self.as_ref()
            .map_or(Ok(()), |guesses| guesses.accepts(layer, rows))
    }

    fn let_go(&self) {
        if let Some(guesses) = self {
            guesses.let_go();
        }
    }

    fn asked(&self, layer: u16) {
        if let Some(guesses) = self {
            guesses.asked(layer);
        }
    }

    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        if let Some(guesses) = self {
            guesses.saw(layer, x, dtype, rows);
        }
    }

    fn holds(&self, key: ExpertKey) -> bool {
        self.as_ref().is_some_and(|guesses| guesses.holds(key))
    }

    fn picked(&self, layer: u16, route: &Routing) {
        if let Some(guesses) = self {
            guesses.picked(layer, route);
        }
    }
}

/// A guesser that is shared: by a pass, and whoever reads how it does.
impl<G: Guesses + ?Sized> Guesses for Arc<G> {
    const ON: bool = G::ON;

    fn on(&self) -> bool {
        (**self).on()
    }

    fn observing(&self) -> Observing {
        (**self).observing()
    }

    fn accepts(&self, layer: u16, rows: Activations) -> Result<()> {
        (**self).accepts(layer, rows)
    }

    fn let_go(&self) {
        (**self).let_go();
    }

    fn asked(&self, layer: u16) {
        (**self).asked(layer);
    }

    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        (**self).saw(layer, x, dtype, rows);
    }

    fn holds(&self, key: ExpertKey) -> bool {
        (**self).holds(key)
    }

    fn picked(&self, layer: u16, route: &Routing) {
        (**self).picked(layer, route);
    }
}

/// Request priority. Demand reads are served before prefetches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Priority {
    /// Needed by the current step.
    Demand,
    /// Predicted; served after demand reads.
    Prefetch,
}

/// What a [`Slot`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotStatus {
    /// Never assigned.
    Free,
    /// Assigned; its load hasn't finished. A lease on it waits for the load.
    Loading(ExpertKey),
    /// Assigned and loaded.
    Resident(ExpertKey),
    /// Its load failed. It serves no one and can be reassigned once nothing uses it.
    Failed(ExpertKey),
}

#[derive(Debug)]
struct Assignment<B: Backend> {
    key: ExpertKey,
    loaded: B::Completion,
}

/// One store slot: a buffer for an expert, and its current assignment.
#[derive(Debug)]
pub struct Slot<B: Backend> {
    index: u32,
    assignment: Option<Assignment<B>>,
    /// Held by each lease too.
    leases: Arc<()>,
    buffer: B::Buffer,
}

impl<B: Backend> Slot<B> {
    /// Creates an unassigned slot with storage for `desc`. The store must keep the returned `Arc` as its
    /// only reference.
    pub fn new(backend: &B, index: u32, desc: &TensorDesc) -> Result<Arc<Self>> {
        Self::over(index, backend.alloc(desc)?)
    }

    /// Creates an unassigned slot over `buffer`, which holds anything: a [part of a block](crate::Blocks::take), say. The store must
    /// keep the returned `Arc` as its only reference.
    ///
    /// Fails with [`Error::Pinned`] if the buffer is [in use](DeviceBuffer::in_use): whoever has a writer could write what a fill
    /// has.
    pub fn over(index: u32, buffer: B::Buffer) -> Result<Arc<Self>> {
        if buffer.in_use() {
            return Err(Error::Pinned(Resource::Slot(index)));
        }
        Ok(Arc::new(Self {
            index,
            assignment: None,
            leases: Arc::default(),
            buffer,
        }))
    }

    /// Index of the slot within its store.
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// The expert currently assigned, whatever the state of its load.
    pub fn key(&self) -> Option<ExpertKey> {
        self.assignment.as_ref().map(|a| a.key)
    }

    /// Asks for slots' memory to be [kept ready](Backend::keep_ready), or no longer: each with whether.
    pub fn keep_ready(backend: &B, changes: &[(&Arc<Self>, bool)]) {
        let changes: Vec<_> = changes
            .iter()
            .map(|(s, ready)| (&s.buffer, *ready))
            .collect();
        backend.keep_ready(&changes);
    }

    /// What the slot holds. Only a successful load makes it [`Resident`](SlotStatus::Resident).
    pub fn status(&self) -> SlotStatus {
        match &self.assignment {
            None => SlotStatus::Free,
            Some(a) => match a.loaded.poll() {
                None => SlotStatus::Loading(a.key),
                Some(Ok(())) => SlotStatus::Resident(a.key),
                Some(Err(_)) => SlotStatus::Failed(a.key),
            },
        }
    }

    /// The slot among `slots` that serves `key`: one resident with it, or one still loading it (a lease
    /// then waits on that load). A slot whose load of `key` failed doesn't serve it, so the next request
    /// starts a new load while earlier leases keep observing the failure.
    pub fn serving(slots: &[Arc<Self>], key: ExpertKey) -> Option<&Arc<Self>> {
        slots.iter().find(|s| match s.status() {
            SlotStatus::Loading(k) | SlotStatus::Resident(k) => k == key,
            SlotStatus::Free | SlotStatus::Failed(_) => false,
        })
    }

    /// Whether a fill, a lease or a queued command still uses the slot, so it can't be reassigned.
    pub fn is_busy(slot: &Arc<Self>) -> bool {
        Arc::strong_count(slot) > 1 || slot.buffer.in_use()
    }

    /// Reassigns the slot to `key` and returns the fill that loads it. Readers wait on the fill's load
    /// completion, created here.
    ///
    /// Fails with [`Error::Pinned`] while the slot [is busy](Self::is_busy).
    pub fn assign(slot: &mut Arc<Self>, key: ExpertKey, backend: &B) -> Result<Fill<B>> {
        let index = slot.index;
        let this = Arc::get_mut(slot)
            .filter(|s| !s.buffer.in_use())
            .ok_or(Error::Pinned(Resource::Slot(index)))?;
        let (signal, loaded) = backend.host_completion()?;
        this.assignment = Some(Assignment { key, loaded });
        let writer = this.buffer.writer();
        Ok(Fill {
            key,
            writer,
            slot: Arc::clone(slot),
            signal,
        })
    }

    /// Lets go of what the slot holds, so that it is [`Free`](SlotStatus::Free), unless it [is busy](Self::is_busy): whether it is.
    pub fn clear(slot: &mut Arc<Self>) -> bool {
        let idle = Arc::get_mut(slot).filter(|slot| !slot.buffer.in_use());
        idle.map(|slot| slot.assignment = None).is_some()
    }

    /// Pins the slot's current expert. Fails with [`Error::Unassigned`] if the slot has none.
    pub fn lease(slot: &Arc<Self>) -> Result<Lease<B>> {
        let assignment = slot
            .assignment
            .as_ref()
            .ok_or(Error::Unassigned(slot.index))?;
        Ok(Lease {
            key: assignment.key,
            loaded: assignment.loaded.clone(),
            counted: Arc::clone(&slot.leases),
            slot: Arc::clone(slot),
            tag: None,
        })
    }
}

/// An in-flight load into one slot: the only write access to it. The slot stays pinned until the fill is
/// finished or dropped. Dropping it unfinished fails the load with [`Error::Abandoned`].
#[derive(Debug)]
pub struct Fill<B: Backend> {
    key: ExpertKey,
    // Field order is drop order: stop writing, unpin, then resolve the load.
    writer: <B::Buffer as DeviceBuffer>::Writer,
    slot: Arc<Slot<B>>,
    signal: B::Signal,
}

impl<B: Backend> Fill<B> {
    /// The expert being loaded.
    pub const fn key(&self) -> ExpertKey {
        self.key
    }

    /// Whether a lease pins the slot, also one that its store has let go of. One may be taken at any time through the store's
    /// reference to it.
    pub fn is_leased(&self) -> bool {
        // Beside the slot's own.
        Arc::strong_count(&self.slot.leases) > 1
    }

    /// A lease on the slot it fills, which waits for this load.
    pub fn lease(&self) -> Result<Lease<B>> {
        Slot::lease(&self.slot)
    }

    /// Write access to the slot's memory, valid while the fill lives.
    pub const fn writer(&self) -> &<B::Buffer as DeviceBuffer>::Writer {
        &self.writer
    }

    /// Ends the load. Readers waiting on it start (on success) or fail.
    pub fn finish(self, outcome: Result<()>) {
        let Self {
            writer,
            slot,
            signal,
            ..
        } = self;
        drop(writer);
        drop(slot);
        signal.complete(outcome);
    }
}

/// A pinned expert. Dropping it, and its clones, unpins the slot.
#[derive(Debug)]
pub struct Lease<B: Backend> {
    key: ExpertKey,
    loaded: B::Completion,
    /// Counts it among its slot's.
    counted: Arc<()>,
    slot: Arc<Slot<B>>,
    tag: Option<Arc<LeaseTag>>,
}

impl<B: Backend> Clone for Lease<B> {
    fn clone(&self) -> Self {
        Self {
            key: self.key,
            loaded: self.loaded.clone(),
            counted: Arc::clone(&self.counted),
            slot: Arc::clone(&self.slot),
            tag: self.tag.clone(),
        }
    }
}

impl<B: Backend> Lease<B> {
    /// The expert held.
    pub const fn key(&self) -> ExpertKey {
        self.key
    }

    /// Resolves when the expert's data has loaded, or failed to.
    pub const fn loaded(&self) -> &B::Completion {
        &self.loaded
    }

    /// The same lease, carrying `tag`: the moment it and its clones are all dropped is noted.
    #[must_use]
    pub fn tagged(mut self, tag: Arc<LeaseTag>) -> Self {
        self.tag = Some(tag);
        self
    }

    /// Its tag, if it carries one.
    pub fn tag(&self) -> Option<u64> {
        self.tag.as_ref().map(|tag| tag.tag)
    }

    /// The expert's weights, read-only and borrowed from the lease. Valid once [`loaded`](Self::loaded)
    /// succeeds.
    pub fn buffer(&self) -> &B::Buffer {
        &self.slot.buffer
    }
}

/// Moments at which tagged leases were let go of: each tag, and when.
pub type Released = Arc<Mutex<Vec<(u64, Instant)>>>;

/// Recording only: a lease's tag. When the last lease that carries it, and their clones, are dropped, the moment is noted in its sink:
/// a guesser letting go of a guess, or a backend's batch letting go of what it read.
#[derive(Debug)]
pub struct LeaseTag {
    tag: u64,
    released: Released,
}

impl LeaseTag {
    /// Tag `tag`, noted in `released` when let go of.
    pub const fn new(tag: u64, released: Released) -> Self {
        Self { tag, released }
    }
}

impl Drop for LeaseTag {
    fn drop(&mut self) {
        let now = Instant::now();
        (self.released.lock().unwrap_or_else(PoisonError::into_inner)).push((self.tag, now));
    }
}

static SCOPES: AtomicU64 = AtomicU64::new(1);

/// A thread's request scope: whether it is in one and whether its caller retries, its id once a call asks for one, and how many calls
/// it has made in it.
type Scope = (Option<bool>, u64, u32);

thread_local! {
    static SCOPE: Cell<Scope> = const { Cell::new((None, 0, 0)) };
}

/// Recording only: a request that its caller may try again. A store's calls on this thread while it lives are one request's attempts.
/// Opened by a caller that retries; a call outside any scope is a request of its own. A scope stays on its thread:
///
/// ```compile_fail
/// fn elsewhere<T: Send>(_: T) {}
/// elsewhere(rheon_core::RequestScope::open(true));
/// ```
#[derive(Debug)]
#[must_use = "a scope ends when it is dropped"]
pub struct RequestScope {
    outer: Scope,
    /// A scope belongs to the thread that opened it: dropped elsewhere, it would restore another thread's scope.
    _thread: PhantomData<*const ()>,
}

impl RequestScope {
    /// Opens a scope on this thread, until the value is dropped, for a caller that `retries` a call that finds no room, or doesn't.
    /// Its id is drawn only when a store that records asks for it.
    pub fn open(retries: bool) -> Self {
        Self {
            outer: SCOPE.replace((Some(retries), 0, 0)),
            _thread: PhantomData,
        }
    }

    /// For a store's call: the scope the thread is in, if any, this call's attempt in it, counted from 0, and whether its caller
    /// retries.
    pub fn attempt() -> Option<(u64, u32, bool)> {
        let (retries, id, made) = SCOPE.get();
        retries.map(|retries| {
            let id = if id == 0 {
                SCOPES.fetch_add(1, Ordering::Relaxed)
            } else {
                id
            };
            SCOPE.set((Some(retries), id, made + 1));
            (id, made, retries)
        })
    }
}

impl Drop for RequestScope {
    fn drop(&mut self) {
        SCOPE.set(self.outer);
    }
}

/// A source of expert weights. Tiers (resident, SSD, remote peer) compose as combinator types. A store
/// that also takes prefetch hints implements [`Hinted`](crate::capability::Hinted).
pub trait ExpertStore<B: Backend>: Send + Sync {
    /// Pins experts `ids` of `layer`, in the same order, starting their loads where needed. Wait on each
    /// lease's [`loaded`](Lease::loaded) completion before reading it. Guesses that there's no room for are left out, and those
    /// whose leases are gone before their loads begin may not be loaded.
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>>;

    /// The same for a step of `rows` rows, of which `used[i]` use expert `ids[i]`. A store may keep experts by it. For steps
    /// that ask for all of a layer's experts in one request. By default, every expert counts the same.
    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        let _ = (rows, used);
        self.request(layer, ids, prio)
    }

    /// Pins the experts of `layer` that are loaded and stay so, by ascending number. Others still come by request. Only a store
    /// that has room for what is asked of it besides may name any.
    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        let _ = layer;
        Ok(Vec::new())
    }

    /// Pins the experts of `layer` that the store means to keep, and that are loaded, by ascending number: only as many as leave room,
    /// by dropping what nothing pins, for any `need` experts of the layer, whatever their sizes, each in one piece. By default none.
    /// Others may still take that room before it's asked for: a caller that finds none asks once more without these pins, and then
    /// fails.
    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        let _ = (layer, need);
        Ok(Vec::new())
    }
}

/// A store that is shared: by a model and a pass that runs some of its experts, say.
impl<B: Backend, S: ExpertStore<B> + ?Sized> ExpertStore<B> for Arc<S> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        (**self).request(layer, ids, prio)
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        (**self).request_for(layer, ids, rows, used, prio)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        (**self).stay(layer)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        (**self).kept(layer, need)
    }
}
