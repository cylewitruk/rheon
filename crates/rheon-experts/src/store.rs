//! Loading experts when they are asked for.

mod in_arena;
mod sized;

use std::{
    cmp::Reverse,
    collections::{BTreeMap, VecDeque},
    fmt, io, mem,
    ops::Range,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        mpsc::Sender,
    },
    thread,
    time::Instant,
    vec,
};

use rheon_core::{
    Backend, Blocks, BufferWriter as _, DType, Error, ExpertKey, ExpertStore, Fill, Lease,
    Priority, Resource, Result, Slot, SlotStatus, TensorDesc,
};

use crate::{
    Keep, Ranked, Reader, Recent,
    by_worth::ByWorth,
    recording::{Call, End, Leased, Recording},
    slots::Slots,
};

pub use in_arena::{ArenaSlots, Clearing};
pub use sized::{SizedSlots, SlotSize};

/// The requested experts cannot be placed in the store.
#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    /// A record extends beyond the slot or has a reversed range.
    #[error("run {range:?} of {key:?}, in a slot of {size} bytes")]
    Run {
        /// Requested key.
        key: ExpertKey,
        /// Requested range.
        range: Range<usize>,
        /// Size in bytes.
        size: usize,
    },
    /// Demand and usage counts disagree.
    #[error("layer {layer}: {experts} experts, uses of {used}, in {rows} rows")]
    Uses {
        /// Layer index.
        layer: u16,
        /// Experts.
        experts: usize,
        /// Number of use counts.
        used: usize,
        /// Number of rows.
        rows: usize,
    },
    /// No slot holds the largest record.
    #[error("no slots of {largest} bytes, the largest record's")]
    Sizes {
        /// Bytes of the largest record.
        largest: usize,
    },
}

/// A store that loads an expert into a slot when it is asked for, in the request that needs it: over a fixed number of slots, each large
/// enough for any expert ([`EqualSlots`]), slots of a few sizes ([`SizedSlots`]), or slots as large as their experts' records ([`ArenaSlots`]).
///
/// A request pins every expert that is resident or loading, then reserves a slot for each other one: one that holds nothing, or the
/// one that the rule `K` names among those that nothing uses. It reads them after letting go of the store, so a read holds up no other
/// request. Requests for an expert that is loading get leases that wait for that load. With [threads that read](Self::with_workers), a
/// request returns before its reads are done.
///
/// A failed read fails its load, not the request: whoever reads the lease sees the failure. The slot then serves no one,
/// and can be loaded again once nothing uses it.
///
/// Training that replays resident records requires a [`ResidentStore`](rheon_core::capability::ResidentStore).
///
/// ```compile_fail,E0277
/// use rheon_core::{Backend, capability::ResidentStore};
/// use rheon_experts::{OnDemand, Reader};
///
/// fn require_resident<B: Backend>(_: &impl ResidentStore<B>) {}
/// fn replay<B: Backend, R: Reader>(store: &OnDemand<B, R>) {
///     require_resident(store);
/// }
/// ```
pub struct OnDemand<B: Backend, R, K = Recent, P = EqualSlots> {
    shared: Arc<Shared<B, R, K, P>>,
    workers: Option<Workers<B>>,
}

/// Who is handed a lease on each load, with its number, as the store commits to reading it; none once it stopped checking.
type Checker<B> = Mutex<Option<Sender<(u64, Lease<B>)>>>;

/// What requests and workers share.
struct Shared<B: Backend, R, K, P> {
    backend: Arc<B>,
    reader: R,
    slots: Mutex<Pool<B, K, P>>,
    /// The most bytes that a thread reads before it takes the most urgent piece: [`OnDemand::with_pieces`].
    piece: AtomicUsize,
    /// How threads pick guesses.
    order: Order,
    /// Bytes of the largest record.
    slot: usize,
    /// Whether the experts it holds stay: [`OnDemand::with_stay`].
    stay: AtomicBool,
    /// Where its calls and loads are noted: [`OnDemand::with_recording`].
    recording: OnceLock<Arc<Recording>>,
    /// Who is handed a lease on each load it commits to reading: [`OnDemand::with_checker`].
    checker: Checker<B>,
    /// Whether it has a checker, so that a store without one looks without locking.
    checking: AtomicBool,
}

/// How threads pick guesses.
#[derive(Default)]
struct Order {
    /// Whether the one needed soonest goes first: [`OnDemand::with_soonest`].
    soonest: AtomicBool,
    /// The most threads that read guesses at a time, or 0 for any: [`OnDemand::with_guessing`].
    most: AtomicUsize,
}

/// The loads that wait for a thread that reads. When it's dropped, those that nobody has begun are abandoned, and the threads end.
struct Workers<B: Backend>(Option<Arc<Waiting<B>>>);

struct Waiting<B: Backend> {
    loads: Mutex<Loads<B>>,
    more: Condvar,
}

struct Loads<B: Backend> {
    /// Loads that a step needs, in the order they were asked for.
    needed: VecDeque<Queued<B>>,
    /// The same of guesses, which are read when nothing else is.
    guessed: VecDeque<Queued<B>>,
    /// The layer last needed, once one is.
    now: Option<u16>,
    /// Threads that read a guess now.
    guessing: usize,
    /// Whether there may be more.
    open: bool,
}

impl<B: Backend> Waiting<B> {
    fn lock(&self) -> MutexGuard<'_, Loads<B>> {
        self.loads.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next part, once there is one, and why it's read: what is needed in the order asked for, then guesses, in that order too
    /// or, if `order` says so, the one whose layer comes soonest after the layer last needed; guesses only while fewer threads read
    /// them than `order` allows. `last` is why the thread read what it read before, if anything. `None` once there will be no more.
    fn next(&self, order: &Order, last: Option<Priority>) -> Option<(Part<B>, Priority)> {
        let mut loads = self.lock();
        if last == Some(Priority::Prefetch) {
            let most = order.most.load(Ordering::Relaxed);
            if most > 0 && loads.guessing == most {
                // A thread kept from guesses may take one now.
                self.more.notify_all();
            }
            loads.guessing -= 1;
        }
        loop {
            let Loads {
                needed,
                guessed,
                now,
                guessing,
                ..
            } = &mut *loads;
            let most = order.most.load(Ordering::Relaxed);
            let picked = if !needed.is_empty() {
                Some((needed, 0, Priority::Demand))
            } else if most > 0 && *guessing >= most {
                None
            } else if let Some(now) = *now
                && order.soonest.load(Ordering::Relaxed)
            {
                // The first of those that come soonest, begun ones first; the layer last needed, and those before it, come last.
                let after = |queued: &Queued<B>| {
                    let layer = queued.whole.load.fill.key().layer;
                    (
                        layer.wrapping_sub(now.wrapping_add(1)),
                        queued.next == (0, 0),
                    )
                };
                let at = (guessed.iter().enumerate()).min_by_key(|(_, q)| after(q));
                at.map(|(at, _)| at)
                    .map(|at| (guessed, at, Priority::Prefetch))
            } else {
                (!guessed.is_empty()).then_some((guessed, 0, Priority::Prefetch))
            };
            if let Some((queue, at, priority)) = picked
                && let Some(queued) = queue.remove(at)
            {
                let (part, rest) = queued.take();
                if let Some(rest) = rest {
                    queue.insert(at, rest);
                }
                if priority == Priority::Prefetch {
                    loads.guessing += 1;
                }
                return Some((part, priority));
            }
            if !loads.open {
                return None;
            }
            loads = (self.more.wait(loads)).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn add(&self, new: Vec<Load<B>>, priority: Priority, piece: usize) {
        if new.is_empty() {
            return;
        }
        let new = new.into_iter().map(|load| Queued::new(load, piece));
        let mut loads = self.lock();
        match priority {
            Priority::Demand => loads.needed.extend(new),
            Priority::Prefetch => loads.guessed.extend(new),
        }
        drop(loads);
        self.more.notify_all();
    }

    /// Guesses that are needed now.
    fn need(&self, layer: u16, ids: &[u16]) {
        let mut loads = self.lock();
        loads.now = Some(layer);
        let Loads {
            needed, guessed, ..
        } = &mut *loads;
        if guessed.is_empty() {
            return;
        }
        let (joined, rest) = mem::take(guessed).into_iter().partition(|queued| {
            let key = queued.whole.load.fill.key();
            key.layer == layer && ids.contains(&key.expert)
        });
        *guessed = rest;
        let joined: VecDeque<_> = joined;
        let woken = !joined.is_empty();
        needed.extend(joined);
        drop(loads);
        if woken {
            // Threads kept from guesses may read them now.
            self.more.notify_all();
        }
    }

    /// Guesses that nobody holds and nobody has begun, which nobody will. Those that are asked for now stay.
    fn unheld<K, P>(&self, slots: &mut Pool<B, K, P>, layer: u16, ids: &[u16]) -> Vec<Queued<B>> {
        let mut loads = self.lock();
        if loads.guessed.is_empty() {
            return Vec::new();
        }
        let guessed = mem::take(&mut loads.guessed).into_iter();
        let (gone, rest): (Vec<_>, Vec<_>) = guessed.partition(|queued| {
            let fill = &queued.whole.load.fill;
            let key = fill.key();
            let asked = key.layer == layer && ids.contains(&key.expert);
            !asked && !fill.is_leased() && slots.give_up(&queued.whole) == GIVEN_UP
        });
        loads.guessed = rest.into();
        gone
    }

    /// No more are added. Returns those that wait, unless the threads are to do them.
    fn close(&self, finish: bool) -> VecDeque<Queued<B>> {
        let mut loads = self.lock();
        loads.open = false;
        let left = if finish {
            VecDeque::new()
        } else {
            let mut left = mem::take(&mut loads.needed);
            left.extend(mem::take(&mut loads.guessed));
            left
        };
        self.more.notify_all();
        left
    }
}

/// A piece a thread reads. If the thread unwinds while reading a guess, its place among those reading guesses is given back.
struct Reading<'a, B: Backend> {
    waiting: &'a Waiting<B>,
    guess: bool,
}

impl<B: Backend> Drop for Reading<'_, B> {
    fn drop(&mut self) {
        if self.guess {
            self.waiting.lock().guessing -= 1;
            self.waiting.more.notify_all();
        }
    }
}

impl<B: Backend> Workers<B> {
    /// Lets the threads do what waits, and end.
    fn finish(mut self) {
        if let Some(waiting) = self.0.take() {
            waiting.close(true);
        }
    }
}

impl<B: Backend> Drop for Workers<B> {
    fn drop(&mut self) {
        // Whoever waits for them hears of it outside the lock.
        drop(self.0.take().map(|waiting| waiting.close(false)));
    }
}

/// Where a store's slots lie in memory, and which of them its loads go to: [`EqualSlots`], [`SizedSlots`] or [`ArenaSlots`]. It works on the store's own books, so
/// nothing else can implement it.
pub trait Room<B: Backend>: Send + Sized {
    /// Whether every slot has room for any expert, so that as many can be loaded as slots are idle.
    const EVEN: bool;
    /// What it keeps while it finds the slots of one request.
    type Picks;

    /// For `count` loads of a request.
    fn picks<K: Keep>(pool: &mut Pool<B, K, Self>, count: usize) -> Self::Picks;

    /// Puts a request's misses, each with where its record's runs go, in the order in which to find their slots. By default as they are.
    fn order(misses: &mut [(ExpertKey, Vec<Range<usize>>)]) {
        let _ = misses;
    }

    /// The number of a slot that nothing uses, for a record of so many bytes, with so many loads still to place, this one among them; none
    /// if there is no room.
    fn next<K: Keep>(
        picks: &mut Self::Picks,
        pool: &mut Pool<B, K, Self>,
        load: (usize, usize),
    ) -> Result<Option<usize>>;

    /// Slot `at` was given a record of so many bytes to load.
    fn given<K>(pool: &mut Pool<B, K, Self>, at: usize, bytes: usize) {
        let _ = (pool, at, bytes);
    }

    /// Asks for the memory of every slot, those to come too, to be [kept ready](Backend::keep_ready). By default of each there is, where
    /// there are never more.
    fn keep_all_ready<K>(pool: &Pool<B, K, Self>, backend: &B) {
        let changes: Vec<_> = pool.slots.iter().map(|(_, slot)| (slot, true)).collect();
        Slot::keep_ready(backend, &changes);
    }

    /// Makes more room for the experts `wanted`, for which there was none `tried` times before now: whether it did. By default it can't.
    fn clear<K: Keep>(
        pool: &mut Pool<B, K, Self>,
        wanted: &BTreeMap<ExpertKey, Vec<Range<usize>>>,
        tried: usize,
    ) -> bool {
        let _ = (pool, wanted, tried);
        false
    }

    /// Its rooms and bytes of each, where the largest record takes `largest`.
    fn size<K>(pool: &Pool<B, K, Self>, largest: usize) -> [usize; 2];

    /// How many of `count` records, from the first on, it has room for at once, whatever the order they come in: the one at each place is
    /// of `bytes` bytes.
    fn fits<K>(
        pool: &Pool<B, K, Self>,
        count: usize,
        bytes: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize>;

    /// Whether what it holds can stay, if it has room for all it will be asked for: whatever is still to come fits beside it. By default
    /// it always does.
    fn may_stay<K: Keep>(pool: &mut Pool<B, K, Self>) -> bool {
        let _ = pool;
        true
    }
}

/// So many slots, each as large as the largest record.
#[derive(Clone, Copy, Debug, Default)]
pub struct EqualSlots;

impl<B: Backend> Room<B> for EqualSlots {
    const EVEN: bool = true;
    type Picks = Free;

    fn picks<K: Keep>(pool: &mut Pool<B, K, Self>, count: usize) -> Free {
        Free::of(pool, count)
    }

    fn next<K: Keep>(
        free: &mut Free,
        pool: &mut Pool<B, K, Self>,
        (_, left): (usize, usize),
    ) -> Result<Option<usize>> {
        Ok(free.next(pool, left))
    }

    fn size<K>(pool: &Pool<B, K, Self>, largest: usize) -> [usize; 2] {
        [pool.slots.numbers(), largest]
    }

    fn fits<K>(
        pool: &Pool<B, K, Self>,
        count: usize,
        _: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize> {
        Ok(pool.slots.numbers().min(count))
    }
}

/// A store's slots, what they hold, and what stays.
pub struct Pool<B: Backend, K, P> {
    slots: Slots<B>,
    /// The number of each slot's last load, if recorded.
    loads: Vec<u64>,
    /// The slot that each expert was last given.
    places: BTreeMap<ExpertKey, usize>,
    /// Whether each slot is kept ready.
    ready: Vec<bool>,
    /// Whether all are, whatever the rule says.
    all_ready: bool,
    rule: K,
    /// Its slots by worth, for a rule that drops [by worth](Keep::by_worth).
    by_worth: Option<ByWorth>,
    room: P,
}

/// The bytes of a record whose runs go to `runs`.
fn bytes_of(runs: &[Range<usize>]) -> usize {
    runs.iter().map(|run| run.end).max().unwrap_or(0)
}

/// Orders a request's misses for slots of unlike sizes: the largest records first.
fn largest_first(misses: &mut [(ExpertKey, Vec<Range<usize>>)]) {
    misses.sort_by_key(|(_, runs)| Reverse(bytes_of(runs)));
}

/// A load that a request has to do: its fill, and where each run of the record goes.
struct Load<B: Backend> {
    fill: Fill<B>,
    runs: Vec<Range<usize>>,
    /// Its number, if recorded.
    id: u64,
    /// Where its end is noted, if recorded: once, when it is dropped, whatever ended it.
    noted: Option<Noted>,
}

/// A load issued, to be noted once the store's lock is let go of: when, its number, and its expert.
type Issued = (Instant, u64, ExpertKey);

/// A recorded load's end, noted when it is dropped: as it was set, or abandoned if nothing set it; at the time set, or when dropped.
struct Noted {
    recording: Arc<Recording>,
    id: u64,
    end: End,
    at: Option<Instant>,
}

impl Noted {
    /// The same, ended at `at`.
    const fn at(mut self, at: Instant) -> Self {
        self.at = Some(at);
        self
    }

    /// Ends as `end`, now: before the load's completion is published, which the recording can say at once.
    fn ends(&mut self, end: End) {
        let at = Instant::now();
        (self.end, self.at) = (end, Some(at));
        self.recording.ending(at, self.id);
    }
}

impl Drop for Noted {
    fn drop(&mut self) {
        let at = self.at.unwrap_or_else(Instant::now);
        self.recording.ended(at, self.id, self.end);
    }
}

/// A part of a load, which other threads have others of. Whoever drops the last ends the load.
struct Part<B: Backend> {
    whole: Arc<Whole<B>>,
    /// Its piece, or `None` for all of the load's parts, whole and in order.
    piece: Option<Piece>,
}

/// Bytes `within` run `run` of a record.
struct Piece {
    run: usize,
    within: Range<usize>,
}

/// A load that waits for threads, and where its next piece starts: a run, and a byte of it.
struct Queued<B: Backend> {
    whole: Arc<Whole<B>>,
    next: (usize, usize),
}

/// A load that threads share.
struct Whole<B: Backend> {
    load: Load<B>,
    /// The most bytes of a piece, or `None` if runs go to the same bytes: then one thread reads them all, so that the last one stays.
    size: Option<usize>,
    /// Its pieces.
    pieces: usize,
    /// Pieces that were read.
    read: AtomicUsize,
    failed: Mutex<Option<Error>>,
    /// Whether it goes on: [`UNDECIDED`] until its first part is taken. It's decided once.
    goes_on: AtomicU8,
    /// Set once the store has committed to reading it, before any of it is read, if anyone is told.
    committed: OnceLock<()>,
}

/// What [`Whole::goes_on`] may be. A guess is given up if nobody holds it before it begins.
const UNDECIDED: u8 = 0;
const GOES_ON: u8 = 1;
const GIVEN_UP: u8 = 2;

impl<B: Backend> Queued<B> {
    /// `load`, in pieces of at most `piece` bytes unless that is 0, each part one otherwise.
    fn new(load: Load<B>, piece: usize) -> Self {
        let mut places: Vec<_> = load.runs.iter().filter(|p| !p.is_empty()).collect();
        places.sort_by_key(|place| place.start);
        let apart = places.is_sorted_by(|a, b| a.end <= b.start);
        let size = apart.then_some(if piece > 0 { piece } else { usize::MAX });
        // An empty part is one empty piece.
        let pieces = match size {
            Some(size) => (load.runs.iter())
                .map(|range| range.len().div_ceil(size).max(1))
                .sum(),
            None => load.runs.len(),
        };
        let whole = Whole {
            load,
            size,
            pieces,
            read: AtomicUsize::new(0),
            failed: Mutex::default(),
            goes_on: AtomicU8::new(UNDECIDED),
            committed: OnceLock::new(),
        };
        Self {
            whole: Arc::new(whole),
            next: (0, 0),
        }
    }

    /// Its next piece, and what is left of it. One without runs has one that reads nothing.
    fn take(self) -> (Part<B>, Option<Self>) {
        let Self { whole, next } = self;
        let runs = &whole.load.runs;
        let (Some(size), (run, at)) = (whole.size, next) else {
            return (Part { whole, piece: None }, None);
        };
        let Some(len) = runs.get(run).map(ExactSizeIterator::len) else {
            return (Part { whole, piece: None }, None);
        };
        let end = at.saturating_add(size).min(len);
        let next = if end < len {
            Some((run, end))
        } else {
            (run + 1 < runs.len()).then_some((run + 1, 0))
        };
        let piece = Some(Piece {
            run,
            within: at..end,
        });
        match next {
            Some(next) => {
                let rest = Self {
                    whole: Arc::clone(&whole),
                    next,
                };
                (Part { whole, piece }, Some(rest))
            }
            None => (Part { whole, piece }, None),
        }
    }
}

impl<B: Backend> Whole<B> {
    /// Decides whether it goes on, unless somebody has, and returns what was decided.
    fn decide(&self, goes_on: u8) -> u8 {
        let order = Ordering::Relaxed;
        let was = self
            .goes_on
            .compare_exchange(UNDECIDED, goes_on, order, order);
        was.map_or_else(|was| was, |_| goes_on)
    }

    /// Ends the load: with success, if every part was read.
    fn finish(self) -> End {
        let failed = self.failed.into_inner();
        let outcome = match failed.unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None if self.goes_on.into_inner() == GIVEN_UP => Err(Error::Abandoned),
            None if self.read.into_inner() < self.pieces => Err(Error::Abandoned),
            None => Ok(()),
        };
        let end = ending(&outcome);
        let Load {
            fill, mut noted, ..
        } = self.load;
        if let Some(noted) = &mut noted {
            noted.ends(end);
        }
        fill.finish(outcome);
        end
    }
}

/// What a request asks for, of a layer.
#[derive(Clone, Copy)]
struct Asked<'a> {
    layer: u16,
    ids: &'a [u16],
    /// The rows of the step, and how many of them use each of `ids`.
    rows: usize,
    used: &'a [usize],
    priority: Priority,
}

/// Leases in the order asked for, and the loads they wait on that are still to be done.
/// Leases, each with the number of the load it waits on and whether that load had ended, and the loads still to be done.
type Reserved<B> = (Vec<(Lease<B>, (u64, bool))>, Vec<Load<B>>);

/// How a load with `outcome` ended.
const fn ending(outcome: &Result<()>) -> End {
    match outcome {
        Ok(()) => End::Loaded,
        Err(Error::Abandoned) => End::Abandoned,
        Err(_) => End::Failed,
    }
}

impl<B: Backend, R: fmt::Debug, K, P> fmt::Debug for OnDemand<B, R, K, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnDemand")
            .field("reader", &self.shared.reader)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, R: Reader> OnDemand<B, R> {
    /// A store with `slots` slots, each as large as `reader`'s largest record, that drops the least recently used.
    pub fn new(backend: Arc<B>, slots: u32, reader: R) -> Result<Self> {
        Self::with_rule(backend, slots, reader, Recent::default())
    }
}

impl<B: Backend, R: Reader, K: Keep> OnDemand<B, R, K> {
    /// The same, with a rule for what is kept.
    pub fn with_rule(backend: Arc<B>, slots: u32, reader: R, rule: K) -> Result<Self> {
        let desc = TensorDesc::new(DType::U8, [reader.size()]);
        let slots: Slots<B> = (0..slots)
            .map(|i| Slot::new(&*backend, i, &desc))
            .collect::<Result<_>>()?;
        let rooms = slots.numbers();
        Ok(Self::over(
            backend,
            (slots, rooms),
            reader,
            rule,
            EqualSlots,
        ))
    }

    /// How many slots it has.
    pub fn slots(&self) -> usize {
        self.shared.lock().slots.numbers()
    }

    /// Bytes of each slot: its reader's largest record.
    pub fn slot_bytes(&self) -> usize {
        self.shared.slot
    }
}

impl<B: Blocks, R: Reader, K: Ranked> OnDemand<B, R, K, ArenaSlots<B>> {
    /// A store of slots as large as their experts' records, packed into `room`, which drops what `rule` says is worth least.
    pub fn in_arena(backend: Arc<B>, room: ArenaSlots<B>, reader: R, rule: K) -> Self {
        let rooms = (room.bytes()).checked_div(reader.size()).unwrap_or(0);
        Self::over(backend, (Slots::from_iter([]), rooms), reader, rule, room)
    }
}

impl<B: Backend, R: Reader, K: Ranked> OnDemand<B, R, K, SizedSlots> {
    /// A store of the slots that `sizes` say, which drops what `rule` says is worth least. Fails if there are any and none holds `reader`'s
    /// largest record.
    pub fn in_sizes(backend: Arc<B>, sizes: Vec<SlotSize>, reader: R, rule: K) -> Result<Self> {
        let (slots, room) = SizedSlots::make(&*backend, sizes, reader.size())?;
        let rooms = room.bytes().checked_div(reader.size()).unwrap_or(0);
        Ok(Self::over(backend, (slots, rooms), reader, rule, room))
    }
}

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> OnDemand<B, R, K, P> {
    /// A store of the slots `slots`, with room for about `rooms` experts, that lie as `room` has it.
    fn over(
        backend: Arc<B>,
        (slots, rooms): (Slots<B>, usize),
        reader: R,
        mut rule: K,
        room: P,
    ) -> Self {
        let slot = reader.size();
        rule.begin(rooms, slot);
        // Slots of unlike sizes go by worth: their rule is `Ranked`.
        let by_worth = !P::EVEN || rule.by_worth();
        let shared = Shared {
            backend,
            reader,
            slots: Mutex::new(Pool {
                ready: vec![false; slots.numbers()],
                all_ready: false,
                places: BTreeMap::new(),
                loads: vec![0; slots.numbers()],
                by_worth: by_worth.then(|| ByWorth::new(slots.numbers())),
                slots,
                rule,
                room,
            }),
            piece: AtomicUsize::new(0),
            order: Order::default(),
            slot,
            stay: AtomicBool::new(false),
            recording: OnceLock::new(),
            checker: Mutex::new(None),
            checking: AtomicBool::new(false),
        };
        Self {
            shared: Arc::new(shared),
            workers: None,
        }
    }

    /// The same, whose slots' memory is all [kept ready](Backend::keep_ready), whatever the rule says.
    #[must_use]
    pub fn with_all_ready(self) -> Self {
        {
            let mut pool = self.shared.lock();
            P::keep_all_ready(&pool, &self.shared.backend);
            let Pool {
                slots,
                ready,
                all_ready,
                ..
            } = &mut *pool;
            for (at, _) in slots.iter() {
                ready[at] = true;
            }
            *all_ready = true;
        }
        self
    }

    /// The same, which names the experts of a layer that it holds in [`stay`](ExpertStore::stay) if `stay`, as
    /// [`set_stay`](Self::set_stay) says.
    #[must_use]
    pub fn with_stay(self, stay: bool) -> Self {
        self.set_stay(stay);
        self
    }

    /// Names the experts of a layer that it holds in [`stay`](ExpertStore::stay) from now on if `stay`: for a caller that has given it
    /// room for everything it will be asked for, so that nothing it holds is dropped. Those named stay pinned while their leases last.
    pub fn set_stay(&self, stay: bool) {
        self.shared.stay.store(stay, Ordering::Relaxed);
    }

    /// The same, whose threads read parts in pieces of at most `bytes`, and between them take the most urgent one. 0 reads whole
    /// parts, as by default. It holds for loads asked for from now on.
    #[must_use]
    pub fn with_pieces(self, bytes: usize) -> Self {
        self.shared.piece.store(bytes, Ordering::Relaxed);
        self
    }

    /// The same, whose threads read first the guess whose layer comes soonest after the one last needed, not the oldest. Layers
    /// count on from the last one to the first: a step's first layers come after its last.
    #[must_use]
    pub fn with_soonest(self, soonest: bool) -> Self {
        self.shared.order.soonest.store(soonest, Ordering::Relaxed);
        self
    }

    /// The same, of whose threads at most `threads` read guesses at a time, so that the others are free for what is needed; 0 lets
    /// them all, as by default.
    #[must_use]
    pub fn with_guessing(self, threads: usize) -> Self {
        let waiting = self.workers.as_ref().and_then(|workers| workers.0.as_ref());
        // Under the queue's lock, so that threads kept from guesses see it when they're woken.
        let loads = waiting.map(|waiting| waiting.lock());
        self.shared.order.most.store(threads, Ordering::Relaxed);
        drop(loads);
        if let Some(waiting) = waiting {
            waiting.more.notify_all();
        }
        self
    }

    /// The same, with `threads` threads that read. Requests return before their reads are done. Threads that it had before do what was
    /// asked for, and end.
    pub fn with_workers(mut self, threads: usize) -> io::Result<Self>
    where
        R: 'static,
        K: 'static,
        P: 'static,
    {
        if let Some(workers) = self.workers.take() {
            workers.finish();
        }
        if threads == 0 {
            return Ok(self);
        }
        let waiting = Arc::new(Waiting {
            loads: Mutex::new(Loads {
                needed: VecDeque::new(),
                guessed: VecDeque::new(),
                now: None,
                guessing: 0,
                open: true,
            }),
            more: Condvar::new(),
        });
        // The threads end with it if one can't be started.
        let workers = Workers(Some(Arc::clone(&waiting)));
        for at in 0..threads {
            let (shared, waiting) = (Arc::clone(&self.shared), Arc::clone(&waiting));
            let thread = thread::Builder::new().name(format!("rheon-read-{at}"));
            thread.spawn(move || {
                let mut last = None;
                while let Some((part, priority)) = waiting.next(&shared.order, last) {
                    let reading = Reading {
                        waiting: &waiting,
                        guess: priority == Priority::Prefetch,
                    };
                    shared.part(part, priority);
                    mem::forget(reading);
                    last = Some(priority);
                }
            })?;
        }
        self.workers = Some(workers);
        Ok(self)
    }

    /// What it reads from.
    pub fn reader(&self) -> &R {
        &self.shared.reader
    }

    /// Its room: how many slots, and bytes of each; or one of all its bytes, if its slots are in an [arena](ArenaSlots) or of a few [sizes](SizedSlots).
    pub fn room(&self) -> [usize; 2] {
        P::size(&self.shared.lock(), self.shared.slot)
    }

    /// How many of `experts`, from the first on, it has room for at once, so that while no others are asked for, none of them is dropped.
    pub fn room_for(&self, experts: &[ExpertKey]) -> Result<usize> {
        let bytes = |at: usize| Ok(bytes_of(&self.shared.reader.runs(experts[at])?));
        P::fits(&self.shared.lock(), experts.len(), bytes)
    }

    /// The same, noting its calls and loads in `recording` from now on, as [`record`](Self::record) does.
    #[must_use]
    pub fn with_recording(self, recording: Arc<Recording>) -> Self {
        self.record(recording);
        self
    }

    /// Notes its calls and loads in `recording` from now on, for replay. A store records into one recording, the first it is given;
    /// returns whether it is this one.
    pub fn record(&self, recording: Arc<Recording>) -> bool {
        self.shared.recording.set(recording).is_ok()
    }

    /// Where it notes its calls and loads, if anywhere.
    pub fn recording(&self) -> Option<&Arc<Recording>> {
        self.shared.recording.get()
    }

    /// The same, handing `checker` a lease on each load, with its number, as it commits to reading it: when a thread that reads has
    /// decided to go on with it, or the request reads it itself. For checking what was read; the store's choices are as without.
    #[must_use]
    pub fn with_checker(self, checker: Sender<(u64, Lease<B>)>) -> Self {
        self.check_with(checker);
        self
    }

    /// Hands `checker` a lease on each load from now on, as [`with_checker`](Self::with_checker) says, unless it has a checker
    /// already; returns whether it took this one.
    pub fn check_with(&self, checker: Sender<(u64, Lease<B>)>) -> bool {
        let mut held = self
            .shared
            .checker
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if held.is_some() {
            return false;
        }
        *held = Some(checker);
        self.shared.checking.store(true, Ordering::Release);
        true
    }

    /// Hands the checker nothing more and lets go of it, so that its channel ends once what was handed is taken.
    pub fn stop_checking(&self) {
        let mut held = self
            .shared
            .checker
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.shared.checking.store(false, Ordering::Release);
        drop(held.take());
    }

    /// Whether a slot holds `key` or is loading it.
    pub fn is_reserved(&self, key: ExpertKey) -> bool {
        self.shared.lock().serving(key).is_some()
    }

    /// Whether the store has asked for the memory of the slot that holds `key`, or is loading it, to be kept ready.
    pub fn is_ready(&self, key: ExpertKey) -> bool {
        let slots = self.shared.lock();
        slots.serving(key).is_some_and(|at| slots.ready[at])
    }

    /// For how many slots it has.
    pub fn ready_slots(&self) -> usize {
        let slots = self.shared.lock();
        slots.ready.iter().filter(|ready| **ready).count()
    }
}

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> Shared<B, R, K, P> {
    fn lock(&self) -> MutexGuard<'_, Pool<B, K, P>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pins the experts asked for, in that order, and returns the loads still to be done. Those that `waiting` takes are given to it while
    /// the store is locked, so that whoever needs a guess finds its parts there.
    fn reserve(&self, asked: Asked<'_>, waiting: Option<&Waiting<B>>) -> Result<Reserved<B>> {
        let Asked {
            layer,
            ids,
            priority,
            ..
        } = asked;
        // What can fail for an expert that doesn't exist fails before anything is reserved.
        let wanted = self.wanted(layer, ids)?;
        if let (Some(waiting), Priority::Demand) = (waiting, priority) {
            let gone = waiting.unheld(&mut self.lock(), layer, ids);
            let reclaimed = !gone.is_empty();
            // Their slots are free then. Whoever waits for them hears of it outside the locks.
            drop(gone);
            if reclaimed {
                self.lock().update_ready(&self.backend);
            }
        }
        // What the recording notes of this, noted once the lock is let go of.
        let (mut issued, mut ends) = (Vec::new(), Vec::new());
        let reserved = {
            let mut slots = self.lock();
            match self.place(&mut slots, asked, wanted, (&mut issued, &mut ends)) {
                Err(error) => {
                    // Slots may hold what they didn't, and nothing that is loaded.
                    slots.update_ready(&self.backend);
                    Err(error)
                }
                Ok((leases, loads)) => match waiting {
                    None => Ok((leases, loads)),
                    // Given to the threads before the lock is let go of, so that a request that finds them finds them queued.
                    Some(waiting) => {
                        if priority == Priority::Demand {
                            waiting.need(layer, ids);
                        }
                        waiting.add(loads, priority, self.piece.load(Ordering::Relaxed));
                        Ok((leases, Vec::new()))
                    }
                },
            }
        };
        if let Some(recording) = self.recording.get() {
            for (at, id, key) in issued {
                recording.issued(at, id, key, priority);
            }
        }
        drop(ends);
        reserved
    }

    /// Where the runs of the records of `layer`'s experts `ids` go.
    fn wanted(&self, layer: u16, ids: &[u16]) -> Result<BTreeMap<ExpertKey, Vec<Range<usize>>>> {
        let mut wanted = BTreeMap::new();
        let size = self.slot;
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            let runs = self.reader.runs(key)?;
            if let Some(range) = runs.iter().find(|r| r.start > r.end || r.end > size) {
                return Err(Error::mismatch(PlacementError::Run {
                    key,
                    range: range.clone(),
                    size,
                }));
            }
            wanted.insert(key, runs);
        }
        Ok(wanted)
    }

    /// The same in locked slots. Loads it issues are added to `issued`, with when, if the store records. On failure, the loads that
    /// were started are abandoned here, and their ends go to `ends`, to be noted once the lock is let go of.
    fn place(
        &self,
        slots: &mut Pool<B, K, P>,
        asked: Asked<'_>,
        wanted: BTreeMap<ExpertKey, Vec<Range<usize>>>,
        (issued, ends): (&mut Vec<Issued>, &mut Vec<Noted>),
    ) -> Result<Reserved<B>> {
        let mut placed = self.place_once(slots, asked, wanted, (&mut *issued, &mut *ends));
        if P::EVEN || asked.priority == Priority::Prefetch {
            return placed;
        }

        // Slots of unlike sizes may have no room for all of it only because of where others are.
        let mut tried = 0;
        while let Err(Error::Pinned(_)) = placed {
            let wanted = self.wanted(asked.layer, asked.ids)?;
            if !P::clear(slots, &wanted, tried) {
                break;
            }
            placed = self.place_once(slots, asked, wanted, (&mut *issued, &mut *ends));
            tried += 1;
        }
        placed
    }

    /// The same, tried once: fails if there is no room for a needed expert while the others that it asks for are held.
    fn place_once(
        &self,
        slots: &mut Pool<B, K, P>,
        asked: Asked<'_>,
        wanted: BTreeMap<ExpertKey, Vec<Range<usize>>>,
        (issued, ends): (&mut Vec<Issued>, &mut Vec<Noted>),
    ) -> Result<Reserved<B>> {
        let Asked {
            layer,
            ids,
            rows,
            used,
            priority,
        } = asked;
        let mut placed = BTreeMap::new();
        let mut pins = Vec::new();
        for &key in wanted.keys() {
            if let Some(at) = slots.serving(key) {
                pins.push(Slot::lease(&slots.slots[at])?);
                placed.insert(key, at);
            }
        }
        let mut loads: Vec<Load<B>> = Vec::new();
        let misses = wanted
            .into_iter()
            .filter(|(key, _)| !placed.contains_key(key));
        let mut misses: Vec<_> = misses.collect();
        P::order(&mut misses);
        let mut left = misses.len();
        let mut picks = P::picks(slots, left);
        for (key, runs) in misses {
            let next = P::next(&mut picks, slots, (bytes_of(&runs), left));
            left -= 1;
            // Those that were started end here, if it fails.
            let next = match next {
                Ok(next) => next,
                Err(error) => {
                    abandon(&mut loads, ends);
                    return Err(error);
                }
            };
            let Some(at) = next else {
                match priority {
                    Priority::Demand => {
                        abandon(&mut loads, ends);
                        return Err(Error::Pinned(Resource::ExpertStore));
                    }
                    Priority::Prefetch => break,
                }
            };
            let (dropped, bytes) = (slots.slots[at].key(), bytes_of(&runs));
            let fill = match Slot::assign(&mut slots.slots[at], key, &self.backend) {
                Ok(fill) => fill,
                Err(error) => {
                    abandon(&mut loads, ends);
                    return Err(error);
                }
            };
            if let Some(by_worth) = &mut slots.by_worth {
                by_worth.given(at);
            }
            P::given(slots, at, bytes);
            if let Some(dropped) = dropped.filter(|dropped| slots.places.get(dropped) == Some(&at))
            {
                slots.places.remove(&dropped);
            }
            slots.places.insert(key, at);
            placed.insert(key, at);
            let recording = self.recording.get();
            let id = recording.map_or(0, |recording| recording.load());
            let noted = recording.map(|recording| {
                issued.push((Instant::now(), id, key));
                Noted {
                    recording: Arc::clone(recording),
                    id,
                    end: End::Abandoned,
                    at: None,
                }
            });
            slots.loads[at] = id;
            loads.push(Load {
                fill,
                runs,
                id,
                noted,
            });
        }
        let found = ids
            .iter()
            .filter_map(|&expert| placed.get(&ExpertKey { layer, expert }));
        let leases = found
            .map(|&at| Ok((Slot::lease(&slots.slots[at])?, self.bound(slots, at))))
            .collect::<Result<_>>()?;
        let counts: BTreeMap<_, _> = ids.iter().copied().zip(used.iter().copied()).collect();
        let is_placed = |expert| placed.contains_key(&ExpertKey { layer, expert });
        let counts = counts.into_iter().filter(|(expert, _)| is_placed(*expert));
        let counts: Vec<_> = counts.collect();
        if slots.rule.used_by(layer, rows, &counts, priority) || !loads.is_empty() {
            slots.update_ready(&self.backend);
        }
        Ok((leases, loads))
    }
}

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> Shared<B, R, K, P> {
    /// Does loads, one after another.
    fn load(&self, loads: Vec<Load<B>>) {
        let mut loading = Loading {
            store: self,
            failed: true,
        };
        let mut failed = false;
        for load in loads {
            self.commit(&load);
            let Load {
                fill: into,
                runs,
                mut noted,
                ..
            } = load;
            let outcome = fill(&self.reader, &into, &runs);
            failed |= outcome.is_err();
            if let Some(noted) = &mut noted {
                noted.ends(ending(&outcome));
            }
            into.finish(outcome);
        }
        loading.failed = failed;
    }

    /// Notes that `load` will be read, and hands the checker a lease on it.
    fn commit(&self, load: &Load<B>) {
        if let Some(recording) = self.recording.get() {
            recording.committed(load.id);
        }
        if !self.checking.load(Ordering::Acquire) {
            return;
        }
        let checker = self.checker.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(checker) = checker.as_ref()
            && let Ok(lease) = load.fill.lease()
        {
            // A checker that has gone checks nothing more.
            drop(checker.send((load.id, lease)));
        }
    }

    /// Whether anything is told about loads: a recording, or a checker.
    fn observed(&self) -> bool {
        self.recording.get().is_some() || self.checking.load(Ordering::Acquire)
    }

    /// The number of slot `at`'s load, and whether it had ended, if the store records.
    fn bound(&self, slots: &Pool<B, K, P>, at: usize) -> (u64, bool) {
        if self.recording.get().is_none() {
            return (0, false);
        }
        let ended = !matches!(slots.slots[at].status(), SlotStatus::Loading(_));
        (slots.loads[at], ended)
    }

    /// Whether a load whose part is taken goes on. If it's a guess that nobody holds, whoever asks for it from now on gets another slot.
    fn goes_on(&self, whole: &Whole<B>, priority: Priority) -> bool {
        match priority {
            Priority::Demand => whole.decide(GOES_ON) == GOES_ON,
            Priority::Prefetch => match whole.goes_on.load(Ordering::Relaxed) {
                UNDECIDED => self.lock().give_up(whole) == GOES_ON,
                decided => decided == GOES_ON,
            },
        }
    }

    /// Reads a part of a load, and ends the load if it was the last.
    fn part(&self, part: Part<B>, priority: Priority) {
        let Part { whole, piece } = part;
        let Load {
            fill: into, runs, ..
        } = &whole.load;
        if self.goes_on(&whole, priority) {
            // Every piece waits until the first has noted the commitment, so nothing is read before it.
            if self.observed() {
                whole.committed.get_or_init(|| self.commit(&whole.load));
            }
            let count = piece.as_ref().map_or(runs.len(), |_| 1);
            // The load is abandoned if its reader panics.
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| match &piece {
                Some(Piece { run, within }) => {
                    fill_run(&self.reader, into, (*run, runs[*run].start), within.clone())
                }
                None => fill(&self.reader, into, runs),
            }));
            match outcome {
                Ok(Ok(())) => {
                    whole.read.fetch_add(count, Ordering::Relaxed);
                }
                Ok(Err(error)) => {
                    let mut failed = whole.failed.lock().unwrap_or_else(PoisonError::into_inner);
                    failed.get_or_insert(error);
                }
                Err(_) => {}
            }
        }
        if let Some(whole) = Arc::into_inner(whole)
            && whole.finish() != End::Loaded
        {
            // Its slot holds nothing.
            self.lock().update_ready(&self.backend);
        }
    }
}

/// Takes from `loads`, which nobody will do, where their ends are noted: now.
fn abandon<B: Backend>(loads: &mut [Load<B>], ends: &mut Vec<Noted>) {
    let at = Instant::now();
    for load in loads {
        ends.extend(load.noted.take().map(|noted| noted.at(at)));
    }
}

/// Reads every run of a record into its slot. `runs` says where each goes.
pub fn fill<B: Backend>(reader: &impl Reader, fill: &Fill<B>, runs: &[Range<usize>]) -> Result<()> {
    let mut runs = runs.iter().enumerate();
    runs.try_for_each(|(run, range)| fill_run(reader, fill, (run, range.start), 0..range.len()))
}

/// Reads bytes `within` run `run` of a record into its slot, where the run goes from `start` on.
fn fill_run<B: Backend>(
    reader: &impl Reader,
    fill: &Fill<B>,
    (run, start): (usize, usize),
    within: Range<usize>,
) -> Result<()> {
    let writer = fill.writer();
    writer.write_with(start + within.start, within.len(), |to| {
        reader.read_run_into(fill.key(), run, within.start, to)
    })
}

impl<B: Backend, K, P> Pool<B, K, P> {
    /// The slot that holds `key`, or is loading it.
    fn serving(&self, key: ExpertKey) -> Option<usize> {
        let at = *self.places.get(&key)?;
        let held = match self.slots[at].status() {
            SlotStatus::Loading(held) | SlotStatus::Resident(held) => held,
            SlotStatus::Free | SlotStatus::Failed(_) => return None,
        };
        (held == key).then_some(at)
    }

    /// Decides whether a guess goes on: not if nobody holds it. Then its slot serves nobody any more.
    fn give_up(&mut self, whole: &Whole<B>) -> u8 {
        let fill = &whole.load.fill;
        if fill.is_leased() {
            return whole.decide(GOES_ON);
        }
        let undecided = whole.goes_on.load(Ordering::Relaxed) == UNDECIDED;
        let decided = whole.decide(GIVEN_UP);
        if undecided && decided == GIVEN_UP {
            self.places.remove(&fill.key());
        }
        decided
    }
}

impl<B: Backend, K: Keep, P> Pool<B, K, P> {
    /// Asks for slots to be kept ready, or no longer, as the rule says of what they hold or load.
    fn update_ready(&mut self, backend: &B) {
        if self.all_ready {
            return;
        }
        let mut changes = Vec::new();
        for (at, slot) in self.slots.iter() {
            let ready = &mut self.ready[at];
            let wanted = match slot.status() {
                SlotStatus::Loading(key) | SlotStatus::Resident(key) => self.rule.is_ready(key),
                SlotStatus::Free | SlotStatus::Failed(_) => false,
            };
            if wanted != *ready {
                *ready = wanted;
                changes.push((slot, wanted));
            }
        }
        if !changes.is_empty() {
            Slot::keep_ready(backend, &changes);
        }
    }
}

impl<B: Backend, K: Keep> Pool<B, K, EqualSlots> {
    /// Up to `count` slots that nothing uses, in the order in which as many calls of [`next_free`](Self::next_free) would give them,
    /// each slot taken before the next call: those that hold nothing, then those whose experts the rule [drops](Keep::drops). None if
    /// the rule names them only one at a time, or names other than it was asked for.
    fn free(&self, count: usize) -> Option<Vec<Pick>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let Idle { free, places, held } = self.idle(count);
        let mut picks: Vec<_> = (free.into_iter())
            .map(|at| Pick { at, held: false })
            .collect();

        // Those that hold nothing go first: the rule is asked only for the rest.
        let more = (count - picks.len()).min(held.len());
        if more > 0 {
            let dropped = self.rule.drops(&held, more).filter(|d| d.len() == more)?;
            for at in dropped {
                picks.push(Pick {
                    at: *places.get(at)?,
                    held: true,
                });
            }
        }
        Some(picks)
    }

    /// A slot that nothing uses: one that holds nothing, or the one whose expert the rule drops.
    fn next_free(&mut self) -> Option<usize> {
        let Idle { free, places, held } = self.idle(1);
        if let Some(&at) = free.first() {
            return Some(at);
        }
        if held.is_empty() {
            return None;
        }
        let dropped = self.rule.next_to_drop(&held);
        // A rule that names none of them drops the first.
        places.get(dropped).or(places.first()).copied()
    }

    /// The slots that nothing uses, in order, until `enough` hold no expert: those found then are all that is needed.
    fn idle(&self, enough: usize) -> Idle {
        let mut idle = Idle {
            free: Vec::new(),
            places: Vec::new(),
            held: Vec::new(),
        };
        for (at, slot) in self.slots.iter().filter(|(_, s)| !Slot::is_busy(s)) {
            match slot.status() {
                SlotStatus::Resident(key) => {
                    idle.places.push(at);
                    idle.held.push(key);
                }
                SlotStatus::Free | SlotStatus::Loading(_) | SlotStatus::Failed(_) => {
                    idle.free.push(at);
                    if idle.free.len() == enough {
                        break;
                    }
                }
            }
        }
        idle
    }
}

/// Slots that nothing uses: those that hold no expert, and those that do, with theirs.
struct Idle {
    free: Vec<usize>,
    places: Vec<usize>,
    held: Vec<ExpertKey>,
}

/// A slot chosen for a load, and whether it held an expert then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pick {
    at: usize,
    held: bool,
}

/// The slots that a request's loads go to, chosen together: from the slots kept in order for a rule that drops by worth, else by one
/// scan where the rule can name several at once. Otherwise one at a time, by a scan for each: always for a single slot of such a rule,
/// as that scan is all there is to do; for more, once more than for each, to find that the rule can't name them together.
pub enum Free {
    Chosen(vec::IntoIter<Pick>),
    OneByOne,
}

impl Free {
    /// For `count` loads in `slots`.
    fn of<B: Backend, K: Keep>(slots: &mut Pool<B, K, EqualSlots>, count: usize) -> Self {
        // A rule that drops by worth: its slots are kept in order.
        if let Some(by_worth) = &mut slots.by_worth {
            let (free, held) =
                by_worth.free(&slots.slots, &slots.rule, 0..slots.slots.numbers(), count);
            let free = free.into_iter().map(|at| Pick { at, held: false });
            let held = held.into_iter().map(|at| Pick { at, held: true });
            return Self::Chosen(free.chain(held).collect::<Vec<_>>().into_iter());
        }
        if count == 1 {
            return Self::OneByOne;
        }
        match slots.free(count) {
            Some(picks) => Self::Chosen(picks.into_iter()),
            None => Self::OneByOne,
        }
    }

    /// The next slot, of `left` still needed, as [`Pool::next_free`] would give it. A chosen slot that something has used since, or
    /// whose load has made it resident, is passed over and the rest are chosen again from the slots as they are now. A slot let go of since
    /// is found then, or by the next request.
    fn next<B: Backend, K: Keep>(
        &mut self,
        slots: &mut Pool<B, K, EqualSlots>,
        left: usize,
    ) -> Option<usize> {
        loop {
            let Self::Chosen(picks) = self else {
                return slots.next_free();
            };
            let Pick { at, held } = picks.next()?;
            let slot = &slots.slots[at];
            let holds = matches!(slot.status(), SlotStatus::Resident(_));
            if !Slot::is_busy(slot) && holds == held {
                return Some(at);
            }
            *self = Self::of(slots, left);
        }
    }
}

/// Loads of a request. If one fails, or a reader panics, slots that hold nothing for it aren't kept ready any more.
struct Loading<'a, B: Backend, R: Reader, K: Keep, P: Room<B>> {
    store: &'a Shared<B, R, K, P>,
    failed: bool,
}

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> Drop for Loading<'_, B, R, K, P> {
    fn drop(&mut self) {
        if self.failed {
            self.store.lock().update_ready(&self.store.backend);
        }
    }
}

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> ExpertStore<B> for OnDemand<B, R, K, P> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        self.request_for(layer, ids, 1, &vec![1; ids.len()], prio)
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        let at = self.shared.recording.get().map(|_| Instant::now());
        let bound = self.request_bound(layer, ids, rows, used, prio);
        let call = || Call::Request {
            layer,
            ids: ids.to_vec(),
            rows,
            used: used.to_vec(),
            demand: prio == Priority::Demand,
        };
        self.recorded(at, call, bound)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        let at = self.shared.recording.get().map(|_| Instant::now());
        let bound = self.stay_bound(layer);
        self.recorded(at, || Call::Stay { layer }, bound)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        let at = self.shared.recording.get().map(|_| Instant::now());
        let bound = self.kept_bound(layer, need);
        self.recorded(at, || Call::Kept { layer, need }, bound)
    }
}

/// Leases, each with the number of the load it waits on and whether that load had ended.
type Bound<B> = Vec<(Lease<B>, (u64, bool))>;

impl<B: Backend, R: Reader, K: Keep, P: Room<B>> OnDemand<B, R, K, P> {
    /// `bound`, the outcome of a call made at `at` (taken only if the store records): noted with the call, its leases tagged.
    fn recorded(
        &self,
        at: Option<Instant>,
        call: impl FnOnce() -> Call,
        bound: Result<Bound<B>>,
    ) -> Result<Vec<Lease<B>>> {
        let (Some(recording), Some(at)) = (self.shared.recording.get(), at) else {
            return bound.map(|bound| bound.into_iter().map(|(lease, _)| lease).collect());
        };
        match bound {
            Ok(bound) => {
                let (leases, noted): (Vec<_>, Vec<_>) = (bound.into_iter())
                    .map(|(lease, (load, ended))| {
                        let (tag, tagged) = recording.tag();
                        let expert = lease.key().expert;
                        let leased = Leased {
                            expert,
                            load,
                            tag,
                            ended,
                        };
                        (lease.tagged(tagged), leased)
                    })
                    .unzip();
                recording.call(at, call(), Ok(&noted));
                Ok(leases)
            }
            Err(error) => {
                recording.call(at, call(), Err(&error));
                Err(error)
            }
        }
    }

    fn request_bound(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Bound<B>> {
        // A step without rows uses no expert.
        if used.len() != ids.len() || (rows == 0 && !ids.is_empty()) {
            return Err(Error::mismatch(PlacementError::Uses {
                layer,
                experts: ids.len(),
                used: used.len(),
                rows,
            }));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let asked = Asked {
            layer,
            ids,
            rows,
            used,
            priority: prio,
        };
        let workers = self.workers.as_ref();
        let waiting = workers.and_then(|workers| workers.0.as_deref());
        let (leases, loads) = self.shared.reserve(asked, waiting)?;
        if !loads.is_empty() {
            self.shared.load(loads);
        }
        Ok(leases)
    }

    fn stay_bound(&self, layer: u16) -> Result<Bound<B>> {
        if !self.shared.stay.load(Ordering::Relaxed) {
            return Ok(Vec::new());
        }
        let mut slots = self.shared.lock();
        if !P::may_stay(&mut slots) {
            return Ok(Vec::new());
        }
        let key = |expert| ExpertKey { layer, expert };
        let held = slots.places.range(key(0)..=key(u16::MAX));
        let held =
            held.filter(|&(&key, &at)| slots.slots[at].status() == SlotStatus::Resident(key));
        held.map(|(_, &at)| {
            Ok((
                Slot::lease(&slots.slots[at])?,
                self.shared.bound(&slots, at),
            ))
        })
        .collect()
    }

    fn kept_bound(&self, layer: u16, need: usize) -> Result<Bound<B>> {
        // Idle slots of unlike sizes don't say what there is room for.
        if !P::EVEN {
            return Ok(Vec::new());
        }
        let slots = self.shared.lock();
        let key = |expert| ExpertKey { layer, expert };
        let mut meant = Vec::new();
        for (&key, &at) in slots.places.range(key(0)..=key(u16::MAX)) {
            if slots.rule.stays(key) && slots.slots[at].status() == SlotStatus::Resident(key) {
                meant.push(at);
            }
        }
        let idle = |slot: &Arc<Slot<B>>| !Slot::is_busy(slot);
        // No more than these can matter.
        let most = need.saturating_add(meant.len());
        let mut left = slots
            .slots
            .iter()
            .filter(|(_, slot)| idle(slot))
            .take(most)
            .count();
        let mut kept = Vec::new();
        for at in meant {
            // One that is pinned already takes no room.
            if idle(&slots.slots[at]) {
                if left <= need {
                    continue;
                }
                left -= 1;
            }
            kept.push((
                Slot::lease(&slots.slots[at])?,
                self.shared.bound(&slots, at),
            ));
        }
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, ops::Range, sync::Arc};

    use rheon_backend_cpu::Backend;
    use rheon_core::{Error, ExpertKey, ExpertStore as _, Priority, Result, Slot, SlotStatus};

    use super::{EqualSlots, Free, Keep, OnDemand, Pick, Pool, Reader};
    use crate::{AccessError, Faded, Fading};

    /// Every expert, of 8 bytes, all zeros; those from 100 on fail to read.
    struct Zeros;

    impl Reader for Zeros {
        fn size(&self) -> usize {
            8
        }

        #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
        fn parts(&self, _key: ExpertKey) -> Result<Vec<Range<usize>>> {
            Ok(vec![0..8])
        }

        fn read(&self, key: ExpertKey, _part: usize) -> Result<Cow<'_, [u8]>> {
            if key.expert >= 100 {
                return Err(Error::request(AccessError::Missing { key }));
            }
            Ok(Cow::Borrowed(&[0; 8]))
        }
    }

    /// A slot as the store found one before it chose several at once: a scan of all slots for each.
    fn one_scan<K: Keep>(slots: &mut Pool<Backend, K, EqualSlots>) -> Option<usize> {
        let (mut places, mut held) = (Vec::new(), Vec::new());
        for (at, slot) in slots.slots.iter().filter(|(_, s)| !Slot::is_busy(s)) {
            let SlotStatus::Resident(key) = slot.status() else {
                return Some(at);
            };
            places.push(at);
            held.push(key);
        }
        if held.is_empty() {
            return None;
        }
        let dropped = slots.rule.next_to_drop(&held);
        places.get(dropped).or(places.first()).copied()
    }

    /// Slots chosen together come in the order that a scan for each gave: failed and empty slots by place, then the experts used the
    /// least, of equal ones the first by place, never one in use. Each slot is held as its load would hold it before the next.
    #[test]
    fn slots_come_in_the_order_that_a_scan_for_each_gave() {
        let rule = Faded::new(Fading::once(4.0)).unwrap();
        let store = OnDemand::with_rule(Arc::new(Backend::new()), 12, Zeros, rule).unwrap();
        let ask = |ids: &[u16], priority| store.request(0, ids, priority).unwrap();

        // Guesses don't count, so the experts they load are used alike, in slots out of the experts' order: 9, 3, 7, 1, 8, 5, 2 and
        // 6, then a failed load and three empty slots. 7 is used once, 2 twice, and 8 is in use.
        for expert in [9, 3, 7, 1, 8, 5, 2, 6, 100] {
            drop(ask(&[expert], Priority::Prefetch));
        }
        drop(ask(&[7, 2], Priority::Demand));
        drop(ask(&[2], Priority::Demand));
        let in_use = ask(&[8], Priority::Demand);
        let mut slots = store.shared.lock();

        let mut by_scan = Vec::new();
        let mut held = Vec::new();
        while let Some(at) = one_scan(&mut slots) {
            by_scan.push(at);
            held.push(Arc::clone(&slots.slots[at]));
        }
        drop(held);
        assert_eq!(by_scan, [8, 9, 10, 11, 0, 1, 3, 5, 7, 2, 6]);

        // Any number at once, also more than there are.
        for count in 1..=12 {
            let mut free = Free::of(&mut slots, count);
            let (mut together, mut held) = (Vec::new(), Vec::new());
            for left in (1..=count).rev() {
                let Some(at) = free.next(&mut slots, left) else {
                    break;
                };
                together.push(at);
                held.push(Arc::clone(&slots.slots[at]));
            }
            assert_eq!(together, by_scan[..count.min(by_scan.len())], "{count}");
        }
        drop(in_use);
    }

    /// Every slot the pool has for loads, as many as there are: by the choice it makes now, and by a scan for each; each slot held, as
    /// its load would hold it, before the next. Both the same.
    fn chosen_as_by_scans(slots: &mut Pool<Backend, Faded, EqualSlots>) {
        let (mut by_scan, mut held) = (Vec::new(), Vec::new());
        while let Some(at) = one_scan(slots) {
            by_scan.push(at);
            held.push(Arc::clone(&slots.slots[at]));
        }
        drop(held);

        // One more than there are.
        let count = by_scan.len() + 1;
        let mut free = Free::of(slots, count);
        let (mut chosen, mut held) = (Vec::new(), Vec::new());
        for left in (1..=count).rev() {
            let Some(at) = free.next(slots, left) else {
                break;
            };
            chosen.push(at);
            held.push(Arc::clone(&slots.slots[at]));
        }
        assert_eq!(chosen, by_scan);
    }

    /// Slots kept in order by worth give what a scan for each gives, after each change: of three layers' experts, out of their slots'
    /// order, uses that tie and uses that don't, slots that join and leave layers, a failed load, and a slot used before its turn.
    #[test]
    fn slots_kept_by_worth_are_those_a_scan_for_each_gives() {
        let fading = Fading {
            half_lives: [2.0, 16.0],
            weight: 0.5,
        };
        let rule = Faded::new(fading).unwrap();
        let store = OnDemand::with_rule(Arc::new(Backend::new()), 12, Zeros, rule).unwrap();
        assert!(store.shared.lock().by_worth.is_some());
        let ask = |layer, ids: &[u16], rows, used: &[usize], priority| {
            drop(store.request_for(layer, ids, rows, used, priority).unwrap());
        };
        let check = || chosen_as_by_scans(&mut store.shared.lock());

        // Guesses don't count, so the experts they load tie, three layers' in turn, then three empty slots.
        for (layer, expert) in [
            (2, 5),
            (0, 9),
            (1, 3),
            (0, 2),
            (2, 1),
            (1, 8),
            (0, 7),
            (2, 4),
            (1, 6),
        ] {
            ask(layer, &[expert], 1, &[1], Priority::Prefetch);
        }
        check();

        // Hits alone change one layer's order, its rows using them unevenly.
        ask(1, &[3, 8], 4, &[3, 1], Priority::Demand);
        check();

        // Guesses fill the empty slots, joining a layer without counting.
        ask(0, &[11, 12, 13], 1, &[1, 1, 1], Priority::Prefetch);
        check();

        // Misses of another layer take slots from the others.
        ask(2, &[20, 21], 2, &[2, 1], Priority::Demand);
        check();

        // A failed load leaves its slot empty, and the first taken; asked again, it fails again in a slot of its own.
        ask(1, &[100], 1, &[1], Priority::Demand);
        check();
        ask(1, &[100], 1, &[1], Priority::Demand);
        check();

        // A guess takes the failed slot, joining a layer whose counts didn't move ahead of experts it ties with.
        ask(0, &[14], 1, &[1], Priority::Prefetch);
        check();

        // The first chosen is used before its turn: the rest are those a scan for each gives now.
        let mut slots = store.shared.lock();
        let mut free = Free::of(&mut slots, 2);
        let Free::Chosen(picks) = &free else {
            panic!("Faded drops by worth");
        };
        let used = Arc::clone(&slots.slots[picks.as_slice()[0].at]);
        let by_scan = one_scan(&mut slots);
        assert_eq!(free.next(&mut slots, 2), by_scan);
        drop(used);
    }

    /// A slot chosen for a load that something uses before its turn is passed over, and the rest are chosen as one at a time would.
    #[test]
    fn a_chosen_slot_used_since_is_passed_over() {
        let store = OnDemand::new(Arc::new(Backend::new()), 4, Zeros).unwrap();
        for expert in 0..4 {
            drop(store.request(0, &[expert], Priority::Demand).unwrap());
        }
        let mut slots = store.shared.lock();

        // The least recent go first: experts 0 and 1, in the slots they were loaded into.
        let mut free = Free::of(&mut slots, 2);
        let Free::Chosen(picks) = &free else {
            panic!("Recent names several at once");
        };
        let held = |at| Pick { at, held: true };
        assert_eq!(picks.as_slice(), [held(0), held(1)]);

        // Slot 0 is used before it's taken: the next is the one that one at a time names now.
        let used = Slot::lease(&slots.slots[0]).unwrap();
        assert_eq!(slots.next_free(), Some(1));
        assert_eq!(free.next(&mut slots, 2), Some(1));

        // Slot 1 is taken, as its load would take it; then comes slot 2.
        let taken = Slot::lease(&slots.slots[1]).unwrap();
        assert_eq!(free.next(&mut slots, 1), Some(2));
        drop((used, taken));
    }
}
