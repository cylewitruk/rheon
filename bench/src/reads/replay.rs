//! Asking a store what a recording says was asked, at the recorded times.

use std::{
    cmp::Reverse,
    collections::{BTreeSet, BinaryHeap, HashMap},
    mem, panic,
    sync::{
        Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Completion as _, Error, ExpertStore, Lease, Priority, RequestScope, Result,
};
use rheon_experts::{
    Recording,
    recording::{Call, Event, Leased, Line},
};
use serde::Serialize;

use super::analysis::{Outcome, Request, ends, percentiles, requests, wait};

/// Where a replay went otherwise than the recording.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Divergence {
    /// Requests that succeeded at an attempt that failed live.
    pub sooner: usize,
    /// Requests that failed for want of room where they succeeded live, then were retried as their caller does.
    pub retried: usize,
    /// Of those, the ones that still failed by the caller's deadline.
    pub gave_up: usize,
    /// Calls whose outcome was of another kind than live, but for those retried: a failure where the live call succeeded or
    /// failed for want of room, or for want of room where it succeeded and its caller wouldn't retry, or failed otherwise.
    pub failed: usize,
    /// Leases the replay got that the live call didn't.
    pub unmatched: usize,
    /// Leases the live call got that the replay didn't.
    pub missing: usize,
    /// Guesses not asked, as the replay had let go of guesses for room and paused them where the live run hadn't.
    pub skipped: usize,
    /// Needed leases whose load the replay waited for and didn't read, when its clock reacts.
    pub unloaded: usize,
}

impl Divergence {
    /// Whether it went as recorded.
    pub const fn none(&self) -> bool {
        self.sooner
            + self.retried
            + self.gave_up
            + self.failed
            + self.unmatched
            + self.missing
            + self.skipped
            + self.unloaded
            == 0
    }

    fn add(&mut self, other: &Self) {
        self.sooner += other.sooner;
        self.retried += other.retried;
        self.gave_up += other.gave_up;
        self.failed += other.failed;
        self.unmatched += other.unmatched;
        self.missing += other.missing;
        self.skipped += other.skipped;
        self.unloaded += other.unloaded;
    }
}

/// What a replay did.
#[derive(Clone, Debug, Serialize)]
pub struct Replayed {
    /// Where it went otherwise than the recording.
    pub divergence: Divergence,
    /// How late its requests' first attempts came, against their times on its clock, in ms: the median, the 90th and 99th
    /// percentiles, and the most.
    pub late_ms: [f64; 4],
    /// The recording's marks at their times on its clock: when it reacts, where the replay predicts them.
    pub marks: Vec<Line>,
    /// Needed requests whose recorded wait is unknown, as a load they were bound to never ended: they move its clock by nothing.
    pub unknown: usize,
    /// Needed requests that got no leases where they did live, when its clock reacts.
    pub lost: usize,
    /// Needed leases whose load's end `store`'s recording couldn't say, so that their wait was timed to when a thread woke: none
    /// if it recorded into the recording given from before the replay began.
    pub woken: usize,
}

impl Replayed {
    /// Whether its prediction is complete: no needed request got no leases where it did live, none's load went unread, and no
    /// recorded wait is unknown.
    pub const fn complete(&self) -> bool {
        self.lost + self.divergence.unloaded + self.unknown == 0
    }
}

/// How a replay's clock runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    /// Everything at its recorded time.
    Recorded,
    /// Everything recorded at a time once every needed request ready before it has finished, later by the sum of their waits less
    /// the recorded ones.
    Reacting,
}

/// When what a recording noted at a time falls due in a replay, by its [`Pace`]: as recorded; or once every needed request ready
/// before that time has finished, later by the sum of the differences their waits made.
struct Clock {
    start: Instant,
    /// The needed requests' recorded ready times, in order, if it reacts; none if it doesn't.
    readies: Vec<f64>,
    state: Mutex<Finished>,
    changed: Condvar,
}

#[derive(Default)]
struct Finished {
    /// Each needed request's difference, once it has finished.
    differences: Vec<Option<f64>>,
    /// The sums of the differences of the first requests that have all finished: `sums[n]` of the first `n`.
    sums: Vec<f64>,
    /// Set when a thread of the replay panics: nobody waits any more.
    cancelled: bool,
}

impl Clock {
    /// A clock that starts now, its needed requests ready at `readies`, in order, if it reacts.
    fn new(readies: Vec<f64>) -> Self {
        let state = Finished {
            differences: vec![None; readies.len()],
            sums: vec![0.0],
            cancelled: false,
        };
        Self {
            start: Instant::now(),
            readies,
            state: Mutex::new(state),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Finished> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The needed requests that something at `at` waits for: those ready before it.
    fn before(&self, at: f64) -> usize {
        self.readies.partition_point(|&r| r < at)
    }

    /// The time on this clock of something recorded at `at`, if the requests it waits for have all finished.
    fn moved(&self, at: f64, state: &Finished) -> Option<f64> {
        let sum = state.sums.get(self.before(at)).copied();
        if state.cancelled {
            return Some(at + sum.unwrap_or_else(|| *state.sums.last().unwrap_or(&0.0)));
        }
        sum.map(|sum| at + sum)
    }

    /// When something recorded at `at` falls due, if it can be told yet.
    fn try_due(&self, at: f64) -> Option<Instant> {
        let moved = self.moved(at, &self.lock())?;
        Some(self.start + Duration::from_secs_f64(moved.max(0.0)))
    }

    /// When something recorded at `at` falls due, waiting until it can be told.
    fn due(&self, at: f64) -> Instant {
        let mut state = self.lock();
        loop {
            if let Some(moved) = self.moved(at, &state) {
                return self.start + Duration::from_secs_f64(moved.max(0.0));
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The needed request at `place` has finished, its wait made `difference`.
    fn finished(&self, place: usize, difference: f64) {
        let mut state = self.lock();
        state.differences[place] = Some(difference);
        while let Some(Some(next)) = state.differences.get(state.sums.len() - 1).copied() {
            let sum = state.sums.last().copied().unwrap_or(0.0) + next;
            state.sums.push(sum);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// Nobody waits any more: a thread of the replay panicked.
    fn cancel(&self) {
        self.lock().cancelled = true;
        self.changed.notify_all();
    }

    /// `lines`' marks at their times on this clock, once every needed request has finished.
    fn marks(&self, lines: &[Line]) -> Vec<Line> {
        let state = self.lock();
        (lines.iter())
            .filter(|line| matches!(line.event, Event::Mark { .. }))
            .map(|line| Line {
                at: self.moved(line.at, &state).unwrap_or(line.at),
                event: line.event.clone(),
            })
            .collect()
    }
}

/// A lease to let go of at a time; a needed one only once its load has ended.
struct Held<B: Backend> {
    lease: Lease<B>,
    needed: bool,
    /// When the recording let go of it.
    at: f64,
}

/// Counts a releaser's leases as let go of once dropped, however their dropping ends.
struct Dropped<'r, B: Backend>(&'r Releaser<B>);

impl<B: Backend> Drop for Dropped<'_, B> {
    fn drop(&mut self) {
        self.0.lock().dropping -= 1;
        self.0.changed.notify_all();
    }
}

/// Lets go of leases at their times.
struct Releaser<B: Backend> {
    state: Mutex<Releasing<B>>,
    changed: Condvar,
}

struct Releasing<B: Backend> {
    /// What is held whose time on the clock can't be told yet, by when the recording let go of it, in ns, and its number.
    pending: BinaryHeap<Reverse<(u64, u64)>>,
    /// What is held, by its time on the clock, and its number.
    due: BinaryHeap<Reverse<(Instant, u64)>>,
    held: HashMap<u64, Held<B>>,
    /// If calls let go of what was let go of before them: what is held, by when the recording let go of it, in ns, and its number;
    /// and some that went since.
    recorded: Option<BTreeSet<(u64, u64)>>,
    /// Leases taken from what is held and being let go of, outside the lock.
    dropping: usize,
    /// Needed leases due whose loads hadn't ended.
    loading: Vec<u64>,
    next: u64,
    open: bool,
    /// Whether what is held goes now, as it would at its time.
    now: bool,
    /// Whether guesses wait, as a guesser that let go of its guesses for room waits until a layer's request succeeds. Under the
    /// same lock as what is held, so that a guess is never kept past letting go.
    paused: bool,
}

/// Leases, each with when the recording let go of it.
type Timed<B> = Vec<(Lease<B>, f64)>;

/// A time of a recording, in ns, rounded as the clock rounds it.
fn ns(at: f64) -> u64 {
    let ns = Duration::from_secs_f64(at.max(0.0)).as_nanos();
    u64::try_from(ns).unwrap_or(u64::MAX)
}

/// How long a needed lease whose load hasn't ended, or one whose time can't be told yet, waits before it is looked at again.
const RECHECK: Duration = Duration::from_micros(100);

impl<B: Backend> Releaser<B> {
    /// A releaser; `by_calls` if calls let go of what was let go of before them ([`Self::release_through`]).
    fn new(by_calls: bool) -> Self {
        Self {
            state: Mutex::new(Releasing {
                pending: BinaryHeap::new(),
                due: BinaryHeap::new(),
                held: HashMap::new(),
                recorded: by_calls.then(BTreeSet::new),
                dropping: 0,
                loading: Vec::new(),
                next: 0,
                open: true,
                now: false,
                paused: false,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Releasing<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Holds `leases`, each until its time: needed ones, or guesses unless guesses are paused. Returns guesses it won't hold.
    fn hold(&self, leases: Timed<B>, needed: bool) -> Option<Timed<B>> {
        let mut state = self.lock();
        if !needed && state.paused {
            return Some(leases);
        }
        for (lease, at) in leases {
            let id = state.next;
            state.next += 1;
            state.held.insert(id, Held { lease, needed, at });
            state.pending.push(Reverse((ns(at), id)));
            if let Some(recorded) = &mut state.recorded {
                recorded.insert((ns(at), id));
            }
        }
        drop(state);
        self.changed.notify_all();
        None
    }

    /// Lets go of `gone`, taken from what is held under `state`, outside the lock; then locks again. Meanwhile it counts as being
    /// let go of, so that [`Self::release_through`] knows its slots aren't free yet.
    fn drop_unlocked<'s>(
        &'s self,
        mut state: MutexGuard<'s, Releasing<B>>,
        gone: Vec<Held<B>>,
    ) -> MutexGuard<'s, Releasing<B>> {
        if gone.is_empty() {
            return state;
        }
        state.dropping += 1;
        drop(state);
        {
            let _dropped = Dropped(self);
            drop(gone);
        }
        self.lock()
    }

    /// Lets go now of what the recording let go of by `at`, as the thread that made a call at `at` had: a needed lease once its
    /// load has ended. Returns once those, and any lease being let go of elsewhere, are let go of.
    fn release_through(&self, at: f64) {
        let mut state = self.lock();
        let Some(recorded) = &mut state.recorded else {
            return;
        };
        let later = recorded.split_off(&(ns(at) + 1, 0));
        let through = mem::replace(recorded, later);
        let mut gone = Vec::new();
        for (_, id) in through {
            let Some(held) = state.held.remove(&id) else {
                continue;
            };
            if held.needed && held.lease.loaded().poll().is_none() {
                state.held.insert(id, held);
                state.loading.push(id);
            } else {
                gone.push(held);
            }
        }
        let mut state = self.drop_unlocked(state, gone);
        while state.dropping > 0 {
            state = (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Whether guesses are paused.
    fn paused(&self) -> bool {
        self.lock().paused
    }

    /// Lets guesses be asked again, as a layer's request that succeeded does.
    fn resume(&self) {
        self.lock().paused = false;
    }

    /// Lets go of every guess held, and pauses guesses until a layer's request succeeds, as a caller that needs room does.
    fn let_go(&self) {
        let mut state = self.lock();
        state.paused = true;
        let guesses: Vec<u64> = (state.held.iter())
            .filter(|(_, h)| !h.needed)
            .map(|(id, _)| *id)
            .collect();
        let gone = (guesses.into_iter())
            .filter_map(|id| state.held.remove(&id))
            .collect();
        drop(self.drop_unlocked(state, gone));
    }

    /// Lets go of what is due on `clock`, until closed and empty.
    fn run(&self, clock: &Clock) {
        let mut state = self.lock();
        loop {
            let now = Instant::now();
            // What can be told goes to the order of its time on the clock: what was let go of later can't be told sooner.
            while let Some(&Reverse((_, id))) = state.pending.peek() {
                let at = state.held.get(&id).map(|held| held.at);
                let due = match at {
                    None => None,
                    Some(_) if state.now => Some(now),
                    Some(at) => match clock.try_due(at) {
                        Some(due) => Some(due),
                        None => break,
                    },
                };
                state.pending.pop();
                if let Some(due) = due {
                    state.due.push(Reverse((due, id)));
                }
            }
            let mut gone = Vec::new();
            let Releasing { held, loading, .. } = &mut *state;
            loading.retain(|id| {
                let loaded = held
                    .get(id)
                    .is_none_or(|h| h.lease.loaded().poll().is_some());
                if loaded {
                    gone.extend(held.remove(id));
                }
                !loaded
            });
            while let Some(&Reverse((due, id))) = state.due.peek() {
                if due > now && !state.now {
                    break;
                }
                state.due.pop();
                let Some(held) = state.held.remove(&id) else {
                    continue;
                };
                if held.needed && held.lease.loaded().poll().is_none() {
                    state.held.insert(id, held);
                    state.loading.push(id);
                } else {
                    gone.push(held);
                }
            }
            if !gone.is_empty() {
                state = self.drop_unlocked(state, gone);
                continue;
            }
            if !state.open && state.held.is_empty() {
                return;
            }
            let next =
                (state.due.peek()).map(|Reverse((due, _))| due.saturating_duration_since(now));
            let waiting = !state.loading.is_empty() || !state.pending.is_empty();
            let wait = match next {
                Some(next) if waiting => next.min(RECHECK),
                Some(next) => next,
                None => RECHECK,
            };
            state = (self.changed.wait_timeout(state, wait))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// No more come; what is held goes as it falls due, or now if `now`.
    fn close(&self, now: bool) {
        let mut state = self.lock();
        state.open = false;
        state.now |= now;
        drop(state);
        self.changed.notify_all();
    }
}

fn ask<B: Backend, S: ExpertStore<B>>(store: &S, call: &Call) -> Result<Vec<Lease<B>>> {
    match call {
        Call::Request {
            layer,
            ids,
            rows,
            used,
            demand,
        } => {
            let prio = if *demand {
                Priority::Demand
            } else {
                Priority::Prefetch
            };
            store.request_for(*layer, ids, *rows, used, prio)
        }
        Call::Stay { layer } => store.stay(*layer),
        Call::Kept { layer, need } => store.kept(*layer, *need),
    }
}

/// The shortest and longest waits between a diverged request's retries.
const BACKOFF: (Duration, Duration) = (Duration::from_micros(10), Duration::from_millis(1));

/// How long before a call's time the thread stops sleeping and waits by yielding: sleeps oversleep.
const SPIN: Duration = Duration::from_millis(2);

fn sleep_until(at: Instant) {
    if let Some(wait) = at.checked_duration_since(Instant::now() + SPIN) {
        thread::sleep(wait);
    }
    while Instant::now() < at {
        thread::yield_now();
    }
}

/// A recording's marks, noted in order, each once every request recorded before it has been asked, and before any request recorded
/// at or after it is: so that the replay's requests fall on the same side of each mark as they did live.
struct Marks<'a> {
    /// Each mark's time and label, and how many requests were recorded before it.
    all: Vec<(f64, &'a str, usize)>,
    state: Mutex<Noting>,
    changed: Condvar,
    /// Whether every mark is noted, so that nobody need lock.
    done: AtomicBool,
    /// Set when a thread of the replay panics: nobody waits for a mark any more.
    cancelled: AtomicBool,
}

/// Cancels `Marks` if its thread panics, so that no other waits for a request that won't be asked.
struct Cancel<'m, 'a>(&'m Marks<'a>);

impl Drop for Cancel<'_, '_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.cancelled.store(true, Ordering::Release);
            drop(self.0.lock());
            self.0.changed.notify_all();
        }
    }
}

/// How far marks are: those noted, those whose time has come, and the requests asked.
#[derive(Default)]
struct Noting {
    noted: usize,
    due: usize,
    asked: usize,
}

impl<'a> Marks<'a> {
    /// The marks of `lines`, whose requests are first made at the times `firsts`, in order.
    fn new(lines: &'a [Line], firsts: &[f64]) -> Self {
        let all: Vec<_> = (lines.iter())
            .filter_map(|line| match &line.event {
                Event::Mark { label } => {
                    let before = firsts.partition_point(|&first| first < line.at);
                    Some((line.at, label.as_str(), before))
                }
                _ => None,
            })
            .collect();
        let done = AtomicBool::new(all.is_empty());
        Self {
            all,
            state: Mutex::default(),
            changed: Condvar::new(),
            done,
            cancelled: AtomicBool::new(false),
        }
    }

    /// Notes with `mark` each mark whose time has come and whose earlier requests have all been asked. A mark is counted before
    /// `mark` is called, so that one whose `mark` panics isn't noted again.
    fn note(&self, state: &mut Noting, mark: &impl Fn(&str)) {
        while let Some(&(_, label, before)) = self.all.get(state.noted) {
            if state.noted >= state.due || state.asked < before {
                break;
            }
            state.noted += 1;
            mark(label);
            self.changed.notify_all();
        }
        if state.noted == self.all.len() {
            self.done.store(true, Ordering::Release);
        }
    }

    fn lock(&self) -> MutexGuard<'_, Noting> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The time `at` has come: notes the marks up to it that can be, without waiting.
    fn come(&self, at: f64, mark: &impl Fn(&str)) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let mut state = self.lock();
        state.due = state
            .due
            .max(self.all.partition_point(|&(when, ..)| when <= at));
        self.note(&mut state, mark);
    }

    /// Before a request recorded at `at` is asked: waits until every mark up to it is noted.
    fn before(&self, at: f64, mark: &impl Fn(&str)) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let up_to = self.all.partition_point(|&(when, ..)| when <= at);
        let mut state = self.lock();
        state.due = state.due.max(up_to);
        self.note(&mut state, mark);
        while state.noted < up_to && !self.cancelled.load(Ordering::Acquire) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// A request has been asked (its first attempt made), or skipped.
    fn asked(&self, mark: &impl Fn(&str)) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let mut state = self.lock();
        state.asked += 1;
        self.note(&mut state, mark);
    }
}

/// Closes the releaser, letting go of what it holds now, if its thread panics: so that nobody waits for it.
struct Closing<'r, B: Backend>(&'r Releaser<B>);

impl<B: Backend> Drop for Closing<'_, B> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.close(true);
        }
    }
}

/// Cancels the clock if its thread panics, so that no other waits for a request that won't finish.
struct Stop<'c>(&'c Clock);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.cancel();
        }
    }
}

/// A needed request whose loads are waited for apart from its thread.
struct Finishing<B: Backend> {
    /// Its place on the clock.
    place: usize,
    /// When its first attempt was made, and the one that succeeded.
    first: Instant,
    succeeded: Instant,
    /// Its recorded wait, if known.
    recorded: Option<f64>,
    /// Its leases' loads, each with its lease's tag in the store's recording.
    loads: Vec<(B::Completion, Option<u64>)>,
}

/// For a needed request on a reacting clock: its place there, and its recorded wait if known.
type Finishes = Option<(usize, Option<f64>)>;

/// The needed requests of `requests`, whose recorded waits are `waits`, that a reacting clock waits for: each one's place among them,
/// by recorded ready time, and those times in order. Ready is the first attempt plus the wait, or the first attempt if the wait is
/// unknown, or the last if it failed.
fn readies(requests: &[Request], waits: &[Option<f64>]) -> (Vec<Option<usize>>, Vec<f64>) {
    let mut needed: Vec<(usize, f64)> = (requests.iter().zip(waits).enumerate())
        .filter(|(_, (request, _))| request.call.needed())
        .map(|(n, (request, wait))| {
            let ready = match (request.leases(), wait) {
                (Some(_), Some(wait)) => request.first + wait,
                (Some(_), None) => request.first,
                (None, _) => request.attempts.last().map_or(request.first, |(at, _)| *at),
            };
            (n, ready)
        })
        .collect();
    needed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut places = vec![None; requests.len()];
    for (place, &(n, _)) in needed.iter().enumerate() {
        places[n] = Some(place);
    }
    (places, needed.into_iter().map(|(_, ready)| ready).collect())
}

/// Asks `store` what `lines` say was asked, from now, at times its clock gives by `pace`: each recorded thread's requests on a thread
/// of its own, in order. Each lease is let go of at the time the recording says, a needed one only once its load has ended. A scoped
/// request that fails for want of room is retried as its caller does (letting go of held guesses, pausing guesses until a needed
/// request comes, until `patience` runs out; between attempts it backs off, where the caller only yields): at its recorded attempts
/// where it succeeded live, or, if the clock reacts, from then on. `recording` is the one `store` records into: each mark the recording
/// has is made again there, at its time, and a reacting clock takes from it when each load ended. A panic on any of its threads reaches
/// the caller.
pub fn replay<B, S>(
    lines: &[Line],
    store: &S,
    (pace, patience): (Pace, Duration),
    recording: &Recording,
) -> Replayed
where
    B: Backend,
    Lease<B>: Send,
    S: ExpertStore<B> + Sync,
{
    let released: HashMap<u64, f64> = (lines.iter())
        .filter_map(|line| match line.event {
            Event::Released { tag } => Some((tag, line.at)),
            _ => None,
        })
        .collect();
    let end = lines.last().map_or(0.0, |line| line.at);
    let requests = requests(lines);
    let ended = ends(lines);
    let waits: Vec<Option<f64>> = requests.iter().map(|r| wait(r, &ended)).collect();
    let unknown = (requests.iter().zip(&waits))
        .filter(|(r, wait)| r.call.needed() && r.leases().is_some() && wait.is_none())
        .count();
    let (places, readies) = match pace {
        Pace::Recorded => (vec![None; requests.len()], Vec::new()),
        Pace::Reacting => readies(&requests, &waits),
    };
    let firsts: Vec<f64> = requests.iter().map(|r| r.first).collect();
    let marks = Marks::new(lines, &firsts);
    let mut threads: HashMap<u64, Vec<(Request, Finishes)>> = HashMap::new();
    for ((request, place), wait) in requests.into_iter().zip(places).zip(waits) {
        let finishes = place.map(|place| (place, wait));
        threads
            .entry(request.thread)
            .or_default()
            .push((request, finishes));
    }
    let released = &released;
    let releaser = Releaser::new(pace == Pace::Reacting);
    let (divergence, late) = (Mutex::new(Divergence::default()), Mutex::new(Vec::new()));
    let (lost, woke) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let clock = Clock::new(readies);
    let mark = |label: &str| recording.mark(label);
    let (marks, mark, clock, lost, woke) = (&marks, &mark, &clock, &lost, &woke);
    let (finishing, finished) = mpsc::channel::<Finishing<B>>();
    let panicked = thread::scope(|scope| {
        // Should this thread panic, as in spawning, nobody waits for what it won't do.
        let _unwind = (Cancel(marks), Stop(clock), Closing(&releaser));
        scope.spawn(|| releaser.run(clock));
        // Marks at their times; a request made after a mark notes it first, however late this thread wakes.
        scope.spawn(|| {
            let _cancel = Cancel(marks);
            for &(at, ..) in &marks.all {
                sleep_until(clock.due(at));
                marks.come(at, mark);
            }
        });
        // A needed request finishes once its loads end; meanwhile its thread goes on.
        let finisher = scope.spawn(|| {
            let _stop = Stop(clock);
            let (mut unloaded, mut woken) = (0, 0);
            for finishing in finished {
                let Finishing {
                    place,
                    first,
                    succeeded,
                    recorded,
                    loads,
                } = finishing;
                // Ready once its last load ended, as the store's recording says, as the recorded wait is; when this thread woke
                // if it can't say.
                let mut ready = succeeded;
                for (load, tag) in &loads {
                    unloaded += usize::from(load.wait_host().is_err());
                    let ended = tag.and_then(|tag| recording.ready(tag));
                    woken += usize::from(ended.is_none());
                    ready = ready.max(ended.unwrap_or_else(Instant::now));
                }
                let waited = ready.saturating_duration_since(first).as_secs_f64();
                clock.finished(place, recorded.map_or(0.0, |recorded| waited - recorded));
            }
            let mut divergence = divergence.lock().unwrap_or_else(PoisonError::into_inner);
            divergence.unloaded += unloaded;
            woke.store(woken, Ordering::Relaxed);
        });
        let workers: Vec<_> = (threads.into_values())
            .map(|requests| {
                let (releaser, divergence, late) = (&releaser, &divergence, &late);
                let finishing = finishing.clone();
                scope.spawn(move || {
                    let (_cancel, _stop) = (Cancel(marks), Stop(clock));
                    let mut seen = Divergence::default();
                    let mut lateness = Vec::with_capacity(requests.len());
                    for (request, finishes) in requests {
                        // A guess is skipped when it comes while guesses are paused, not before.
                        let due = clock.due(request.first);
                        sleep_until(due);
                        marks.before(request.first, mark);
                        if !request.call.needed() && releaser.paused() {
                            seen.skipped += 1;
                            marks.asked(mark);
                            continue;
                        }
                        // What was let go of before the call, by its thread or another, goes before it is made again.
                        if pace == Pace::Reacting {
                            releaser.release_through(request.first);
                        }
                        let asked = || marks.asked(mark);
                        let (leases, first, succeeded) = match pace {
                            Pace::Recorded => {
                                let due = |at| clock.due(at);
                                let (leases, first) = attempt(
                                    store,
                                    &request,
                                    (patience, &due),
                                    (releaser, asked),
                                    &mut seen,
                                );
                                (leases, first, first)
                            }
                            Pace::Reacting => {
                                reacting(store, &request, patience, (releaser, asked), &mut seen)
                            }
                        };
                        lateness.push(first.saturating_duration_since(due).as_secs_f64() * 1e3);
                        let Some(leases) = leases else {
                            if let Some((place, _)) = finishes {
                                lost.fetch_add(
                                    usize::from(request.leases().is_some()),
                                    Ordering::Relaxed,
                                );
                                clock.finished(place, 0.0);
                            }
                            continue;
                        };
                        let loads = finishes.map(|finishes| {
                            let loads: Vec<_> = (leases.iter())
                                .map(|lease| (lease.loaded().clone(), lease.tag()))
                                .collect();
                            (finishes, loads)
                        });
                        if request.resumes_guesses() {
                            releaser.resume();
                        }
                        let live = request.leases().unwrap_or_default();
                        let at = |lease: &Leased| released.get(&lease.tag).copied().unwrap_or(end);
                        let latest = live
                            .iter()
                            .map(at)
                            .fold(None, |m: Option<f64>, at| Some(m.map_or(at, |m| m.max(at))));
                        let (matched, unmatched) = matched(live, &leases);
                        seen.missing += live.len() - matched.iter().flatten().count();
                        seen.unmatched += unmatched;
                        let timed = (leases.into_iter().zip(matched))
                            .map(|(lease, live)| {
                                (lease, live.map_or_else(|| latest.unwrap_or(0.0), at))
                            })
                            .collect();
                        // A guess that comes back once guesses were let go of is let go of at once, as the guesser does.
                        if let Some(refused) = releaser.hold(timed, request.call.needed()) {
                            seen.skipped += 1;
                            drop(refused);
                        }
                        // Once its leases are held, so that a call the clock lets through after it finds them to let go of.
                        if let Some(((place, recorded), loads)) = loads {
                            let finished = Finishing {
                                place,
                                first,
                                succeeded,
                                recorded,
                                loads,
                            };
                            // The finisher outlives every worker.
                            let _ = finishing.send(finished);
                        }
                    }
                    divergence
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .add(&seen);
                    late.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .extend(lateness);
                })
            })
            .collect();
        drop(finishing);
        let mut panicked = None;
        for worker in workers {
            if let Err(payload) = worker.join() {
                panicked.get_or_insert(payload);
            }
        }
        if let Err(payload) = finisher.join() {
            panicked.get_or_insert(payload);
        }
        if panicked.is_none() {
            sleep_until(clock.due(end));
        }
        releaser.close(panicked.is_some());
        panicked
    });
    if let Some(payload) = panicked {
        panic::resume_unwind(payload);
    }
    let late = late.into_inner().unwrap_or_else(PoisonError::into_inner);
    Replayed {
        divergence: divergence
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner),
        late_ms: percentiles(&late),
        marks: clock.marks(lines),
        unknown,
        lost: lost.load(Ordering::Relaxed),
        woken: woke.load(Ordering::Relaxed),
    }
}

/// For each of `leases`, the live lease of the same expert and occurrence, if any; and how many of `leases` have none.
fn matched<'a, B: Backend>(
    live: &'a [Leased],
    leases: &[Lease<B>],
) -> (Vec<Option<&'a Leased>>, usize) {
    let mut by_expert: HashMap<u16, Vec<&Leased>> = HashMap::new();
    for lease in live.iter().rev() {
        by_expert.entry(lease.expert).or_default().push(lease);
    }
    let matched: Vec<_> = (leases.iter())
        .map(|lease| by_expert.get_mut(&lease.key().expert).and_then(Vec::pop))
        .collect();
    let unmatched = matched.iter().filter(|m| m.is_none()).count();
    (matched, unmatched)
}

/// Makes `request`'s attempts at their times, in a request scope if it had one; the leases of the one that succeeds, and when its
/// first attempt was made. An outcome of another kind than the live attempt's is counted; one that fails for want of room where the
/// live one succeeded is retried if its caller retries, as the recording says.
fn attempt<B: Backend, S: ExpertStore<B>>(
    store: &S,
    request: &Request,
    (patience, due): (Duration, &impl Fn(f64) -> Instant),
    (releaser, asked): (&Releaser<B>, impl FnOnce()),
    seen: &mut Divergence,
) -> (Option<Vec<Lease<B>>>, Instant) {
    // Told once the first attempt has been made, or that there is none.
    let mut asked = Some(asked);
    let mut tell = || {
        if let Some(asked) = asked.take() {
            asked();
        }
    };
    let _scope = request.scoped.then(|| RequestScope::open(request.retries));
    let mut first = None;
    // One deadline for the request, from its first failure for want of room, as its caller has.
    let mut until = None;
    for (at, live) in &request.attempts {
        sleep_until(due(*at));
        let now = Instant::now();
        let first = *first.get_or_insert(now);
        let answer = ask(store, &request.call);
        tell();
        match answer {
            Ok(leases) => {
                seen.sooner += usize::from(!matches!(live, Outcome::Leases(_)));
                return (Some(leases), first);
            }
            Err(Error::Pinned(_)) if matches!(live, Outcome::Leases(_)) => {
                if !request.retries {
                    seen.failed += 1;
                    return (None, first);
                }
                seen.retried += 1;
                let until = *until.get_or_insert(now + patience);
                return match retry(store, &request.call, until, releaser).0 {
                    Ok(leases) => (Some(leases), first),
                    Err(Error::Pinned(_)) => {
                        seen.gave_up += 1;
                        (None, first)
                    }
                    Err(_) => {
                        seen.failed += 1;
                        (None, first)
                    }
                };
            }
            Err(Error::Pinned(_)) if matches!(live, Outcome::Pinned) => {
                until.get_or_insert(now + patience);
            }
            // Failed live too: as recorded.
            Err(error) if !matches!(error, Error::Pinned(_)) && matches!(live, Outcome::Failed) => {
                return (None, first);
            }
            Err(_) => {
                seen.failed += 1;
                return (None, first);
            }
        }
    }
    tell();
    (None, first.unwrap_or_else(Instant::now))
}

/// Asks again, as a caller that needs room does: lets go of the guesses held, which pauses them, then backs off from yielding to a
/// millisecond until it succeeds, fails otherwise, or finds no room at `until`. Its last answer, and when that attempt was made.
fn retry<B: Backend, S: ExpertStore<B>>(
    store: &S,
    call: &Call,
    until: Instant,
    releaser: &Releaser<B>,
) -> (Result<Vec<Lease<B>>>, Instant) {
    releaser.let_go();
    let mut wait = Duration::ZERO;
    loop {
        // Backing off, a replay that went otherwise makes a bounded number of attempts, each of them recorded.
        if wait.is_zero() {
            thread::yield_now();
        } else {
            thread::sleep(wait);
        }
        wait = (wait * 2).clamp(BACKOFF.0, BACKOFF.1);
        let at = Instant::now();
        match ask(store, call) {
            Err(Error::Pinned(_)) if Instant::now() < until => {}
            answer => return (answer, at),
        }
    }
}

/// Makes `request`'s first attempt now, in a request scope if it had one, and if it finds no room retries it as its caller does;
/// the leases it got, when its first attempt was made, and its last. An outcome of another kind than the live request's is counted.
fn reacting<B: Backend, S: ExpertStore<B>>(
    store: &S,
    request: &Request,
    patience: Duration,
    (releaser, asked): (&Releaser<B>, impl FnOnce()),
    seen: &mut Divergence,
) -> (Option<Vec<Lease<B>>>, Instant, Instant) {
    let _scope = request.scoped.then(|| RequestScope::open(request.retries));
    let (Some((_, live_first)), Some((_, live))) =
        (request.attempts.first(), request.attempts.last())
    else {
        asked();
        let now = Instant::now();
        return (None, now, now);
    };
    let first = Instant::now();
    let (mut answer, mut last) = (ask(store, &request.call), first);
    asked();
    // The live attempt this answer is set against: the first, or once retried, the last.
    let mut against = live_first;
    if matches!(answer, Err(Error::Pinned(_))) && request.retries {
        seen.retried += usize::from(matches!(live_first, Outcome::Leases(_)));
        (answer, last) = retry(store, &request.call, first + patience, releaser);
        against = live;
    }
    let leases = match (answer, live) {
        (Ok(leases), _) => {
            seen.sooner += usize::from(!matches!(against, Outcome::Leases(_)));
            Some(leases)
        }
        (Err(Error::Pinned(_)), Outcome::Pinned) => None,
        (Err(Error::Pinned(_)), Outcome::Leases(_)) if request.retries => {
            seen.gave_up += 1;
            None
        }
        (Err(error), Outcome::Failed) if !matches!(error, Error::Pinned(_)) => None,
        (Err(_), _) => {
            seen.failed += 1;
            None
        }
    };
    (leases, first, last)
}

#[cfg(test)]
mod tests {
    use std::{
        borrow::Cow,
        ops::Range,
        sync::{
            Arc, Condvar, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use rheon_backend_cpu::Backend;
    use rheon_core::{Completion as _, ExpertKey, ExpertStore as _, Lease, Priority, Result};
    use rheon_experts::{
        OnDemand, Reader,
        recording::{Event, Leased, Line},
    };

    use rheon_experts::recording::Call;

    use super::{
        Cancel, Clock, Divergence, Marks, Outcome, Releaser, Request, attempt, matched, reacting,
        readies,
    };

    /// Records of one byte, each of its expert's number.
    struct Bytes;

    impl Reader for Bytes {
        fn size(&self) -> usize {
            1
        }

        fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
            Ok(std::iter::once(0..1).collect())
        }

        fn read(&self, key: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
            Ok(Cow::Owned(vec![u8::try_from(key.expert).unwrap_or(0)]))
        }
    }

    /// Records like `Bytes`, read only once `open`.
    struct Shut(Arc<(Mutex<bool>, Condvar)>);

    impl Reader for Shut {
        fn size(&self) -> usize {
            1
        }

        fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
            Bytes.parts(key)
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            let (open, opened) = &*self.0;
            drop(
                opened
                    .wait_while(open.lock().unwrap(), |open| !*open)
                    .unwrap(),
            );
            Ok(Cow::Owned(Bytes.read(key, part)?.into_owned()))
        }
    }

    fn leases(store: &OnDemand<Backend, Bytes>, ids: &[u16]) -> Vec<Lease<Backend>> {
        store.request(0, ids, Priority::Demand).unwrap()
    }

    fn live(experts: &[u16]) -> Vec<Leased> {
        (experts.iter().zip(1..))
            .map(|(&expert, tag)| Leased {
                expert,
                load: tag,
                tag,
                ended: false,
            })
            .collect()
    }

    /// The tag each replayed lease is matched to, if any.
    fn tags(live: &[Leased], leases: &[Lease<Backend>]) -> (Vec<Option<u64>>, usize) {
        let (matched, unmatched) = matched(live, leases);
        (
            matched.iter().map(|m| m.map(|l| l.tag)).collect(),
            unmatched,
        )
    }

    #[test]
    fn guesses_are_held_only_while_guesses_are_not_paused() {
        let store = OnDemand::new(Arc::new(Backend::new()), 8, Bytes).unwrap();
        let releaser = super::Releaser::new(false);
        let later = 60.0;
        let timed = |ids: &[u16]| {
            leases(&store, ids)
                .into_iter()
                .map(|l| (l, later))
                .collect::<Vec<_>>()
        };
        assert!(releaser.hold(timed(&[1]), false).is_none());
        // Letting go drops what is held of guesses, and pauses them; needed leases are still held.
        releaser.let_go();
        assert_eq!(releaser.lock().held.len(), 0);
        assert!(releaser.hold(timed(&[2]), false).is_some());
        assert!(releaser.hold(timed(&[3]), true).is_none());
        // A layer's request that succeeded lets guesses be held again.
        releaser.resume();
        assert!(releaser.hold(timed(&[4]), false).is_none());
        assert_eq!(releaser.lock().held.len(), 2);
    }

    #[test]
    fn a_guess_is_let_go_of_at_its_time_though_its_load_has_not_ended() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let store = OnDemand::new(Arc::new(Backend::new()), 8, Shut(Arc::clone(&gate)))
            .unwrap()
            .with_workers(1)
            .unwrap();
        let releaser = super::Releaser::new(false);
        let (clock, due) = (Clock::new(Vec::new()), 0.0);
        let ask = |id| {
            (store.request(0, &[id], Priority::Prefetch).unwrap())
                .into_iter()
                .map(|l| (l, due))
                .collect::<Vec<_>>()
        };
        assert!(releaser.hold(ask(1), true).is_none());
        assert!(releaser.hold(ask(2), false).is_none());
        let held = thread::scope(|scope| {
            scope.spawn(|| releaser.run(&clock));
            // Both are due and neither load can end: only the needed one is held.
            let until = Instant::now() + Duration::from_secs(5);
            while releaser.lock().held.len() > 1 && Instant::now() < until {
                thread::yield_now();
            }
            let held: Vec<_> = (releaser.lock().held.values())
                .map(|held| (held.lease.key().expert, held.needed))
                .collect();
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            releaser.close(false);
            held
        });
        assert_eq!(held, [(1, true)]);
    }

    #[test]
    fn leases_match_by_expert_and_occurrence_not_place() {
        let store = OnDemand::new(Arc::new(Backend::new()), 8, Bytes).unwrap();
        // The same experts, in another order.
        assert_eq!(
            tags(&live(&[3, 5]), &leases(&store, &[5, 3])),
            (vec![Some(2), Some(1)], 0)
        );
        // A different subset of the same length: neither place nor length decides.
        assert_eq!(
            tags(&live(&[3, 5]), &leases(&store, &[3, 6])),
            (vec![Some(1), None], 1)
        );
        // One more, and one fewer.
        assert_eq!(
            tags(&live(&[3]), &leases(&store, &[3, 4])),
            (vec![Some(1), None], 1)
        );
        assert_eq!(
            tags(&live(&[3, 4]), &leases(&store, &[4])),
            (vec![Some(2)], 0)
        );
        // An expert asked twice matches its occurrences in order.
        assert_eq!(
            tags(&live(&[3, 3]), &leases(&store, &[3, 3])),
            (vec![Some(1), Some(2)], 0)
        );
    }

    #[test]
    fn a_mark_waits_for_the_requests_before_it_and_holds_back_those_after() {
        let mark = |at, label: &str| Line {
            at,
            event: Event::Mark {
                label: label.into(),
            },
        };
        let lines = [mark(1.0, "a"), mark(3.0, "b")];
        // Requests first made at 0.5 and 1.0 (a tie, after "a"), and at 2.0.
        let marks = Marks::new(&lines, &[0.5, 1.0, 2.0]);
        let noted = Mutex::new(Vec::new());
        let note = |label: &str| noted.lock().unwrap().push(label.to_owned());
        thread::scope(|scope| {
            // The request at 1.0 waits for "a", whose time it brings, which waits for the one at 0.5, delayed.
            let after = scope.spawn(|| {
                marks.before(1.0, &note);
                noted.lock().unwrap().push("asked 1.0".into());
            });
            parked(&marks, 1);
            assert!(noted.lock().unwrap().is_empty());
            noted.lock().unwrap().push("asked 0.5".into());
            marks.asked(&note);
            after.join().unwrap();
        });
        assert_eq!(*noted.lock().unwrap(), ["asked 0.5", "a", "asked 1.0"]);
        marks.asked(&note);
        marks.asked(&note);
        // "b" once its time comes, its three earlier requests asked; once.
        marks.come(5.0, &note);
        marks.come(5.0, &note);
        assert_eq!(noted.lock().unwrap().last().map(String::as_str), Some("b"));
        assert_eq!(
            noted.lock().unwrap().iter().filter(|l| *l == "b").count(),
            1
        );
    }

    /// Waits until a thread in `Marks::before` has brought `due` marks' times: it has since been waiting, as it doesn't let go of
    /// the lock between.
    fn parked(marks: &Marks<'_>, due: usize) {
        while marks.lock().due < due {
            thread::yield_now();
        }
    }

    #[test]
    fn a_mark_whose_note_panics_is_not_noted_again() {
        let lines = [Line {
            at: 1.0,
            event: Event::Mark { label: "a".into() },
        }];
        let marks = Marks::new(&lines, &[]);
        let calls = AtomicUsize::new(0);
        let note = |_: &str| {
            calls.fetch_add(1, Ordering::Relaxed);
            panic!("noting a mark");
        };
        thread::scope(|scope| {
            assert!(scope.spawn(|| marks.come(1.0, &note)).join().is_err());
        });
        marks.come(1.0, &note);
        marks.before(1.0, &note);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_panic_before_a_mark_wakes_those_waiting_for_it() {
        let lines = [Line {
            at: 1.0,
            event: Event::Mark { label: "a".into() },
        }];
        let marks = Marks::new(&lines, &[0.5, 1.0]);
        let note = |_: &str| {};
        thread::scope(|scope| {
            let waiting = scope.spawn(|| marks.before(1.0, &note));
            parked(&marks, 1);
            let failing = scope.spawn(|| {
                let _cancel = Cancel(&marks);
                panic!("a request before the mark");
            });
            assert!(failing.join().is_err());
            waiting.join().unwrap();
        });
    }

    #[test]
    fn a_request_is_counted_asked_at_its_first_attempt_not_after_its_retries() {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Bytes).unwrap();
        let held = leases(&store, &[1]);
        let request = Request {
            first: 0.0,
            thread: 0,
            scoped: true,
            retries: true,
            call: Call::Request {
                layer: 0,
                ids: vec![2],
                rows: 1,
                used: vec![1],
                demand: true,
            },
            attempts: vec![(0.0, Outcome::Leases(live(&[2])))],
        };
        let now = std::time::Instant::now();
        let mut seen = Divergence::default();
        // Only what is done once the request is counted asked makes room, as a mark that waits for it would.
        let (got, _) = attempt(
            &store,
            &request,
            (Duration::from_secs(5), &|_| now),
            (&Releaser::new(false), move || drop(held)),
            &mut seen,
        );
        assert_eq!(got.map(|l| l.len()), Some(1));
        assert_eq!((seen.retried, seen.gave_up), (1, 0));
    }

    /// Something recorded at `at`'s time on `clock`, from its start, if it can be told yet.
    fn moved(clock: &Clock, at: f64) -> Option<f64> {
        let due = clock.try_due(at)?;
        Some(due.duration_since(clock.start).as_secs_f64())
    }

    fn close(got: Option<f64>, want: f64) -> bool {
        got.is_some_and(|got| (got - want).abs() < 1e-9)
    }

    #[test]
    fn a_reacting_clock_moves_what_follows_a_wait_by_its_difference() {
        // Two needed requests in a chain, ready at 1 and 2 s as recorded.
        let clock = Clock::new(vec![1.0, 2.0]);
        // What came before the first is due as recorded; what came after it waits for it.
        assert!(close(moved(&clock, 0.5), 0.5));
        assert_eq!(moved(&clock, 1.5), None);
        // It waited 250 ms longer: what follows it comes 250 ms later, up to the second request.
        clock.finished(0, 0.25);
        assert!(close(moved(&clock, 1.5), 1.75));
        assert_eq!(moved(&clock, 2.5), None);
        // The second waited 500 ms less: what follows both comes 250 ms sooner than recorded.
        clock.finished(1, -0.5);
        assert!(close(moved(&clock, 2.5), 2.25));
        // So something let go of at 2.1 s now falls due before something let go of at 1.9 s.
        assert!(moved(&clock, 2.1) < moved(&clock, 1.9));
    }

    #[test]
    fn a_clock_waits_for_every_earlier_request_whatever_order_they_finish_in() {
        let clock = Clock::new(vec![1.0, 2.0]);
        clock.finished(1, 0.5);
        assert_eq!(moved(&clock, 2.5), None);
        assert_eq!(moved(&clock, 1.5), None);
        clock.finished(0, 0.0);
        assert!(close(moved(&clock, 1.5), 1.5));
        assert!(close(moved(&clock, 2.5), 3.0));
    }

    #[test]
    fn a_clock_places_marks_and_a_cancelled_one_waits_for_nobody() {
        let mark = |at| Line {
            at,
            event: Event::Mark {
                label: "token".into(),
            },
        };
        let clock = Clock::new(vec![1.0]);
        let waiting = thread::scope(|scope| {
            let waiting = scope.spawn(|| clock.due(1.5));
            clock.cancel();
            waiting.join()
        });
        assert!(waiting.is_ok());

        let clock = Clock::new(vec![1.0]);
        clock.finished(0, 0.1);
        let marks = clock.marks(&[mark(0.5), mark(1.5)]);
        assert_eq!(
            marks
                .iter()
                .map(|l| (l.at * 1e3).round())
                .collect::<Vec<_>>(),
            [500.0, 1600.0]
        );
    }

    #[test]
    fn needed_requests_are_ready_after_their_wait_or_their_last_attempt() {
        let request = |first: f64, outcome: Outcome, last: f64, demand: bool| Request {
            first,
            thread: 0,
            scoped: true,
            retries: true,
            call: Call::Request {
                layer: 0,
                ids: vec![1],
                rows: 1,
                used: vec![1],
                demand,
            },
            attempts: vec![(first, Outcome::Pinned), (last, outcome)],
        };
        let ended = |load, at| Line {
            at,
            event: Event::Ended {
                load,
                end: rheon_experts::recording::End::Loaded,
            },
        };
        let requests = [
            // Retried until 0.3, its load ending at 0.4: ready at 0.4.
            request(0.0, Outcome::Leases(live(&[1])), 0.3, true),
            // A guess: not waited for.
            request(0.1, Outcome::Leases(live(&[2])), 0.1, false),
            // Its load never ended: ready at its first attempt.
            request(0.2, Outcome::Leases(live(&[3, 3])[1..].to_vec()), 0.2, true),
            // Failed at its last attempt, 0.35.
            request(0.25, Outcome::Failed, 0.35, true),
        ];
        let lines = [ended(1, 0.4)];
        let ended = super::ends(&lines);
        let waits: Vec<_> = requests.iter().map(|r| super::wait(r, &ended)).collect();
        let (places, readies) = readies(&requests, &waits);
        assert_eq!(places, [Some(2), None, Some(0), Some(1)]);
        assert_eq!(readies, [0.2, 0.35, 0.4]);
    }

    #[test]
    fn a_call_lets_go_of_what_was_let_go_of_before_it_first() {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Bytes).unwrap();
        let releaser = Releaser::new(true);
        let held = leases(&store, &[1]);
        held[0].loaded().wait_host().unwrap();
        assert!(
            releaser
                .hold(held.into_iter().map(|l| (l, 1.0)).collect(), true)
                .is_none()
        );
        // A call before its release finds no room; one at it, after letting go, finds the slot free.
        releaser.release_through(0.5);
        assert!(store.request(0, &[2], Priority::Demand).is_err());
        releaser.release_through(1.0);
        assert_eq!(leases(&store, &[2]).len(), 1);
    }

    fn scoped(attempts: Vec<(f64, Outcome)>) -> Request {
        Request {
            first: 0.0,
            thread: 0,
            scoped: true,
            retries: true,
            call: Call::Request {
                layer: 0,
                ids: vec![2],
                rows: 1,
                used: vec![1],
                demand: true,
            },
            attempts,
        }
    }

    #[test]
    fn a_reacting_request_retries_as_its_caller_until_its_deadline() {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Bytes).unwrap();
        let held = leases(&store, &[1]);
        let mut seen = Divergence::default();
        // It succeeded live; here the only slot stays held, so it gives up.
        let request = scoped(vec![(0.0, Outcome::Leases(live(&[2])))]);
        let patience = Duration::from_millis(20);
        let (got, ..) = reacting(
            &store,
            &request,
            patience,
            (&Releaser::new(true), || {}),
            &mut seen,
        );
        assert!(got.is_none());
        assert_eq!((seen.retried, seen.gave_up, seen.sooner), (1, 1, 0));

        // Live it found no room at first; here it succeeds at once: sooner.
        drop(held);
        let request = scoped(vec![
            (0.0, Outcome::Pinned),
            (0.1, Outcome::Leases(live(&[2]))),
        ]);
        let mut seen = Divergence::default();
        let (got, ..) = reacting(
            &store,
            &request,
            patience,
            (&Releaser::new(true), || {}),
            &mut seen,
        );
        assert_eq!(got.map(|l| l.len()), Some(1));
        assert_eq!((seen.retried, seen.gave_up, seen.sooner), (0, 0, 1));
    }
}
