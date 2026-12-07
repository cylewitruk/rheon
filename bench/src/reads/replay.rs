//! Asking a store what a recording says was asked, at the recorded times.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    panic,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Completion as _, Error, ExpertStore, Lease, Priority, RequestScope, Result,
};
use rheon_experts::recording::{Call, Event, Leased, Line};
use serde::Serialize;

use super::analysis::{Outcome, Request, percentiles, requests};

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
    }
}

/// What a replay did.
#[derive(Clone, Debug, Serialize)]
pub struct Replayed {
    /// Where it went otherwise than the recording.
    pub divergence: Divergence,
    /// How late its requests' first attempts came, against their recorded times, in ms: the median, the 90th and 99th percentiles,
    /// and the most.
    pub late_ms: [f64; 4],
}

/// A lease to let go of at a time; a needed one only once its load has ended.
struct Held<B: Backend> {
    lease: Lease<B>,
    needed: bool,
}

/// Lets go of leases at their times.
struct Releaser<B: Backend> {
    state: Mutex<Releasing<B>>,
    changed: Condvar,
}

struct Releasing<B: Backend> {
    due: BinaryHeap<Reverse<(Instant, u64)>>,
    held: HashMap<u64, Held<B>>,
    next: u64,
    open: bool,
    /// Whether guesses wait, as a guesser that let go of its guesses for room waits until a layer's request succeeds. Under the
    /// same lock as what is held, so that a guess is never kept past letting go.
    paused: bool,
}

/// Leases, each with when to let go of it.
type Timed<B> = Vec<(Lease<B>, Instant)>;

/// How long a needed lease whose load hasn't ended waits before it is looked at again.
const RECHECK: Duration = Duration::from_micros(100);

impl<B: Backend> Releaser<B> {
    fn new() -> Self {
        Self {
            state: Mutex::new(Releasing {
                due: BinaryHeap::new(),
                held: HashMap::new(),
                next: 0,
                open: true,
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
        for (lease, until) in leases {
            let id = state.next;
            state.next += 1;
            state.held.insert(id, Held { lease, needed });
            state.due.push(Reverse((until, id)));
        }
        drop(state);
        self.changed.notify_all();
        None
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
        let gone: Vec<_> = {
            let mut state = self.lock();
            state.paused = true;
            let guesses: Vec<u64> = (state.held.iter())
                .filter(|(_, h)| !h.needed)
                .map(|(id, _)| *id)
                .collect();
            (guesses.into_iter())
                .filter_map(|id| state.held.remove(&id))
                .collect()
        };
        drop(gone);
    }

    /// Lets go of what is due, until closed and empty.
    fn run(&self) {
        let mut state = self.lock();
        loop {
            let now = Instant::now();
            let mut gone = Vec::new();
            while let Some(&Reverse((at, id))) = state.due.peek() {
                if at > now {
                    break;
                }
                state.due.pop();
                let Some(held) = state.held.remove(&id) else {
                    continue;
                };
                if held.needed && held.lease.loaded().poll().is_none() {
                    state.held.insert(id, held);
                    state.due.push(Reverse((now + RECHECK, id)));
                } else {
                    gone.push(held);
                }
            }
            if !gone.is_empty() {
                drop(state);
                drop(gone);
                state = self.lock();
                continue;
            }
            if !state.open && state.held.is_empty() {
                return;
            }
            let wait = state.due.peek().map_or(RECHECK, |Reverse((at, _))| {
                at.saturating_duration_since(now)
            });
            state = (self.changed.wait_timeout(state, wait))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// No more come; what is held goes as it falls due, or now if `now`.
    fn close(&self, now: bool) {
        let mut state = self.lock();
        state.open = false;
        if now {
            let at = Instant::now();
            let due: Vec<_> = state.held.keys().map(|&id| Reverse((at, id))).collect();
            state.due.extend(due);
        }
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

/// Asks `store` what `lines` say was asked, at the recorded times from now: each recorded thread's requests on a thread of its own,
/// in order. Each lease is let go of when the recording says, a needed one only once its load has ended. A scoped request that fails
/// for want of room where it succeeded live is retried as its caller does: letting go of held guesses, pausing guesses until a
/// needed request comes, until `patience` runs out; between attempts it backs off, where the caller only yields. Each mark the recording has is made again with `mark`, at its time. A panic on
/// any of its threads reaches the caller.
pub fn replay<B, S>(
    lines: &[Line],
    store: &S,
    patience: Duration,
    mark: impl Fn(&str) + Sync,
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
    let mut threads: HashMap<u64, Vec<Request>> = HashMap::new();
    for request in requests(lines) {
        threads.entry(request.thread).or_default().push(request);
    }
    let released = &released;
    let releaser = Releaser::new();
    let start = Instant::now();
    let due = |at: f64| start + Duration::from_secs_f64(at.max(0.0));
    let (divergence, late) = (Mutex::new(Divergence::default()), Mutex::new(Vec::new()));
    let panicked = thread::scope(|scope| {
        scope.spawn(|| releaser.run());
        scope.spawn(|| {
            for line in lines {
                if let Event::Mark { label } = &line.event {
                    sleep_until(due(line.at));
                    mark(label);
                }
            }
        });
        let workers: Vec<_> = (threads.into_values())
            .map(|requests| {
                let (releaser, divergence, late) = (&releaser, &divergence, &late);
                scope.spawn(move || {
                    let mut seen = Divergence::default();
                    let mut lateness = Vec::with_capacity(requests.len());
                    for request in requests {
                        // A guess is skipped when it comes while guesses are paused, not before.
                        sleep_until(due(request.first));
                        if !request.call.needed() && releaser.paused() {
                            seen.skipped += 1;
                            continue;
                        }
                        let (leases, first) =
                            attempt(store, &request, (patience, &due), releaser, &mut seen);
                        lateness.push(
                            (first.saturating_duration_since(due(request.first))).as_secs_f64()
                                * 1e3,
                        );
                        let Some(leases) = leases else {
                            continue;
                        };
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
                                (lease, due(live.map_or_else(|| latest.unwrap_or(0.0), at)))
                            })
                            .collect();
                        // A guess that comes back once guesses were let go of is let go of at once, as the guesser does.
                        if let Some(refused) = releaser.hold(timed, request.call.needed()) {
                            seen.skipped += 1;
                            drop(refused);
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
        let mut panicked = None;
        for worker in workers {
            if let Err(payload) = worker.join() {
                panicked.get_or_insert(payload);
            }
        }
        if panicked.is_none() {
            sleep_until(due(end));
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
    releaser: &Releaser<B>,
    seen: &mut Divergence,
) -> (Option<Vec<Lease<B>>>, Instant) {
    let _scope = request.scoped.then(|| RequestScope::open(request.retries));
    let mut first = None;
    // One deadline for the request, from its first failure for want of room, as its caller has.
    let mut until = None;
    for (at, live) in &request.attempts {
        sleep_until(due(*at));
        let now = Instant::now();
        let first = *first.get_or_insert(now);
        match ask(store, &request.call) {
            Ok(leases) => {
                seen.sooner += usize::from(!matches!(live, Outcome::Leases(_)));
                return (Some(leases), first);
            }
            Err(Error::Pinned) if matches!(live, Outcome::Leases(_)) => {
                if !request.retries {
                    seen.failed += 1;
                    return (None, first);
                }
                seen.retried += 1;
                releaser.let_go();
                let until = *until.get_or_insert(now + patience);
                let mut wait = Duration::ZERO;
                loop {
                    // Backs off from yielding to a millisecond, so that a replay that went otherwise makes a bounded number of
                    // attempts, each of them recorded.
                    if wait.is_zero() {
                        thread::yield_now();
                    } else {
                        thread::sleep(wait);
                    }
                    wait = (wait * 2).clamp(BACKOFF.0, BACKOFF.1);
                    match ask(store, &request.call) {
                        Ok(leases) => return (Some(leases), first),
                        Err(Error::Pinned) if Instant::now() < until => {}
                        Err(Error::Pinned) => {
                            seen.gave_up += 1;
                            return (None, first);
                        }
                        Err(_) => {
                            seen.failed += 1;
                            return (None, first);
                        }
                    }
                }
            }
            Err(Error::Pinned) if matches!(live, Outcome::Pinned) => {
                until.get_or_insert(now + patience);
            }
            // Failed live too: as recorded.
            Err(error) if !matches!(error, Error::Pinned) && matches!(live, Outcome::Failed) => {
                return (None, first);
            }
            Err(_) => {
                seen.failed += 1;
                return (None, first);
            }
        }
    }
    (None, first.unwrap_or_else(Instant::now))
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, ops::Range, sync::Arc};

    use rheon_backend_cpu::Backend;
    use rheon_core::{ExpertKey, ExpertStore as _, Lease, Priority, Result};
    use rheon_experts::{OnDemand, Reader, recording::Leased};

    use super::matched;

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
        let releaser = super::Releaser::new();
        let later = std::time::Instant::now() + std::time::Duration::from_secs(60);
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
}
