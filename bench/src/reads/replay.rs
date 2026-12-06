//! Asking a store what a recording says was asked, at the recorded times.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Completion as _, Error, ExpertStore, Lease, Priority, RequestScope, Result,
};
use rheon_experts::recording::{Call, Event, Line};
use serde::Serialize;

use super::analysis::{Request, requests};

/// Where a replay went otherwise than the recording.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Divergence {
    /// Requests that succeeded at an attempt that failed live.
    pub sooner: usize,
    /// Requests that failed for want of room where they succeeded live, then were retried as the caller does.
    pub retried: usize,
    /// Of those, the ones that still failed by the caller's deadline.
    pub gave_up: usize,
    /// Calls that failed otherwise.
    pub failed: usize,
    /// Leases returned in the replay that the recording doesn't have.
    pub unmatched: usize,
}

impl Divergence {
    /// Whether it went as recorded.
    pub const fn none(&self) -> bool {
        self.sooner + self.retried + self.gave_up + self.failed + self.unmatched == 0
    }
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
}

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
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Releasing<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn hold(&self, lease: Lease<B>, needed: bool, until: Instant) {
        let mut state = self.lock();
        let id = state.next;
        state.next += 1;
        state.held.insert(id, Held { lease, needed });
        state.due.push(Reverse((until, id)));
        drop(state);
        self.changed.notify_all();
    }

    /// Lets go of every guess held, as a caller that needs room does.
    fn let_go(&self) {
        let gone: Vec<_> = {
            let mut state = self.lock();
            let guesses: Vec<u64> = (state.held.iter())
                .filter(|(_, h)| !h.needed)
                .map(|(id, _)| *id)
                .collect();
            guesses
                .into_iter()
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

    /// No more come; what is held goes as it falls due.
    fn close(&self) {
        self.lock().open = false;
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
/// in order. Each lease is let go of when the recording says, a needed one only once its load has ended. A request that fails for
/// want of room where it succeeded live is retried as the caller does: letting go of held guesses, until `patience` runs out. Each
/// mark the recording has is made again with `mark`, at its time. Returns where it went otherwise, and when its times began.
pub fn replay<B, S>(
    lines: &[Line],
    store: &S,
    patience: Duration,
    mark: impl Fn(&str) + Sync,
) -> (Divergence, Instant)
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
    let start = Instant::now();
    let due = |at: f64| start + Duration::from_secs_f64(at.max(0.0));
    let releaser = Releaser::new();
    let divergence = Mutex::new(Divergence::default());
    thread::scope(|scope| {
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
                let (releaser, divergence) = (&releaser, &divergence);
                scope.spawn(move || {
                    for request in requests {
                        let mut seen = Divergence::default();
                        if let Some(leases) =
                            attempt(store, &request, (patience, &due), releaser, &mut seen)
                        {
                            let live = request.leases().unwrap_or_default();
                            let latest = live
                                .iter()
                                .filter_map(|l| released.get(&l.tag))
                                .fold(None, |m: Option<f64>, &at| {
                                    Some(m.map_or(at, |m| m.max(at)))
                                });
                            for (i, lease) in leases.into_iter().enumerate() {
                                let at = match live.get(i) {
                                    Some(l) => released.get(&l.tag).copied().unwrap_or(end),
                                    None => {
                                        seen.unmatched += 1;
                                        latest.unwrap_or(0.0)
                                    }
                                };
                                releaser.hold(lease, request.call.needed(), due(at));
                            }
                        }
                        let mut total = divergence.lock().unwrap_or_else(PoisonError::into_inner);
                        total.sooner += seen.sooner;
                        total.retried += seen.retried;
                        total.gave_up += seen.gave_up;
                        total.failed += seen.failed;
                        total.unmatched += seen.unmatched;
                    }
                })
            })
            .collect();
        for worker in workers {
            drop(worker.join());
        }
        sleep_until(due(end));
        releaser.close();
    });
    let divergence = divergence.into_inner();
    (divergence.unwrap_or_else(PoisonError::into_inner), start)
}

/// Makes `request`'s attempts at their times, in its own request scope; the leases of the one that succeeds.
fn attempt<B: Backend, S: ExpertStore<B>>(
    store: &S,
    request: &Request,
    (patience, due): (Duration, &impl Fn(f64) -> Instant),
    releaser: &Releaser<B>,
    seen: &mut Divergence,
) -> Option<Vec<Lease<B>>> {
    let _scope = RequestScope::open();
    for (at, live) in &request.attempts {
        sleep_until(due(*at));
        match ask(store, &request.call) {
            Ok(leases) => {
                seen.sooner += usize::from(live.is_none());
                return Some(leases);
            }
            Err(Error::Pinned) if live.is_some() => {
                seen.retried += 1;
                releaser.let_go();
                let until = Instant::now() + patience;
                loop {
                    thread::yield_now();
                    match ask(store, &request.call) {
                        Ok(leases) => return Some(leases),
                        Err(Error::Pinned) if Instant::now() < until => {}
                        Err(_) => {
                            seen.gave_up += 1;
                            return None;
                        }
                    }
                }
            }
            Err(Error::Pinned) => {}
            Err(_) => {
                seen.failed += 1;
                return None;
            }
        }
    }
    None
}
