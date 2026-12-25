//! What backends share: completions that are resolved from the host, and memories that hold several buffers.

use std::{
    collections::BTreeMap,
    fmt, mem,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{Error, Faults, Resource, Result, backend, records::RECORD_ALIGN, unwind};

/// Invalid slices of a shared host block.
#[derive(Debug, thiserror::Error)]
pub enum HostRangeError {
    /// The range is empty, misaligned or outside the block.
    #[error("bytes {range:?} of a block of {capacity}, from a multiple of {alignment} on")]
    Invalid {
        /// Requested range.
        range: Range<usize>,
        /// Available capacity.
        capacity: usize,
        /// Required alignment.
        alignment: usize,
    },
}

/// A number that no other memory, allocation or queue of this process has, whichever backend's.
pub fn unique_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Outcome shared by a completion's handles. Failures are shared, not re-wrapped, along a chain of waits.
pub type Outcome = std::result::Result<(), Arc<Error>>;

/// A one-shot completion point, created only with its producer.
#[derive(Clone, Debug)]
pub struct Completion(Arc<State>);

#[derive(Debug, Default)]
struct State {
    slot: Mutex<Slot>,
    resolved: Condvar,
}

/// The outcome, once there is one, and whom to tell of it until then: gates, each with whether it waits for success, and others.
#[derive(Debug, Default)]
struct Slot {
    outcome: Option<Outcome>,
    /// Engines that retired this work while it could still fail.
    reports: Vec<Faults>,
    gates: Vec<(Arc<Gate>, bool)>,
    tells: Vec<Tell>,
}

/// Is told of an outcome, once.
struct Tell(Box<dyn FnOnce(Outcome) + Send>);

impl Tell {
    /// Tells of `outcome`. A panic goes no further.
    fn tell(self, outcome: Outcome) {
        unwind::contain(|| (self.0)(outcome));
    }
}

impl fmt::Debug for Tell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tell").finish_non_exhaustive()
    }
}

/// Wakes a thread once each completion it waits for has succeeded, or one, or one it watches, has failed.
#[derive(Debug, Default)]
struct Gate {
    /// How many it waits for are left, and whether one has failed.
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, (usize, bool)> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tells of an outcome of what it waits for, if `waits`, or watches.
    fn tell(&self, outcome: &Outcome, waits: bool) {
        let mut state = self.lock();
        match outcome {
            Ok(()) if waits => state.0 = state.0.saturating_sub(1),
            Ok(()) => return,
            Err(_) => state.1 = true,
        }
        drop(state);
        self.changed.notify_one();
    }
}

impl Completion {
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.0.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn resolve(&self, outcome: Outcome) {
        let mut slot = self.lock();
        if slot.outcome.is_none() {
            // A reaper may immediately admit new work once it sees the outcome.
            let reports = mem::take(&mut slot.reports);
            // Dropping a last record can also run subscriber code. Keep all of
            // them alive until after unlocking, even for a successful outcome.
            let mut wake = Vec::new();
            if let Err(error) = &outcome {
                wake.extend(reports.iter().filter_map(|record| record.publish(error)));
            }
            let gates = mem::take(&mut slot.gates);
            for (gate, waits) in &gates {
                gate.tell(&outcome, *waits);
            }
            let tells = mem::take(&mut slot.tells);
            let told = outcome.clone();
            slot.outcome = Some(outcome);
            drop(slot);
            self.0.resolved.notify_all();
            for tell in tells {
                tell.tell(told.clone());
            }
            for notify in wake {
                notify();
            }
        }
    }

    /// Blocks the calling thread until resolved, and returns the outcome as its producer gave it.
    pub fn wait_outcome(&self) -> Outcome {
        let slot = self.lock();
        let slot = self
            .0
            .resolved
            .wait_while(slot, |slot| slot.outcome.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        slot.outcome.clone().unwrap_or(Ok(()))
    }

    /// Tells `tell` of the outcome as its producer gave it: see [`then`](backend::Completion::then).
    pub fn then_outcome(&self, tell: impl FnOnce(Outcome) + Send + 'static) {
        let tell = Tell(Box::new(tell));
        let mut slot = self.lock();
        match slot.outcome.clone() {
            Some(outcome) => {
                drop(slot);
                tell.tell(outcome);
            }
            None => slot.tells.push(tell),
        }
    }

    /// Blocks the calling thread until each of `waits` has succeeded, and returns true; or until one of them, or of `watched`, has
    /// failed, and returns false.
    pub fn wait_all(waits: &[Self], watched: &[Self]) -> bool {
        let now = |completion: &Self| completion.lock().outcome.as_ref().map(Result::is_ok);
        if waits.iter().all(|wait| now(wait) == Some(true)) {
            return !watched.iter().any(|part| now(part) == Some(false));
        }
        let gate = Arc::new(Gate::default());
        gate.lock().0 = waits.len();
        let all = || {
            waits
                .iter()
                .map(|c| (c, true))
                .chain(watched.iter().map(|c| (c, false)))
        };
        for (completion, waits) in all() {
            let mut slot = completion.lock();
            match &slot.outcome {
                Some(outcome) => gate.tell(outcome, waits),
                None => slot.gates.push((Arc::clone(&gate), waits)),
            }
        }
        let state = gate.lock();
        let state = gate
            .changed
            .wait_while(state, |(left, failed)| *left > 0 && !*failed);
        let failed = state.unwrap_or_else(PoisonError::into_inner).1;
        // What is still to come doesn't tell this gate.
        for (completion, _) in all() {
            completion
                .lock()
                .gates
                .retain(|(other, _)| !Arc::ptr_eq(other, &gate));
        }
        !failed
    }
}

impl backend::Completion for Completion {
    fn report_fault_to(&self, faults: &Faults) {
        let mut slot = self.lock();
        match &slot.outcome {
            Some(Err(error)) => {
                let error = Arc::clone(error);
                drop(slot);
                faults.record(&error);
            }
            Some(Ok(())) => {}
            None => slot.reports.push(faults.clone()),
        }
    }

    fn poll(&self) -> Option<Result<()>> {
        let slot = self.lock();
        slot.outcome.clone().map(|o| o.map_err(Error::Upstream))
    }

    fn wait_host(&self) -> Result<()> {
        self.wait_outcome().map_err(Error::Upstream)
    }

    fn then(&self, tell: impl FnOnce(Result<()>) + Send + 'static) {
        self.then_outcome(|outcome| tell(outcome.map_err(Error::Upstream)));
    }
}

/// The single producer of a completion. Dropping it unresolved fails the completion with [`Error::Abandoned`];
/// queued batches hold one, so a stopped queue fails them rather than hanging.
#[derive(Debug)]
pub struct Signal(Option<Completion>);

impl Signal {
    /// A signal and the completion it resolves.
    pub fn new() -> (Self, Completion) {
        let completion = Completion(Arc::default());
        (Self(Some(completion.clone())), completion)
    }

    /// Resolves the completion with an outcome that may be shared with others.
    pub fn resolve(mut self, outcome: Outcome) {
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

/// Ranges of bytes, each with what it stands for, as often as it was added. Those around some bytes are found without looking at the
/// rest: at none further before them than the longest there has been since there were none.
#[derive(Debug)]
pub struct Ranges<T> {
    /// By where they start, and then in the order they came: where each ends, and what it stands for.
    held: BTreeMap<(usize, u64), (usize, T)>,
    /// The number of the next.
    next: u64,
    /// The length of the longest there has been since it was last empty: none there is is longer.
    longest: usize,
}

impl<T> Default for Ranges<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Ranges<T> {
    /// None yet.
    pub const fn new() -> Self {
        Self {
            held: BTreeMap::new(),
            next: 0,
            longest: 0,
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// Adds `range`, which stands for `what`.
    pub fn add(&mut self, range: &Range<usize>, what: T) {
        self.held
            .insert((range.start, self.next), (range.end, what));
        self.next += 1;
        self.longest = self.longest.max(range.len());
    }

    /// Takes back one that was [added](Self::add), if there is such a one: equal ones are as good as each other.
    pub fn remove(&mut self, range: &Range<usize>, what: &T)
    where
        T: PartialEq,
    {
        let mut equal = self.held.range((range.start, 0)..=(range.start, u64::MAX));
        let found = equal.find(|(_, (end, held))| *end == range.end && held == what);
        if let Some((&at, _)) = found {
            self.held.remove(&at);
        }
        if self.held.is_empty() {
            self.longest = 0;
        }
    }

    /// Those that start before `bytes` end, and end after they start.
    pub fn around(&self, bytes: &Range<usize>) -> impl Iterator<Item = (Range<usize>, &T)> {
        let first = bytes.start.saturating_sub(self.longest);
        let (start, end) = (bytes.start, bytes.end.max(first));
        let held = self.held.range((first, 0)..(end, 0));
        held.filter(move |(_, (end, _))| *end > start)
            .map(|(&(start, _), (end, what))| (start..*end, what))
    }
}

/// Which bytes of one memory its live handles have. Bytes that none has are given out, to one at a time: those past all of them
/// ([`add_after`](Self::add_after)), or any ([`take`](Self::take)). Each handle counts from when it's made until its last use has
/// ended.
#[derive(Debug)]
pub struct Reach {
    len: usize,
    handles: Mutex<Ranges<()>>,
}

impl Reach {
    /// A memory of `len` bytes, without a handle.
    pub const fn new(len: usize) -> Self {
        Self {
            len,
            handles: Mutex::new(Ranges::new()),
        }
    }

    /// Counts a handle of `bytes`, which nobody else is given meanwhile: the first of a memory, or one made of handles that live.
    pub fn add(&self, bytes: &Range<usize>) {
        self.lock().add(bytes, ());
    }

    /// Counts a handle of `len` bytes from `end` on, and returns where it ends; `None` if they don't fit, or a handle reaches further
    /// than `end`.
    pub fn add_after(&self, end: usize, len: usize) -> Option<usize> {
        let mut handles = self.lock();
        let next = end.checked_add(len).filter(|next| *next <= self.len)?;
        if handles.around(&(end..usize::MAX)).next().is_some() {
            return None;
        }
        handles.add(&(end..next), ());
        Some(next)
    }

    /// Counts a handle of `bytes`, up to the next multiple of [`RECORD_ALIGN`], where the next may start, and returns what it counts.
    /// Fails with [`Error::Pinned`] if a handle has any of those, and with [`Error::Mismatch`] if `bytes` are none, don't start at such a
    /// multiple, or aren't within the memory.
    pub fn take(&self, bytes: &Range<usize>) -> Result<Range<usize>> {
        let within = !bytes.is_empty() && bytes.end <= self.len;
        let end = bytes.end.checked_next_multiple_of(RECORD_ALIGN);
        let (Some(end), true, true) = (end, within, bytes.start.is_multiple_of(RECORD_ALIGN))
        else {
            return Err(Error::mismatch(HostRangeError::Invalid {
                range: bytes.clone(),
                capacity: self.len,
                alignment: RECORD_ALIGN,
            }));
        };
        let counted = bytes.start..end;
        let mut handles = self.lock();
        if handles.around(&counted).any(|(held, ())| !held.is_empty()) {
            return Err(Error::Pinned(Resource::Range(counted)));
        }
        handles.add(&counted, ());
        Ok(counted)
    }

    /// Takes back a handle of `bytes`, as they were counted.
    pub fn release(&self, bytes: &Range<usize>) {
        self.lock().remove(bytes, &());
    }

    fn lock(&self) -> MutexGuard<'_, Ranges<()>> {
        self.handles.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches, slice,
        sync::{Arc, mpsc},
        thread,
        time::{Duration, Instant},
    };

    use super::{Completion, Error, Outcome, Ranges, Reach, Signal};

    fn failed() -> Outcome {
        Err(Arc::new(Error::Unassigned(0)))
    }

    /// Gates that a completion still tells.
    fn gates(completion: &Completion) -> usize {
        completion.lock().gates.len()
    }

    /// Waits, up to a few seconds, until a gate waits for `completion`.
    fn registered(completion: &Completion) {
        let until = Instant::now() + Duration::from_secs(5);
        while gates(completion) == 0 {
            assert!(Instant::now() < until, "nothing waits for it");
            thread::yield_now();
        }
    }

    /// True once every wait has succeeded, whenever each does; false once one, or one watched, has failed.
    #[test]
    fn wait_all_is_told_by_each() {
        let (first, one) = Signal::new();
        let (second, two) = Signal::new();
        let (_running, watched) = Signal::new();
        first.resolve(Ok(()));
        let waits = [one.clone(), two.clone()];
        let waiting = {
            let watched = watched.clone();
            thread::spawn(move || Completion::wait_all(&waits, &[watched]))
        };
        registered(&two);
        second.resolve(Ok(()));
        assert!(waiting.join().unwrap());
        assert_eq!(gates(&watched), 0);
        let (dropped, abandoned) = Signal::new();
        let waiting = {
            let abandoned = abandoned.clone();
            thread::spawn(move || Completion::wait_all(&[abandoned], &[]))
        };
        registered(&abandoned);
        drop(dropped);
        assert!(!waiting.join().unwrap());
        let (_producer, never) = Signal::new();
        let (failing, part) = Signal::new();
        failing.resolve(failed());
        assert!(!Completion::wait_all(&[never], &[part]));
    }

    /// Waits that end early leave nothing behind on what is still to come.
    #[test]
    fn early_ends_leave_no_gates() {
        let (_producer, never) = Signal::new();
        for _ in 0..3 {
            let (failing, part) = Signal::new();
            failing.resolve(failed());
            assert!(!Completion::wait_all(slice::from_ref(&never), &[part]));
            let (failing, part) = Signal::new();
            let waiting = {
                let never = never.clone();
                thread::spawn(move || Completion::wait_all(&[never], &[part]))
            };
            registered(&never);
            failing.resolve(failed());
            assert!(!waiting.join().unwrap());
        }
        assert_eq!(gates(&never), 0);
    }

    /// Each is told as the producer resolved it, also one that asks as another is told, and one after another that panicked.
    #[test]
    fn everyone_is_told_the_outcome_itself() {
        let (signal, done) = Signal::new();
        let (tell, told) = mpsc::channel();
        done.then_outcome(|_| panic!("test observer"));
        done.then_outcome({
            let (tell, done) = (tell.clone(), done.clone());
            move |outcome| {
                tell.send(outcome).unwrap();
                done.then_outcome(move |outcome| tell.send(outcome).unwrap());
            }
        });

        let error = Arc::new(Error::Unassigned(0));
        signal.resolve(Err(Arc::clone(&error)));
        done.then_outcome(move |outcome| tell.send(outcome).unwrap());
        let all: Vec<_> = told.iter().collect();
        assert_eq!(all.len(), 3);
        for outcome in all {
            assert!(Arc::ptr_eq(&outcome.unwrap_err(), &error));
        }
    }

    /// Made-up ranges that come and go, against a list of them.
    #[test]
    fn ranges_around_bytes_are_those_a_list_has() {
        let mut state = 11_u64;
        let mut draw = move |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from((state >> 33) % below).unwrap()
        };
        let (mut ranges, mut list) = (Ranges::new(), Vec::new());
        for _ in 0..2000 {
            if draw(5) < 3 || list.is_empty() {
                let start = draw(40);
                let one = (start..start + draw(9), draw(2));
                ranges.add(&one.0, one.1);
                list.push(one);
            } else {
                let (range, what) = list.swap_remove(draw(list.len() as u64));
                ranges.remove(&range, &what);
                // One that isn't there.
                ranges.remove(&range, &7);
            }
            assert_eq!(ranges.is_empty(), list.is_empty());
            let start = draw(45);
            let bytes = start..start + draw(9);
            let mut got: Vec<_> = (ranges.around(&bytes))
                .map(|(range, what)| (range.start, range.end, *what))
                .collect();
            let around = (list.iter()).filter(|(r, _)| r.start < bytes.end && r.end > bytes.start);
            let mut want: Vec<_> = around.map(|(r, what)| (r.start, r.end, *what)).collect();
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "{bytes:?}");
        }
    }

    /// Bytes are taken once, up to where the next may start, whatever kind of handle has them; and a range that can't be isn't one
    /// in use.
    #[test]
    fn bytes_are_taken_while_no_handle_has_them() {
        let reach = Reach::new(100);
        let one = reach.take(&(0..18)).unwrap();
        assert_eq!(one, 0..32);
        assert_matches!(reach.take(&(16..20)), Err(Error::Pinned(_)));
        let two = reach.take(&(32..48)).unwrap();
        assert_eq!(two, 32..48);
        // Behind all, and joined.
        assert_eq!(reach.add_after(32, 4), None);
        assert_eq!(reach.add_after(48, 4), Some(52));
        assert_matches!(reach.take(&(48..49)), Err(Error::Pinned(_)));
        reach.add(&(32..52));
        reach.release(&two);
        reach.release(&(48..52));
        assert_matches!(reach.take(&(32..33)), Err(Error::Pinned(_)));
        reach.release(&(32..52));
        assert_eq!(reach.take(&(32..33)).unwrap(), 32..48);
        // The last one may end before the next multiple.
        assert_eq!(reach.take(&(96..100)).unwrap(), 96..112);
        #[expect(clippy::reversed_empty_ranges, reason = "refused")]
        for bytes in [0..0, 8..12, 96..101, 112..113, 48..32, 0..usize::MAX] {
            assert_matches!(reach.take(&bytes), Err(Error::Mismatch(_)), "{bytes:?}");
        }
        reach.release(&one);
        assert_eq!(reach.take(&(16..32)).unwrap(), 16..32);
    }
}
