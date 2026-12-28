//! Shares work between the host's cores, on a pool of worker threads that starts with the first shared call.

use std::{
    any::Any,
    cell::Cell,
    hint, mem,
    panic::{self, AssertUnwindSafe},
    ptr,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

#[cfg(debug_assertions)]
use crate::checked;

/// The minimum work per thread, in multiplications: about 20 µs of a product. Below it, sharing costs more than it saves.
const LEAST: usize = 1 << 17;
/// The average number of shares per thread. More than one, because cores differ in speed.
const SHARES: usize = 4;
/// How long an idle worker polls for work before it sleeps. Consecutive calls then don't wait for threads to wake up.
const SPIN: Duration = Duration::from_micros(50);

/// How many calls can wait for a busy worker. A call that finds the queue full continues without that worker.
const WAITING: usize = 4;

/// Calls `each` for every item and returns the values in order. Uses several cores if `work`, the multiplications per item, makes it
/// worthwhile. Each item is processed by one thread, so the number of cores doesn't affect the results.
///
/// A nested call runs on its calling thread only.
pub fn flat_map<I: Copy + Sync, V: Send, O: IntoIterator<Item = V>>(
    items: &[I],
    work: usize,
    each: impl Fn(I) -> O + Sync,
) -> Vec<V> {
    let serial = || items.iter().flat_map(|&item| each(item)).collect();
    let worth = (items.len().saturating_mul(work) / LEAST).min(items.len());
    if worth < 2 || SHARING.get() {
        return serial();
    }

    let threads = worth.min(workers().len() + 1);
    if threads < 2 {
        return serial();
    }

    let share = items.len().div_ceil(threads * SHARES);
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Vec<V>)>> = Mutex::new(Vec::new());
    let take = || {
        let mut own = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(items) = items.chunks(share).nth(at) else {
                break;
            };
            own.push((at, items.iter().flat_map(|&item| each(item)).collect()));
        }
        lock(&done).extend(own);
    };

    // In debug builds, each thread checks its uses against what the caller's part holds.
    #[cfg(debug_assertions)]
    let held = checked::current();
    let shared = || {
        #[cfg(debug_assertions)]
        return checked::within(held.clone(), take);
        #[cfg(not(debug_assertions))]
        take();
    };
    run_shared(threads - 1, &shared);

    let mut done = done.into_inner().unwrap_or_else(PoisonError::into_inner);
    done.sort_unstable_by_key(|&(at, _)| at);
    done.into_iter().flat_map(|(_, values)| values).collect()
}

thread_local! {
    /// Whether this thread is running shared work. Always true on a worker.
    static SHARING: Cell<bool> = const { Cell::new(false) };
}

/// One call's work, sent to a worker. The pointer's lifetime is erased. It is valid while the worker has joined `call`.
struct Lent {
    work: *const (dyn Fn() + Sync),
    call: Arc<Call>,
}

// SAFETY: the work is `Sync`. A worker uses it only between `Call::join` and `Call::leave`, and `run_shared` doesn't return before then.
unsafe impl Send for Lent {}

/// Tracks which workers are running a call's work.
struct Call {
    state: Mutex<State>,
    /// Notified when the last running worker leaves.
    idle: Condvar,
}

struct State {
    /// Whether workers may still join.
    open: bool,
    running: usize,
    /// The first panic of a worker.
    panic: Option<Box<dyn Any + Send>>,
}

impl Call {
    fn new() -> Self {
        Self {
            state: Mutex::new(State {
                open: true,
                running: 0,
                panic: None,
            }),
            idle: Condvar::new(),
        }
    }

    /// Registers a worker, unless the call has already ended.
    fn join(&self) -> bool {
        let mut state = lock(&self.state);
        if state.open {
            state.running += 1;
        }
        state.open
    }

    /// Removes a worker that joined.
    fn leave(&self, panicked: Option<Box<dyn Any + Send>>) {
        let mut state = lock(&self.state);
        state.running -= 1;
        if state.running == 0 {
            self.idle.notify_all();
        }

        if let Some(panic) = panicked {
            if state.panic.is_none() {
                state.panic = Some(panic);
            } else {
                // Only the first panic is reported. Dropping this payload could panic again, so it is leaked.
                mem::forget(panic);
            }
        }
    }

    /// Stops workers from joining, and waits for those that did. Workers that haven't started aren't waited for, so a sleeping or busy
    /// worker doesn't delay the caller.
    fn close(&self) {
        let mut state = lock(&self.state);
        state.open = false;
        while state.running > 0 {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Closes the call when dropped, so that no worker uses the borrowed work after that, even if the caller unwinds.
struct Closing<'a>(&'a Call);

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The worker threads, one fewer than the host's cores, because the calling thread works too.
fn workers() -> &'static [SyncSender<Lent>] {
    static WORKERS: OnceLock<Vec<SyncSender<Lent>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        let started = (1..cores).map_while(|n| {
            let (sender, receiver) = mpsc::sync_channel(WAITING);
            let worker = thread::Builder::new().name(format!("rheon-cpu-{n}"));
            // If the system refuses a thread, the pool is smaller.
            let started = worker.spawn(move || serve(&receiver));
            started.is_ok().then_some(sender)
        });
        started.collect()
    })
}

/// Runs the work sent to a worker.
fn serve(receiver: &Receiver<Lent>) {
    SHARING.set(true);
    while let Some(Lent { work, call }) = next(receiver) {
        if call.join() {
            // SAFETY: this worker has joined the call, so `run_shared` hasn't returned and the work is alive.
            let ran = panic::catch_unwind(AssertUnwindSafe(|| unsafe { (*work)() }));
            call.leave(ran.err());
        }
    }
}

/// The next work, polling for [`SPIN`] before sleeping. `None` once the sender is gone.
fn next(receiver: &Receiver<Lent>) -> Option<Lent> {
    let start = Instant::now();
    while start.elapsed() < SPIN {
        match receiver.try_recv() {
            Ok(lent) => return Some(lent),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) => hint::spin_loop(),
        }
    }
    receiver.recv().ok()
}

/// Runs `work` on this thread and on up to `others` workers at the same time. Returns when every thread that started it has finished,
/// and resumes the first panic.
fn run_shared(others: usize, work: &(dyn Fn() + Sync)) {
    let call = Arc::new(Call::new());
    #[expect(
        clippy::transmute_ptr_to_ptr,
        reason = "a cast can't lengthen a trait object's lifetime"
    )]
    // SAFETY: only the lifetime is erased. `closing` closes the call before this function returns or unwinds.
    let erased: *const (dyn Fn() + Sync + 'static) = unsafe { mem::transmute(ptr::from_ref(work)) };
    let closing = Closing(&call);
    for worker in &workers()[..others] {
        // The other threads take the shares of a worker that is gone or whose queue is full.
        let _ = worker.try_send(Lent {
            work: erased,
            call: Arc::clone(&call),
        });
    }

    let was = SHARING.replace(true);
    let own = panic::catch_unwind(AssertUnwindSafe(work));
    SHARING.set(was);

    drop(closing);
    let theirs = lock(&call.state).panic.take();
    match (theirs, own) {
        (Some(panic), own) => {
            // Dropping this thread's own payload could panic again, so it is leaked.
            mem::forget(own);
            panic::resume_unwind(panic);
        }
        (None, Err(panic)) => panic::resume_unwind(panic),
        (None, Ok(())) => {}
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;

    #[test]
    fn items_keep_their_order_however_many_cores_share_them() {
        for count in [0, 1, 2, 3, 63, 64, 65, 1000] {
            let items: Vec<usize> = (0..count).collect();
            // Items of unequal lengths, none for some.
            let each = |item: usize| (0..item % 4).map(move |at| (item, at));
            let want: Vec<_> = items.iter().flat_map(|&item| each(item)).collect();
            for work in [0, 1, LEAST / 8, LEAST, usize::MAX] {
                assert_eq!(
                    flat_map(&items, work, each),
                    want,
                    "{count} items of {work}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "item 7")]
    fn a_panic_is_the_callers() {
        let items: Vec<usize> = (0..64).collect();
        flat_map(&items, LEAST, |item| {
            assert!(item != 7, "item {item}");
            [item]
        });
    }

    /// A nested call runs on the thread that makes it.
    #[test]
    fn a_nested_call_stays_on_its_thread() {
        let items: Vec<usize> = (0..64).collect();

        let same = flat_map(&items, usize::MAX, |_| {
            let outer = thread::current().id();
            flat_map(&items, usize::MAX, move |_| {
                [thread::current().id() == outer]
            })
        });

        assert_eq!(same, vec![true; 64 * 64]);
    }

    /// Calls from several threads share the workers, and each gets its own values.
    #[test]
    fn calls_from_several_threads_dont_mix() {
        let items: Vec<usize> = (0..200).collect();

        thread::scope(|scope| {
            for caller in 0..8 {
                let items = &items;
                scope.spawn(move || {
                    for _ in 0..50 {
                        let got = flat_map(items, usize::MAX, |item| [item * 8 + caller]);
                        let want: Vec<_> = items.iter().map(|item| item * 8 + caller).collect();
                        assert_eq!(got, want);
                    }
                });
            }
        });
    }

    /// A worker that gets to a call after its end doesn't join it.
    #[test]
    fn a_closed_call_takes_no_workers() {
        let call = Call::new();
        assert!(call.join());
        call.leave(None);

        call.close();

        assert!(!call.join());
    }

    /// A caller that unwinds first waits for the workers that joined.
    #[test]
    fn an_unwinding_caller_waits_for_running_workers() {
        let call = Call::new();
        let finished = AtomicBool::new(false);
        assert!(call.join());

        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(20));
                finished.store(true, Ordering::Release);
                call.leave(None);
            });

            let ran = panic::catch_unwind(AssertUnwindSafe(|| {
                let _closing = Closing(&call);
                panic!("the caller");
            }));

            assert!(ran.is_err());
            assert!(finished.load(Ordering::Acquire));
        });
        assert!(!call.join());
    }

    /// A panic on every thread, with payloads that panic when dropped, reaches the caller once and leaves the workers usable.
    #[test]
    fn workers_survive_panics() {
        struct Loud;
        impl Drop for Loud {
            fn drop(&mut self) {
                panic!("a payload dropped");
            }
        }

        let items: Vec<usize> = (0..1000).collect();
        for _ in 0..3 {
            let caught = panic::catch_unwind(|| {
                flat_map(&items, usize::MAX, |_| -> [usize; 0] {
                    panic::panic_any(Loud)
                })
            });
            let Err(payload) = caught else {
                panic!("the caller should panic");
            };
            assert!(payload.is::<Loud>());
            mem::forget(payload);

            assert_eq!(flat_map(&items, usize::MAX, |item| [item]), items);
        }
    }
}
