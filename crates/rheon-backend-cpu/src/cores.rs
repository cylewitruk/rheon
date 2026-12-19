//! Work shared out among the host's cores.

use std::{
    panic,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

#[cfg(debug_assertions)]
use crate::checked;

/// The least work, in multiplications, that pays for a thread.
const LEAST: usize = 1 << 19;
/// Shares a thread takes on average: more than one, as cores are unequal.
const SHARES: usize = 4;

/// `each` of every item of `items`, in order, one after another: on the host's cores, where `work` multiplications an item pay for
/// them. An item's values are its own, so the cores change none.
pub fn flat_map<I: Copy + Sync, V: Send, O: IntoIterator<Item = V>>(
    items: &[I],
    work: usize,
    each: impl Fn(I) -> O + Sync,
) -> Vec<V> {
    let serial = || items.iter().flat_map(|&item| each(item)).collect();
    let worth = (items.len().saturating_mul(work) / LEAST).min(items.len());
    if worth < 2 {
        return serial();
    }
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let threads = threads.min(worth);
    if threads < 2 {
        return serial();
    }
    let share = items.len().div_ceil(threads * SHARES);
    let next = AtomicUsize::new(0);
    let take = || {
        let mut done = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(items) = items.chunks(share).nth(at) else {
                return done;
            };
            let values: Vec<V> = items.iter().flat_map(|&item| each(item)).collect();
            done.push((at, values));
        }
    };
    // In debug builds, each thread checks its uses against what the caller's part holds.
    #[cfg(debug_assertions)]
    let held = checked::current();
    let shared = || {
        #[cfg(debug_assertions)]
        return checked::within(held.clone(), take);
        #[cfg(not(debug_assertions))]
        take()
    };
    let mut done: Vec<(usize, Vec<V>)> = thread::scope(|scope| {
        // A thread the system refuses is done without: the others take its shares.
        let others: Vec<_> = (1..threads)
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, shared).ok())
            .collect();
        let mut done = take();
        for other in others {
            done.extend(other.join().unwrap_or_else(|e| panic::resume_unwind(e)));
        }
        done
    });
    done.sort_unstable_by_key(|&(at, _)| at);
    done.into_iter().flat_map(|(_, values)| values).collect()
}

#[cfg(test)]
mod tests {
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
}
