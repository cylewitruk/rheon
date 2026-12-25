//! What was freed, kept to be used again.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{Mutex, MutexGuard, PoisonError},
};

/// Values that nobody uses any more, by their sizes, up to what all may cost. The oldest go first.
#[derive(Debug)]
pub struct Freed<T>(Mutex<Kept<T>>);

#[derive(Debug)]
struct Kept<T> {
    most: usize,
    cost: usize,
    next: u64,
    /// In the order they came.
    values: BTreeMap<u64, One<T>>,
    /// The places of each size, in order.
    places: HashMap<usize, VecDeque<u64>>,
}

#[derive(Debug)]
struct One<T> {
    size: usize,
    cost: usize,
    value: T,
}

/// Keeps nothing.
impl<T> Default for Freed<T> {
    fn default() -> Self {
        Self(Mutex::new(Kept {
            most: 0,
            cost: 0,
            next: 0,
            values: BTreeMap::new(),
            places: HashMap::new(),
        }))
    }
}

impl<T> Freed<T> {
    /// Keeps what costs at most `most` from now on.
    pub fn limit(&self, most: usize) {
        let mut kept = self.lock();
        kept.most = most;
        let gone = kept.trim(0);
        // Values may take a while to drop.
        drop(kept);
        drop(gone);
    }

    /// What is kept costs.
    pub fn cost(&self) -> usize {
        self.lock().cost
    }

    /// Keeps `value`, or drops it if it costs too much.
    pub fn keep(&self, size: usize, cost: usize, value: T) {
        let mut kept = self.lock();
        if cost > kept.most {
            return;
        }
        // Room is made first, so the costs never add up past `most`.
        let gone = kept.trim(cost);
        let place = kept.next;
        kept.next += 1;
        kept.cost += cost;
        kept.values.insert(place, One { size, cost, value });
        kept.places.entry(size).or_default().push_back(place);
        drop(kept);
        drop(gone);
    }

    /// The value of `size` that came last.
    pub fn take(&self, size: usize) -> Option<T> {
        let mut kept = self.lock();
        let place = kept.places.get_mut(&size)?.pop_back()?;
        kept.remove(place)
    }

    /// Reuse the smallest cached allocation large enough for a suballocator.
    pub fn take_at_least(&self, size: usize) -> Option<T> {
        let mut kept = self.lock();
        let size = kept.places.keys().copied().filter(|&n| n >= size).min()?;
        let place = kept.places.get_mut(&size)?.pop_back()?;
        kept.remove(place)
    }

    /// Return all unused allocations to the driver without changing the configured cache size.
    pub fn clear(&self) {
        let mut kept = self.lock();
        let limit = kept.most;
        let gone = kept.trim(limit);
        drop(kept);
        drop(gone);
    }

    fn lock(&self) -> MutexGuard<'_, Kept<T>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T> Kept<T> {
    /// Takes the oldest out, as long as there isn't room for `more` besides them. `more` is at most `most`.
    fn trim(&mut self, more: usize) -> Vec<T> {
        let mut gone = Vec::new();
        while self.cost > self.most - more
            && let Some((&place, One { size, .. })) = self.values.first_key_value()
        {
            if let Some(places) = self.places.get_mut(size) {
                places.pop_front();
            }
            gone.extend(self.remove(place));
        }
        gone
    }

    /// The value at `place`, which is no longer among the places of its size.
    fn remove(&mut self, place: u64) -> Option<T> {
        let One { size, cost, value } = self.values.remove(&place)?;
        self.cost -= cost;
        if self.places.get(&size).is_some_and(VecDeque::is_empty) {
            self.places.remove(&size);
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::Freed;

    /// Costs that would add up past the largest number make room first.
    #[test]
    fn costs_never_add_up_past_the_limit() {
        let freed = up_to(usize::MAX);
        freed.keep(1, usize::MAX, 'a');
        freed.keep(2, 1, 'b');
        assert_eq!(freed.cost(), 1);
        assert_eq!(freed.take(1), None);
        assert_eq!(freed.take(2), Some('b'));
    }

    /// A larger slab may satisfy a smaller request. Trimming leaves the cache enabled.
    #[test]
    fn reuses_the_smallest_fitting_slab() {
        let freed = up_to(50);
        for size in [4, 8, 16] {
            freed.keep(size, size, 'a');
        }
        assert_eq!(freed.take_at_least(5), Some('a'));
        assert_eq!(freed.cost(), 20);
        assert_eq!(freed.take_at_least(17), None);
        freed.clear();
        assert_eq!(freed.cost(), 0);
        freed.keep(8, 8, 'b');
        assert_eq!(freed.take_at_least(8), Some('b'));
    }

    fn up_to(most: usize) -> Freed<char> {
        let freed = Freed::default();
        freed.limit(most);
        freed
    }

    #[test]
    fn nothing_is_kept_unless_it_is_asked_for() {
        let freed = Freed::default();
        freed.keep(0, 0, 'a');
        freed.keep(1, 1, 'b');
        assert_eq!((freed.take(1), freed.cost()), (None, 0));
    }

    #[test]
    fn values_of_the_size_come_back_once_the_last_first() {
        let freed = up_to(100);
        for (size, value) in [(4, 'a'), (8, 'b'), (4, 'c')] {
            freed.keep(size, size, value);
        }
        assert_eq!((freed.cost(), freed.take(5)), (16, None));
        assert_eq!(
            [4, 4, 4, 8].map(|s| freed.take(s)),
            [Some('c'), Some('a'), None, Some('b')]
        );
        assert_eq!(freed.cost(), 0);
    }

    #[test]
    fn the_oldest_go_when_there_is_too_much() {
        let freed = up_to(10);
        for (size, value) in [(4, 'a'), (6, 'b'), (4, 'c')] {
            freed.keep(size, size, value);
        }
        assert_eq!(freed.cost(), 10);
        assert_eq!(
            [4, 4, 6].map(|size| freed.take(size)),
            [Some('c'), None, Some('b')]
        );
        // Larger than all that may be kept: the others stay.
        freed.keep(4, 4, 'd');
        freed.keep(11, 11, 'e');
        assert_eq!((freed.take(11), freed.take(4)), (None, Some('d')));
    }

    #[test]
    fn a_lower_limit_holds_at_once() {
        let freed = up_to(10);
        for (size, value) in [(4, 'a'), (4, 'b'), (2, 'c')] {
            freed.keep(size, size, value);
        }
        freed.limit(6);
        assert_eq!(
            (freed.cost(), freed.take(4), freed.take(4)),
            (6, Some('b'), None)
        );
        freed.limit(0);
        assert_eq!((freed.cost(), freed.take(2)), (0, None));
    }

    /// They are found by size, and go by cost.
    #[test]
    fn values_count_as_what_they_cost() {
        let freed = up_to(100);
        for (value, cost) in [('a', 60), ('b', 101), ('c', 40), ('d', 1)] {
            freed.keep(4, cost, value);
        }
        assert_eq!(freed.cost(), 41);
        assert_eq!(
            [4, 4, 4].map(|size| freed.take(size)),
            [Some('d'), Some('c'), None]
        );
    }

    /// What is taken in between isn't dropped, or counted, again.
    #[test]
    fn values_are_dropped_once() {
        let value = Arc::new(());
        let freed = Freed::default();
        freed.limit(12);
        for size in [4, 4, 8, 8, 2] {
            freed.keep(size, size, Arc::clone(&value));
            drop(freed.take(4));
        }
        assert_eq!((Arc::strong_count(&value), freed.cost()), (3, 10));
        drop(freed);
        assert_eq!(Arc::strong_count(&value), 1);
    }
}
