//! Where exchanges spend their time, summed apart for decoded rows (two at most, as in a check) and for longer ones such as prompts:
//! for finding what a step waits for. Each mark is the time between two points; some overlap others' work. Each answer is also kept
//! whole ([`Answered`]), for its spread by peer.

use std::{
    collections::BTreeMap,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

/// A part of an exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// On the rank that routes: from reading the rows (its reply's rows allocated) to the request sent.
    Pack,
    /// From sent to the reply copied into its rows: the network, the serving rank, and the wake of the thread that waits for it.
    Answer,
    /// The call that lets the step go on; not how long the step takes to resume.
    Signal,
    /// On a serving rank, from a request read: its rows uploaded, its experts asked for, its work encoded and committed.
    Unpack,
    /// From committed to every expert loaded, as the host sees it.
    Load,
    /// From the experts loaded to the work done, as the host sees it.
    Compute,
    /// From the work done to the reply sent.
    Reply,
}

impl Mark {
    /// Every mark, in order.
    pub const ALL: [Self; 7] = [
        Self::Pack,
        Self::Answer,
        Self::Signal,
        Self::Unpack,
        Self::Load,
        Self::Compute,
        Self::Reply,
    ];

    /// Its name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pack => "pack",
            Self::Answer => "answer",
            Self::Signal => "signal",
            Self::Unpack => "unpack",
            Self::Load => "load",
            Self::Compute => "compute",
            Self::Reply => "reply",
        }
    }
}

/// The most rows that count as decoded.
const DECODED: usize = 2;

/// One exchange as the rank that routes saw it: the rank asked, the rows, the reply's bytes (0 for one that landed without a copy),
/// and the nanoseconds from the request sent to its reply in the step's rows.
pub type Answered = (u16, usize, usize, u64);

/// How often each mark was taken, and how long it took in all: for decoded rows, then for longer ones. Also, of decoded rows, each
/// layer's experts asked for, how many of them were loaded already, and how many were guessed but not loaded yet.
#[derive(Debug, Default)]
pub struct Marks {
    times: [[(AtomicU64, AtomicU64); Mark::ALL.len()]; 2],
    layers: Mutex<BTreeMap<u16, [u64; 3]>>,
    answered: Mutex<Vec<Answered>>,
}

impl Marks {
    /// Adds the time from `since` to now to `mark` of an exchange of `rows` rows, and returns now.
    pub fn add(&self, mark: Mark, rows: usize, since: Instant) -> Instant {
        let now = Instant::now();
        let nanos = u64::try_from((now - since).as_nanos()).unwrap_or(u64::MAX);
        let (count, total) = &self.times[usize::from(rows > DECODED)][mark as usize];
        count.fetch_add(1, Ordering::Relaxed);
        total.fetch_add(nanos, Ordering::Relaxed);
        now
    }

    /// As [`add`](Self::add) of [`Mark::Answer`], keeping the exchange too: of `rows` rows, asked of `peer`, its reply `bytes`.
    pub fn answered(&self, peer: u16, rows: usize, bytes: usize, sent: Instant) -> Instant {
        let now = self.add(Mark::Answer, rows, sent);
        let nanos = u64::try_from((now - sent).as_nanos()).unwrap_or(u64::MAX);
        let mut answered = self.answered.lock().unwrap_or_else(PoisonError::into_inner);
        answered.push((peer, rows, bytes, nanos));
        now
    }

    /// Every exchange answered since the last [`clear`](Self::clear), in the order answered.
    pub fn exchanges(&self) -> Vec<Answered> {
        self.answered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Forgets what was taken: for leaving out the first steps.
    pub fn clear(&self) {
        for (count, total) in self.times.iter().flatten() {
            count.store(0, Ordering::Relaxed);
            total.store(0, Ordering::Relaxed);
        }
        self.layers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.answered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Counts, for an exchange of `rows` rows (decoded ones only), that `layer` asked for `asked` experts of which `ready` were loaded,
    /// and `late` were guessed but not loaded yet: `count`'s.
    pub fn experts(&self, layer: u16, rows: usize, count: impl FnOnce() -> (usize, usize, usize)) {
        if rows > DECODED {
            return;
        }
        let (asked, ready, late) = count();
        let mut layers = self.layers.lock().unwrap_or_else(PoisonError::into_inner);
        let counts = layers.entry(layer).or_default();
        counts[0] += asked as u64;
        counts[1] += ready as u64;
        counts[2] += late as u64;
    }

    /// Of decoded rows, each layer's experts asked for, how many of them were loaded already, and how many were guessed but late.
    pub fn layers(&self) -> Vec<(u16, u64, u64, u64)> {
        let layers = self.layers.lock().unwrap_or_else(PoisonError::into_inner);
        let each = layers
            .iter()
            .map(|(&layer, &[asked, ready, late])| (layer, asked, ready, late));
        each.collect()
    }

    /// Each mark that was taken: its name, whether of decoded rows, how often, and its mean and its total in microseconds.
    pub fn means(&self) -> Vec<(&'static str, bool, u64, f64, f64)> {
        let classes = self.times.iter().zip([true, false]);
        let taken = classes.flat_map(|(marks, decoded)| {
            Mark::ALL.iter().filter_map(move |&mark| {
                let (count, total) = &marks[mark as usize];
                let count = count.load(Ordering::Relaxed);
                #[expect(clippy::cast_precision_loss, reason = "for people to read")]
                let total = total.load(Ordering::Relaxed) as f64 / 1e3;
                #[expect(clippy::cast_precision_loss, reason = "for people to read")]
                let mean = total / count.max(1) as f64;
                (count > 0).then_some((mark.name(), decoded, count, mean, total))
            })
        });
        taken.collect()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn experts_count_decoded_rows_only_until_cleared() {
        let marks = Marks::default();
        let counted = Cell::new(0);
        let count = |n| {
            counted.set(counted.get() + 1);
            (n, 2, 1)
        };
        marks.experts(3, 1, || count(8));
        marks.experts(3, 2, || count(16));
        marks.experts(4, 2, || count(4));
        // A prompt's isn't counted, nor even looked at.
        marks.experts(3, 3, || count(100));
        assert_eq!(counted.get(), 3);
        assert_eq!(marks.layers(), [(3, 24, 4, 2), (4, 4, 2, 1)]);
        marks.clear();
        assert_eq!(marks.layers(), []);
    }

    #[test]
    fn each_answer_is_kept_with_its_peer_until_cleared() {
        let marks = Marks::default();
        let sent = Instant::now();
        marks.answered(2, 1, 4096, sent);
        marks.answered(1, 3, 0, sent);

        let answered = marks.exchanges();
        let kept: Vec<_> = answered.iter().map(|&(peer, rows, bytes, _)| (peer, rows, bytes)).collect();
        assert_eq!(kept, [(2, 1, 4096), (1, 3, 0)]);
        // Each also counts as an answer of its class.
        let answers: Vec<_> = (marks.means().into_iter())
            .filter(|&(name, ..)| name == "answer")
            .map(|(_, decoded, count, ..)| (decoded, count))
            .collect();
        assert_eq!(answers, [(true, 1), (false, 1)]);

        marks.clear();
        assert_eq!(marks.exchanges(), []);
    }
}
