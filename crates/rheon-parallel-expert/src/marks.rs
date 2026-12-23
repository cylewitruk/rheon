//! Where exchanges spend their time, summed apart for decoded rows (two at most, as in a check) and for longer ones such as prompts:
//! for finding what a step waits for. Each mark is the time between two points; some overlap others' work. The rank that routes also
//! keeps its last answers one by one ([`Answered`]), and counts how often each expert was picked.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime},
};

/// A part of an exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// On the rank that routes: from reading the rows (its reply's rows allocated) to the request sent.
    Pack,
    /// From sent to the reply in its rows, or landed: the network, the serving rank, and the wake of the thread that waits for it. Of
    /// replies that came whole.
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

/// The most answers kept: some hundreds of decoded steps, in about 4 MB.
const KEPT: usize = 1 << 16;

/// A request sent, as the rank that routes knows it before its answer.
#[derive(Clone, Copy, Debug)]
pub struct Sent {
    /// The step it is of: 1 for the first that the pass lowered.
    pub step: u64,
    /// The layer whose experts it asks for.
    pub layer: u16,
    /// The rank asked.
    pub peer: u16,
    /// The step's rows, whether or not this peer runs a pick of each.
    pub rows: usize,
    /// The request's bytes.
    pub request: usize,
    /// When it was sent.
    pub at: Instant,
}

/// One exchange, as the rank that routes saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answered {
    /// The step it was of: 1 for the first that the pass lowered. Steps whose tokens were rejected count too.
    pub step: u64,
    /// The layer.
    pub layer: u16,
    /// The rank asked.
    pub peer: u16,
    /// The step's rows, whether or not this peer ran a pick of each.
    pub rows: usize,
    /// The request's bytes.
    pub request: usize,
    /// The reply's bytes.
    pub reply: usize,
    /// Whether the reply landed where the device reads it; if not, it was copied into the step's rows.
    pub landed: bool,
    /// Nanoseconds from the request sent to its reply usable by the step.
    pub nanos: u64,
    /// When that was, in nanoseconds since the marks began ([`Marks::began`]).
    pub at: u64,
}

/// The answers kept, in the order they were kept: those of two peers at once may not be in the order of [`Answered::at`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LastAnswers {
    /// The last ones.
    pub kept: VecDeque<Answered>,
    /// How many came before those and were let go of.
    pub dropped: u64,
}

impl LastAnswers {
    /// Keeps `answer`, letting go of the oldest if there are `most`.
    fn keep(&mut self, answer: Answered, most: usize) {
        if self.kept.len() >= most {
            self.kept.pop_front();
            self.dropped += 1;
        }
        self.kept.push_back(answer);
    }
}

/// How often each mark was taken, and how long it took in all: for decoded rows, then for longer ones. Also, of decoded rows, each
/// layer's experts asked for, how many of them were loaded already, and how many were guessed but not loaded yet. On the rank that
/// routes, its last answers and how often each expert was picked.
#[derive(Debug)]
pub struct Marks {
    times: [[(AtomicU64, AtomicU64); Mark::ALL.len()]; 2],
    layers: Mutex<BTreeMap<u16, [u64; 3]>>,
    answers: Mutex<LastAnswers>,
    /// How often each expert was picked, by layer, then by its number.
    picks: Mutex<BTreeMap<u16, Vec<u64>>>,
    began: (Instant, SystemTime),
}

impl Default for Marks {
    fn default() -> Self {
        Self {
            times: Default::default(),
            layers: Mutex::default(),
            answers: Mutex::default(),
            picks: Mutex::default(),
            began: (Instant::now(), SystemTime::now()),
        }
    }
}

/// The nanoseconds from `since` to `now`.
fn nanos(since: Instant, now: Instant) -> u64 {
    u64::try_from((now - since).as_nanos()).unwrap_or(u64::MAX)
}

impl Marks {
    /// When the marks began, by the host's clock: for lining answers up with what other clocks recorded, such as another host's.
    pub const fn began(&self) -> SystemTime {
        self.began.1
    }

    /// Adds the time from `since` to now to `mark` of an exchange of `rows` rows, and returns now.
    pub fn add(&self, mark: Mark, rows: usize, since: Instant) -> Instant {
        let now = Instant::now();
        let nanos = nanos(since, now);
        let (count, total) = &self.times[usize::from(rows > DECODED)][mark as usize];
        count.fetch_add(1, Ordering::Relaxed);
        total.fetch_add(nanos, Ordering::Relaxed);
        now
    }

    /// Adds to [`Mark::Answer`] the time from `sent` to now, its reply of `reply` bytes usable, `landed` or copied, and keeps the
    /// exchange.
    pub fn answered(&self, sent: Sent, reply: usize, landed: bool) {
        let now = self.add(Mark::Answer, sent.rows, sent.at);
        let answer = Answered {
            step: sent.step,
            layer: sent.layer,
            peer: sent.peer,
            rows: sent.rows,
            request: sent.request,
            reply,
            landed,
            nanos: nanos(sent.at, now),
            at: nanos(self.began.0, now),
        };
        self.answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keep(answer, KEPT);
    }

    /// The last answers since the last [`clear`](Self::clear).
    pub fn answers(&self) -> LastAnswers {
        self.answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Counts each of `experts`, by number, as picked once by a row of `layer`.
    pub fn picked(&self, layer: u16, experts: impl IntoIterator<Item = u16>) {
        let mut picks = self.picks.lock().unwrap_or_else(PoisonError::into_inner);
        let counts = picks.entry(layer).or_default();
        for expert in experts.into_iter().map(usize::from) {
            if counts.len() <= expert {
                counts.resize(expert + 1, 0);
            }
            counts[expert] += 1;
        }
    }

    /// Each expert picked, by layer and number, and how often, in that order: of the layers that the pass splits, whichever rank ran
    /// the pick. [`clear`](Self::clear) keeps them, as the first steps' picks count as much as others'.
    pub fn picks(&self) -> Vec<(u16, u16, u64)> {
        let picks = self.picks.lock().unwrap_or_else(PoisonError::into_inner);
        let each = picks.iter().flat_map(|(&layer, counts)| {
            (0..=u16::MAX)
                .zip(counts)
                .filter(|&(_, &count)| count > 0)
                .map(move |(expert, &count)| (layer, expert, count))
        });
        each.collect()
    }

    /// Forgets what was taken, but for the picks: for leaving out the first steps.
    pub fn clear(&self) {
        for (count, total) in self.times.iter().flatten() {
            count.store(0, Ordering::Relaxed);
            total.store(0, Ordering::Relaxed);
        }
        self.layers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        *(self.answers.lock()).unwrap_or_else(PoisonError::into_inner) = LastAnswers::default();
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

    /// A request of step `step` to rank `peer`, sent now.
    fn sent(step: u64, peer: u16, rows: usize) -> Sent {
        Sent {
            step,
            layer: 3,
            peer,
            rows,
            request: 64,
            at: Instant::now(),
        }
    }

    #[test]
    fn each_answer_is_kept_and_counted_until_cleared() {
        let marks = Marks::default();
        marks.answered(sent(1, 2, 1), 4096, false);
        marks.answered(sent(2, 1, 3), 8192, true);

        let LastAnswers { kept, dropped } = marks.answers();
        assert_eq!(dropped, 0);
        let said = |a: &Answered| {
            (
                a.step, a.layer, a.peer, a.rows, a.request, a.reply, a.landed,
            )
        };
        let said: Vec<_> = kept.iter().map(said).collect();
        assert_eq!(
            said,
            [(1, 3, 2, 1, 64, 4096, false), (2, 3, 1, 3, 64, 8192, true)]
        );
        // Each was sent after the marks began, and answered in this order.
        assert!(kept.iter().all(|a| a.nanos <= a.at));
        assert!(kept[0].at <= kept[1].at);

        // Each also counts as an answer of its class: decoded, then longer.
        let answers: Vec<_> = (marks.means().into_iter())
            .map(|(name, decoded, count, ..)| (name, decoded, count))
            .collect();
        assert_eq!(answers, [("answer", true, 1), ("answer", false, 1)]);

        marks.clear();
        assert_eq!(marks.answers(), LastAnswers::default());
    }

    #[test]
    fn the_oldest_answers_go_first_and_are_counted() {
        let marks = Marks::default();
        let mut few = LastAnswers::default();
        for step in 1..=5 {
            marks.answered(sent(step, 1, 1), 0, false);
            few.keep(*marks.answers().kept.back().unwrap(), 3);
        }

        let steps: Vec<_> = few.kept.iter().map(|answer| answer.step).collect();
        assert_eq!((steps, few.dropped), (vec![3, 4, 5], 2));
    }

    #[test]
    fn picks_are_counted_by_expert_through_a_clear() {
        let marks = Marks::default();
        marks.picked(3, [5, 1, 5]);
        marks.picked(2, [7]);
        marks.clear();
        marks.picked(3, [5]);
        assert_eq!(marks.picks(), [(2, 7, 1), (3, 1, 1), (3, 5, 3)]);
    }
}
