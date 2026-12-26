//! A general arena: records of any size in ranges of pages, each where it fits, and neighbours that leave for one that fits nowhere.
//!
//! It only keeps books: its caller reads into the pages it names, once what left them is no longer used.
//!
//! Segments (records and holes) are linked by address, so that holes join as records leave. Holes are found as TLSF does. Where none is
//! large enough, a run of neighbouring segments is cleared: the one whose records are worth least, for their pages. No record moves.

use std::{collections::BTreeSet, iter, mem, ops::Range};

/// No segment.
const NONE: u32 = u32::MAX;

/// What a segment holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holds {
    /// Nothing.
    Free,
    /// The record of this number.
    Record(u32),
    /// The end of a range: no run crosses it.
    Wall,
    /// Nothing, and it isn't a segment: a node to use again.
    Unused,
}

/// Pages next to each other, between its neighbours by address.
#[derive(Clone, Copy, Debug)]
struct Segment {
    start: u32,
    len: u32,
    before: u32,
    after: u32,
    holds: Holds,
}

/// What a record is to the arena as it looks for room.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Standing {
    /// In use: it can't leave.
    Pinned,
    /// Idle, with how much a page of it is worth keeping: zero or more.
    Idle(f64),
}

/// Where a record went, and what left for it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    /// Its first page.
    pub start: u32,
    /// Those that left.
    pub evicted: Vec<u32>,
}

/// Second-level classes of a first-level one, as a power of two.
const SPLIT: u32 = 5;
/// Classes of holes: first-level ones up to 2^32 pages.
const CLASSES: usize = (32 - SPLIT as usize + 1) << SPLIT;

/// Holes by length, as TLSF keeps them (two-level segregated fit): a list for each class, 32 classes for each power of two, and bits that
/// say which lists hold any. Adding, removing and finding take the same few steps however many holes there are.
#[derive(Debug)]
struct Holes {
    heads: Vec<u32>,
    /// Each node's neighbours in its list, by node.
    links: Vec<[u32; 2]>,
    /// Which second-level lists of each first-level class hold any.
    second: [u32; 32],
    first: u32,
    count: usize,
}

impl Holes {
    fn new() -> Self {
        Self {
            heads: vec![NONE; CLASSES],
            links: Vec::new(),
            second: [0; 32],
            first: 0,
            count: 0,
        }
    }

    /// The class of holes of `len` pages: lengths below 32 have one each.
    const fn class(len: u32) -> usize {
        if len < 1 << SPLIT {
            return len as usize;
        }
        let shift = len.ilog2() - SPLIT;
        (((shift + 1) << SPLIT) + ((len >> shift) - (1 << SPLIT))) as usize
    }

    fn insert(&mut self, node: u32, len: u32) {
        let class = Self::class(len);
        let head = self.heads[class];
        if self.links.len() <= node as usize {
            self.links.resize(node as usize + 1, [NONE; 2]);
        }
        self.links[node as usize] = [NONE, head];
        if head != NONE {
            self.links[head as usize][0] = node;
        }
        self.heads[class] = node;
        self.second[class >> SPLIT] |= 1 << (class & 31);
        self.first |= 1 << (class >> SPLIT);
        self.count += 1;
    }

    fn remove(&mut self, node: u32, len: u32) {
        let class = Self::class(len);
        let [before, after] = self.links[node as usize];
        if after != NONE {
            self.links[after as usize][0] = before;
        }
        if before == NONE {
            self.heads[class] = after;
        } else {
            self.links[before as usize][1] = after;
        }
        if self.heads[class] == NONE {
            self.second[class >> SPLIT] &= !(1 << (class & 31));
            if self.second[class >> SPLIT] == 0 {
                self.first &= !(1 << (class >> SPLIT));
            }
        }
        self.count -= 1;
    }

    /// The holes of a class.
    fn of(&self, class: usize) -> impl Iterator<Item = u32> {
        let mut at = self.heads[class];
        iter::from_fn(move || {
            let node = at;
            at = *self.links.get(node as usize)?.last()?;
            Some(node)
        })
    }

    /// The first class above `class` that holds any.
    fn above(&self, class: usize) -> Option<usize> {
        let (row, column) = (class >> SPLIT, class & 31);
        let rest = self.second[row] & (u32::MAX << column) & !(1 << column);
        if rest != 0 {
            return Some((row << SPLIT) + rest.trailing_zeros() as usize);
        }
        // Two shifts, as one of 32 isn't one.
        let rows = self.first & (u32::MAX << row << 1);
        if rows == 0 {
            return None;
        }
        let row = rows.trailing_zeros() as usize;
        Some((row << SPLIT) + self.second[row].trailing_zeros() as usize)
    }

    /// A hole of at least `len` pages, if there is one: the smallest that does of a few of the length's own class, else one of the next
    /// class that holds any.
    fn find(&self, len: u32, segments: &[Segment]) -> Option<u32> {
        let class = Self::class(len);
        let pages = |node: u32| segments[node as usize].len;
        let own = || self.of(class).filter(|&node| pages(node) >= len);
        let few = self.of(class).take(LOOKED_AT);
        few.filter(|&node| pages(node) >= len)
            .min_by_key(|&node| pages(node))
            .or_else(|| self.above(class).map(|class| self.heads[class]))
            .or_else(|| own().next())
    }

    /// The holes from the class of the largest down.
    fn largest(&self) -> impl Iterator<Item = u32> {
        let rows = (0..32_usize)
            .rev()
            .filter(|&row| self.first >> row & 1 == 1);
        let classes = rows.flat_map(move |row| {
            let columns = (0..32)
                .rev()
                .filter(move |&column| self.second[row] >> column & 1 == 1);
            columns.map(move |column| (row << SPLIT) + column)
        });
        classes.flat_map(|class| self.of(class))
    }
}

/// Holes of a class that are looked at for the smallest.
const LOOKED_AT: usize = 32;

/// How a hole is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The one at the lowest address.
    First,
    /// The smallest.
    Best,
    /// Two-level segregated fit: a small enough one in a few steps.
    Tlsf,
}

/// How far an arena looks for the run to clear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// How many of the largest holes it looks around.
    pub holes: usize,
    /// How little of a run it takes to be holes as it decides to stop: 0 looks around every idle record and finds the best run there
    /// is, 1 is soonest done, and may miss one that is mostly holes.
    pub sure: f64,
}

/// A run of neighbours, by its first and last nodes, and what clearing it costs: what its records are worth, less where the room left over
/// is worth something.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    cost: f64,
    first: u32,
    last: u32,
}

/// A segment that a run could have, or lie beside: its node, its pages, and what its record is worth, for them; none for a hole.
type Near = (u32, u32, Option<f64>);

/// Records in ranges of pages.
#[derive(Debug)]
pub struct Arena {
    pages: u32,
    segments: Vec<Segment>,
    unused: Vec<u32>,
    first: u32,
    holes: Holes,
    /// Each record's segment, if it is here.
    places: Vec<u32>,
    free: u32,
    /// The pages of the smallest record there was.
    smallest: u32,
    /// Room to look at runs in.
    near: Vec<Near>,
}

impl Arena {
    /// So many free pages in each of `ranges`. Their pages are numbered on from one range to the next, with a page
    /// between them that nothing has.
    ///
    /// # Panics
    ///
    /// If a range is empty.
    pub fn new(ranges: &[u32]) -> Self {
        let mut arena = Self {
            pages: 0,
            segments: Vec::new(),
            unused: Vec::new(),
            first: NONE,
            holes: Holes::new(),
            places: Vec::new(),
            free: 0,
            smallest: u32::MAX,
            near: Vec::new(),
        };
        let mut last = NONE;
        for &pages in ranges {
            assert!(pages > 0, "a range of no pages");
            if last != NONE {
                last = arena.append(last, 1, Holds::Wall);
            }
            last = arena.append(last, pages, Holds::Free);
            arena.holes.insert(last, pages);
            arena.free += pages;
        }
        arena
    }

    /// Adds a segment of `len` pages behind segment `last`, the last: its node.
    fn append(&mut self, last: u32, len: u32, holds: Holds) -> u32 {
        let node = self.node(Segment {
            start: self.pages,
            len,
            before: last,
            after: NONE,
            holds,
        });
        if let Some(last) = self.segments.get_mut(last as usize) {
            last.after = node;
        } else {
            self.first = node;
        }
        self.pages += len;
        node
    }

    /// A node for `segment`: one to use again, or a new one.
    fn node(&mut self, segment: Segment) -> u32 {
        if let Some(node) = self.unused.pop() {
            self.segments[node as usize] = segment;
            return node;
        }
        self.segments.push(segment);
        u32::try_from(self.segments.len() - 1).unwrap_or(NONE)
    }

    /// The segment of `record`, if it is here.
    fn seat(&self, record: u32) -> Option<(u32, &Segment)> {
        let at = *self.places.get(record as usize)?;
        Some((at, self.segments.get(at as usize)?))
    }

    /// Whether `record` is here.
    pub fn holds(&self, record: u32) -> bool {
        self.seat(record).is_some()
    }

    /// The pages of `record`, if it is here.
    pub fn range(&self, record: u32) -> Option<Range<u32>> {
        let (_, segment) = self.seat(record)?;
        Some(segment.start..segment.start + segment.len)
    }

    /// Pages that hold nothing.
    pub const fn free(&self) -> u32 {
        self.free
    }

    /// How many holes there are.
    pub const fn holes(&self) -> usize {
        self.holes.count
    }

    /// Whether every hole is at the end of its range, so that whatever its records take together, more fit as if in one piece.
    pub fn is_gapless(&self) -> bool {
        self.all_holes().all(|hole| {
            let after = self
                .segments
                .get(self.segments[hole as usize].after as usize);
            after.is_none_or(|after| after.holds == Holds::Wall)
        })
    }

    /// Whether `len` pages could be cleared somewhere, given what `standing` says of the records.
    pub fn can_clear(&self, len: u32, standing: impl Fn(u32) -> Standing) -> bool {
        let (mut at, mut pages) = (self.first, 0);
        while let Some(segment) = self.segments.get(at as usize) {
            let stays = match segment.holds {
                Holds::Wall => true,
                Holds::Record(record) => standing(record) == Standing::Pinned,
                Holds::Free | Holds::Unused => false,
            };
            pages = if stays { 0 } else { pages + segment.len };
            if pages >= len {
                return true;
            }
            at = segment.after;
        }
        false
    }

    /// The nodes that are holes.
    fn all_holes(&self) -> impl Iterator<Item = u32> {
        self.holes.largest()
    }

    /// Puts `record`, which isn't here, into a hole of at least `len` pages, chosen as `fit` says: where it starts, if there is one.
    pub fn fit(&mut self, record: u32, len: u32, fit: Fit) -> Option<u32> {
        debug_assert!(!self.holds(record) && len > 0);
        let holes = || {
            self.all_holes()
                .filter(|&at| self.segments[at as usize].len >= len)
        };
        let hole = match fit {
            Fit::First => holes().min_by_key(|&at| self.segments[at as usize].start),
            Fit::Best => holes().min_by_key(|&at| self.segments[at as usize].len),
            Fit::Tlsf => self.holes.find(len, &self.segments),
        }?;
        Some(self.fill(hole, record, len))
    }

    /// Finds `len` pages, at least one, for `record`, which isn't here: a hole, or else the run of neighbours whose records are worth least, which leave.
    /// None, and nothing changes, if no run is long enough.
    ///
    /// Runs are looked for around the `look.holes` largest holes, and around the idle records, which `least` names by worth, the least
    /// first. It may name some again, or that have left, or are in use. That ends once runs of the records to come, of which all pages but
    /// a share of `1 - look.sure` would have to leave, cost no less than the best so far. `standing` says what any record here is.
    pub fn place(
        &mut self,
        (record, len): (u32, u32),
        look: Look,
        least: impl IntoIterator<Item = u32>,
        standing: impl Fn(u32) -> Standing,
    ) -> Option<Placed> {
        if let Some(start) = self.fit(record, len, Fit::Tlsf) {
            return Some(Placed {
                start,
                ..Placed::default()
            });
        }

        // A free page is worth as much as one of the record worth least that is worth anything, if some record fits in its hole: for a small
        // one, a large one that is worth little leaves before a small one that is worth much, as others can use what is left.
        let mut least = least.into_iter();
        let (mut first, mut price) = (Vec::new(), 0.0);
        while price == 0.0
            && let Some(seed) = least.next()
        {
            if let (true, Standing::Idle(worth)) = (self.holds(seed), standing(seed)) {
                price = worth;
                first.push(seed);
            }
        }
        let smallest = self.smallest.min(len);
        let value = |hole: u32| {
            if hole < smallest {
                0.0
            } else {
                price * f64::from(hole)
            }
        };

        let mut near = mem::take(&mut self.near);
        let mut best: Option<Run> = None;
        let mut weigh = |run: Option<Run>| {
            if let Some(run) = run
                && best.is_none_or(|best| run.cost < best.cost)
            {
                best = Some(run);
            }
            best.map_or(f64::INFINITY, |best| best.cost)
        };
        for hole in self.holes.largest().take(look.holes) {
            let seat = self.look_around(hole, len, &standing, &mut near);
            weigh(least_run(&near, seat, len, &value));
        }

        // No hole is large enough, so every run that is has an idle record.
        let mut cheapest = weigh(None);
        for seed in first.into_iter().chain(least) {
            let (Some((at, segment)), Standing::Idle(worth)) = (self.seat(seed), standing(seed))
            else {
                continue;
            };
            // Less than nothing is possible, where holes that fit no record join: 0 still looks on.
            if look.sure > 0.0 && worth * look.sure * f64::from(len) >= cheapest {
                break;
            }
            // Without a price, a run costs at least what its records are worth.
            if price == 0.0 && worth * f64::from(segment.len) >= cheapest {
                continue;
            }
            let seat = self.look_around(at, len, &standing, &mut near);
            cheapest = weigh(least_run(&near, seat, len, &value));
        }
        self.near = near;

        // Its records leave, and what is left of their pages is one hole.
        let Run { first, last, .. } = best?;
        let mut evicted = Vec::new();
        let mut at = first;
        loop {
            let segment = self.segments[at as usize];
            if let Holds::Record(gone) = segment.holds {
                evicted.push(gone);
            }
            if at == last {
                break;
            }
            at = segment.after;
        }
        let mut hole = first;
        for &gone in &evicted {
            hole = self.remove(gone);
        }
        Some(Placed {
            start: self.fill(hole, record, len),
            evicted,
        })
    }

    /// Makes segment `node`, whose record goes, a hole: the one that it is part of then.
    fn empty(&mut self, node: u32) -> u32 {
        let segment = &mut self.segments[node as usize];
        segment.holds = Holds::Free;
        let len = segment.len;
        self.free += len;
        self.holes.insert(node, len);
        self.join(node)
    }

    /// Forgets `record`, which is here: the hole where it was.
    pub fn remove(&mut self, record: u32) -> u32 {
        let node = self.places[record as usize];
        self.places[record as usize] = NONE;
        self.empty(node)
    }

    /// Puts into `near` the segments around `at`, a hole or an idle record, by address: as far as a run of `len` pages with it could need
    /// them, and a hole behind that on either side. Returns where `at` is among them.
    fn look_around(
        &self,
        at: u32,
        len: u32,
        standing: &impl Fn(u32) -> Standing,
        near: &mut Vec<Near>,
    ) -> usize {
        // None for a record in use, which ends every run.
        let segment = |at: u32| {
            let segment = self.segments.get(at as usize)?;
            let worth = match segment.holds {
                Holds::Record(record) => match standing(record) {
                    Standing::Idle(worth) => Some(worth * f64::from(segment.len)),
                    Standing::Pinned => return None,
                },
                Holds::Wall => return None,
                Holds::Free | Holds::Unused => None,
            };
            Some(((at, segment.len, worth), [segment.before, segment.after]))
        };
        near.clear();
        let Some((middle, beside)) = segment(at) else {
            return 0;
        };
        let side = |near: &mut Vec<Near>, way: usize| {
            let (mut next, mut pages) = (beside[way], middle.1);
            while let Some((found, beside)) = segment(next)
                && (pages < len || found.2.is_none())
            {
                near.push(found);
                pages += found.1;
                next = beside[way];
            }
        };
        side(near, 0);
        near.reverse();
        let seat = near.len();
        near.push(middle);
        side(near, 1);
        seat
    }

    /// Puts `record` at the start of `hole`: where it starts.
    fn fill(&mut self, hole: u32, record: u32, len: u32) -> u32 {
        let whole = self.segments[hole as usize];
        self.smallest = self.smallest.min(len);
        self.holes.remove(hole, whole.len);
        self.free -= len;
        let room = record as usize + 1;
        if self.places.len() < room {
            self.places.resize(room, NONE);
        }
        self.places[record as usize] = hole;
        self.segments[hole as usize].holds = Holds::Record(record);
        self.segments[hole as usize].len = len;
        if whole.len == len {
            return whole.start;
        }

        let rest = Segment {
            start: whole.start + len,
            len: whole.len - len,
            before: hole,
            after: whole.after,
            holds: Holds::Free,
        };
        let node = self.node(rest);
        self.segments[hole as usize].after = node;
        if whole.after != NONE {
            self.segments[whole.after as usize].before = node;
        }
        self.holes.insert(node, rest.len);
        whole.start
    }

    /// Joins hole `node` with the holes beside it: the hole that is left.
    fn join(&mut self, node: u32) -> u32 {
        let mut hole = node;
        let before = self.segments[node as usize].before;
        if before != NONE && self.segments[before as usize].holds == Holds::Free {
            self.absorb(before, node);
            hole = before;
        }
        let after = self.segments[hole as usize].after;
        if after != NONE && self.segments[after as usize].holds == Holds::Free {
            self.absorb(hole, after);
        }
        hole
    }

    /// Makes hole `next`, right behind hole `hole`, a part of it.
    fn absorb(&mut self, hole: u32, next: u32) {
        let (kept, gone) = (self.segments[hole as usize], self.segments[next as usize]);
        self.holes.remove(hole, kept.len);
        self.holes.remove(next, gone.len);
        self.segments[hole as usize].len += gone.len;
        self.segments[hole as usize].after = gone.after;
        if gone.after != NONE {
            self.segments[gone.after as usize].before = hole;
        }
        self.segments[next as usize].holds = Holds::Unused;
        self.unused.push(next);
        self.holes.insert(hole, kept.len + gone.len);
    }

    /// Checks everything that must hold of the books, and says what doesn't.
    pub fn check(&self) -> Result<(), String> {
        let (mut at, mut before, mut next, mut free, mut held) = (self.first, NONE, 0, 0, 0);
        let (mut after_hole, mut holes, mut walls) = (false, 0, 0);
        while at != NONE {
            let segment = self.segments[at as usize];
            if segment.start != next || segment.before != before || segment.len == 0 {
                return Err(format!("segment {at} is {segment:?}, expected at {next}"));
            }
            match segment.holds {
                Holds::Free if after_hole => return Err(format!("two holes at {next}")),
                Holds::Free
                    if !self
                        .holes
                        .of(Holes::class(segment.len))
                        .any(|hole| hole == at) =>
                {
                    return Err(format!("no hole {segment:?}"));
                }
                Holds::Free => {
                    free += segment.len;
                    holes += 1;
                }
                Holds::Record(record) if self.places[record as usize] != at => {
                    return Err(format!("record {record} isn't at {at}"));
                }
                Holds::Record(_) => held += 1,
                Holds::Wall => walls += 1,
                Holds::Unused => return Err(format!("unused segment {at} is linked")),
            }
            after_hole = segment.holds == Holds::Free;
            next += segment.len;
            (before, at) = (at, segment.after);
        }
        // Every node is a segment or to be used again, once.
        let unused: BTreeSet<u32> = self.unused.iter().copied().collect();
        let is_unused = |node: &u32| {
            let segment = self.segments.get(*node as usize);
            segment.is_some_and(|segment| segment.holds == Holds::Unused)
        };
        let nodes = held + holes + walls + unused.len();
        if nodes != self.segments.len()
            || unused.len() != self.unused.len()
            || !unused.iter().all(is_unused)
        {
            return Err(format!("{nodes} nodes of {}", self.segments.len()));
        }

        // The lists have the holes and no other, linked both ways, and the bits say which hold any.
        let mut listed = 0;
        for class in 0..CLASSES {
            let mut before = NONE;
            for node in self.holes.of(class) {
                if self.holes.links[node as usize][0] != before {
                    return Err(format!("hole {node} isn't linked back"));
                }
                before = node;
                listed += 1;
            }
            let (row, column) = (class >> SPLIT, class & 31);
            let any = before != NONE;
            if any != (self.holes.second[row] >> column & 1 == 1)
                || any && self.holes.first >> row & 1 == 0
            {
                return Err(format!("the bits of class {class} are wrong"));
            }
        }
        if listed != holes {
            return Err(format!("{listed} holes are listed of {holes}"));
        }
        let placed = self.places.iter().filter(|&&at| at != NONE).count();
        if (next, free, held, holes) != (self.pages, self.free, placed, self.holes.count) {
            return Err(format!(
                "ends at {next}, {free} free, {held} records, {holes} holes"
            ));
        }
        Ok(())
    }
}

/// Of the runs of `near` that have its segment `seat` and at least `len` pages, the one that costs least, where a hole of so many pages is
/// worth what `value` says: what its records are worth, and the holes that it takes and joins, less the hole that is there then.
fn least_run(near: &[Near], seat: usize, len: u32, value: &impl Fn(u32) -> f64) -> Option<Run> {
    // For each start, the shortest run: a longer one frees pages that aren't needed yet.
    let (mut end, mut pages, mut lost, mut holes) = (0, 0, 0.0, 0.0);
    let mut best: Option<Run> = None;
    for start in 0..=seat.min(near.len().saturating_sub(1)) {
        while end < near.len() && (pages < len || end <= seat) {
            let (_, more, worth) = near[end];
            pages += more;
            match worth {
                Some(worth) => lost += worth,
                None => holes += value(more),
            }
            end += 1;
        }
        if pages < len {
            break;
        }

        // What is left over joins the holes on either side.
        let before = start.checked_sub(1).and_then(|before| near.get(before));
        let beside = [before, near.get(end)].into_iter().flatten();
        let beside = beside.filter(|(.., worth)| worth.is_none());
        let (joined, taken) = beside.fold((pages - len, holes), |(joined, taken), (_, more, _)| {
            (joined + more, taken + value(*more))
        });
        let cost = lost + taken - value(joined);
        if best.is_none_or(|best| cost < best.cost) {
            best = Some(Run {
                cost,
                first: near[start].0,
                last: near[end - 1].0,
            });
        }

        // What is left of a much larger sum is mostly its rounding.
        let (_, less, worth) = near[start];
        pages -= less;
        match worth {
            None => holes = (holes - value(less)).max(0.0),
            Some(worth) if lost - worth < lost * 1e-6 => {
                let rest = near[start + 1..end].iter();
                lost = rest.filter_map(|(.., worth)| *worth).sum();
            }
            Some(worth) => lost -= worth,
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use rheon_bench::stats::Draws;

    use super::{Arena, BTreeSet, Fit, Holds, Look, Placed, Standing};

    /// A small arena, and what its records are worth, if they are idle.
    struct Case {
        arena: Arena,
        idle: Vec<Option<f64>>,
    }

    impl Case {
        /// The idle records here, by worth.
        fn order(&self) -> Vec<u32> {
            let idle = (0..).zip(&self.idle);
            let idle = idle.filter_map(|(record, worth)| Some((record, (*worth)?)));
            let mut order: Vec<_> = idle
                .filter(|&(record, _)| self.arena.holds(record))
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            order.into_iter().map(|(record, _)| record).collect()
        }

        /// Every run of at least `len` pages without a record in use: what it costs, its records, and whether it is the shortest from where
        /// it starts.
        fn runs(&self, len: u32) -> Vec<(f64, BTreeSet<u32>, bool)> {
            let order = self.order();
            let mut worths = order
                .iter()
                .map(|&record| self.idle[record as usize].unwrap());
            let price = worths.find(|&worth| worth > 0.0).unwrap_or(0.0);
            let smallest = self.arena.smallest.min(len);
            let value = |hole: u32| {
                if hole < smallest {
                    0.0
                } else {
                    price * f64::from(hole)
                }
            };

            let mut runs = Vec::new();
            let mut start = self.arena.first;
            while let Some(first) = self.arena.segments.get(start as usize) {
                let (mut at, mut pages, mut cost) = (start, 0, 0.0);
                let (mut records, mut shortest) = (BTreeSet::new(), true);
                while let Some(segment) = self.arena.segments.get(at as usize) {
                    cost += match segment.holds {
                        Holds::Record(record) => {
                            let Some(worth) = self.idle[record as usize] else {
                                break;
                            };
                            records.insert(record);
                            worth * f64::from(segment.len)
                        }
                        Holds::Wall => break,
                        Holds::Free | Holds::Unused => value(segment.len),
                    };
                    pages += segment.len;
                    if pages >= len {
                        // The holes on either side join what is left over.
                        let beside = [first.before, segment.after];
                        let beside = beside.map(|at| self.arena.segments.get(at as usize));
                        let holes = beside.into_iter().flatten();
                        let holes = holes.filter(|beside| beside.holds == Holds::Free);
                        let holes: Vec<u32> = holes.map(|hole| hole.len).collect();
                        let taken: f64 = holes.iter().map(|&hole| value(hole)).sum();
                        let joined = value(pages - len + holes.iter().sum::<u32>());
                        runs.push((cost + taken - joined, records.clone(), shortest));
                        shortest = false;
                    }
                    at = segment.after;
                }
                start = first.after;
            }
            runs
        }

        fn place(&mut self, record: u32, len: u32, look: Look) -> Option<Placed> {
            let (order, idle) = (self.order(), self.idle.clone());
            let standing =
                |record: u32| idle[record as usize].map_or(Standing::Pinned, Standing::Idle);
            self.arena.place((record, len), look, order, standing)
        }
    }

    /// A number below `n`.
    fn below(draws: &mut Draws, n: u32) -> u32 {
        u32::try_from(draws.below(n as usize)).unwrap()
    }

    /// Records come and go at random, some in use. Only what is said to leave does, nothing else changes its place, room is refused only
    /// where there is none, and looking everywhere finds the cheapest run there is.
    #[test]
    fn only_the_cheapest_run_leaves() {
        const RECORDS: u32 = 40;
        for (holes, sure) in [(0, 0.0), (8, 0.0), (0, 0.5), (0, 1.0), (4, 1.0)] {
            let look = Look { holes, sure };
            let mut draws = Draws::new(7);
            let sizes: Vec<u32> = (0..RECORDS).map(|_| 1 + below(&mut draws, 40)).collect();
            let mut case = Case {
                arena: Arena::new(&[120, 60, 120]),
                idle: vec![None; RECORDS as usize],
            };
            let (mut evicted, mut several, mut refused) = (0, 0, 0);
            for _ in 0..20_000 {
                // Worths are whole, so that their sums are exact, and often equal.
                for worth in &mut case.idle {
                    *worth = (draws.below(5) > 1).then(|| f64::from(below(&mut draws, 30)));
                }
                let record = below(&mut draws, RECORDS);
                if case.arena.holds(record) {
                    if draws.below(4) == 0 {
                        case.arena.remove(record);
                        case.arena.check().unwrap();
                    }
                    continue;
                }

                let len = sizes[record as usize];
                let runs = case.runs(len);
                let was: Vec<_> = (0..RECORDS).map(|r| case.arena.range(r)).collect();
                let placed = case.place(record, len, look);
                case.arena.check().unwrap();
                let Some(placed) = placed else {
                    assert_eq!(runs.len(), 0);
                    assert!((0..RECORDS).all(|r| case.arena.range(r) == was[r as usize]));
                    refused += 1;
                    continue;
                };

                let gone: BTreeSet<u32> = placed.evicted.iter().copied().collect();
                assert_eq!(gone.len(), placed.evicted.len());
                for other in (0..RECORDS).filter(|other| *other != record) {
                    let now = case.arena.range(other);
                    if gone.contains(&other) {
                        assert!(now.is_none() && was[other as usize].is_some());
                    } else {
                        assert_eq!(now, was[other as usize]);
                    }
                }
                assert_eq!(
                    case.arena.range(record),
                    Some(placed.start..placed.start + len)
                );
                // All of a run, and where it looks everywhere, one that costs no more than any that is as short as it can be.
                let of = runs.iter().filter(|(_, records, _)| *records == gone);
                let cost = of.map(|(cost, ..)| *cost).min_by(f64::total_cmp).unwrap();
                let short = runs.iter().filter(|(.., shortest)| *shortest);
                let least = short
                    .map(|(cost, ..)| *cost)
                    .min_by(f64::total_cmp)
                    .unwrap();
                if sure == 0.0 && !gone.is_empty() {
                    assert!(cost <= least, "{cost} {least}");
                }
                evicted += gone.len();
                several += usize::from(gone.len() > 1);
            }
            assert!(
                evicted > 1_000 && several > 100 && refused > 10,
                "{evicted} {several} {refused}"
            );
        }
    }

    /// A small record takes the place of a large one that is worth little, and leaves room, before that of a small one that is worth much.
    #[test]
    fn room_left_over_counts() {
        let look = Look {
            holes: 8,
            sure: 1.0,
        };
        let mut case = Case {
            arena: Arena::new(&[110]),
            idle: vec![Some(1.0), Some(5.0), None],
        };
        for (record, len) in [(0, 100), (1, 10)] {
            case.arena.fit(record, len, Fit::Tlsf).unwrap();
        }
        assert_eq!(case.place(2, 10, look).unwrap().evicted, [0]);
        case.arena.check().unwrap();
    }

    /// The holes on either side of a record join as it leaves: that is worth more than a cheaper one alone. One worth nothing doesn't make
    /// free pages worth nothing.
    #[test]
    fn joining_holes_counts() {
        let look = Look {
            holes: 8,
            sure: 0.0,
        };
        let mut case = Case {
            arena: Arena::new(&[17]),
            idle: vec![Some(1.0), None, None, Some(1.5), None, None],
        };
        // [0 of 4, 1 in use, a hole of 2, 3 of 4, a hole of 2, 5 in use].
        for (record, len) in [(0, 4), (1, 4), (2, 2), (3, 4), (4, 2), (5, 1)] {
            case.arena.fit(record, len, Fit::First).unwrap();
        }
        case.arena.smallest = 4;
        for hole in [2, 4] {
            case.arena.remove(hole);
        }
        assert_eq!(case.place(2, 4, look).unwrap().evicted, [3]);
        case.arena.check().unwrap();
    }

    /// The run may need neighbours on both sides of the record of least worth, and many of them.
    #[test]
    fn a_run_reaches_both_ways_and_far() {
        let mut case = Case {
            arena: Arena::new(&[9]),
            idle: vec![Some(5.0); 10],
        };
        for record in 0..9 {
            assert_eq!(case.arena.fit(record, 1, Fit::Tlsf), Some(record));
        }
        case.idle[4] = Some(1.0);
        let placed = case
            .place(
                9,
                9,
                Look {
                    holes: 0,
                    sure: 1.0,
                },
            )
            .unwrap();
        assert_eq!((placed.start, placed.evicted), (0, (0..9).collect()));
        case.arena.check().unwrap();
    }

    /// Worths of very unlike sizes don't lose the small ones: a run worth a little isn't taken for one worth nothing.
    #[test]
    fn a_small_worth_beside_a_large_one_counts() {
        let look = Look {
            holes: 8,
            sure: 0.0,
        };
        let mut case = Case {
            arena: Arena::new(&[8]),
            idle: vec![
                Some(1.0),
                Some(1e-20),
                None,
                Some(0.0),
                None,
                Some(0.0),
                None,
            ],
        };
        for (record, len) in [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 3)] {
            case.arena.fit(record, len, Fit::Tlsf).unwrap();
        }
        case.arena.remove(2);
        assert_eq!(case.place(6, 3, look).unwrap().evicted, [5]);
    }

    /// A record worth more a page, beside a large hole, leaves before one that is worth less but has no hole.
    #[test]
    fn a_large_hole_makes_its_neighbour_cheap() {
        let look = Look {
            holes: 8,
            sure: 1.0,
        };
        let mut case = Case {
            arena: Arena::new(&[2208]),
            idle: vec![None, Some(0.8), Some(1.0), None],
        };
        for (record, len) in [(0, 480), (1, 864), (2, 480)] {
            case.arena.fit(record, len, Fit::Tlsf).unwrap();
        }
        assert_eq!(case.place(3, 864, look).unwrap().evicted, [2]);
        case.arena.check().unwrap();
    }
}
