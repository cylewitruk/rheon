//! Replays requests for experts of unlike sizes through ways of keeping them in one budget of memory:
//!
//! `arena (--recording FILE | --uses FILE) (--pages FILE | --sizes even|packed|escaped|tiers|rare|both|widths|hot-wide|hot-narrow|any|wide|models) [--gib G] [--tokens N]
//! [--textbook] [--classes N]... [--sure S]...`
//!
//! Books only: nothing is read. The rule of what to keep is the builder's default (`Faded`). The ways are equal slots as large
//! as the largest record, a budget of bytes without places (dropping the least worth first: what to compare an arena's packing with,
//! though not a bound on it), and an [arena](rheon_experts::arena) that clears the neighbours worth least, for each `--sure`. `--textbook`
//! adds the allocators everybody knows, for which the least worth leaves until one finds room. `--classes` adds slots of so many sizes, the
//! sizes that waste least, with the budget divided among them for good: by the records there are, by what the budget of bytes holds in other
//! requests made from `--uses`, and, with hindsight, by what it held; each has slots enough for any `--pinned` layers' experts at once. `--pages` has every expert's pages, `[[layer, expert, pages]…]`, as `reads`
//! writes them; otherwise only experts that are asked for have a size.
//!
//! Requests are a store recording's, or made from how often each expert was used (`[[layer, expert, uses]…]`): each session of
//! `--session` tokens tilts the layers' popularities anew, and some picks repeat those of the last four tokens. Prints one JSON line a
//! way, counting from `--warm` of the requests on: GiB read, the share of the budget that holds records, and µs that a
//! request that loads takes to order its layer and find room for all it lacks; with `--victims`, how much of what was idle is worth less
//! than each that leaves, and how much of what left is read again within one token and ten.

use std::{
    cell::Cell,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque, binary_heap::PeekMut},
    error,
    fs::File,
    io::BufReader,
    mem,
    path::PathBuf,
    time::Instant,
};

use clap::{Parser, ValueEnum, builder};
use rheon_bench::stats::{self, Draws};
use rheon_core::{ExpertKey, Priority};
use rheon_experts::{
    Faded, Fading, Keep as _,
    arena::{Arena, Fit, Look, Standing},
    recording::{self, Call, Event},
};

/// Pages of a GiB: pages are what a direct read's blocks are.
const GIB: f64 = 65_536.0;
/// Pages of a GLM-5.3 expert's 25,165,824 weights, for each bit of a weight; scales and biases take another half bit.
const PER_BIT: f64 = 192.0;

/// Bits of a weight, where experts have unlike widths.
const WIDTHS: [f64; 5] = [2.0, 3.0, 4.0, 6.0, 8.0];

/// Sizes of the experts' records.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Sizes {
    /// 4 bits each.
    Even,
    /// 4 bits each with their scales and biases as a palette: whole pages, as many as GLM-5.3's real records take.
    Packed,
    /// `bf16` with exponents escaped: whole pages, about as many as Qwen4's records take.
    Escaped,
    /// `bf16`, escaped for the half of each layer that is used least and plain for the others: no answer changes.
    Tiers,
    /// 2 bits for the half of each layer that is used least, 4 for the others.
    Rare,
    /// The same, all with palettes.
    Both,
    /// 2, 3, 4, 6 or 8 bits, at random.
    Widths,
    /// As many of each in each layer, the widest for the experts used most.
    HotWide,
    /// As many of each, the narrowest for the experts used most.
    HotNarrow,
    /// Any number of pages between half and one and a half times that of 4 bits.
    Any,
    /// Any between 0.5 and 14 MB, as many between 1 and 2 as between 5 and 10.
    Wide,
    /// Two models': every other layer's as `packed`, the others' of about 0.6 MB.
    Models,
}

/// Pages of GLM-5.3-Flash's 4-bit records with palettes, and how many of 6,665 take them (a rank's copy, from its headers).
const PACKED: [(u32, usize); 9] = [
    (793, 6),
    (794, 28),
    (795, 191),
    (796, 660),
    (797, 2102),
    (798, 3645),
    (799, 25),
    (800, 4),
    (802, 4),
];

/// Pages of Qwen4-35B-A3B's escaped records, and how many of 10,496 take them: a sweep of the payloads, with the two pages more that the
/// largest record takes as built.
const ESCAPED: [(u32, usize); 4] = [(277, 51), (278, 9492), (279, 939), (280, 14)];
/// Pages of its plain records.
const PLAIN: u32 = 384;

/// The pages of a record drawn from `of`.
fn drawn(of: &[(u32, usize)], draws: &mut Draws) -> u32 {
    let mut at = draws.below(of.iter().map(|(_, count)| count).sum());
    for &(pages, count) in of {
        if at < count {
            return pages;
        }
        at -= count;
    }
    of[0].0
}

/// Replay requests for experts through ways of keeping them.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version)]
struct Args {
    /// A store's recording.
    #[arg(long, required_unless_present = "uses")]
    recording: Option<PathBuf>,
    /// How often each expert was used, to give sizes by, and to make requests from if there is no recording.
    #[arg(long)]
    uses: Option<PathBuf>,
    /// Sizes of the records.
    #[arg(long, value_enum, required_unless_present = "pages")]
    sizes: Option<Sizes>,
    /// Pages of each expert's record.
    #[arg(long, conflicts_with = "sizes")]
    pages: Option<PathBuf>,
    /// Budgets.
    #[arg(long, num_args = 1.., default_values_t = [36.0])]
    gib: Vec<f64>,
    /// Tokens to make.
    #[arg(long, default_value_t = 2000)]
    tokens: usize,
    /// Tokens of a session.
    #[arg(long, default_value_t = 250)]
    session: usize,
    /// Whether every other session asks only every other layer: two models that take turns.
    #[arg(long)]
    turns: bool,
    /// How unlike the sessions' popularities are.
    #[arg(long, default_value_t = 1.0)]
    tilt: f64,
    /// The share of picks that repeat recent ones.
    #[arg(long, default_value_t = 0.35)]
    repeat: f64,
    /// Requests that go before what is counted, as a share.
    #[arg(long, default_value_t = 0.3)]
    warm: f64,
    /// How little of a run the arena takes to be holes as it decides to stop looking: 0 looks everywhere.
    #[arg(long, num_args = 1.., default_values_t = [1.0])]
    sure: Vec<f64>,
    /// The largest holes that the arena looks around.
    #[arg(long, num_args = 1.., default_values_t = [8])]
    holes: Vec<usize>,
    /// Also a buddy allocator, and arenas that evict the least worth until it fits.
    #[arg(long)]
    textbook: bool,
    /// Also slots of so many sizes.
    #[arg(long, num_args = 1.., value_parser = builder::RangedU64ValueParser::<usize>::new().range(1..))]
    classes: Vec<usize>,
    /// Whether to rank each expert that leaves among those there are, which is timed with the rest.
    #[arg(long)]
    victims: bool,
    /// Pages that an arena rounds sizes up to.
    #[arg(long, num_args = 1.., default_values_t = [1])]
    grain: Vec<u32>,
    /// Requests whose experts stay in use.
    #[arg(long, default_value_t = 2)]
    pinned: usize,
    /// Seed of what is drawn.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Checks the arena's books after every request.
    #[arg(long)]
    check: bool,
}

/// A step of a layer: its token, its rows, and how many use each expert.
struct Step {
    token: usize,
    layer: u16,
    rows: usize,
    uses: Vec<(u16, usize)>,
}

/// The needed requests of a recording.
fn recorded(path: &PathBuf) -> Result<Vec<Step>, Box<dyn error::Error>> {
    let lines = recording::read(BufReader::new(File::open(path)?))?;
    let steps = lines.into_iter().filter_map(|line| match line.event {
        Event::Call {
            call:
                Call::Request {
                    layer,
                    ids,
                    rows,
                    used,
                    demand: true,
                },
            leases: Some(_),
            ..
        } => {
            // Each expert once, as the store counts them; an attempt that failed isn't one.
            let uses: BTreeMap<u16, usize> = ids.into_iter().zip(used).collect();
            Some(Step {
                token: 0,
                layer,
                rows,
                uses: uses.into_iter().collect(),
            })
        }
        _ => None,
    });

    // Each token asks every layer once.
    let mut steps: Vec<Step> = steps.collect();
    let layers: BTreeSet<u16> = steps.iter().map(|step| step.layer).collect();
    for (at, step) in steps.iter_mut().enumerate() {
        step.token = at / layers.len();
    }
    Ok(steps)
}

/// A number between 0 and 1.
fn share(draws: &mut Draws) -> f64 {
    (draws.next() >> 11) as f64 / (1u64 << 53) as f64
}

/// One row a token through every layer, eight experts each.
fn made(
    args: &Args,
    path: &PathBuf,
    draws: &mut Draws,
) -> Result<Vec<Step>, Box<dyn error::Error>> {
    let counted: Vec<(u16, u16, f64)> = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    let mut layers: BTreeMap<u16, Vec<(u16, f64)>> = BTreeMap::new();
    for (layer, expert, uses) in counted {
        layers.entry(layer).or_default().push((expert, uses));
    }
    for experts in layers.values() {
        let used = experts.iter().filter(|(_, uses)| *uses > 0.0);
        if used
            .map(|(expert, _)| expert)
            .collect::<BTreeSet<_>>()
            .len()
            < 8
        {
            return Err("a layer of fewer experts than a row picks".into());
        }
    }

    let mut steps = Vec::with_capacity(args.tokens * layers.len());
    let mut tilted = layers.clone();
    let mut recent: BTreeMap<u16, VecDeque<Vec<u16>>> = BTreeMap::new();
    for token in 0..args.tokens {
        if token % args.session == 0 {
            for (layer, experts) in &layers {
                let tilted = tilted.get_mut(layer).ok_or("no layer")?;
                for (to, (expert, uses)) in tilted.iter_mut().zip(experts) {
                    // About normal.
                    let normal = (0..12).map(|_| share(draws)).sum::<f64>() - 6.0;
                    *to = (*expert, uses * (normal * args.tilt).exp());
                }
            }
        }
        for (&layer, experts) in &tilted {
            if args.turns && usize::from(layer) % 2 != token / args.session % 2 {
                continue;
            }
            let recent = recent.entry(layer).or_default();
            let mut ids: Vec<u16> = Vec::with_capacity(8);
            let all: f64 = experts.iter().map(|(_, weight)| weight).sum();
            while ids.len() < 8 {
                let expert = if !recent.is_empty() && share(draws) < args.repeat {
                    let back = &recent[draws.below(recent.len())];
                    back[draws.below(back.len())]
                } else {
                    let mut at = share(draws) * all;
                    let picked = experts.iter().find(|(_, weight)| {
                        at -= weight;
                        at < 0.0
                    });
                    picked.or(experts.last()).ok_or("no experts")?.0
                };
                if !ids.contains(&expert) {
                    ids.push(expert);
                }
            }
            recent.push_front(ids.clone());
            recent.truncate(4);
            steps.push(Step {
                token,
                layer,
                rows: 1,
                uses: ids.into_iter().map(|expert| (expert, 1)).collect(),
            });
        }
    }
    Ok(steps)
}

/// A buddy allocator: blocks of a power of two of pages, halved to fit and joined again with their other halves.
struct Buddy {
    /// Free blocks, by order and start.
    free: BTreeSet<(u32, u32)>,
    /// Each record's block, if it is here.
    places: Vec<Option<(u32, u32)>>,
}

impl Buddy {
    fn new(pages: u32, records: usize) -> Self {
        // The largest blocks that the pages divide into, each at a multiple of its size.
        let (mut free, mut start) = (BTreeSet::new(), 0);
        for order in (0..32).rev().filter(|order| pages >> order & 1 == 1) {
            free.insert((order, start));
            start += 1 << order;
        }
        Self {
            free,
            places: vec![None; records],
        }
    }

    fn fit(&mut self, record: u32, len: u32) -> bool {
        let wanted = len.next_power_of_two().ilog2();
        let Some(&(mut order, start)) = self.free.range((wanted, 0)..).next() else {
            return false;
        };
        self.free.remove(&(order, start));
        while order > wanted {
            order -= 1;
            self.free.insert((order, start + (1 << order)));
        }
        self.places[record as usize] = Some((order, start));
        true
    }

    fn remove(&mut self, record: u32) {
        let Some((mut order, mut start)) = self.places[record as usize].take() else {
            return;
        };
        while self.free.remove(&(order, start ^ (1 << order))) {
            start &= !(1 << order);
            order += 1;
        }
        self.free.insert((order, start));
    }
}

/// Slots of a few sizes, so many of each for good.
struct Classes {
    /// Pages of each class's slots, ever larger.
    tops: Vec<u32>,
    /// Slots of each that hold nothing.
    free: Vec<usize>,
    /// The class of each record's slot, if it is here.
    places: Vec<Option<usize>>,
}

impl Classes {
    /// The largest record of each of at most `count` classes, divided so that slots as large waste the fewest pages for `sizes`.
    fn tops(sizes: &[u32], count: usize) -> Vec<u32> {
        let mut many: BTreeMap<u32, u64> = BTreeMap::new();
        for &size in sizes {
            *many.entry(size).or_default() += 1;
        }
        let of: Vec<(u32, u64)> = many.into_iter().collect();

        // The fewest pages for the slots of the first so many sizes, and where the last class begins, class by class.
        let mut least: Vec<u64> = (0..=of.len())
            .map(|n| if n == 0 { 0 } else { u64::MAX })
            .collect();
        let mut begins: Vec<Vec<usize>> = Vec::new();
        for _ in 0..count.min(of.len()) {
            let mut next = vec![u64::MAX; of.len() + 1];
            let mut begin = vec![0; of.len() + 1];
            for end in 1..=of.len() {
                let (top, mut records) = (u64::from(of[end - 1].0), 0);
                for from in (0..end).rev() {
                    records += of[from].1;
                    let pages = least[from].saturating_add(top * records);
                    if pages < next[end] {
                        (next[end], begin[end]) = (pages, from);
                    }
                }
            }
            least = next;
            begins.push(begin);
        }

        let mut tops = Vec::new();
        let mut end = of.len();
        for begin in begins.iter().rev() {
            tops.push(of[end - 1].0);
            end = begin[end];
        }
        tops.reverse();
        tops
    }

    /// The class of the smallest slots that hold `size` pages.
    fn of(tops: &[u32], size: u32) -> usize {
        tops.partition_point(|&top| top < size)
    }

    /// The fewest slots of each class of `tops` with which any `layers` layers' records of `sizes`, of the layers `of`, fit at once.
    fn least(tops: &[u32], sizes: &[u32], of: &[u16], layers: usize) -> Vec<usize> {
        let mut least = vec![0; tops.len()];
        let mut above = 0;
        for class in (0..tops.len()).rev() {
            // Records too large for the class below go to this one or a larger one.
            let mut many: BTreeMap<u16, usize> = BTreeMap::new();
            for (&size, &layer) in sizes.iter().zip(of) {
                if Self::of(tops, size) >= class {
                    *many.entry(layer).or_default() += 1;
                }
            }
            let mut many: Vec<usize> = many.into_values().collect();
            many.sort_unstable_by_key(|&many| Reverse(many));
            let all: usize = many.iter().take(layers).sum();
            least[class] = all.saturating_sub(above);
            above += least[class];
        }
        least
    }

    /// `pages` divided among classes of `tops`: each has the slots that `least` says, and what is left goes to those whose `sizes`' records
    /// would take more in slots of theirs, each counted by its `weights`. None if there is too little for `least`.
    fn new(
        pages: u32,
        tops: Vec<u32>,
        (sizes, weights): (&[u32], &[u64]),
        least: &[usize],
    ) -> Option<Self> {
        let mut shares = vec![0.0; tops.len()];
        for (&size, &weight) in sizes.iter().zip(weights) {
            let class = Self::of(&tops, size);
            shares[class] += f64::from(tops[class]) * weight as f64;
        }
        let all: f64 = shares.iter().sum();
        let taken = |slots: &[usize]| -> u32 {
            let each = slots.iter().zip(&tops);
            each.map(|(slots, top)| *slots as u32 * top).sum()
        };
        let rest = f64::from(pages.checked_sub(taken(least))?);

        // How much more than its least each would have if there were no least.
        let more = shares.iter().zip(least.iter().zip(&tops));
        let more: Vec<f64> = more
            .map(|(share, (&least, &top))| {
                let wanted = f64::from(pages) * share / all.max(1.0);
                (wanted - least as f64 * f64::from(top)).max(0.0)
            })
            .collect();
        let every: f64 = more.iter().sum();
        let slots = |(more, (least, &top)): (&f64, (&usize, &u32))| {
            least + (rest * more / every.max(1.0) / f64::from(top)) as usize
        };
        let mut free: Vec<usize> = more
            .iter()
            .zip(least.iter().zip(&tops))
            .map(slots)
            .collect();

        // What is left over, for the largest that fit.
        let mut left = pages - taken(&free);
        for (free, &top) in free.iter_mut().zip(&tops).rev() {
            *free += (left / top) as usize;
            left %= top;
        }
        Some(Self {
            tops,
            free,
            places: vec![None; sizes.len()],
        })
    }

    /// Puts `record` of `size` pages in the smallest free slot that holds it, or else in that of the record of least worth among the smallest
    /// slots that hold it and of which any is idle. That record, if one leaves; none at all if there is no room.
    fn put<S: Fn(u32) -> Standing + Copy>(
        &mut self,
        (record, size): (u32, u32),
        idle: &mut Idle<'_, S>,
    ) -> Option<Option<u32>> {
        let least = Self::of(&self.tops, size);
        let free = (least..self.tops.len()).find(|&class| self.free[class] > 0);
        if let Some(class) = free {
            self.free[class] -= 1;
            self.places[record as usize] = Some(class);
            return Some(None);
        }

        for class in least..self.tops.len() {
            let gone = (0..)
                .map_while(|at| Some(idle.nth(at)?.0))
                .find(|&record| self.places[record as usize] == Some(class));
            if let Some(gone) = gone {
                self.places[gone as usize] = None;
                self.places[record as usize] = Some(class);
                return Some(Some(gone));
            }
        }
        None
    }
}

/// How an arena makes room.
#[derive(Clone, Copy, Debug)]
enum Room {
    /// The least worth leaves, wherever it is, until a hole is large enough.
    Naive(Fit),
    /// The neighbours worth least leave, looked for until so sure.
    Runs(Look),
}

/// Ways of keeping records.
enum Way {
    /// So many slots, each for one record.
    Slots {
        slots: usize,
        held: Vec<bool>,
        count: usize,
    },
    /// Slots of a few sizes.
    Classes(Classes),
    /// So many pages, wherever they are.
    Budget { free: u32, held: Vec<bool> },
    /// A buddy allocator; the least worth leaves until a block is large enough.
    Buddy(Buddy),
    /// An arena, how it makes room, and what it rounds sizes up to.
    Arena(Box<Arena>, Room, u32),
}

/// A layer's next record, the least worth first.
type Head = Reverse<(u64, u32, usize, usize)>;

/// The idle records of least worth, least first, found as they are asked for by merging the layers' orders.
struct Idle<'a, S> {
    order: &'a Order,
    /// Each layer's next: the bits of its worth, which order as worths do since none is negative, the record, the layer and its place.
    /// None before it is asked for any.
    heads: Option<BinaryHeap<Head>>,
    found: Vec<(u32, f64)>,
    /// How many of those found have been dropped, by ways that drop them in order.
    dropped: usize,
    standing: S,
}

impl<'a, S: Fn(u32) -> Standing + Copy> Idle<'a, S> {
    const fn new(order: &'a Order, standing: S) -> Self {
        Self {
            order,
            heads: None,
            found: Vec::new(),
            dropped: 0,
            standing,
        }
    }

    /// The record that is the `at`th of least worth, and its worth.
    fn nth(&mut self, at: usize) -> Option<(u32, f64)> {
        let (order, standing) = (self.order, self.standing);
        let head = |layer: usize, from: usize| order.head(layer, from, standing);
        let heads = self.heads.get_or_insert_with(|| {
            let heads = (0..order.0.len()).filter_map(|layer| head(layer, 0));
            heads.collect::<Vec<_>>().into()
        });
        while self.found.len() <= at {
            let mut least = heads.peek_mut()?;
            let Reverse((worth, record, layer, place)) = *least;
            self.found.push((record, f64::from_bits(worth)));
            if let Some(next) = head(layer, place + 1) {
                *least = next;
            } else {
                PeekMut::pop(least);
            }
        }
        Some(self.found[at])
    }

    /// The next to drop.
    fn drop_next(&mut self) -> Option<u32> {
        self.dropped += 1;
        Some(self.nth(self.dropped - 1)?.0)
    }
}

impl Way {
    fn holds(&self, record: u32) -> bool {
        match self {
            Self::Slots { held, .. } | Self::Budget { held, .. } => held[record as usize],
            Self::Classes(classes) => classes.places[record as usize].is_some(),
            Self::Buddy(buddy) => buddy.places[record as usize].is_some(),
            Self::Arena(arena, ..) => arena.holds(record),
        }
    }

    /// Forgets `record`, which is there.
    fn remove(&mut self, record: u32, sizes: &[u32]) {
        match self {
            Self::Slots { held, count, .. } => {
                held[record as usize] = false;
                *count -= 1;
            }
            Self::Budget { free, held } => {
                held[record as usize] = false;
                *free += sizes[record as usize];
            }
            Self::Classes(classes) => {
                if let Some(class) = classes.places[record as usize].take() {
                    classes.free[class] += 1;
                }
            }
            Self::Buddy(buddy) => buddy.remove(record),
            Self::Arena(arena, ..) => {
                arena.remove(record);
            }
        }
    }

    /// Puts `record` there, and those that leave into `evicted`, also if it fails: whether there is room.
    fn put<S: Fn(u32) -> Standing + Copy>(
        &mut self,
        record: u32,
        sizes: &[u32],
        idle: &mut Idle<'_, S>,
        evicted: &mut Vec<u32>,
    ) -> bool {
        let size = sizes[record as usize];
        match self {
            Self::Slots { slots, held, count } => {
                if count == slots {
                    let Some(gone) = idle.drop_next() else {
                        return false;
                    };
                    held[gone as usize] = false;
                    evicted.push(gone);
                } else {
                    *count += 1;
                }
                held[record as usize] = true;
            }
            Self::Classes(classes) => {
                let Some(gone) = classes.put((record, size), idle) else {
                    return false;
                };
                evicted.extend(gone);
            }
            Self::Budget { free, held } => {
                while *free < size {
                    let Some(gone) = idle.drop_next() else {
                        return false;
                    };
                    held[gone as usize] = false;
                    *free += sizes[gone as usize];
                    evicted.push(gone);
                }
                *free -= size;
                held[record as usize] = true;
            }
            Self::Buddy(buddy) => {
                while !buddy.fit(record, size) {
                    let Some(gone) = idle.drop_next() else {
                        return false;
                    };
                    buddy.remove(gone);
                    evicted.push(gone);
                }
            }
            Self::Arena(arena, Room::Naive(fit), grain) => {
                while arena
                    .fit(record, size.next_multiple_of(*grain), *fit)
                    .is_none()
                {
                    let Some(gone) = idle.drop_next() else {
                        return false;
                    };
                    arena.remove(gone);
                    evicted.push(gone);
                }
            }
            Self::Arena(arena, Room::Runs(look), grain) => {
                let wanted = (record, size.next_multiple_of(*grain));
                let standing = idle.standing;
                let least = (0..).map_while(|at| Some(idle.nth(at)?.0));
                let Some(placed) = arena.place(wanted, *look, least, standing) else {
                    return false;
                };
                evicted.extend(placed.evicted);
            }
        }
        true
    }
}

/// Records of each layer that were held, or asked for, when the layer's worths last changed: those of least worth first.
struct Order(Vec<Vec<(f64, u32)>>);

impl Order {
    /// The first idle record of `layer` from place `from` on.
    fn head(&self, layer: usize, from: usize, standing: impl Fn(u32) -> Standing) -> Option<Head> {
        let rest = self.0[layer].iter().enumerate().skip(from);
        let mut idle = rest.filter(|(_, (_, record))| standing(*record) != Standing::Pinned);
        let (at, &(worth, record)) = idle.next()?;
        Some(Reverse((worth.to_bits(), record, layer, at)))
    }
}

/// What a way did, once warm.
#[derive(Default)]
struct Did {
    asked: usize,
    loads: usize,
    /// Of each that left, the share of idle pages worth less, ranked before any of its load's left.
    ranks: Vec<f64>,
    /// The pages that left, and those of them that were read again within a token, and ten.
    gone: u64,
    soon: [u64; 2],
    /// How many requests each record was there after, under a budget of bytes.
    stays: Vec<u64>,
    /// Requests that found no room, and placed all they need in a cleared one.
    again: usize,
    /// Records of least worth found.
    looked: usize,
    read: u64,
    /// Shares of the budget that held records, summed over requests.
    filled: f64,
    requests: usize,
    /// µs of requests that load.
    found_us: Vec<f64>,
}

/// Replays `steps` through `way`.
fn replay(
    steps: &[Step],
    records: &BTreeMap<ExpertKey, u32>,
    sizes: &[u32],
    pages: u32,
    mut way: Way,
    args: &Args,
) -> Result<Did, Box<dyn error::Error>> {
    let mut rule = Faded::new(Fading {
        half_lives: [8.0, 32.0],
        weight: 0.2,
    })?;
    let mut keys: Vec<ExpertKey> = records.keys().copied().collect();
    keys.sort_by_key(|key| records[key]);
    let last = steps.iter().map(|step| step.layer).max().unwrap_or(0);
    let mut order = Order(vec![Vec::new(); usize::from(last) + 1]);
    let mut worth = vec![0.0; sizes.len()];
    let mut in_use = vec![0_usize; sizes.len()];
    let here = vec![Cell::new(false); sizes.len()];
    let mut using: VecDeque<Vec<u32>> = VecDeque::new();
    let warm = (steps.len() as f64 * args.warm) as usize;
    let (mut did, mut held) = (Did::default(), 0_u64);
    let mut gone_at: Vec<Option<usize>> = vec![None; sizes.len()];

    for (at, step) in steps.iter().enumerate() {
        // What it asks for is in use before anything makes way.
        let asked = step.uses.iter().map(|&(expert, _)| {
            records[&ExpertKey {
                layer: step.layer,
                expert,
            }]
        });
        let asked: Vec<u32> = asked.collect();
        for &record in &asked {
            in_use[record as usize] += 1;
        }
        using.push_back(asked.clone());
        if using.len() > args.pinned.max(1) {
            for record in using.pop_front().unwrap_or_default() {
                in_use[record as usize] -= 1;
            }
        }

        let start = Instant::now();
        let missed = asked.iter().copied().filter(|&record| !way.holds(record));
        let mut missed: Vec<u32> = missed.collect();
        let counted = at >= warm;
        let mut again = false;
        while !missed.is_empty() {
            missed.sort_by_key(|&record| Reverse(sizes[record as usize]));
            // One that has left can't leave again.
            let standing = |record: u32| {
                if in_use[record as usize] == 0 && here[record as usize].get() {
                    Standing::Idle(worth[record as usize])
                } else {
                    Standing::Pinned
                }
            };
            let mut idle = Idle::new(&order, standing);
            let mut placed = true;
            for &record in &missed {
                let mut evicted = Vec::new();
                placed = way.put(record, sizes, &mut idle, &mut evicted);
                if counted && args.victims {
                    // The share of what was idle, by pages, that is worth less than each.
                    let idle = |record: usize| here[record].get() && in_use[record] == 0;
                    let all = (0..sizes.len()).filter(|&record| idle(record));
                    let mut all: Vec<_> = all.map(|r| (worth[r], u64::from(sizes[r]))).collect();
                    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    let pages: u64 = all.iter().map(|(_, pages)| pages).sum();
                    for &gone in &evicted {
                        let less = all
                            .iter()
                            .take_while(|(value, _)| *value < worth[gone as usize]);
                        let less: u64 = less.map(|(_, pages)| pages).sum();
                        did.ranks.push(less as f64 / pages.max(1) as f64);
                        did.gone += u64::from(sizes[gone as usize]);
                        gone_at[gone as usize] = Some(step.token);
                    }
                }
                for &gone in &evicted {
                    if !here[gone as usize].replace(false) {
                        return Err("a record left twice".into());
                    }
                    held -= u64::from(sizes[gone as usize]);
                }
                if !placed {
                    break;
                }
                here[record as usize].set(true);
                held += u64::from(sizes[record as usize]);
            }
            did.looked += usize::from(counted) * idle.found.len();
            if placed {
                break;
            }

            // In a room as clear as it can be, once: only what other requests use stays.
            if mem::replace(&mut again, true) {
                return Err("no room".into());
            }
            did.again += usize::from(counted);
            let ours: BTreeSet<u32> = asked.iter().copied().collect();
            for record in 0..u32::try_from(sizes.len())? {
                let others = in_use[record as usize] - usize::from(ours.contains(&record));
                if others == 0 && here[record as usize].replace(false) {
                    way.remove(record, sizes);
                    held -= u64::from(sizes[record as usize]);
                }
            }
            missed = asked
                .iter()
                .copied()
                .filter(|&record| !way.holds(record))
                .collect();
        }
        for &record in &missed {
            if let Some(gone) = gone_at[record as usize].take() {
                for (within, soon) in [1, 10].into_iter().zip(&mut did.soon) {
                    let again = step.token - gone <= within;
                    *soon += u64::from(sizes[record as usize]) * u64::from(again);
                }
            }
        }
        if counted {
            did.loads += missed.len();
            did.read += missed
                .iter()
                .map(|&record| u64::from(sizes[record as usize]))
                .sum::<u64>();
        }

        // Then its uses count, as the store has it, and its layer is ordered anew. Others lose what left.
        rule.used_by(step.layer, step.rows, &step.uses, Priority::Demand);
        let of = &mut order.0[usize::from(step.layer)];
        of.retain(|&(_, record)| way.holds(record) && !missed.contains(&record));
        of.extend(missed.iter().map(|&record| (0.0, record)));
        for (value, record) in &mut *of {
            *value = rule.worth(keys[*record as usize]);
            worth[*record as usize] = *value;
        }
        of.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if counted && !missed.is_empty() {
            did.found_us.push(start.elapsed().as_secs_f64() * 1e6);
        }
        if args.check && held > u64::from(pages) {
            return Err("more than there is room for".into());
        }
        if args.check
            && let Way::Arena(arena, ..) = &way
        {
            arena.check()?;
        }
        if counted && let Way::Budget { held, .. } = &way {
            did.stays.resize(held.len(), 0);
            for (stays, held) in did.stays.iter_mut().zip(held) {
                *stays += u64::from(*held);
            }
        }
        if counted {
            did.asked += asked.len();
            did.requests += 1;
            did.filled += held as f64 / f64::from(pages);
        }
    }
    Ok(did)
}

fn main() -> Result<(), Box<dyn error::Error>> {
    let args = Args::parse();
    let mut draws = Draws::new(args.seed);
    let steps = match (&args.recording, &args.uses) {
        (Some(path), _) => recorded(path)?,
        (None, Some(path)) => made(&args, path, &mut draws)?,
        (None, None) => return Err("nothing to replay".into()),
    };

    // Each expert's record, and its size.
    let mut uses: BTreeMap<ExpertKey, usize> = BTreeMap::new();
    for step in &steps {
        for &(expert, rows) in &step.uses {
            let key = ExpertKey {
                layer: step.layer,
                expert,
            };
            *uses.entry(key).or_default() += rows;
        }
    }
    // Those of a file are all there are.
    let listed = args
        .pages
        .as_ref()
        .map(|path| -> Result<_, Box<dyn error::Error>> {
            let listed: Vec<(u16, u16, u32)> =
                serde_json::from_reader(BufReader::new(File::open(path)?))?;
            let listed = listed
                .into_iter()
                .map(|(layer, expert, pages)| (ExpertKey { layer, expert }, pages));
            Ok(listed.collect::<BTreeMap<_, _>>())
        });
    let listed = listed.transpose()?;
    if let Some(listed) = &listed {
        if uses.keys().any(|key| !listed.contains_key(key)) {
            return Err("an expert without a size".into());
        }
        for key in listed.keys() {
            uses.entry(*key).or_default();
        }
    }
    let records: BTreeMap<ExpertKey, u32> = uses.keys().copied().zip(0..).collect();
    // The half of each layer that is used least: from the counts that requests are made from, or else, with hindsight, from the requests.
    let mut by_layer: BTreeMap<u16, Vec<(usize, u16)>> = BTreeMap::new();
    for (key, &count) in &uses {
        by_layer
            .entry(key.layer)
            .or_default()
            .push((count, key.expert));
    }
    if let Some(path) = &args.uses {
        let counted: Vec<(u16, u16, usize)> =
            serde_json::from_reader(BufReader::new(File::open(path)?))?;
        by_layer.clear();
        for (layer, expert, count) in counted {
            by_layer.entry(layer).or_default().push((count, expert));
        }
    }
    let mut rare = BTreeSet::new();
    let mut ranked: BTreeMap<ExpertKey, f64> = BTreeMap::new();
    for (&layer, counts) in &mut by_layer {
        counts.sort_unstable();
        let half = &counts[..counts.len() / 2];
        rare.extend(half.iter().map(|&(_, expert)| ExpertKey { layer, expert }));
        // From 0 on, the least used first, below 1.
        for (at, &(_, expert)) in counts.iter().enumerate() {
            ranked.insert(ExpertKey { layer, expert }, at as f64 / counts.len() as f64);
        }
    }
    let rank = |key: &ExpertKey| ranked.get(key).copied().unwrap_or(0.0);
    let bits = |bits: f64| (PER_BIT * (bits + 0.5)) as u32;
    let mut drawn_as = |key: &ExpertKey, sizes| match sizes {
        Sizes::Even => bits(4.0),
        Sizes::Packed => drawn(&PACKED, &mut draws),
        Sizes::Escaped => drawn(&ESCAPED, &mut draws),
        Sizes::Tiers if rare.contains(key) => drawn(&ESCAPED, &mut draws),
        Sizes::Tiers => PLAIN,
        Sizes::Rare => bits(if rare.contains(key) { 2.0 } else { 4.0 }),
        // 2 bits fewer a weight, and a palette as large.
        Sizes::Both => {
            let fewer = if rare.contains(key) {
                2 * PER_BIT as u32
            } else {
                0
            };
            drawn(&PACKED, &mut draws) - fewer
        }
        Sizes::Widths => bits(WIDTHS[draws.below(5)]),
        Sizes::HotWide => bits(WIDTHS[(rank(key) * 5.0) as usize]),
        Sizes::HotNarrow => bits(WIDTHS[4 - (rank(key) * 5.0) as usize]),
        Sizes::Wide => (31.0 * (864.0_f64 / 31.0).powf(share(&mut draws))) as u32,
        Sizes::Models if key.layer.is_multiple_of(2) => drawn(&PACKED, &mut draws),
        Sizes::Models => 36 + draws.below(9) as u32,
        Sizes::Any => 432 + draws.below(865) as u32,
    };
    let sizes: Vec<u32> = match (&listed, args.sizes) {
        (Some(listed), _) => listed.values().copied().collect(),
        (None, Some(sizes)) => uses.keys().map(|key| drawn_as(key, sizes)).collect(),
        (None, None) => return Err("no sizes".into()),
    };
    let layers: Vec<u16> = records.keys().map(|key| key.layer).collect();
    let largest = sizes.iter().copied().max().ok_or("no experts")?;

    // Requests of other sessions, for the same experts, to divide classes by.
    let training = match &args.uses {
        Some(path) if !args.classes.is_empty() => {
            let mut steps = made(&args, path, &mut Draws::new(args.seed + 1_000))?;
            for step in &mut steps {
                let layer = step.layer;
                (step.uses)
                    .retain(|&(expert, _)| records.contains_key(&ExpertKey { layer, expert }));
            }
            steps
        }
        _ => Vec::new(),
    };

    for &gib in &args.gib {
        let pages = (gib * GIB) as u32;
        let none = vec![false; sizes.len()];
        let arena = || Box::new(Arena::new(&[pages]));
        let slots = Way::Slots {
            slots: (pages / largest) as usize,
            held: none.clone(),
            count: 0,
        };
        let budget = Way::Budget {
            free: pages,
            held: none,
        };
        let mut ways = vec![("slots".to_owned(), slots), ("budget".to_owned(), budget)];
        if args.textbook {
            let buddy = Way::Buddy(Buddy::new(pages, sizes.len()));
            ways.push(("buddy".to_owned(), buddy));
            for fit in [Fit::First, Fit::Best, Fit::Tlsf] {
                let way = Way::Arena(arena(), Room::Naive(fit), 1);
                ways.push((format!("least leaves, {fit:?} fit"), way));
            }
        }
        for &grain in &args.grain {
            for &sure in &args.sure {
                for &holes in &args.holes {
                    let way = Way::Arena(arena(), Room::Runs(Look { holes, sure }), grain);
                    ways.push((format!("runs sure={sure} holes={holes} grain={grain}"), way));
                }
            }
        }

        let mut best = None;
        let mut ways: VecDeque<(String, Way)> = ways.into();
        while let Some((name, way)) = ways.pop_front() {
            let classes = match &way {
                Way::Classes(classes) => {
                    let each = classes.tops.iter().zip(&classes.free);
                    Some(each.map(|(&top, &free)| (top, free)).collect::<Vec<_>>())
                }
                _ => None,
            };
            let did = match replay(&steps, &records, &sizes, pages, way, &args) {
                Ok(did) => did,
                // Another way may have room.
                Err(why) => {
                    let line =
                        serde_json::json!({"way": name, "gib": gib, "failed": why.to_string()});
                    println!("{line}");
                    continue;
                }
            };
            let read = did.read as f64 / GIB;
            if name == "budget" {
                best = Some(read);

                let mut weights = vec![("records", vec![1; sizes.len()])];
                if !training.is_empty() {
                    let budget = Way::Budget {
                        free: pages,
                        held: vec![false; sizes.len()],
                    };
                    let trained = replay(&training, &records, &sizes, pages, budget, &args)?;
                    weights.push(("training", trained.stays));
                }
                weights.push(("hindsight", did.stays.clone()));

                for &count in &args.classes {
                    let tops = Classes::tops(&sizes, count);
                    let least = Classes::least(&tops, &sizes, &layers, args.pinned);
                    for (by, weights) in &weights {
                        let weighted = (&sizes[..], &weights[..]);
                        let Some(classes) = Classes::new(pages, tops.clone(), weighted, &least)
                        else {
                            continue;
                        };
                        let name = format!("{} classes by {by}", tops.len());
                        ways.push_back((name, Way::Classes(classes)));
                    }
                }
            }
            let at = |share| stats::quantile(&did.found_us, share).unwrap_or(f64::NAN);
            let ranks = [0.5, 0.9, 0.99, 1.0].map(|share| stats::quantile(&did.ranks, share));
            let upper = did.ranks.iter().filter(|&&rank| rank > 0.5).count();
            let line = serde_json::json!({
                "way": name,
                "gib": gib,
                "classes": classes,
                "read_gib": read,
                "over_budget": best.map(|best| read / best - 1.0),
                "missed": did.loads as f64 / did.asked as f64,
                "ranks": ranks,
                "upper_half": upper as f64 / did.ranks.len().max(1) as f64,
                "read_again": did.soon.map(|soon| soon as f64 / did.gone.max(1) as f64),
                "again": did.again,
                "looked": did.looked as f64 / did.found_us.len() as f64,
                "filled": did.filled / did.requests as f64,
                "found_us": [at(0.5), at(0.99)],
            });
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rheon_bench::stats::Draws;

    use clap::Parser as _;

    use super::{
        Arena, Args, BTreeMap, Classes, Did, ExpertKey, Fit, Idle, Look, Order, Room, Standing,
        Step, Way, replay,
    };

    /// What `requests` of layer 0 do in an arena of eight pages that makes `room`, where only the current request's experts are in use.
    fn asked(requests: &[&[u16]], sizes: &[u32], room: Room) -> Did {
        let steps: Vec<Step> = (requests.iter())
            .map(|ids| Step {
                token: 0,
                layer: 0,
                rows: 1,
                uses: ids.iter().map(|&expert| (expert, 1)).collect(),
            })
            .collect();
        let key = |expert| ExpertKey { layer: 0, expert };
        let records: BTreeMap<ExpertKey, u32> = (0..).map(key).zip(0..sizes.len() as u32).collect();
        let line = "arena --uses none --sizes any --pinned 1 --warm 0 --check";
        let args = Args::try_parse_from(line.split(' ')).unwrap();
        let way = Way::Arena(Box::new(Arena::new(&[8])), room, 1);
        replay(&steps, &records, sizes, 8, way, &args).unwrap()
    }

    /// A request that fits only in a cleared room gets one, whatever left before it was refused.
    #[test]
    fn a_request_gets_a_cleared_room() {
        let runs = Room::Runs(Look {
            holes: 8,
            sure: 1.0,
        });
        for room in [runs, Room::Naive(Fit::Tlsf)] {
            // [A2 B4 C2], B worth least, and then two of four pages.
            let requests: [&[u16]; 6] = [&[0], &[1], &[2], &[0, 2], &[0, 2], &[3, 4]];
            let did = asked(&requests, &[2, 4, 2, 4, 4], room);
            assert_eq!((did.loads, did.read), (5, 16), "{room:?}");

            // [C3 A2, 3 free], and then A with one of four pages, which no run beside A holds.
            let did = asked(&[&[0], &[1], &[1, 2]], &[3, 2, 4], room);
            assert_eq!((did.again, did.loads, did.read), (1, 4, 11), "{room:?}");
        }
    }

    /// Classes end where slots waste least, have as many slots as fit, and lend larger free ones; the least worth of a class leaves it.
    #[test]
    fn classes_waste_little_and_evict_their_own() {
        let sizes = [2, 2, 2, 3, 7, 8];
        assert_eq!(Classes::tops(&sizes, 1), [8]);
        assert_eq!(Classes::tops(&sizes, 2), [3, 8]);
        assert_eq!(Classes::tops(&sizes, 9), [2, 3, 7, 8]);

        // Twelve pages for the small ones and sixteen for the large, as their slots would take, of 28; and what is left over.
        let with =
            |pages, least: &[usize]| Classes::new(pages, vec![3, 8], (&sizes, &[1; 6]), least);
        let classes = |pages| with(pages, &[0, 0]).unwrap();
        assert_eq!(classes(28).free, [4, 2]);
        assert_eq!(classes(15).free, [2, 1]);

        // Three large ones at the least leave four pages for a small one. Four have no room.
        assert_eq!(with(28, &[0, 3]).unwrap().free, [1, 3]);
        assert!(with(28, &[0, 4]).is_none());

        // Any one layer's fit: two small ones of layer 0, and of layer 1 one small and two large. Any two: all.
        let of = [0, 0, 1, 1, 1, 1];
        assert_eq!(Classes::least(&[3, 8], &sizes, &of, 1), [2, 2]);
        assert_eq!(Classes::least(&[3, 8], &sizes, &of, 2), [4, 2]);

        // Worth the least first: 4 of the large class, then 0 and 1.
        let order = Order(vec![vec![(1.0, 4), (2.0, 0), (3.0, 1)]]);
        let mut classes = classes(15);
        for record in [0, 1, 4] {
            let size = sizes[record as usize];
            let mut idle = Idle::new(&order, |_| Standing::Pinned);
            assert_eq!(classes.put((record, size), &mut idle), Some(None));
        }
        let mut idle = Idle::new(&order, |_| Standing::Idle(1.0));
        assert_eq!(classes.put((2, 2), &mut idle), Some(Some(0)));
        assert_eq!(classes.put((5, 8), &mut idle), Some(Some(4)));
        let mut idle = Idle::new(&order, |_| Standing::Pinned);
        assert_eq!(classes.put((3, 3), &mut idle), None);
    }

    /// Merging the layers' orders names every idle record once, as sorting them all does.
    #[test]
    fn the_least_worth_come_first() {
        let mut draws = Draws::new(3);
        for _ in 0..500 {
            let worths: Vec<f64> = (0..60).map(|_| draws.below(12) as f64).collect();
            let pinned: Vec<bool> = (0..60).map(|_| draws.below(4) == 0).collect();
            let mut order = Order(vec![Vec::new(); 5]);
            for (record, &worth) in (0..).zip(&worths) {
                order.0[draws.below(4)].push((worth, record));
            }
            for layer in &mut order.0 {
                layer.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let standing = |record: u32| {
                if pinned[record as usize] {
                    Standing::Pinned
                } else {
                    Standing::Idle(worths[record as usize])
                }
            };

            let mut idle = Idle::new(&order, standing);
            let got: Vec<_> = (0..).map_while(|at| idle.nth(at)).collect();
            assert!(got.is_sorted_by(|a, b| a.1 <= b.1));
            let mut records: Vec<u32> = got.iter().map(|&(record, _)| record).collect();
            records.sort_unstable();
            let want = (0..60).filter(|&record| !pinned[record as usize]);
            assert!(records.into_iter().eq(want));
            assert!(
                got.iter()
                    .all(|&(record, worth)| worths[record as usize] == worth)
            );
        }
    }
}
